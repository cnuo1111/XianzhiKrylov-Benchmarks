#include "XianzhiKrylovAPI.h"
#include "common/matrix_io.hpp"

#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

const char* status_name(xianzhikrylov_status_t st) {
    switch (st) {
        case XIANZHIKRYLOV_SUCCESS: return "SUCCESS";
        case XIANZHIKRYLOV_CONVERGED: return "CONVERGED";
        case XIANZHIKRYLOV_MAX_ITERATIONS: return "MAX_ITERATIONS";
        case XIANZHIKRYLOV_BREAKDOWN: return "BREAKDOWN";
        case XIANZHIKRYLOV_INVALID_ARGUMENT: return "INVALID_ARGUMENT";
        case XIANZHIKRYLOV_UNSUPPORTED: return "UNSUPPORTED";
        case XIANZHIKRYLOV_STALE_SYSTEM: return "STALE_SYSTEM";
        case XIANZHIKRYLOV_DEVICE_ERROR: return "DEVICE_ERROR";
        case XIANZHIKRYLOV_STATE_ERROR: return "STATE_ERROR";
        case XIANZHIKRYLOV_RESIDUAL_MISMATCH: return "RESIDUAL_MISMATCH";
        case XIANZHIKRYLOV_STAGNATED: return "STAGNATED";
        case XIANZHIKRYLOV_LICENSE_ERROR: return "LICENSE_ERROR";
        default: return "ERROR";
    }
}

std::string capture_print_info(xianzhikrylov_handle_t handle) {
    std::fflush(stdout);
    FILE* tmp = std::tmpfile();
    if (!tmp) return {};
    const int saved_fd = ::dup(STDOUT_FILENO);
    if (saved_fd < 0) {
        std::fclose(tmp);
        return {};
    }
    ::dup2(fileno(tmp), STDOUT_FILENO);
    (void)xianzhikrylov_print_info(handle);
    std::fflush(stdout);
    ::dup2(saved_fd, STDOUT_FILENO);
    ::close(saved_fd);

    std::rewind(tmp);
    std::string captured;
    char buf[4096];
    while (std::fgets(buf, sizeof(buf), tmp) != nullptr) {
        captured += buf;
    }
    std::fclose(tmp);
    return captured;
}

bool extract_uint_field(const std::string& text, const std::string& key, uint64_t& out) {
    const std::string token = key + "=";
    size_t pos = text.find(token);
    while (pos != std::string::npos) {
        if (pos == 0 || text[pos - 1] == ' ' || text[pos - 1] == '\n' || text[pos - 1] == '\t') {
            const char* p = text.c_str() + pos + token.size();
            char* endp = nullptr;
            const unsigned long long val = std::strtoull(p, &endp, 10);
            if (endp != p) {
                out = static_cast<uint64_t>(val);
                return true;
            }
        }
        pos = text.find(token, pos + token.size());
    }
    return false;
}

std::string extract_error_line(const std::string& text) {
    size_t pos = text.find("error=");
    if (pos == std::string::npos) return {};
    pos += 6;
    const size_t eol = text.find('\n', pos);
    std::string msg = (eol == std::string::npos) ? text.substr(pos) : text.substr(pos, eol - pos);
    while (!msg.empty() && (msg.back() == '\r' || msg.back() == ' ')) msg.pop_back();
    return msg;
}

std::string detect_xk_version() {
    Dl_info dli{};
    if (dladdr(reinterpret_cast<const void*>(&xianzhikrylov_create), &dli) == 0 || !dli.dli_fname) {
        return "unknown";
    }
    std::string lib_path = dli.dli_fname;
    if (char* rp = ::realpath(dli.dli_fname, nullptr)) {
        lib_path = rp;
        std::free(rp);
    }

    // Try SDK_INFO.json located in parent of lib/
    const size_t slash1 = lib_path.rfind('/');
    if (slash1 != std::string::npos) {
        const size_t slash2 = lib_path.rfind('/', slash1 - 1);
        if (slash2 != std::string::npos) {
            const std::string sdk_info_path = lib_path.substr(0, slash2) + "/SDK_INFO.json";
            std::ifstream in(sdk_info_path);
            if (in) {
                std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                const size_t vpos = content.find("\"version\"");
                if (vpos != std::string::npos) {
                    const size_t q1 = content.find('"', content.find(':', vpos));
                    if (q1 != std::string::npos) {
                        const size_t q2 = content.find('"', q1 + 1);
                        if (q2 != std::string::npos && q2 > q1 + 1) {
                            return content.substr(q1 + 1, q2 - q1 - 1);
                        }
                    }
                }
            }
        }
    }

    // Fallback to parsing libXianzhiKrylov.so.MAJOR.MINOR.PATCH
    const size_t base_pos = lib_path.rfind('/');
    const std::string base = (base_pos == std::string::npos) ? lib_path : lib_path.substr(base_pos + 1);
    const std::string prefix = "libXianzhiKrylov.so.";
    if (base.rfind(prefix, 0) == 0) {
        std::string ver = base.substr(prefix.size());
        const size_t d1 = ver.find('.');
        if (d1 != std::string::npos) {
            const size_t d2 = ver.find('.', d1 + 1);
            if (d2 != std::string::npos) return ver.substr(0, d2);
        }
        return ver;
    }
    return "unknown";
}

struct Args {
    std::string matrix_path;
    std::string format = "auto";
    std::string rhs_path;
    std::string strategy = "custom";
    std::string config_path;
    std::string output_path;
    uint32_t block_size = 1;
    int device_id = 0;
    int warmup = 5;
    int measured = 5;
    double rtol = 1e-8;
    bool inspect_only = false;
};

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        auto need_val = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing argument for ") + name);
            return argv[++i];
        };
        if (flag == "--matrix") a.matrix_path = need_val("--matrix");
        else if (flag == "--format") a.format = need_val("--format");
        else if (flag == "--rhs") a.rhs_path = need_val("--rhs");
        else if (flag == "--strategy") a.strategy = need_val("--strategy");
        else if (flag == "--config") a.config_path = need_val("--config");
        else if (flag == "--output") a.output_path = need_val("--output");
        else if (flag == "--block-size") a.block_size = static_cast<uint32_t>(std::stoul(need_val("--block-size")));
        else if (flag == "--device") a.device_id = std::stoi(need_val("--device"));
        else if (flag == "--warmup") a.warmup = std::stoi(need_val("--warmup"));
        else if (flag == "--measured") a.measured = std::stoi(need_val("--measured"));
        else if (flag == "--rtol") a.rtol = std::stod(need_val("--rtol"));
        else if (flag == "--inspect-only") a.inspect_only = true;
        else throw std::runtime_error("unknown flag: " + flag);
    }
    if (a.matrix_path.empty() || a.output_path.empty()) {
        throw std::runtime_error("usage: xk_runner --matrix PATH --output JSON [--inspect-only | --config JSON]");
    }
    if (!a.inspect_only && a.config_path.empty()) {
        throw std::runtime_error("--config JSON is required unless --inspect-only is set");
    }
    if (a.warmup < 0 || a.measured < 1) {
        throw std::runtime_error("--warmup must be >= 0 and --measured >= 1");
    }
    if (a.block_size != 1 && (a.block_size < 2 || a.block_size > 5)) {
        throw std::runtime_error("--block-size must be 1, 2, 3, 4, or 5");
    }
    return a;
}

struct RoundRecord {
    int round = 0;
    bool is_warmup = false;
    std::string status;
    uint64_t iterations = 0;
    double true_residual = std::numeric_limits<double>::quiet_NaN();
    double setup_ms = std::numeric_limits<double>::quiet_NaN();
    double solve_ms = std::numeric_limits<double>::quiet_NaN();
    double total_ms = std::numeric_limits<double>::quiet_NaN();
    std::string error;
};

void write_json_file(const std::string& path, const std::string& body) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot open output file '" + path + "'");
    out << body << '\n';
}

struct DeviceBuffers {
    void* d_row_offsets = nullptr;
    void* d_col_indices = nullptr;
    void* d_diag_pos = nullptr;
    double* d_values = nullptr;
    double* d_rhs = nullptr;
    double* d_x = nullptr;
    ~DeviceBuffers() {
        if (d_row_offsets) cudaFree(d_row_offsets);
        if (d_col_indices) cudaFree(d_col_indices);
        if (d_diag_pos) cudaFree(d_diag_pos);
        if (d_values) cudaFree(d_values);
        if (d_rhs) cudaFree(d_rhs);
        if (d_x) cudaFree(d_x);
    }
};

template <typename T>
void cuda_alloc(T** ptr, size_t bytes, const char* what) {
    void* raw = nullptr;
    cuda_check(cudaMalloc(&raw, bytes), what);
    *ptr = static_cast<T*>(raw);
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    try {
        args = parse_args(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xk_runner error: %s\n", e.what());
        return 2;
    }

    if (args.inspect_only) {
        try {
            const std::string fmt = bench_io::detect_format(args.matrix_path, args.format);
            const auto csr = bench_io::load_matrix(args.matrix_path, fmt);
            const auto p = bench_io::inspect_csr(csr);
            std::ostringstream os;
            os << "{\n"
               << "  \"format\": \"" << bench_io::json_escape(fmt) << "\",\n"
               << "  \"rows\": " << p.rows << ",\n"
               << "  \"cols\": " << p.cols << ",\n"
               << "  \"nnz\": " << p.nnz << ",\n"
               << "  \"has_zero_diagonal\": " << (p.has_zero_diagonal ? "true" : "false") << ",\n"
               << "  \"missing_diagonal_rows\": " << p.missing_diagonal_rows << ",\n"
               << "  \"is_numerically_symmetric\": " << (p.is_numerically_symmetric ? "true" : "false") << ",\n"
               << "  \"all_diag_positive\": " << (p.all_diag_positive ? "true" : "false") << ",\n"
               << "  \"is_spd_candidate\": " << (p.is_spd_candidate ? "true" : "false") << ",\n"
               << "  \"max_row_nnz\": " << p.max_row_nnz << ",\n"
               << "  \"median_row_nnz\": " << bench_io::json_double(p.median_row_nnz) << "\n"
               << "}";
            write_json_file(args.output_path, os.str());
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "xk_runner inspect error: %s\n", e.what());
            return 1;
        }
    }

    std::string gpu_name = "unknown";
    const std::string xk_version = detect_xk_version();
    std::vector<RoundRecord> rounds;
    std::string final_status = "ERROR";
    std::string final_error;
    uint64_t final_iterations = 0;
    double final_residual = std::numeric_limits<double>::quiet_NaN();
    double med_setup_ms = std::numeric_limits<double>::quiet_NaN();
    double med_solve_ms = std::numeric_limits<double>::quiet_NaN();
    double med_total_ms = std::numeric_limits<double>::quiet_NaN();

    try {
        cuda_check(cudaSetDevice(args.device_id), "cudaSetDevice");
        cudaDeviceProp props{};
        cuda_check(cudaGetDeviceProperties(&props, args.device_id), "cudaGetDeviceProperties");
        gpu_name = props.name;

        const std::string fmt = bench_io::detect_format(args.matrix_path, args.format);
        const auto csr = bench_io::load_matrix(args.matrix_path, fmt);
        const std::vector<double> rhs = args.rhs_path.empty()
            ? bench_io::generate_rhs_A_ones(csr)
            : bench_io::load_rhs_vector(args.rhs_path, csr.rows, "auto");

        DeviceBuffers dev;
        xianzhikrylov_matrix_data_t md{};
        md.abi_version = XIANZHIKRYLOV_ABI_VERSION;
        md.struct_size = sizeof(md);
        md.value_type = XIANZHIKRYLOV_FP64;
        md.block_layout = XIANZHIKRYLOV_BLOCK_ROW_MAJOR;
        md.memory_space = XIANZHIKRYLOV_DEVICE;
        md.device_id = args.device_id;

        if (args.block_size == 1) {
            const size_t rp_bytes = (static_cast<size_t>(csr.rows) + 1) * sizeof(int32_t);
            const size_t ci_bytes = static_cast<size_t>(csr.nnz) * sizeof(int32_t);
            const size_t va_bytes = static_cast<size_t>(csr.nnz) * sizeof(double);
            cuda_alloc(&dev.d_row_offsets, rp_bytes, "cudaMalloc row_offsets");
            cuda_alloc(&dev.d_col_indices, ci_bytes ? ci_bytes : sizeof(int32_t), "cudaMalloc col_indices");
            cuda_alloc(&dev.d_values, va_bytes ? va_bytes : sizeof(double), "cudaMalloc values");
            cuda_check(cudaMemcpy(dev.d_row_offsets, csr.row_offsets.data(), rp_bytes, cudaMemcpyHostToDevice), "H2D row_offsets");
            if (ci_bytes) cuda_check(cudaMemcpy(dev.d_col_indices, csr.column_indices.data(), ci_bytes, cudaMemcpyHostToDevice), "H2D col_indices");
            if (va_bytes) cuda_check(cudaMemcpy(dev.d_values, csr.values.data(), va_bytes, cudaMemcpyHostToDevice), "H2D values");

            md.format = XIANZHIKRYLOV_CSR;
            md.index_type = XIANZHIKRYLOV_INDEX_I32;
            md.block_size = 1;
            md.rows = csr.rows;
            md.columns = csr.cols;
            md.entries = csr.nnz;
            md.row_offsets = {dev.d_row_offsets, static_cast<uint64_t>(rp_bytes)};
            md.column_indices = {dev.d_col_indices, static_cast<uint64_t>(ci_bytes)};
            md.values = {dev.d_values, static_cast<uint64_t>(va_bytes)};
        } else {
            const auto bsr = bench_io::csr_to_bsr(csr, args.block_size);
            const size_t rp_bytes = (static_cast<size_t>(bsr.block_rows) + 1) * sizeof(uint64_t);
            const size_t ci_bytes = static_cast<size_t>(bsr.block_nnz) * sizeof(uint64_t);
            const size_t dp_bytes = static_cast<size_t>(bsr.block_rows) * sizeof(uint64_t);
            const size_t va_bytes = bsr.values.size() * sizeof(double);
            cuda_alloc(&dev.d_row_offsets, rp_bytes, "cudaMalloc bsr row_offsets");
            cuda_alloc(&dev.d_col_indices, ci_bytes ? ci_bytes : sizeof(uint64_t), "cudaMalloc bsr col_indices");
            cuda_alloc(&dev.d_diag_pos, dp_bytes, "cudaMalloc bsr diag_positions");
            cuda_alloc(&dev.d_values, va_bytes ? va_bytes : sizeof(double), "cudaMalloc bsr values");
            cuda_check(cudaMemcpy(dev.d_row_offsets, bsr.row_offsets.data(), rp_bytes, cudaMemcpyHostToDevice), "H2D bsr row_offsets");
            if (ci_bytes) cuda_check(cudaMemcpy(dev.d_col_indices, bsr.column_indices.data(), ci_bytes, cudaMemcpyHostToDevice), "H2D bsr col_indices");
            cuda_check(cudaMemcpy(dev.d_diag_pos, bsr.diagonal_positions.data(), dp_bytes, cudaMemcpyHostToDevice), "H2D bsr diag_positions");
            if (va_bytes) cuda_check(cudaMemcpy(dev.d_values, bsr.values.data(), va_bytes, cudaMemcpyHostToDevice), "H2D bsr values");

            md.format = XIANZHIKRYLOV_BSR;
            md.index_type = XIANZHIKRYLOV_INDEX_I64;
            md.block_size = bsr.block_size;
            md.rows = static_cast<int64_t>(bsr.block_rows);
            md.columns = static_cast<int64_t>(bsr.block_cols);
            md.entries = static_cast<int64_t>(bsr.block_nnz);
            md.row_offsets = {dev.d_row_offsets, static_cast<uint64_t>(rp_bytes)};
            md.column_indices = {dev.d_col_indices, static_cast<uint64_t>(ci_bytes)};
            md.diagonal_positions = {dev.d_diag_pos, static_cast<uint64_t>(dp_bytes)};
            md.values = {dev.d_values, static_cast<uint64_t>(va_bytes)};
        }

        const size_t vec_bytes = static_cast<size_t>(csr.rows) * sizeof(double);
        cuda_alloc(&dev.d_rhs, vec_bytes, "cudaMalloc rhs");
        cuda_alloc(&dev.d_x, vec_bytes, "cudaMalloc x");
        cuda_check(cudaMemcpy(dev.d_rhs, rhs.data(), vec_bytes, cudaMemcpyHostToDevice), "H2D rhs");
        cuda_check(cudaMemset(dev.d_x, 0, vec_bytes), "cudaMemset x");
        cuda_check(cudaDeviceSynchronize(), "upload sync");

        xianzhikrylov_matrix_t mat_obj = nullptr;
        xianzhikrylov_vector_t b_obj = nullptr;
        xianzhikrylov_vector_t x_obj = nullptr;
        if (xianzhikrylov_matrix_create(&mat_obj, &md) != XIANZHIKRYLOV_SUCCESS ||
            xianzhikrylov_vector_create(&b_obj, csr.rows, dev.d_rhs, XIANZHIKRYLOV_FP64, XIANZHIKRYLOV_DEVICE) != XIANZHIKRYLOV_SUCCESS ||
            xianzhikrylov_vector_create(&x_obj, csr.rows, dev.d_x, XIANZHIKRYLOV_FP64, XIANZHIKRYLOV_DEVICE) != XIANZHIKRYLOV_SUCCESS) {
            if (x_obj) (void)xianzhikrylov_vector_destroy(x_obj);
            if (b_obj) (void)xianzhikrylov_vector_destroy(b_obj);
            if (mat_obj) (void)xianzhikrylov_matrix_destroy(mat_obj);
            throw std::runtime_error("failed to create XianzhiKrylov device descriptors");
        }

        const int total_rounds = args.warmup + args.measured;
        std::vector<double> h_x(static_cast<size_t>(csr.rows), 0.0);
        std::vector<double> timed_setup, timed_solve, timed_total;
        bool all_passed = true;

        for (int r = 1; r <= total_rounds; ++r) {
            RoundRecord rec;
            rec.round = r;
            rec.is_warmup = (r <= args.warmup);

            cuda_check(cudaMemset(dev.d_x, 0, vec_bytes), "cudaMemset x reset");
            xianzhikrylov_handle_t handle = nullptr;
            xianzhikrylov_status_t st = xianzhikrylov_create(args.device_id, &handle);
            if (st != XIANZHIKRYLOV_SUCCESS) {
                rec.status = status_name(st);
                rec.error = "xianzhikrylov_create failed";
                rounds.push_back(rec);
                all_passed = false;
                break;
            }

            st = xianzhikrylov_config_set(handle, XIANZHIKRYLOV_CONFIG_FILE, args.config_path.c_str());
            if (st != XIANZHIKRYLOV_SUCCESS) {
                const std::string info = capture_print_info(handle);
                (void)xianzhikrylov_destroy(handle);
                rec.status = status_name(st);
                rec.error = extract_error_line(info);
                if (rec.error.empty()) rec.error = "xianzhikrylov_config_set failed";
                rounds.push_back(rec);
                all_passed = false;
                break;
            }

            cuda_check(cudaDeviceSynchronize(), "pre-round sync");
            const auto t0 = Clock::now();
            const xianzhikrylov_status_t st_a =
                xianzhikrylov_execute(handle, XIANZHIKRYLOV_PHASE_ANALYSIS, mat_obj, nullptr, nullptr);
            xianzhikrylov_status_t st_n = XIANZHIKRYLOV_SUCCESS;
            if (st_a == XIANZHIKRYLOV_SUCCESS) {
                st_n = xianzhikrylov_execute(handle, XIANZHIKRYLOV_PHASE_NUMERIC_PREPARE, mat_obj, nullptr, nullptr);
            }
            cuda_check(cudaDeviceSynchronize(), "setup sync");
            const auto t1 = Clock::now();

            xianzhikrylov_status_t st_s = XIANZHIKRYLOV_SUCCESS;
            if (st_a == XIANZHIKRYLOV_SUCCESS && st_n == XIANZHIKRYLOV_SUCCESS) {
                st_s = xianzhikrylov_execute(handle, XIANZHIKRYLOV_PHASE_SOLVE, mat_obj, x_obj, b_obj);
            }
            cuda_check(cudaDeviceSynchronize(), "solve sync");
            const auto t2 = Clock::now();

            const std::string info = capture_print_info(handle);
            (void)xianzhikrylov_destroy(handle);

            rec.setup_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            rec.solve_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            rec.total_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
            (void)extract_uint_field(info, "iterations", rec.iterations);

            if (st_a != XIANZHIKRYLOV_SUCCESS) {
                rec.status = status_name(st_a);
                rec.error = extract_error_line(info);
                rounds.push_back(rec);
                all_passed = false;
                break;
            }
            if (st_n != XIANZHIKRYLOV_SUCCESS) {
                rec.status = status_name(st_n);
                rec.error = extract_error_line(info);
                rounds.push_back(rec);
                all_passed = false;
                break;
            }

            if (st_s == XIANZHIKRYLOV_CONVERGED ||
                st_s == XIANZHIKRYLOV_MAX_ITERATIONS ||
                st_s == XIANZHIKRYLOV_STAGNATED ||
                st_s == XIANZHIKRYLOV_RESIDUAL_MISMATCH ||
                st_s == XIANZHIKRYLOV_BREAKDOWN) {
                cuda_check(cudaMemcpy(h_x.data(), dev.d_x, vec_bytes, cudaMemcpyDeviceToHost), "D2H x");
                const bool fin = std::all_of(h_x.begin(), h_x.end(), [](double v) { return std::isfinite(v); });
                if (fin) {
                    rec.true_residual = bench_io::true_rel_residual_l2(csr, rhs, h_x);
                }
            }

            if (st_s == XIANZHIKRYLOV_CONVERGED) {
                if (std::isfinite(rec.true_residual) && rec.true_residual <= args.rtol) {
                    rec.status = "CONVERGED";
                } else {
                    rec.status = "RESIDUAL_MISMATCH";
                }
            } else {
                rec.status = status_name(st_s);
                rec.error = extract_error_line(info);
            }

            rounds.push_back(rec);
            if (rec.status != "CONVERGED") {
                all_passed = false;
                break;
            }
            if (!rec.is_warmup) {
                timed_setup.push_back(rec.setup_ms);
                timed_solve.push_back(rec.solve_ms);
                timed_total.push_back(rec.total_ms);
            }
        }

        (void)xianzhikrylov_vector_destroy(x_obj);
        (void)xianzhikrylov_vector_destroy(b_obj);
        (void)xianzhikrylov_matrix_destroy(mat_obj);

        if (!rounds.empty()) {
            const auto& last = rounds.back();
            final_status = last.status;
            final_error = last.error;
            final_iterations = last.iterations;
            final_residual = last.true_residual;
        }
        if (all_passed && timed_total.size() == static_cast<size_t>(args.measured)) {
            med_setup_ms = bench_io::median_of(timed_setup);
            med_solve_ms = bench_io::median_of(timed_solve);
            med_total_ms = bench_io::median_of(timed_total);
            double max_res = 0.0;
            for (const auto& rec : rounds) {
                if (!rec.is_warmup && std::isfinite(rec.true_residual)) {
                    max_res = std::max(max_res, rec.true_residual);
                }
            }
            final_residual = max_res;
        }
    } catch (const std::exception& e) {
        final_status = "ERROR";
        final_error = e.what();
    }

    std::ostringstream os;
    os << "{\n"
       << "  \"library\": \"xianzhikrylov\",\n"
       << "  \"version\": \"" << bench_io::json_escape(xk_version) << "\",\n"
       << "  \"gpu\": \"" << bench_io::json_escape(gpu_name) << "\",\n"
       << "  \"strategy\": \"" << bench_io::json_escape(args.strategy) << "\",\n"
       << "  \"status\": \"" << bench_io::json_escape(final_status) << "\",\n"
       << "  \"iterations\": " << final_iterations << ",\n"
       << "  \"true_residual\": " << bench_io::json_double(final_residual) << ",\n"
       << "  \"setup_ms\": " << bench_io::json_ms(med_setup_ms) << ",\n"
       << "  \"solve_ms\": " << bench_io::json_ms(med_solve_ms) << ",\n"
       << "  \"total_ms\": " << bench_io::json_ms(med_total_ms) << ",\n"
       << "  \"error\": " << (final_error.empty() ? "null" : ("\"" + bench_io::json_escape(final_error) + "\"")) << ",\n"
       << "  \"rounds\": [";
    for (size_t i = 0; i < rounds.size(); ++i) {
        const auto& rec = rounds[i];
        os << (i == 0 ? "\n" : ",\n")
           << "    {\"round\": " << rec.round
           << ", \"warmup\": " << (rec.is_warmup ? "true" : "false")
           << ", \"status\": \"" << bench_io::json_escape(rec.status) << "\""
           << ", \"iterations\": " << rec.iterations
           << ", \"true_residual\": " << bench_io::json_double(rec.true_residual)
           << ", \"setup_ms\": " << bench_io::json_ms(rec.setup_ms)
           << ", \"solve_ms\": " << bench_io::json_ms(rec.solve_ms)
           << ", \"total_ms\": " << bench_io::json_ms(rec.total_ms)
           << "}";
    }
    os << (rounds.empty() ? "]\n" : "\n  ]\n") << "}";

    try {
        write_json_file(args.output_path, os.str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xk_runner write error: %s\n", e.what());
        return 1;
    }
    return 0;
}
