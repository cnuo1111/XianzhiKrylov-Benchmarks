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
#include <utility>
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

    const size_t slash1 = lib_path.rfind('/');
    if (slash1 != std::string::npos && slash1 > 0) {
        const size_t slash2 = lib_path.rfind('/', slash1 - 1);
        if (slash2 != std::string::npos) {
            const std::string sdk_info_path = lib_path.substr(0, slash2) + "/SDK_INFO.json";
            std::ifstream in(sdk_info_path);
            if (in) {
                std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                const size_t vpos = content.find("\"version\"");
                if (vpos != std::string::npos) {
                    const size_t colon = content.find(':', vpos);
                    if (colon != std::string::npos) {
                        const size_t q1 = content.find('"', colon);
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
    }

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

std::pair<int, int> base_tier_rounds(int64_t rows, uint64_t stored_scalars) {
    if (rows >= 10000000LL || stored_scalars >= 100000000ULL) return {0, 1};
    if (rows >= 1000000LL || stored_scalars >= 10000000ULL) return {2, 3};
    return {5, 5};
}

struct Args {
    std::string matrix_path;
    std::string format = "auto";
    std::string rhs_path;
    std::string config_dir;
    std::string output_path;
    std::string spd = "auto";
    uint32_t block_size = 1;
    int device_id = 0;
    int warmup = -1;
    int measured = -1;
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
        else if (flag == "--config-dir") a.config_dir = need_val("--config-dir");
        else if (flag == "--output") a.output_path = need_val("--output");
        else if (flag == "--block-size") a.block_size = static_cast<uint32_t>(std::stoul(need_val("--block-size")));
        else if (flag == "--spd") a.spd = need_val("--spd");
        else if (flag == "--device") a.device_id = std::stoi(need_val("--device"));
        else if (flag == "--warmup") a.warmup = std::stoi(need_val("--warmup"));
        else if (flag == "--measured") a.measured = std::stoi(need_val("--measured"));
        else if (flag == "--rtol") a.rtol = std::stod(need_val("--rtol"));
        else if (flag == "--inspect-only") a.inspect_only = true;
        else throw std::runtime_error("unknown flag: " + flag);
    }
    if (a.matrix_path.empty() || a.output_path.empty()) {
        throw std::runtime_error("usage: xk_runner --matrix PATH --output JSON [--inspect-only | --config-dir DIR]");
    }
    if (!a.inspect_only && a.config_dir.empty()) {
        throw std::runtime_error("--config-dir DIR is required unless --inspect-only is set");
    }
    if (a.spd != "auto" && a.spd != "true" && a.spd != "false") {
        throw std::runtime_error("--spd must be auto, true, or false");
    }
    if (a.warmup < -1 || a.measured < -1 || a.measured == 0) {
        throw std::runtime_error("invalid --warmup / --measured values");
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

struct StrategyOutcome {
    std::string id;
    std::string status = "ERROR";
    uint64_t iterations = 0;
    double true_residual = std::numeric_limits<double>::quiet_NaN();
    double setup_ms = std::numeric_limits<double>::quiet_NaN();
    double solve_ms = std::numeric_limits<double>::quiet_NaN();
    double total_ms = std::numeric_limits<double>::quiet_NaN();
    int effective_warmup = 0;
    int effective_measured = 0;
    std::string error;
    std::vector<RoundRecord> rounds;
};

void write_json_file(const std::string& path, const std::string& body) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot open output file '" + path + "'");
    out << body << '\n';
}

template <typename T>
void cuda_alloc(T** ptr, size_t bytes, const char* what) {
    void* raw = nullptr;
    cuda_check(cudaMalloc(&raw, bytes), what);
    *ptr = static_cast<T*>(raw);
}

struct MatrixDeviceMemory {
    void* d_row_offsets = nullptr;
    void* d_col_indices = nullptr;
    void* d_diag_pos = nullptr;
    double* d_values = nullptr;
    void release() {
        if (d_row_offsets) { cudaFree(d_row_offsets); d_row_offsets = nullptr; }
        if (d_col_indices) { cudaFree(d_col_indices); d_col_indices = nullptr; }
        if (d_diag_pos) { cudaFree(d_diag_pos); d_diag_pos = nullptr; }
        if (d_values) { cudaFree(d_values); d_values = nullptr; }
    }
    ~MatrixDeviceMemory() { release(); }
};

struct VectorDeviceMemory {
    double* d_rhs = nullptr;
    double* d_x = nullptr;
    ~VectorDeviceMemory() {
        if (d_rhs) cudaFree(d_rhs);
        if (d_x) cudaFree(d_x);
    }
};

StrategyOutcome run_one_strategy(
    const std::string& strategy_id,
    const std::string& config_path,
    int device_id,
    xianzhikrylov_matrix_t mat_obj,
    xianzhikrylov_vector_t b_obj,
    xianzhikrylov_vector_t x_obj,
    double* d_x,
    const bench_io::CsrMatrix& csr,
    const std::vector<double>& rhs,
    int base_warmup,
    int base_measured,
    bool allow_adaptive,
    double rtol) {
    StrategyOutcome out;
    out.id = strategy_id;

    try {
        const size_t vec_bytes = static_cast<size_t>(csr.rows) * sizeof(double);
        std::vector<double> h_x(static_cast<size_t>(csr.rows), 0.0);
        std::vector<double> timed_setup, timed_solve, timed_total;
        int target_w = base_warmup;
        int target_m = base_measured;
        bool all_passed = true;

        for (int r = 1; r <= target_w + target_m; ++r) {
            RoundRecord rec;
            rec.round = r;
            rec.is_warmup = (r <= target_w);

            cuda_check(cudaMemset(d_x, 0, vec_bytes), "cudaMemset x reset");
            xianzhikrylov_handle_t handle = nullptr;
            xianzhikrylov_status_t st = xianzhikrylov_create(device_id, &handle);
            if (st != XIANZHIKRYLOV_SUCCESS) {
                rec.status = status_name(st);
                rec.error = "xianzhikrylov_create failed";
                out.rounds.push_back(rec);
                all_passed = false;
                break;
            }

            st = xianzhikrylov_config_set(handle, XIANZHIKRYLOV_CONFIG_FILE, config_path.c_str());
            if (st != XIANZHIKRYLOV_SUCCESS) {
                const std::string info = capture_print_info(handle);
                (void)xianzhikrylov_destroy(handle);
                rec.status = status_name(st);
                rec.error = extract_error_line(info);
                if (rec.error.empty()) rec.error = "xianzhikrylov_config_set failed";
                out.rounds.push_back(rec);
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
                out.rounds.push_back(rec);
                all_passed = false;
                break;
            }
            if (st_n != XIANZHIKRYLOV_SUCCESS) {
                rec.status = status_name(st_n);
                rec.error = extract_error_line(info);
                out.rounds.push_back(rec);
                all_passed = false;
                break;
            }

            if (st_s == XIANZHIKRYLOV_CONVERGED ||
                st_s == XIANZHIKRYLOV_MAX_ITERATIONS ||
                st_s == XIANZHIKRYLOV_STAGNATED ||
                st_s == XIANZHIKRYLOV_RESIDUAL_MISMATCH ||
                st_s == XIANZHIKRYLOV_BREAKDOWN) {
                cuda_check(cudaMemcpy(h_x.data(), d_x, vec_bytes, cudaMemcpyDeviceToHost), "D2H x");
                const bool fin = std::all_of(h_x.begin(), h_x.end(), [](double v) { return std::isfinite(v); });
                if (fin) {
                    rec.true_residual = bench_io::true_rel_residual_l2(csr, rhs, h_x);
                }
            }

            if (st_s == XIANZHIKRYLOV_CONVERGED) {
                rec.status = (std::isfinite(rec.true_residual) && rec.true_residual <= rtol)
                    ? "CONVERGED"
                    : "RESIDUAL_MISMATCH";
            } else {
                rec.status = status_name(st_s);
                rec.error = extract_error_line(info);
            }

            if (rec.status != "CONVERGED") {
                out.rounds.push_back(rec);
                all_passed = false;
                break;
            }

            if (allow_adaptive && r == 1 && (target_w + target_m > 1)) {
                if (rec.total_ms >= 30000.0) {
                    target_w = 0;
                    target_m = 1;
                    rec.is_warmup = false;
                } else if (target_w == 5 && target_m == 5 && rec.total_ms >= 5000.0) {
                    target_w = 2;
                    target_m = 3;
                }
            }

            out.rounds.push_back(rec);
            if (!rec.is_warmup) {
                timed_setup.push_back(rec.setup_ms);
                timed_solve.push_back(rec.solve_ms);
                timed_total.push_back(rec.total_ms);
            }
        }

        out.effective_warmup = target_w;
        out.effective_measured = target_m;
        if (!out.rounds.empty()) {
            const auto& last = out.rounds.back();
            out.status = last.status;
            out.error = last.error;
            out.iterations = last.iterations;
            out.true_residual = last.true_residual;
        }
        if (all_passed && timed_total.size() == static_cast<size_t>(target_m)) {
            out.setup_ms = bench_io::median_of(timed_setup);
            out.solve_ms = bench_io::median_of(timed_solve);
            out.total_ms = bench_io::median_of(timed_total);
            double max_res = 0.0;
            for (const auto& rec : out.rounds) {
                if (!rec.is_warmup && std::isfinite(rec.true_residual)) {
                    max_res = std::max(max_res, rec.true_residual);
                }
            }
            out.true_residual = max_res;
        }
    } catch (const std::exception& e) {
        (void)cudaGetLastError();
        out.status = "ERROR";
        out.error = e.what();
    }
    return out;
}

std::string serialize_outcome(const StrategyOutcome& o) {
    std::ostringstream os;
    os << "    \"" << bench_io::json_escape(o.id) << "\": {\n"
       << "      \"status\": \"" << bench_io::json_escape(o.status) << "\",\n"
       << "      \"iterations\": " << o.iterations << ",\n"
       << "      \"true_residual\": " << bench_io::json_double(o.true_residual) << ",\n"
       << "      \"setup_ms\": " << bench_io::json_ms(o.setup_ms) << ",\n"
       << "      \"solve_ms\": " << bench_io::json_ms(o.solve_ms) << ",\n"
       << "      \"total_ms\": " << bench_io::json_ms(o.total_ms) << ",\n"
       << "      \"effective_warmup\": " << o.effective_warmup << ",\n"
       << "      \"effective_measured\": " << o.effective_measured << ",\n"
       << "      \"error\": " << (o.error.empty() ? "null" : ("\"" + bench_io::json_escape(o.error) + "\"")) << ",\n"
       << "      \"rounds\": [";
    for (size_t i = 0; i < o.rounds.size(); ++i) {
        const auto& rec = o.rounds[i];
        os << (i == 0 ? "\n" : ",\n")
           << "        {\"round\": " << rec.round
           << ", \"warmup\": " << (rec.is_warmup ? "true" : "false")
           << ", \"status\": \"" << bench_io::json_escape(rec.status) << "\""
           << ", \"iterations\": " << rec.iterations
           << ", \"true_residual\": " << bench_io::json_double(rec.true_residual)
           << ", \"setup_ms\": " << bench_io::json_ms(rec.setup_ms)
           << ", \"solve_ms\": " << bench_io::json_ms(rec.solve_ms)
           << ", \"total_ms\": " << bench_io::json_ms(rec.total_ms)
           << "}";
    }
    os << (o.rounds.empty() ? "]\n" : "\n      ]\n") << "    }";
    return os.str();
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

    const std::string xk_version = detect_xk_version();
    std::string gpu_name = "unknown";
    std::string detected_fmt = args.format;
    bench_io::MatrixProfile prof{};
    bool is_spd = false;
    std::vector<StrategyOutcome> outcomes;

    try {
        cuda_check(cudaSetDevice(args.device_id), "cudaSetDevice");
        cudaDeviceProp props{};
        cuda_check(cudaGetDeviceProperties(&props, args.device_id), "cudaGetDeviceProperties");
        gpu_name = props.name;

        detected_fmt = bench_io::detect_format(args.matrix_path, args.format);
        const auto csr = bench_io::load_matrix(args.matrix_path, detected_fmt);
        prof = bench_io::inspect_csr(csr);
        if (args.spd == "true") is_spd = true;
        else if (args.spd == "false") is_spd = false;
        else is_spd = prof.is_spd_candidate;

        const std::vector<double> rhs = args.rhs_path.empty()
            ? bench_io::generate_rhs_A_ones(csr)
            : bench_io::load_rhs_vector(args.rhs_path, csr.rows, "auto");

        const bool has_override = (args.warmup >= 0 || args.measured >= 0);
        const bool allow_adaptive = !has_override;

        auto resolve_rounds = [&](int64_t rows, uint64_t stored_scalars) {
            auto base = base_tier_rounds(rows, stored_scalars);
            const int w = (args.warmup >= 0) ? args.warmup : base.first;
            const int m = (args.measured >= 0) ? args.measured : base.second;
            return std::make_pair(w, m);
        };

        VectorDeviceMemory vec_dev;
        const size_t vec_bytes = static_cast<size_t>(csr.rows) * sizeof(double);
        cuda_alloc(&vec_dev.d_rhs, vec_bytes, "cudaMalloc rhs");
        cuda_alloc(&vec_dev.d_x, vec_bytes, "cudaMalloc x");
        cuda_check(cudaMemcpy(vec_dev.d_rhs, rhs.data(), vec_bytes, cudaMemcpyHostToDevice), "H2D rhs");
        cuda_check(cudaMemset(vec_dev.d_x, 0, vec_bytes), "cudaMemset x");
        cuda_check(cudaDeviceSynchronize(), "vector upload sync");

        xianzhikrylov_vector_t b_obj = nullptr;
        xianzhikrylov_vector_t x_obj = nullptr;
        if (xianzhikrylov_vector_create(&b_obj, csr.rows, vec_dev.d_rhs, XIANZHIKRYLOV_FP64, XIANZHIKRYLOV_DEVICE) != XIANZHIKRYLOV_SUCCESS ||
            xianzhikrylov_vector_create(&x_obj, csr.rows, vec_dev.d_x, XIANZHIKRYLOV_FP64, XIANZHIKRYLOV_DEVICE) != XIANZHIKRYLOV_SUCCESS) {
            if (x_obj) (void)xianzhikrylov_vector_destroy(x_obj);
            if (b_obj) (void)xianzhikrylov_vector_destroy(b_obj);
            throw std::runtime_error("failed to create XianzhiKrylov vector descriptors");
        }

        // 1. CSR strategies (upload CSR once)
        {
            MatrixDeviceMemory csr_dev;
            const size_t rp_bytes = (static_cast<size_t>(csr.rows) + 1) * sizeof(int32_t);
            const size_t ci_bytes = static_cast<size_t>(csr.nnz) * sizeof(int32_t);
            const size_t va_bytes = static_cast<size_t>(csr.nnz) * sizeof(double);
            cuda_alloc(&csr_dev.d_row_offsets, rp_bytes, "cudaMalloc csr row_offsets");
            cuda_alloc(&csr_dev.d_col_indices, ci_bytes ? ci_bytes : sizeof(int32_t), "cudaMalloc csr col_indices");
            cuda_alloc(&csr_dev.d_values, va_bytes ? va_bytes : sizeof(double), "cudaMalloc csr values");
            cuda_check(cudaMemcpy(csr_dev.d_row_offsets, csr.row_offsets.data(), rp_bytes, cudaMemcpyHostToDevice), "H2D csr row_offsets");
            if (ci_bytes) cuda_check(cudaMemcpy(csr_dev.d_col_indices, csr.column_indices.data(), ci_bytes, cudaMemcpyHostToDevice), "H2D csr col_indices");
            if (va_bytes) cuda_check(cudaMemcpy(csr_dev.d_values, csr.values.data(), va_bytes, cudaMemcpyHostToDevice), "H2D csr values");
            cuda_check(cudaDeviceSynchronize(), "csr upload sync");

            xianzhikrylov_matrix_data_t md{};
            md.abi_version = XIANZHIKRYLOV_ABI_VERSION;
            md.struct_size = sizeof(md);
            md.format = XIANZHIKRYLOV_CSR;
            md.value_type = XIANZHIKRYLOV_FP64;
            md.index_type = XIANZHIKRYLOV_INDEX_I32;
            md.block_size = 1;
            md.block_layout = XIANZHIKRYLOV_BLOCK_ROW_MAJOR;
            md.memory_space = XIANZHIKRYLOV_DEVICE;
            md.device_id = args.device_id;
            md.rows = csr.rows;
            md.columns = csr.cols;
            md.entries = csr.nnz;
            md.row_offsets = {csr_dev.d_row_offsets, static_cast<uint64_t>(rp_bytes)};
            md.column_indices = {csr_dev.d_col_indices, static_cast<uint64_t>(ci_bytes)};
            md.values = {csr_dev.d_values, static_cast<uint64_t>(va_bytes)};

            xianzhikrylov_matrix_t mat_csr = nullptr;
            if (xianzhikrylov_matrix_create(&mat_csr, &md) != XIANZHIKRYLOV_SUCCESS) {
                (void)xianzhikrylov_vector_destroy(x_obj);
                (void)xianzhikrylov_vector_destroy(b_obj);
                throw std::runtime_error("failed to create XianzhiKrylov CSR descriptor");
            }

            std::vector<std::string> csr_ids;
            if (is_spd) csr_ids.push_back("csr_cg_jacobi");
            csr_ids.push_back("csr_bicgstab_jacobi");
            csr_ids.push_back("csr_bicgstab_ilu0_l0");
            csr_ids.push_back("csr_gmres_ilu0_l0");
            csr_ids.push_back("csr_gmres_ilu0_l2");

            const auto csr_rounds = resolve_rounds(csr.rows, static_cast<uint64_t>(csr.nnz));
            for (const auto& sid : csr_ids) {
                const std::string cfg_path = args.config_dir + "/" + sid + ".json";
                outcomes.push_back(run_one_strategy(
                    sid, cfg_path, args.device_id, mat_csr, b_obj, x_obj,
                    vec_dev.d_x, csr, rhs, csr_rounds.first, csr_rounds.second,
                    allow_adaptive, args.rtol));
            }
            (void)xianzhikrylov_matrix_destroy(mat_csr);
        }

        // 2. BSR strategies (upload BSR once if block_size in {2,3,4,5} and divisible)
        if (args.block_size >= 2 && args.block_size <= 5 &&
            csr.rows > 0 && csr.rows % static_cast<int32_t>(args.block_size) == 0) {
            std::vector<std::string> bsr_ids = {"bsr_fgmres_ilu0"};
            if (args.block_size == 3) bsr_ids.push_back("bsr3_bicgstab_ilu0");

            try {
                const auto bsr = bench_io::csr_to_bsr(csr, args.block_size);
                MatrixDeviceMemory bsr_dev;
                const size_t rp_bytes = (static_cast<size_t>(bsr.block_rows) + 1) * sizeof(uint64_t);
                const size_t ci_bytes = static_cast<size_t>(bsr.block_nnz) * sizeof(uint64_t);
                const size_t dp_bytes = static_cast<size_t>(bsr.block_rows) * sizeof(uint64_t);
                const size_t va_bytes = bsr.values.size() * sizeof(double);
                cuda_alloc(&bsr_dev.d_row_offsets, rp_bytes, "cudaMalloc bsr row_offsets");
                cuda_alloc(&bsr_dev.d_col_indices, ci_bytes ? ci_bytes : sizeof(uint64_t), "cudaMalloc bsr col_indices");
                cuda_alloc(&bsr_dev.d_diag_pos, dp_bytes, "cudaMalloc bsr diag_positions");
                cuda_alloc(&bsr_dev.d_values, va_bytes ? va_bytes : sizeof(double), "cudaMalloc bsr values");
                cuda_check(cudaMemcpy(bsr_dev.d_row_offsets, bsr.row_offsets.data(), rp_bytes, cudaMemcpyHostToDevice), "H2D bsr row_offsets");
                if (ci_bytes) cuda_check(cudaMemcpy(bsr_dev.d_col_indices, bsr.column_indices.data(), ci_bytes, cudaMemcpyHostToDevice), "H2D bsr col_indices");
                cuda_check(cudaMemcpy(bsr_dev.d_diag_pos, bsr.diagonal_positions.data(), dp_bytes, cudaMemcpyHostToDevice), "H2D bsr diag_positions");
                if (va_bytes) cuda_check(cudaMemcpy(bsr_dev.d_values, bsr.values.data(), va_bytes, cudaMemcpyHostToDevice), "H2D bsr values");
                cuda_check(cudaDeviceSynchronize(), "bsr upload sync");

                xianzhikrylov_matrix_data_t md{};
                md.abi_version = XIANZHIKRYLOV_ABI_VERSION;
                md.struct_size = sizeof(md);
                md.format = XIANZHIKRYLOV_BSR;
                md.value_type = XIANZHIKRYLOV_FP64;
                md.index_type = XIANZHIKRYLOV_INDEX_I64;
                md.block_size = bsr.block_size;
                md.block_layout = XIANZHIKRYLOV_BLOCK_ROW_MAJOR;
                md.memory_space = XIANZHIKRYLOV_DEVICE;
                md.device_id = args.device_id;
                md.rows = static_cast<int64_t>(bsr.block_rows);
                md.columns = static_cast<int64_t>(bsr.block_cols);
                md.entries = static_cast<int64_t>(bsr.block_nnz);
                md.row_offsets = {bsr_dev.d_row_offsets, static_cast<uint64_t>(rp_bytes)};
                md.column_indices = {bsr_dev.d_col_indices, static_cast<uint64_t>(ci_bytes)};
                md.diagonal_positions = {bsr_dev.d_diag_pos, static_cast<uint64_t>(dp_bytes)};
                md.values = {bsr_dev.d_values, static_cast<uint64_t>(va_bytes)};

                xianzhikrylov_matrix_t mat_bsr = nullptr;
                if (xianzhikrylov_matrix_create(&mat_bsr, &md) != XIANZHIKRYLOV_SUCCESS) {
                    throw std::runtime_error("failed to create XianzhiKrylov BSR descriptor");
                }

                const uint64_t bsr_stored = bsr.block_nnz * static_cast<uint64_t>(bsr.block_size) * bsr.block_size;
                const auto bsr_rounds = resolve_rounds(csr.rows, bsr_stored);
                for (const auto& sid : bsr_ids) {
                    const std::string cfg_path = args.config_dir + "/" + sid + ".json";
                    outcomes.push_back(run_one_strategy(
                        sid, cfg_path, args.device_id, mat_bsr, b_obj, x_obj,
                        vec_dev.d_x, csr, rhs, bsr_rounds.first, bsr_rounds.second,
                        allow_adaptive, args.rtol));
                }
                (void)xianzhikrylov_matrix_destroy(mat_bsr);
            } catch (const std::exception& e) {
                (void)cudaGetLastError();
                for (const auto& sid : bsr_ids) {
                    StrategyOutcome err_out;
                    err_out.id = sid;
                    err_out.status = "ERROR";
                    err_out.error = e.what();
                    outcomes.push_back(err_out);
                }
            }
        }

        (void)xianzhikrylov_vector_destroy(x_obj);
        (void)xianzhikrylov_vector_destroy(b_obj);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xk_runner fatal error: %s\n", e.what());
        return 1;
    }

    std::ostringstream os;
    os << "{\n"
       << "  \"library\": \"xianzhikrylov\",\n"
       << "  \"version\": \"" << bench_io::json_escape(xk_version) << "\",\n"
       << "  \"gpu\": \"" << bench_io::json_escape(gpu_name) << "\",\n"
       << "  \"matrix_profile\": {\n"
       << "    \"format\": \"" << bench_io::json_escape(detected_fmt) << "\",\n"
       << "    \"rows\": " << prof.rows << ",\n"
       << "    \"cols\": " << prof.cols << ",\n"
       << "    \"nnz\": " << prof.nnz << ",\n"
       << "    \"has_zero_diagonal\": " << (prof.has_zero_diagonal ? "true" : "false") << ",\n"
       << "    \"missing_diagonal_rows\": " << prof.missing_diagonal_rows << ",\n"
       << "    \"is_numerically_symmetric\": " << (prof.is_numerically_symmetric ? "true" : "false") << ",\n"
       << "    \"all_diag_positive\": " << (prof.all_diag_positive ? "true" : "false") << ",\n"
       << "    \"is_spd_candidate\": " << (prof.is_spd_candidate ? "true" : "false") << ",\n"
       << "    \"spd\": " << (is_spd ? "true" : "false") << ",\n"
       << "    \"max_row_nnz\": " << prof.max_row_nnz << ",\n"
       << "    \"median_row_nnz\": " << bench_io::json_double(prof.median_row_nnz) << "\n"
       << "  },\n"
       << "  \"results\": {";
    for (size_t i = 0; i < outcomes.size(); ++i) {
        os << (i == 0 ? "\n" : ",\n") << serialize_outcome(outcomes[i]);
    }
    os << (outcomes.empty() ? "}\n" : "\n  }\n") << "}";

    try {
        write_json_file(args.output_path, os.str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "xk_runner write error: %s\n", e.what());
        return 1;
    }
    return 0;
}
