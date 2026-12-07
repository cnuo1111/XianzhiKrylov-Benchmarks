#include "common/matrix_io.hpp"

#include <cuda_runtime_api.h>
#include <ginkgo/ginkgo.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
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

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

std::map<std::string, std::pair<int, int>> parse_strategy_rounds(const std::string& s) {
    std::map<std::string, std::pair<int, int>> out;
    for (const auto& entry : split_csv(s)) {
        const size_t p1 = entry.find(':');
        const size_t p2 = (p1 == std::string::npos) ? std::string::npos : entry.find(':', p1 + 1);
        if (p1 == std::string::npos || p2 == std::string::npos) {
            throw std::runtime_error("invalid --strategy-rounds token: " + entry);
        }
        const std::string id = entry.substr(0, p1);
        const int w = std::stoi(entry.substr(p1 + 1, p2 - p1 - 1));
        const int m = std::stoi(entry.substr(p2 + 1));
        if (w < 0 || m < 1) {
            throw std::runtime_error("invalid warmup/measured in --strategy-rounds: " + entry);
        }
        out[id] = {w, m};
    }
    return out;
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
    std::vector<std::string> strategies;
    std::map<std::string, std::pair<int, int>> strategy_rounds;
    std::string output_path;
    int device_id = 0;
    int warmup = -1;
    int measured = -1;
    double rtol = 1e-8;
    uint32_t max_iter = 1000;
    uint32_t restart = 30;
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
        else if (flag == "--strategies") a.strategies = split_csv(need_val("--strategies"));
        else if (flag == "--strategy-rounds") a.strategy_rounds = parse_strategy_rounds(need_val("--strategy-rounds"));
        else if (flag == "--output") a.output_path = need_val("--output");
        else if (flag == "--device") a.device_id = std::stoi(need_val("--device"));
        else if (flag == "--warmup") a.warmup = std::stoi(need_val("--warmup"));
        else if (flag == "--measured") a.measured = std::stoi(need_val("--measured"));
        else if (flag == "--rtol") a.rtol = std::stod(need_val("--rtol"));
        else if (flag == "--max-iter") a.max_iter = static_cast<uint32_t>(std::stoul(need_val("--max-iter")));
        else if (flag == "--restart") a.restart = static_cast<uint32_t>(std::stoul(need_val("--restart")));
        else throw std::runtime_error("unknown flag: " + flag);
    }
    if (a.matrix_path.empty() || a.strategies.empty() || a.output_path.empty()) {
        throw std::runtime_error("usage: gko_runner --matrix PATH --strategies ID1,ID2 --output JSON");
    }
    if (a.warmup < -1 || a.measured < -1 || a.measured == 0) {
        throw std::runtime_error("invalid --warmup / --measured values");
    }
    if (a.restart == 0) {
        throw std::runtime_error("--restart must be >= 1");
    }
    return a;
}

std::shared_ptr<const gko::LinOpFactory> build_factory(
    const std::shared_ptr<gko::Executor>& exec,
    const std::string& strategy,
    const Args& args) {
    using IluExact = gko::preconditioner::Ilu<
        gko::solver::LowerTrs<double, int32_t>,
        gko::solver::UpperTrs<double, int32_t>,
        false, int32_t>;
    using IluIsai = gko::preconditioner::Ilu<
        gko::preconditioner::LowerIsai<double, int32_t>,
        gko::preconditioner::UpperIsai<double, int32_t>,
        false, int32_t>;

    auto stop_tol = gko::share(
        gko::stop::ResidualNorm<double>::build()
            .with_reduction_factor(args.rtol)
            .with_baseline(gko::stop::mode::rhs_norm)
            .on(exec));
    auto stop_iter = gko::share(
        gko::stop::Iteration::build()
            .with_max_iters(args.max_iter)
            .on(exec));

    auto make_jacobi = [&]() {
        return gko::share(
            gko::preconditioner::Jacobi<double, int32_t>::build()
                .with_max_block_size(1u)
                .on(exec));
    };
    auto make_ilu_exact = [&]() {
        auto fact = gko::share(gko::factorization::Ilu<double, int32_t>::build().on(exec));
        return gko::share(IluExact::build().with_factorization(fact).on(exec));
    };
    auto make_ilu_isai = [&]() {
        auto fact = gko::share(gko::factorization::Ilu<double, int32_t>::build().on(exec));
        return gko::share(IluIsai::build().with_factorization(fact).on(exec));
    };

    if (strategy == "csr_cg_jacobi") {
        return gko::solver::Cg<double>::build()
            .with_preconditioner(make_jacobi())
            .with_criteria(stop_iter, stop_tol)
            .on(exec);
    }
    if (strategy == "csr_bicgstab_jacobi") {
        return gko::solver::Bicgstab<double>::build()
            .with_preconditioner(make_jacobi())
            .with_criteria(stop_iter, stop_tol)
            .on(exec);
    }
    if (strategy == "csr_bicgstab_ilu0_l0" || strategy == "bsr3_bicgstab_ilu0") {
        return gko::solver::Bicgstab<double>::build()
            .with_preconditioner(make_ilu_exact())
            .with_criteria(stop_iter, stop_tol)
            .on(exec);
    }
    if (strategy == "csr_gmres_ilu0_l0") {
        return gko::solver::Gmres<double>::build()
            .with_krylov_dim(args.restart)
            .with_preconditioner(make_ilu_exact())
            .with_criteria(stop_iter, stop_tol)
            .on(exec);
    }
    if (strategy == "csr_gmres_ilu0_l2") {
        return gko::solver::Gmres<double>::build()
            .with_krylov_dim(args.restart)
            .with_preconditioner(make_ilu_isai())
            .with_criteria(stop_iter, stop_tol)
            .on(exec);
    }
    if (strategy == "bsr_fgmres_ilu0_l0") {
        return gko::solver::Gmres<double>::build()
            .with_flexible(true)
            .with_krylov_dim(args.restart)
            .with_preconditioner(make_ilu_exact())
            .with_criteria(stop_iter, stop_tol)
            .on(exec);
    }
    if (strategy == "bsr_fgmres_ilu0_l2") {
        return gko::solver::Gmres<double>::build()
            .with_flexible(true)
            .with_krylov_dim(args.restart)
            .with_preconditioner(make_ilu_isai())
            .with_criteria(stop_iter, stop_tol)
            .on(exec);
    }
    throw std::runtime_error("unsupported Ginkgo strategy: " + strategy);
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

StrategyOutcome run_one_strategy(
    const std::string& strategy_id,
    const std::shared_ptr<gko::Executor>& exec,
    const std::shared_ptr<const gko::matrix::Csr<double, int32_t>>& d_mat,
    const gko::matrix::Dense<double>* d_rhs,
    const gko::matrix::Dense<double>* d_x0,
    gko::matrix::Dense<double>* d_sol,
    const bench_io::CsrMatrix& csr,
    const std::vector<double>& rhs_vec,
    const Args& args,
    int base_warmup,
    int base_measured,
    bool allow_adaptive) {
    StrategyOutcome out;
    out.id = strategy_id;

    try {
        auto factory = build_factory(exec, strategy_id, args);
        std::vector<double> h_sol(static_cast<size_t>(csr.rows), 0.0);
        std::vector<double> timed_setup, timed_solve, timed_total;
        int target_w = base_warmup;
        int target_m = base_measured;
        bool all_passed = true;

        for (int r = 1; r <= target_w + target_m; ++r) {
            RoundRecord rec;
            rec.round = r;
            rec.is_warmup = (r <= target_w);

            d_sol->copy_from(d_x0);
            exec->synchronize();

            const auto t0 = Clock::now();
            auto solver = factory->generate(d_mat);
            exec->synchronize();
            const auto t1 = Clock::now();

            auto logger = gko::share(gko::log::Convergence<double>::create());
            solver->add_logger(logger);
            solver->apply(d_rhs, d_sol);
            exec->synchronize();
            const auto t2 = Clock::now();

            rec.setup_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            rec.solve_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
            rec.total_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
            rec.iterations = static_cast<uint64_t>(logger->get_num_iterations());

            cuda_check(cudaMemcpy(h_sol.data(), d_sol->get_const_values(),
                                  h_sol.size() * sizeof(double), cudaMemcpyDeviceToHost),
                       "D2H sol");
            const bool fin = std::all_of(h_sol.begin(), h_sol.end(), [](double v) { return std::isfinite(v); });
            if (fin) {
                rec.true_residual = bench_io::true_rel_residual_l2(csr, rhs_vec, h_sol);
            }

            const bool gko_converged = logger->has_converged();
            if (gko_converged) {
                rec.status = (std::isfinite(rec.true_residual) && rec.true_residual <= args.rtol)
                    ? "CONVERGED"
                    : "RESIDUAL_MISMATCH";
            } else if (!fin || !std::isfinite(rec.true_residual)) {
                rec.status = "BREAKDOWN";
            } else if (rec.iterations >= static_cast<uint64_t>(args.max_iter)) {
                rec.status = "MAX_ITERATIONS";
            } else {
                rec.status = "BREAKDOWN";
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
        std::fprintf(stderr, "gko_runner error: %s\n", e.what());
        return 2;
    }

    const auto& gko_ver = gko::version_info::get().core_version;
    const std::string gko_version = std::to_string(gko_ver.major) + "." +
                                    std::to_string(gko_ver.minor) + "." +
                                    std::to_string(gko_ver.patch);
    std::string gpu_name = "unknown";
    std::vector<StrategyOutcome> outcomes;

    try {
        cuda_check(cudaSetDevice(args.device_id), "cudaSetDevice");
        cudaDeviceProp props{};
        cuda_check(cudaGetDeviceProperties(&props, args.device_id), "cudaGetDeviceProperties");
        gpu_name = props.name;

        const std::string fmt = bench_io::detect_format(args.matrix_path, args.format);
        const auto csr = bench_io::load_matrix(args.matrix_path, fmt);
        const std::vector<double> rhs_vec = args.rhs_path.empty()
            ? bench_io::generate_rhs_A_ones(csr)
            : bench_io::load_rhs_vector(args.rhs_path, csr.rows, "auto");

        auto host = gko::ReferenceExecutor::create();
        auto exec = gko::CudaExecutor::create(args.device_id, host);

        using Csr = gko::matrix::Csr<double, int32_t>;
        using Dense = gko::matrix::Dense<double>;
        const auto rows = static_cast<gko::size_type>(csr.rows);

        auto h_mat = Csr::create(host, gko::dim<2>{rows, rows}, static_cast<gko::size_type>(csr.nnz));
        std::copy(csr.row_offsets.begin(), csr.row_offsets.end(), h_mat->get_row_ptrs());
        std::copy(csr.column_indices.begin(), csr.column_indices.end(), h_mat->get_col_idxs());
        std::copy(csr.values.begin(), csr.values.end(), h_mat->get_values());
        auto d_mat = gko::share(gko::clone(exec, h_mat));
        h_mat.reset();

        auto h_rhs = Dense::create(host, gko::dim<2>{rows, 1});
        auto h_x0 = Dense::create(host, gko::dim<2>{rows, 1});
        std::copy(rhs_vec.begin(), rhs_vec.end(), h_rhs->get_values());
        std::fill(h_x0->get_values(), h_x0->get_values() + csr.rows, 0.0);

        auto d_rhs = gko::clone(exec, h_rhs);
        auto d_x0 = gko::clone(exec, h_x0);
        auto d_sol = gko::clone(exec, h_x0);
        h_rhs.reset();
        h_x0.reset();
        exec->synchronize();

        const bool has_override = (args.warmup >= 0 || args.measured >= 0);
        const bool allow_adaptive = !has_override;
        const auto base = base_tier_rounds(csr.rows, static_cast<uint64_t>(csr.nnz));

        for (const auto& sid : args.strategies) {
            int w = (args.warmup >= 0) ? args.warmup : base.first;
            int m = (args.measured >= 0) ? args.measured : base.second;
            if (!has_override) {
                auto it = args.strategy_rounds.find(sid);
                if (it != args.strategy_rounds.end()) {
                    w = it->second.first;
                    m = it->second.second;
                }
            }
            outcomes.push_back(run_one_strategy(
                sid, exec, d_mat, d_rhs.get(), d_x0.get(), d_sol.get(),
                csr, rhs_vec, args, w, m, allow_adaptive));
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gko_runner fatal error: %s\n", e.what());
        return 1;
    }

    std::ostringstream os;
    os << "{\n"
       << "  \"library\": \"ginkgo\",\n"
       << "  \"version\": \"" << bench_io::json_escape(gko_version) << "\",\n"
       << "  \"gpu\": \"" << bench_io::json_escape(gpu_name) << "\",\n"
       << "  \"results\": {";
    for (size_t i = 0; i < outcomes.size(); ++i) {
        os << (i == 0 ? "\n" : ",\n") << serialize_outcome(outcomes[i]);
    }
    os << (outcomes.empty() ? "}\n" : "\n  }\n") << "}";

    try {
        write_json_file(args.output_path, os.str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "gko_runner write error: %s\n", e.what());
        return 1;
    }
    return 0;
}
