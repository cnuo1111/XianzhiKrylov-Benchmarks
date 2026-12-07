# XianzhiKrylov Single-GPU Customer Benchmark Suite

Open-source single-GPU benchmark harness comparing **XianzhiKrylov** (public C ABI v3) against default **Ginkgo** on customer-submitted sparse linear systems (MatrixMarket `.mtx` and PETSc binary).

## Compared Strategies (Fixed 7 Entries)

All strategies run in **FP64**, zero initial guess (`x0 = 0`), relative RHS tolerance `1e-8`, `max_iterations = 1000`, and `restart = 30` (GMRES/FGMRES), with GPU-resident timing (`setup_ms` + `solve_ms`) and independent host `long double` true residual verification.

| # | Strategy ID | Activation | XianzhiKrylov (JSON v2) | Ginkgo (Default C++ API) |
|---|---|---|---|---|
| 1 | `csr_cg_jacobi` | SPD candidate | `csr`, `matrix_symmetry: "spd"`, `pcg` + `jacobi` | `Cg` + `Jacobi(max_block_size=1)` |
| 2 | `csr_bicgstab_jacobi` | Always | `csr`, `bicgstab` + `jacobi` | `Bicgstab` + `Jacobi(max_block_size=1)` |
| 3 | `csr_bicgstab_ilu0_l0` | Always | `csr`, `bicgstab` + `ilu0` (`level: 0`) | `Bicgstab` + `Ilu<LowerTrs, UpperTrs>` |
| 4 | `csr_gmres_ilu0_l0` | Always | `csr`, `gmres(30)` + `ilu0` (`level: 0`) | `Gmres(30)` + `Ilu<LowerTrs, UpperTrs>` |
| 5 | `csr_gmres_ilu0_l2` | Always | `csr`, `gmres(30)` + `ilu0` (`level: 2`) | `Gmres(30)` + `Ilu<LowerIsai, UpperIsai>` |
| 6 | `bsr_fgmres_ilu0` | `--block-size b` (`2,3,4,5`) | `bsr(b)`, `fgmres(30)` + `ilu0` (`level: 0` for `b=3`; `level: 2` for `b=2,4,5`) | CSR `Gmres(30, flexible=true)` + `Ilu<LowerTrs/UpperTrs>` (`b=3`) or `Ilu<LowerIsai/UpperIsai>` (`b=2,4,5`) |
| 7 | `bsr3_bicgstab_ilu0` | `--block-size 3` | `bsr(3)`, `bicgstab` + `ilu0` (`level: 0`) | CSR `Bicgstab` + `Ilu<LowerTrs, UpperTrs>` |

Non-applicable strategies emit `"status": "SKIPPED"` with `"reason"`.

## Build

You can build both runners in one CMake tree or in separate build directories (for example, if XianzhiKrylov and Ginkgo target different CUDA toolkit versions).

```bash
# Build xk_runner
cmake -S . -B build-xk \
  -DBUILD_XK_RUNNER=ON -DBUILD_GINKGO_RUNNER=OFF \
  -DXIANZHIKRYLOV_ROOT=/path/to/XianzhiKrylov
cmake --build build-xk -j

# Build gko_runner
cmake -S . -B build-gko \
  -DBUILD_XK_RUNNER=OFF -DBUILD_GINKGO_RUNNER=ON \
  -DGINKGO_ROOT=/path/to/ginkgo
cmake --build build-gko -j
```

## Usage

```bash
python3 scripts/run_suite.py \
  --matrix /path/to/matrix.mtx \
  --xk-runner ./build-xk/xk_runner \
  --gko-runner ./build-gko/gko_runner \
  --output report.json
```

Optional flags:
- `--rhs /path/to/rhs.mtx` (or PETSc Vec; when omitted, deterministically computes `b = A * 1`)
- `--format auto|mtx|petsc` (default `auto`)
- `--block-size 1|2|3|4|5` (default `1`; enables native BSR strategies)
- `--spd auto|true|false` (default `auto`)
- `--rtol 1e-8 --max-iter 1000 --restart 30`
- `--raw-output raw.json` (optional per-round raw timings)

## Timing Alignment

- Input `A`, `b`, and `x0` are uploaded to GPU memory prior to timing.
- Each round resets `x0 = 0`, constructs a fresh solver instance, and synchronizes around two intervals:
  - `setup_ms`: `ANALYSIS + NUMERIC_PREPARE` (XianzhiKrylov) vs `factory->generate(A)` (Ginkgo).
  - `solve_ms`: `SOLVE` (XianzhiKrylov) vs `solver->apply(b, x)` (Ginkgo).
- Round counts (`5+5`, `2+3`, or `0+1` for large systems) are selected automatically by matrix size.
- After timing, solutions are copied back to host and verified against the original scalar system (`||A x - b||_2 / ||b||_2 <= rtol`).
