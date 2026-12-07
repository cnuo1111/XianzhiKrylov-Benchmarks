# XianzhiKrylov 单卡性能评测套件

面向客户提交稀疏线性系统（支持 MatrixMarket `.mtx` 与 PETSc 二进制格式）的单 GPU 自动化评测开源套件，用于对比 **XianzhiKrylov** 与 **Ginkgo** 的端到端准备及求解性能。

## 固定 7 组评测策略

所有策略均采用 **FP64**、零初值 `x0 = 0`、相对残差容差 `1e-8`（`||b - A x||_2 / ||b||_2 <= 1e-8`）、`max_iterations = 1000`、`restart = 30`（GMRES / FGMRES），在 GPU 驻留数据上计时，并在计时外独立使用 `long double` 验算原系统真实相对残差 `||A x - b||_2 / ||b||_2`。

| # | 策略 ID | 触发条件 | XianzhiKrylov 配置（JSON v2） | Ginkgo 配置（C++ API） |
|---|---|---|---|---|
| 1 | `csr_cg_jacobi` | 检测到 SPD（或 `--spd true`） | `csr`, `matrix_symmetry: "spd"`, `pcg` + `jacobi` | `Cg` + `Jacobi(max_block_size=1)` |
| 2 | `csr_bicgstab_jacobi` | 必跑 | `csr`, `bicgstab` + `jacobi` | `Bicgstab` + `Jacobi(max_block_size=1)` |
| 3 | `csr_bicgstab_ilu0_l0` | 必跑 | `csr`, `bicgstab` + `ilu0` (`level: 0`) | `Bicgstab` + `Ilu<LowerTrs, UpperTrs>` |
| 4 | `csr_gmres_ilu0_l0` | 必跑 | `csr`, `gmres(30)` + `ilu0` (`level: 0`) | `Gmres(30)` + `Ilu<LowerTrs, UpperTrs>` |
| 5 | `csr_gmres_ilu0_l2` | 必跑 | `csr`, `gmres(30)` + `ilu0` (`level: 2`) | `Gmres(30)` + `Ilu<LowerIsai, UpperIsai>` |
| 6 | `bsr_fgmres_ilu0` | `--block-size b` (`2,3,4,5`) | `bsr(b)`, `fgmres(30)` + `ilu0`（`b=3` 用 `level: 0`；`b=2/4/5` 用 `level: 2`） | CSR `Gmres(30, flexible=true)` + `Ilu<LowerTrs/UpperTrs>`（`b=3`）或 `Ilu<LowerIsai/UpperIsai>`（`b=2/4/5`） |
| 7 | `bsr3_bicgstab_ilu0` | `--block-size 3` | `bsr(3)`, `bicgstab` + `ilu0` (`level: 0`) | CSR `Bicgstab` + `Ilu<LowerTrs, UpperTrs>` |

`report.json` 中固定保留全部 7 条 `results`；未激活的策略输出 `"status": "SKIPPED"` 及 `"reason"`。

## 编译构建

支持合并构建，也支持分目录独立构建（例如 XianzhiKrylov 与 Ginkgo 依赖不同 CUDA 工具链版本时）：

```bash
# 编译 xk_runner
cmake -S . -B build-xk \
  -DBUILD_XK_RUNNER=ON -DBUILD_GINKGO_RUNNER=OFF \
  -DXIANZHIKRYLOV_ROOT=/path/to/XianzhiKrylov
cmake --build build-xk -j

# 编译 gko_runner
cmake -S . -B build-gko \
  -DBUILD_XK_RUNNER=OFF -DBUILD_GINKGO_RUNNER=ON \
  -DGINKGO_ROOT=/path/to/ginkgo
cmake --build build-gko -j
```

## 运行方式

```bash
python3 scripts/run_suite.py \
  --matrix /path/to/matrix.mtx \
  --xk-runner ./build-xk/xk_runner \
  --gko-runner ./build-gko/gko_runner \
  --output report.json
```

常用可选参数：
- `--rhs /path/to/rhs.mtx`：指定右端项向量（`.mtx` 或 PETSc Vec）；省略时自动按 `b = A · 1` 生成。
- `--format auto|mtx|petsc`：显式指定输入格式（默认 `auto` 自动识别）。
- `--block-size 1|2|3|4|5`：声明块结构并开启原生 BSR 对比策略（默认 `1`）。
- `--spd auto|true|false`：控制 SPD 检测与 `csr_cg_jacobi` 触发（默认 `auto`）。
- `--rtol 1e-8 --max-iter 1000 --restart 30`：调整停止容差、最大步数与重启维数。
- `--timeout 1800`：单个库批处理进程的总超时上限（秒，默认 `1800`）。
- `--raw-output raw.json`：可选输出每轮原始计时明细。

## 执行架构与分阶段计时口径

- **每库单进程批处理**：每个库只启动一个进程、读取矩阵一次、上传 GPU 数据一次，并在进程内顺序跑完全部激活策略；单个策略未收敛或异常时独立记录并继续下一策略。
- **GPU 驻留分阶段计时**：输入矩阵 `A`、右端项 `b` 与初值 `x0` 在计时开始前上传至 GPU；每轮重置 `x0 = 0`、重新创建求解器句柄/工厂并同步：
  - `setup_ms`：XianzhiKrylov 为 `ANALYSIS + NUMERIC_PREPARE`；Ginkgo 为 `factory->generate(A)`。
  - `solve_ms`：XianzhiKrylov 为 `SOLVE`；Ginkgo 为 `solver->apply(b, x)`。
- **自适应轮次分档**：根据矩阵规模及首轮用时自动选择预热与测量轮次（常规 `5+5`；≥100 万阶 / ≥1000 万标量 / 首轮 ≥5 秒自动 `2+3`；≥1000 万阶 / ≥1 亿标量 / 首轮 ≥30 秒自动 `0+1`），确保两库按一致轮次对齐统计。
- **独立真残差验收**：仅当求解器声明收敛且独立计算的原系统相对 L2 残差 `<= rtol` 时记为 `CONVERGED` 并计算加速比。
