# FP8 / MXFP8 多方案矩阵乘微架构仿真工具交接文档

> 本文档面向项目接手与协作同事，系统说明本代码库的整体架构、逐文件职责、微架构仿真口径、评测指标体系、标准操作命令及常见问题排查方式。

---

## 1. 项目定位与整体架构

本项目是一套 **FP8 / MXFP8 矩阵乘（GEMM）微架构逐 bit 仿真、误差归因与无偏性评测工具**，用于评估多种低精度硬件方案（H100、DeepSeek-V3、A5、A6、B200）在 LLM 前向与反向三类矩阵乘算子上的数值表现。

### 核心能力

1. **六套硬件微架构逐 bit 仿真**：统一支持 `h100_tensor_fp8`、`deepseek_v3_fp8`、`deepseek_v3_a5`、`a5_mxfp8`、`a6_mxfp8`、`b200_mxfp8`，提供 **Python 向量化 / C99+OpenMP 多核快核 / 独立标量逐块调试** 三路对齐实现，保证跨路径逐 bit 一致。
2. **双参考误差分解与小值分段统计**：默认基于 FP64 高精度参考同时计算**纯计算误差**（隔离量化误差，仅衡量对阶截位与累加器微架构）和**端到端误差**（量化 + 累加），并按端到端高精度参考绝对值 `|R0|` 划分 7 个百分位段统计小值区表现。
3. **跨训练步无偏性与多 Rank 累加评测**：直读 DeepSeek-V4.1 实测 `.pt` 张量（支持 BF16 原始输入与 MXFP8 真机轨迹输入），计算均值偏置、向零收缩偏置、投影比例偏差、五类互斥方向/压零分解及跨 Rank `1/√R` 噪声衰减校验。
4. **一键池化汇总、汇报 Excel 与柱状图**：支持将跨步、跨层、跨模块/专家的全部矩阵做数学等价的全元素精确池化，零外部依赖直接生成 Excel / WPS 原生兼容的多 Sheet `.xlsx` 汇报文件与 300 DPI 分段误差柱状图。

### 整体数据流

```mermaid
flowchart TD
    IN1["合成随机数据 (data_gen.py)"] --> E1["mxfp8_unified_arch_test.py"]
    IN2["10 组 .npy 模块 (W/A/dA.npy)"] --> E2["mxfp8_unified_arch_test_npy.py"]
    IN2 --> E3["mxfp8_overall.py"]
    IN3["DeepSeek-V4.1 多步 .pt Dump"] --> E3
    IN3 --> E4["mxfp8_dsv41_pt_runner.py"]

    E1 --> CORE["实验编排与双参考计算 - mxfp8_unified_experiments.py"]
    E2 --> CORE
    E4 --> CORE
    E3 --> SIM["统一微架构仿真引擎 - mxfp8_unified_arch_sim.py / mxfp8_quant.py"]
    CORE --> SIM
    SIM <--> CACC["C99 + OpenMP 多核快核 - mxfp8_fast_kernel.c / mxfp8_c_accel.py"]
    CORE --> MET["误差、分段与无偏性指标引擎 - mxfp8_error_metrics.py"]

    MET --> R1["单模块与跨模块归因中文报表 - fp8_error_contributions_to_results_H100.py"]
    MET --> R2["全元素池化、6表汇报Excel与4张柱状图 - mxfp8_dsv41_report.py"]
```

---

## 2. 运行环境与依赖要求

| 组件 | 版本 / 要求 | 说明 |
|---|---|---|
| 操作系统 | Linux（推荐 Ubuntu 20.04 / 22.04 / 24.04） | 仿真与批量实验均在 Linux 多核 CPU 服务器运行 |
| Python | 3.8 及以上 | 全套代码严格保持 Python 3.8 语法兼容 |
| `numpy` | 必需 | 核心数组计算与向量化仿真 |
| `gcc` | 推荐（兼容 GCC 5.4+，支持 `-fopenmp`） | 首次运行自动在 `h100_sim/` 下编译 OpenMP `.so` 快核并执行六套方案逐 bit 自检；无 `gcc` 时自动回退 Python 路径 |
| `torch` | 读取 `.pt` 时必需 | 仅 `mxfp8_dsv41_pt_runner.py` 及 `mxfp8_overall.py --bf16-root` 需要 |
| `matplotlib` | 绘图时必需 | 仅 `mxfp8_dsv41_report.py --mode charts/all` 和 `mxfp8_unified_plots.py` 需要 |
| Excel 导出依赖 | **无需** `openpyxl` / `pandas` | 内置纯标准库原子 `.xlsx` 生成器（`write_xlsx_atomic`），直接兼容 Excel 与 WPS |

### 中文字体配置（Linux 无头服务器绘图建议）

如果需要在无图形界面的 Linux 服务器上绘制带中文标题/坐标轴的柱状图，推荐安装 TrueType 中文字体并刷新缓存：

```bash
# Ubuntu / Debian 推荐安装文泉驿微米黑（TrueType .ttf，兼容所有版本 Matplotlib）
sudo apt-get update && sudo apt-get install -y fonts-wqy-microhei fontconfig
fc-cache -fv

# 清理旧 Matplotlib 字体缓存（若安装字体前已运行过 matplotlib）
rm -rf ~/.cache/matplotlib
```

> 即使未安装中文字体，`mxfp8_dsv41_report.py` 也会自动探测 `fc-list :lang=zh`；若未检测到可用字体，会自动回退为英文标签，不会出现方块乱码。

---

## 3. 目录结构与文件作用详解

### 3.1 目录树

```text
.
├── HANDOVER.md                                  # 本交接文档（架构、文件职责、操作手册与排错）
├── README.md                                    # 项目简要说明与快速入门
├── fp8_error_contributions_to_results_H100.py   # 误差归因报表整理器、中文多 Sheet Excel 导出与 write_xlsx_atomic
└── h100_sim/
    ├── mxfp8_unified_arch_sim.py                # 六套微架构统一仿真核心（ArchConfig + 方案工厂 + 仿真函数）
    ├── mxfp8_fast_kernel.c                      # C99 + OpenMP 逐 bit 精确加速内核
    ├── mxfp8_c_accel.py                         # 动态编译、缓存管理、ctypes 调度与六方案逐 bit 自检
    ├── mxfp8_quant.py                           # FP8 (E4M3/E5M2) / MXFP8 (E8M0) 量化与反量化实现
    ├── mxfp8_unified_numeric.py                 # 浮点 LUT、FP22/BF16/FP32 舍入、对阶截断与数值辅助
    ├── mxfp8_error_metrics.py                   # 全局/分段误差指标、KL 散度、无偏性与五类方向分解
    ├── mxfp8_unified_experiments.py             # 实验调度引擎、双参考构建、写回、对阶归因与落盘
    ├── mxfp8_inputs.py                          # 输入批次封装、数组哈希与输入审计
    ├── data_gen.py                              # 合成测试矩阵生成器（支持 A*W / W*dA / dA*A）
    ├── mxfp8_reports.py                         # JSON / UTF-8-SIG CSV / NPZ 统一读写辅助
    ├── mxfp8_unified_plots.py                   # 单次实验误差对比折线/散点绘图工具
    ├── mxfp8_unified_debug.py                   # 独立标量逐块调试路径、B200 零乘积诊断与三路对齐校验
    ├── mxfp8_unified_arch_test.py               # 中心参数配置表 + 合成数据仿真/调试入口
    ├── mxfp8_unified_arch_test_npy.py           # 10 组 .npy 模块批量多方案仿真入口
    ├── mxfp8_overall.py                         # A5/A6/B200 轻量快速全矩阵误差对比入口
    ├── mxfp8_dsv41_pt_runner.py                 # DeepSeek-V4.1 多步 .pt 仿真、多 Rank 累加与真机轨迹对比入口
    ├── mxfp8_dsv41_report.py                    # 全元素精确池化汇总、6 表组件汇报 Excel 与 4 张分段柱状图工具
    ├── test_issues_regression.py                # 核心三路（Py/C/标量）回归测试集
    ├── test_a6.py                               # A6 四轮微架构专项单元测试
    ├── test_overall.py                          # mxfp8_overall.py 轻量入口专项测试
    └── test_dsv41_report.py                     # mxfp8_dsv41_report.py 池化等价性、Excel 与绘图专项测试
```

### 3.2 逐文件职责对照表

#### （一）根目录文件

| 文件 | 角色定位 | 核心职责与使用时机 |
|---|---|---|
| `fp8_error_contributions_to_results_H100.py` | 报表转换与 Excel 引擎 | 递归扫描 `.npy` 或单次仿真结果目录，生成纯计算/端到端 31 列合并中文表、对阶/累加/量化误差占比归因、跨方案比值（NPU/GPU）、绝对值分段 Sheet 与跨模块汇总总表（`results_all_modules_summary.xlsx`）。其内部的 `write_xlsx_atomic()` 也被 `mxfp8_dsv41_report.py` 复用作为标准 `.xlsx` 写入器。 |
| `README.md` | 快速说明 | 简要列出方案定义、基础命令与默认参数。 |
| `HANDOVER.md` | 正式交接文档 | 系统化的接手指南、全文件清单、完整操作命令与避坑说明。 |

#### （二）核心微架构仿真与加速层（`h100_sim/`）

| 文件 | 角色定位 | 核心职责与关键接口 |
|---|---|---|
| `mxfp8_unified_arch_sim.py` | **仿真核心（最关键）** | 定义 `ArchConfig` 数据类、六套方案默认工厂（`default_arch_config`, `default_a5_config`, `default_a6_config`, `default_b200_config` 等），以及对应矩阵乘 Python 向量化仿真与 C 快核分发入口（如 `simulate_a6_matmul`、统一 GEMM 入口）。新增方案或调整硬件对阶/舍入规则时首先看此文件。 |
| `mxfp8_fast_kernel.c` | C99+OpenMP 快核 | 与 `mxfp8_unified_arch_sim.py` 逐 bit 等价的多线程 C 实现，覆盖全部六套微架构的块内乘积、对阶截位、分组/轮次累加与写回逻辑。修改硬件计算细节时必须与 Python 路径和标量调试路径同步修改。 |
| `mxfp8_c_accel.py` | 快核编译与调度 | 根据 `mxfp8_fast_kernel.c` 的内容哈希自动调用本地 `gcc -O3 -fopenmp -shared -fPIC` 编译 `.so`（产物放在 `h100_sim/` 下，带源码哈希后缀，修改 C 文件后自动重编），加载后自动对全部六套方案跑小矩阵逐 bit 一致性自检；提供 `set_accel_options(enabled, num_threads)`。 |
| `mxfp8_quant.py` | 量化/反量化引擎 | 实现 Per-Tensor FP8、DeepSeek-V3 分块 FP8（`1×128` / `128×128`，支持 FP32 与 E8M0 scale）、标准 MXFP8（Block32 E4M3FN + E8M0 scale，含 `legacy_0x7f` 与 `nvidia_0x00` 两种全零块编码策略）。 |
| `mxfp8_unified_numeric.py` | 底层数值原语 | 提供 E4M3FN / E5M2 查表解码 LUT、FP22(`E8M13`) RNE/RZ 舍入、直接 BF16 RNE 与 `fp32_then_bf16` 写回、以及定点尾数对齐与向零截断（RTZ）辅助函数。 |

#### （三）指标统计、实验调度与调试层（`h100_sim/`）

| 文件 | 角色定位 | 核心职责与关键接口 |
|---|---|---|
| `mxfp8_error_metrics.py` | **指标计算引擎** | 定义 `MetricContext` 与 `compute_unbiasedness_stats()`：统一计算 MAE / MERE / MARE / RMSE / NRMSE（RMS/Std/Range）/ KL 散度（bits）、基于 `|R0|` 的 7 段百分位分桶指标、均值偏置、向零收缩偏置、投影比例偏差、余弦夹角、临界主导步数及五类互斥方向/压零分解。 |
| `mxfp8_unified_experiments.py` | 实验编排引擎 | 定义 `ExperimentConfig` 与 `run_experiment()`：串联“输入准备 → 量化 → FP64/FP32 双参考构建（`compute_reference_pair`）→ 精确对阶基线与待测位宽仿真 → 可选写回 → 指标统计 → 归因分析 → `summary.json` / CSV 落盘”。 |
| `mxfp8_inputs.py` | 输入与审计工具 | 封装 `CASE_OPERANDS`（`A*W` / `W*dA` / `dA*A`）、数组 SHA256 哈希（`array_hash`）与输入审计元数据，确保跨方案比较时校验输入完全一致。 |
| `data_gen.py` | 合成数据生成 | 生成可控分布、带离群值或全零块的随机 `W / A / dA` 矩阵，供快速实验和调试使用。 |
| `mxfp8_reports.py` | 序列化辅助 | 提供 `write_json`、`write_csv`（UTF-8-SIG，Excel 打开中文不乱码）、`safe_key`、复现 `.npz` 读写等工具。 |
| `mxfp8_unified_plots.py` | 单次实验绘图 | 针对单次多候选位宽 sweep 生成误差趋势图（`make_plot=True` 时触发）。 |
| `mxfp8_unified_debug.py` | **白盒调试与诊断** | 提供完全独立的 Python 标量精确路径（例如 A6 用 `2^-272` 整数单位校验组内/组间/加 C/写回四段误差之和），支持导出单个 `(row, col, block)` 的 32 项乘积、每轮对阶与舍入明细 CSV；内置 `diagnose_b200_zero_alignment()` 用于统计 B200 零乘积抬高公共指数事件。 |

#### （四）业务运行入口与后处理工具层（`h100_sim/`）

| 文件 | 适用场景 | 一句话说明 |
|---|---|---|
| `mxfp8_unified_arch_test.py` | **全局配置中心 + 合成单测/调试** | 集中维护六套方案的默认位宽、缩放格式、写回、分段策略、线程数等全局常量；直接运行可执行合成数据全量仿真或 `RUN_MODE="debug"` 单块白盒排查。 |
| `mxfp8_unified_arch_test_npy.py` | **10 组 `.npy` 模块批量仿真** | 依次读取 `atten_qa` / `atten_qb` / `expr_down_W_1..4` / `expr_up_W_1..4` 的 `W.npy / A.npy / dA.npy`，运行启用方案并导出每个模块的 `summary.json` 与 `scheme_comparison.csv`。 |
| `mxfp8_overall.py` | **极速全矩阵三方案对比** | 仅对比 A5 / A6 / B200 默认位宽的全矩阵基础误差，三方案共用一次量化和 FP64 参考，跳过分段、无偏性与精确基线，速度最快，适合快速摸底。 |
| `mxfp8_dsv41_pt_runner.py` | **DeepSeek-V4.1 多步 `.pt` 评测** | 直读实测训练 dump（支持 Attention 与 MoE 分专家切分），提供三大模式：`sim`（多方案跨步仿真）、`rank_accum`（跨多 Rank 流式累加检验 `1/√R` 衰减）、`real_traj`（真机 MXFP8 与 BF16 张量轨迹直接对比）。 |
| `mxfp8_dsv41_report.py` | **最终汇总报表与柱状图** | 扫描仿真目录中的 `summary.json`（自动按最新时间戳去重）及 `rank_accum`/`real_traj` CSV，输出全元素池化 7-Sheet 中文 Excel、按 `qa/qb/down/up_gate` 四组件整理的 6-Sheet 汇报 Excel，以及 4 张 300 DPI 分段柱状图。 |

#### （五）自动化测试层（`h100_sim/`）

| 文件 | 校验范围 |
|---|---|
| `test_issues_regression.py` | 核心回归测试集：覆盖 FP64/FP32 参考、A5/B200/H100/DeepSeek-V3 的 Py/C/独立标量三路逐 bit 对齐、全零块 `nvidia_0x00` vs `legacy_0x7f`、零乘积对阶开关、写回格式、`rank_accum` 多 Rank 累加与输入一致性校验。 |
| `test_a6.py` | A6 四轮微架构专项测试：验证组内 8×4、组间 4 轮顺序累加、加 C 与负零保留、以及 Py/C/独立标量三路逐 bit 等价。 |
| `test_overall.py` | `mxfp8_overall.py` 端到端测试：验证无分段/无无偏性快速路径与完整路径基础指标完全一致、缺失目录容错与防覆盖保护。 |
| `test_dsv41_report.py` | `mxfp8_dsv41_report.py` 专项测试：验证 Python 3.8 语法兼容、全元素池化数学等价性（相对误差 `< 1e-10`）、7-Sheet 与 6-Sheet Excel 的 ZIP/XML/合并表头规范、4 张 PNG 柱状图生成、重复运行去重以及 `.npy` 目录兼容。 |

---

## 4. 六套硬件微架构仿真规则速查

### 4.1 三类矩阵乘算子口径

| 算子标识 | 数学定义 | 训练阶段 | 说明 |
|---|---|---|---|
| `A*W` | `A @ W^T` | 前向传播（Fprop） | 激活乘权重转置 |
| `W*dA` | `W @ dA^T` | 反向传播（Dgrad） | 权重乘输出梯度转置，得到输入激活梯度 |
| `dA*A` | `dA @ A^T` | 反向传播（Wgrad） | 输出梯度乘激活转置，得到权重梯度（也是多 Rank AllReduce 的对象） |

### 4.2 六套方案微架构参数总表

| 方案键名 | 报表简称 | 数据与缩放粒度 | 块内/块间累加与对阶规则 | 默认截位位宽 | 累加输出精度 |
|---|---|---|---|---|---|
| `h100_tensor_fp8` | H100 | Per-Tensor FP8(E4M3) + 整张量 FP32 scale | 每 32 项乘积 + 旧 C 做 33 路统一对阶，向零截断（RTZ）至 `P` 位后精确求和，舍入回 FP22(`E8M13`)；全程结束后统一乘回 `sa * sb` | `P = 13` | FP22 还原至 FP64 |
| `deepseek_v3_fp8` | H100-DS | W: `128×128`，A/dA: `1×128`（默认 FP32 scale，可切 E8M0） | 每 128-tile 内分 4 个 32 项块按 H100 FP22(`P=13`) 累加，每 128 项乘回 tile scale 后以标准 FP32 块间累加 | `P = 13` | FP32 |
| `deepseek_v3_a5` | A5-DS | 同 `deepseek_v3_fp8` | 128-tile 内改用 A5 三级微架构累加 4 轮，tile 间以标准 FP32 累加 | `I18 / G23 / C23` | FP32 |
| `a5_mxfp8` | A5 | Block32 MXFP8(E4M3FN) + 每 32 项 E8M0 scale | 乘积 `S2P6 → S1P7` 规格化；每 32 项分 2×16 组内对阶 RTZ(`I18`) → 2 组间对阶 RTZ(`G23`) → 与旧 C 对阶 RTZ(`C23`) → FP32 RNE | `I18 / G23 / C23` | FP32 |
| `a6_mxfp8` | A6 | Block32 MXFP8(E4M3FN) + 每 32 项 E8M0 scale | 乘积保留原始 `S2P6`（不规格化）；每 4 项为 1 组（共 8 组）组内 RTZ(`I16`) → 4 轮顺序三路对阶 RTZ(`G24`) → 与旧 C 对阶 RTZ(`C27`, 指数偏移 0) → FP32 RNE；部分和为 0 时旁路保留旧 C 位模式（含 `-0.0`） | `I16 / G24 / C27` | FP32 |
| `b200_mxfp8` | B200 | Block32 MXFP8(E4M3FN) + 每 32 项 E8M0 scale | 每 32 项带各自 scale 指数与旧 C 做 33 路统一对阶，RTZ 至 `P` 位后求和，每块做 FP32 RNE（可切 RZ） | `P = 25` | FP32 |

> **说明**：A6 模型复现了原 A6 仿真设计规格，尚未与 A6 真机硬件输出逐项比对验证。

---

## 5. 评测口径与核心指标说明

### 5.1 双参考口径（`pure` vs `e2e`）

- **纯计算参考（`pure`）**：`R = X_dq64 @ Y_dq64`，即将量化后的 FP8/MXFP8 操作数在 FP64 下反量化并做精确矩阵乘。`Y - R` **完全隔离了量化误差**，专门用于比较不同硬件的累加器位宽、对阶截断与舍入微架构（例如 A5 vs A6 vs B200）。
- **端到端参考（`e2e`）**：`R0 = X64 @ Y64`，即原始未量化高精度输入的 FP64 矩阵乘。`Y - R0` 同时衡量**量化误差 + 累加器误差**，用于跨量化粒度方案对比（例如 H100 张量级 vs DeepSeek-V3 分块 vs MXFP8 32 块）。
- **为什么默认用 FP64 参考**：当累加器本身输出为 FP32（如 B200）时，若参考也用 FP32，参考自身的最后一步舍入误差会与 B200 产生同源抵消，从而严重低估纯计算误差；使用 FP64 参考可消除参考侧噪声。如需复现早期口径，可显式指定 `--reference-dtype fp32`。

### 5.2 核心误差与分布指标

| 指标 | 定义与物理意义 |
|---|---|
| `MAE`（平均绝对误差） | `mean(|Y - R|)`，反映整体绝对偏差幅值 |
| `MERE`（平均相对误差） | `mean(|Y - R| / max(|R|, rel_floor))`，其中 `rel_floor = max(1e-6 * RMS(R), 1e-30)` 防止近零点除零爆炸；对小值区误差最敏感 |
| `MARE`（最大相对误差） | `max(|Y - R| / max(|R|, rel_floor))`，反映最坏单点相对误差 |
| `RMSE` / `NRMSE` | 均方根误差 `sqrt(mean((Y - R)^2))`，以及归一化 `NRMSE = RMSE / RMS(R)`（反映整体信噪比倒数，对大值区更敏感） |
| `KL散度 (bits)` | 对比 `Y` 与 `R` 经验分布（基于参考范围构桶）的 Kullback–Leibler 散度，衡量输出分布形态偏移；当误差远小于桶宽时趋近于 `0` |
| `绝对值分段` | 固定依据端到端高精度参考 `|R0|` 的百分位划分为 7 段：`[0%,1%)`、`[1%,5%)`、`[5%,10%)`、`[10%,25%)`、`[25%,50%)`、`[50%,90%)`、`[90%,100%]`。保证所有方案、纯计算与端到端在同一段内统计完全相同的矩阵元素 |

### 5.3 无偏性与五类互斥方向/压零分解

在长时间多步训练中，零均值随机噪声可通过步数/多卡平均按 `1/√T` 抵消，但**系统性偏置（Bias）会沿步数线性累积**。项目重点输出以下无偏性指标（令 `Δ = Y - R`）：

| 指标 | 定义 | 判读标准 |
|---|---|---|
| `bias_mean`（`E[Δ]`） | `mean(Y - R)` | 绝对均值偏置，越接近 0 越无偏 |
| `bias_rmse_ratio`（`E[Δ]/RMSE`） | 均值偏置与均方根误差之比 | 衡量偏置在总误差中的占比，绝对值 `< 1e-3` 通常表示方向性漂移极弱 |
| `signed_bias_mean` / `signed_bias_rmse_ratio` | `E[sign(R)·Δ]` 及其除以 RMSE | **向零收缩偏置**：负值说明系统性向零截断/幅度缩小（RTZ 对阶的典型特征） |
| `scale_bias`（`α - 1`） | `(Y·R)/(R·R) - 1` | 投影比例偏差：负值表示整体幅度系统性缩水（例如 `-1e-3` 表示整体偏小 0.1%） |
| `cosine_angle_deg` | `arccos((Y·R)/(‖Y‖‖R‖))`（度） | 输出向量与参考向量的全局方向夹角，反映梯度方向保真度 |
| `T_crit`（`signed_bias_crit_steps`） | `Var / Bias²` | **偏置主导临界步数**：累计步数超过 `T_crit` 后，系统偏置平方将超过随机方差成为主误差源；越大越安全 |
| 五类互斥方向比例（在 `R ≠ 0` 上合计 100%） | `sign_flip_pct`（严格异号率 `Y·R < 0`）、`zeroed_pct`（压零/置零率 `R≠0 且 Y=0`）、`same_sign_amplified_pct`（同号放大）、`same_sign_shrunk_pct`（同号缩小）、`same_sign_equal_pct`（同号精确相等） | 精细刻画小值区梯度方向破坏与压零风险；另有 `n_ref_zero_nonzero_out` 记录 `R=0 且 Y≠0` 的元素计数 |

### 5.4 全元素精确池化（Element-wise Pooling）

当一次实验覆盖多个 Step、多个 Layer、多个模块/专家（矩阵形状与数值量级差异很大）时，直接对各子任务指标取算术平均或中位数会丢失样本量权重且导致 RMSE / 夹角 / t 统计量失真。

`mxfp8_dsv41_report.py` 利用充分统计量（元素数 `n`、绝对误差和 `Σ|Δ|`、平方误差和 `ΣΔ²`、参考能量和 `ΣR²`、有符号误差和 `ΣΔ`、内积偏差和 `ΣR·Δ`、五类方向计数和等）做**严格全元素池化**——**数学上严格等价于把全部矩阵拼成一整份大张量后重新计算指标**（`KL_wmean_bits` 为按元素数加权的 KL 均值）。

---

## 6. 标准操作手册（6 大常用场景）

以下命令均默认在**项目根目录**执行（除非命令内明确标注 `cd h100_sim`）。

### 场景 1：环境验收与全量自动化回归测试

接手环境或修改代码后，首先运行全部 4 套测试（约 15~30 秒）：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 h100_sim/test_issues_regression.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 h100_sim/test_a6.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 h100_sim/test_overall.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 h100_sim/test_dsv41_report.py
```

首次运行会自动触发 `gcc` 编译 `h100_sim/_mxfp8_fast_kernel_*.so` 并打印 `[C/OpenMP 加速] 内核就绪（...，六套方案逐 bit 自检通过）`。全部测试返回 `OK` / `ALL PASSED` 即说明环境与核心逻辑完好。

---

### 场景 2：合成数据单测、位宽扫描与逐块白盒调试

#### 2.1 修改中心配置运行全量合成实验或位宽扫描

打开 `h100_sim/mxfp8_unified_arch_test.py` 顶部修改配置：
- `ENABLED_SCHEMES`：选择启用的方案（如只测 `("a5_mxfp8", "a6_mxfp8", "b200_mxfp8")`）。
- `SCHEME_WIDTH_CONFIG`：每个方案默认仅测默认位宽；填写多项元组即可自动做位宽 sweep（例如 A6 可设为 `A6_RANDOM_JOINT`、`A6_NPY_JOINT` 或 `a6_sweep_widths()`）。
- `RUN_MODE = "full"`：运行完整矩阵仿真（默认 `FULL_M=64, FULL_K=4096`）。

运行命令：

```bash
cd h100_sim
python3 mxfp8_unified_arch_test.py
```

#### 2.2 逐块白盒调试（排查单点差异）

将 `h100_sim/mxfp8_unified_arch_test.py` 中的 `RUN_MODE` 改为 `"debug"`，指定 `DEBUG_CASE`、`DEBUG_ROW`、`DEBUG_COL`、`DEBUG_BLOCK` 后运行同上命令：
- 终端打印该 32 项块内全部乘积、旧 C、对阶公共指数、截断前后尾数与舍入结果；
- 同时写出 `debug/*_operands.csv`、`*_rounds.csv`、`*_blocks.csv`，并用独立标量精确路径校验 Python / C / 标量三路逐 bit 一致性。

#### 2.3 Python 脚本直接调用单方案仿真 API（以 A6 为例）

```python
import sys
sys.path.insert(0, "h100_sim")
import numpy as np
from mxfp8_quant import quantize_bf16_to_mxfp8
from mxfp8_unified_arch_sim import default_a6_config, simulate_a6_matmul

a, sa = quantize_bf16_to_mxfp8(np.ones((2, 64), np.float32), axis=1)
b, sb = quantize_bf16_to_mxfp8(np.ones((64, 3), np.float32), axis=0)
out = simulate_a6_matmul(a, sa, b, sb, default_a6_config())
assert out.shape == (2, 3) and np.all(out == 64.0)
```

---

### 场景 3：批量 `.npy` 模块多方案仿真与中文归因报表

适用于已有 10 组真实模块 `.npy` 权重/激活/梯度数据（目录结构为 `<INPUT_DIR>/<module>/{W.npy, A.npy, dA.npy}`，默认包含 `atten_qa`, `atten_qb`, `expr_down_W_1..4`, `expr_up_W_1..4`）。

1. 检查并按需修改 `h100_sim/mxfp8_unified_arch_test_npy.py` 顶部的 `INPUT_DIR`（以及 `h100_sim/mxfp8_unified_arch_test.py` 中的 `ENABLED_SCHEMES`、`MXFP8_ZERO_BLOCK_SCALE_MODE` 等参数）。
2. 执行批量仿真：

```bash
cd h100_sim
python3 mxfp8_unified_arch_test_npy.py
```

3. 返回项目根目录，导出单模块中文表、多 Sheet Excel 及跨模块汇总总表：

```bash
cd ..
python3 fp8_error_contributions_to_results_H100.py h100_sim/MXFP8_unified_experiments
```

**核心产物**（位于 `h100_sim/MXFP8_unified_experiments/`）：
- 各模块目录下：中文合并 CSV 与多 Sheet `.xlsx`（含纯计算/端到端归因占比、NPU/GPU 比值、绝对值分段 Sheet）。
- 根目录下：`results_all_modules_summary.xlsx`（总表）、`results_all_modules_summary.csv`、`results_all_modules_binned.csv`。
- 若需要与 DeepSeek-V4.1 同口径的全元素池化报告和 4 张分段柱状图，也可直接对该目录运行：

```bash
python3 h100_sim/mxfp8_dsv41_report.py h100_sim/MXFP8_unified_experiments
```

---

### 场景 4：A5 / A6 / B200 极速全矩阵对比（`mxfp8_overall.py`）

当你只关心 **A5 / A6 / B200 默认位宽** 的全矩阵整体误差（MAE / MERE / MARE / RMSE / NRMSE / KL），不需要分段、无偏性和位宽扫描时，使用此轻量入口速度最快（三方案共用量化与 FP64 参考，且默认采用 `nvidia_0x00` 全零块编码）：

```bash
# 方式 A：跑 10 组 .npy 模块
python3 h100_sim/mxfp8_overall.py \
  --npy-root /mnt/mez/compare_test/data_BF16 \
  --output-root ./overall_npy_out \
  --threads 32

# 方式 B：跑 DeepSeek-V4.1 BF16 dump（默认 step 1/15/30、rank_0、层 0/3/6/9、4 类模块、expert 0）
python3 h100_sim/mxfp8_overall.py \
  --bf16-root /dev/shm/dsv41/bf16/module_dump \
  --output-root ./overall_dsv41_out \
  --threads 32
```

**产物**（位于 `--output-root`，若已有结果会拒绝覆盖保护现场）：
- `detail.csv`：每模块 × 算子 × 方案一行，逐行实时落盘。
- `median.csv`：按 `(step, case, scheme, width)` 取各模块中位数。
- `overall.xlsx`：含 `median` 与 `detail` 两张表。
- `settings.json`：完整记录输入路径、架构配置、运行状态与缺失目录。

---

### 场景 5：DeepSeek-V4.1 多步 `.pt` 完整仿真与无偏性评测

#### 5.1 输入数据目录结构说明

DeepSeek-V4.1 实测数据包含两套 dump 目录（可放在内存盘 `/dev/shm/dsv41` 以加速 I/O）：
- **BF16 轨迹目录**（`bf16/module_dump`）：包含 `step_0001 / step_0015 / step_0030` × `rank_0..rank_7` × `layer_00..layer_09` × 4 类模块（`attn.wq_a`、`attn.wq_b`、`ffn.experts.down_proj`、`ffn.experts.gate_up_proj`）。注意：**仅 `rank_0` 保存了 `weights.pt`**，`rank_1..rank_7` 仅含 `activation.pt` 与 `activation_grad.pt`（用于 `dA*A` 多 Rank 累加）。
- **MXFP8 真机轨迹目录**（`mxfp8/module_dump`）：包含 `step_0001 / step_0015 / step_0030` × `rank_0` × `layer_00..layer_09` × 同上 4 类模块（内部已存真机 E4M3FN + E8M0 量化张量，工具会自动调用反量化恢复）。

#### 5.2 标准四步完整实验命令

建议将同一次实验的所有产出统一放在一个根目录（例如 `EXP_ROOT=/dev/shm/dsv41_exp`），这样后续一键汇报脚本无需手写子路径：

```bash
EXP_ROOT=/dev/shm/dsv41_exp
BF16_DUMP=/dev/shm/dsv41/bf16/module_dump
MXFP8_DUMP=/dev/shm/dsv41/mxfp8/module_dump

# ------------------------------------------------------------------
# Step 1：BF16 原始输入 × 五方案跨步仿真（代表 4 层 × 全部专家）
# 注意：不要加 --no-save-per-run，以便保留各 workload 的 summary.json 供后续全元素池化
# ------------------------------------------------------------------
python3 h100_sim/mxfp8_dsv41_pt_runner.py \
  --mode sim \
  --bf16-root "$BF16_DUMP" \
  --output-root "$EXP_ROOT/bf16_sim" \
  --schemes h100_tensor_fp8,deepseek_v3_fp8,a5_mxfp8,a6_mxfp8,b200_mxfp8 \
  --steps step_0001,step_0015,step_0030 \
  --rank rank_0 \
  --layers layer_00,layer_03,layer_06,layer_09 \
  --experts all \
  --reference-dtype fp64 \
  --writeback-format none \
  --zero-block-scale-mode nvidia_0x00

# ------------------------------------------------------------------
# Step 2：BF16 跨 8 Rank 流式累加（仅 dA*A，检验噪声是否按 1/√R 衰减）
# ------------------------------------------------------------------
python3 h100_sim/mxfp8_dsv41_pt_runner.py \
  --mode rank_accum \
  --bf16-root "$BF16_DUMP" \
  --output-root "$EXP_ROOT/bf16_rank_accum" \
  --schemes a5_mxfp8,a6_mxfp8,b200_mxfp8 \
  --steps step_0001,step_0015,step_0030 \
  --layers layer_00,layer_03,layer_06,layer_09 \
  --experts all \
  --reference-dtype fp64 \
  --writeback-format none \
  --zero-block-scale-mode nvidia_0x00

# ------------------------------------------------------------------
# Step 3：MXFP8 真机轨迹输入仿真——口径 A（考察真机数据分布下的纯计算误差与无偏性）
# ------------------------------------------------------------------
python3 h100_sim/mxfp8_dsv41_pt_runner.py \
  --mode sim \
  --bf16-root "$MXFP8_DUMP" \
  --output-root "$EXP_ROOT/mxfp8_sim" \
  --schemes a5_mxfp8,a6_mxfp8,b200_mxfp8 \
  --steps step_0001,step_0015,step_0030 \
  --rank rank_0 \
  --layers layer_00,layer_03,layer_06,layer_09 \
  --experts all \
  --reference-dtype fp64 \
  --writeback-format none \
  --zero-block-scale-mode nvidia_0x00

# ------------------------------------------------------------------
# Step 4：真机 MXFP8 vs BF16 张量轨迹直接对比——口径 B
# （不经仿真器，直接对比真机两条训练轨迹的权重/激活/梯度偏差与分布漂移）
# ------------------------------------------------------------------
python3 h100_sim/mxfp8_dsv41_pt_runner.py \
  --mode real_traj \
  --bf16-root "$BF16_DUMP" \
  --mxfp8-root "$MXFP8_DUMP" \
  --output-root "$EXP_ROOT/real_traj" \
  --steps step_0001,step_0015,step_0030 \
  --rank rank_0 \
  --layers layer_00,layer_03,layer_06,layer_09
```

> **提示**：若想加快初步验证，可把 `--experts all` 改为 `--experts 0`（每层 MoE 仅跑第 0 号专家，耗时约缩减为原来的 1/4）。

---

### 场景 6：一键全元素池化汇总、6 表汇报 Excel 与 4 张分段柱状图

场景 5 跑完后，一条命令即可自动完成全元素池化、Excel 导出与柱状图绘制：

```bash
# 一键生成全部产物（默认输出至 /dev/shm/dsv41_exp/final_report）
python3 h100_sim/mxfp8_dsv41_report.py /dev/shm/dsv41_exp

# 如需仅重新出图（例如刚安装完中文字体后）或单独生成某一类产物：
python3 h100_sim/mxfp8_dsv41_report.py /dev/shm/dsv41_exp --mode charts
python3 h100_sim/mxfp8_dsv41_report.py /dev/shm/dsv41_exp --mode report
python3 h100_sim/mxfp8_dsv41_report.py /dev/shm/dsv41_exp --mode pooled --no-print-digest

# 也支持手动指定各子目录和输出目录：
python3 h100_sim/mxfp8_dsv41_report.py \
  --bf16-sim-dir /path/to/bf16_sim \
  --mxfp8-sim-dir /path/to/mxfp8_sim \
  --rank-accum-csv /path/to/dsv41_rank_accum_unbiasedness.csv \
  --real-traj-csv /path/to/dsv41_real_traj_unbiasedness.csv \
  --output-dir /path/to/my_report
```

#### 输出产物清单（默认位于 `<exp_root>/final_report/`）

1. **`dsv41_final_report.xlsx`（面向评审/对齐的 6-Sheet 组件汇报总表）**：
   - `表1_纯计算_AW` / `表2_纯计算_WdA` / `表3_纯计算_dAA`：按 `qa / qb / down / up_gate` 四组件 × `A5 / A6 / B200` 三方案，列出 6 项核心指标（`MAE`、`MERE`、`RMSE`、`KL散度(bits)`、`压零率(%)`、`符号翻转率(%)`）。
   - `表4_端到端_五方案`：四组件 × `H100 / H100-DS / A5 / A6 / B200` 五方案 × 三算子（双行合并表头）× `MAE / MERE / RMSE / KL散度`。
   - `表5_无偏性_BF16输入` / `表6_无偏性_MXFP8输入`：纯计算与端到端双口径 × 四组件 × `A5 / A6 / B200` × 三算子 × 6 项核心无偏指标（均值偏置 `E[Δ]`、均值偏置比 `E[Δ]/RMSE`、向零收缩比 `E[sign·Δ]/RMSE`、比例偏差 `scale_bias`、夹角误差、向零主导步数 `T_crit`）。
2. **`pooled_all_summary_zh.xlsx`（7-Sheet 全维度中文明细池化总表）**：
   - `BF16全量池化`、`MXFP8全量池化`、`分步池化`、`BF16分段池化`、`MXFP8分段池化`、`多Rank累加池化`、`真机轨迹池化`（按实际存在的数据自动包含对应 Sheet）。
3. **4 张 300 DPI 白底简洁柱状图（纯计算 `A5 / A6 / B200`，按 `|R0|` 7 段展示三算子）**：
   - `fig1_binned_mae_actual.png`：分段绝对误差（MAE 实际值，对数纵轴）。
   - `fig2_binned_mere_actual.png`：分段相对误差（MERE 实际值，对数纵轴）。
   - `fig3_binned_mae_ratio_vs_B200.png`：分段绝对误差倍数（`A5/B200`、`A6/B200`，含 `1.0x` 基准线与柱顶倍数标签）。
   - `fig4_binned_mere_ratio_vs_B200.png`：分段相对误差倍数（`A5/B200`、`A6/B200`）。
4. **配套文本与 CSV**：
   - `pooled_csv/`（英文表头全量高精度数值 CSV，便于二次脚本分析）。
   - `pooled_zh_csv/`（与 7 个 Sheet 一一对应的中文 UTF-8-SIG CSV）。
   - `terminal_digest.txt`（终端紧凑摘要备份，覆盖 `[1]`~`[5]` 五大汇总板块）。

---

## 7. 常用参数与消融实验开关速查

### 7.1 统计前写回格式（`--writeback-format` / `WRITEBACK_FORMAT`）

| 取值 | 对参考与仿真输出执行的操作 | 说明 |
|---|---|---|
| `none`（默认） | 保持原值不做额外写回 | 标准评测口径 |
| `fp32` | 转为 FP32 | 对齐单精度输出 |
| `bf16` | 直接向最近偶数舍入至 BF16 | 真实硬件单次舍入至 BF16 |
| `fp32_then_bf16` | 先转 FP32 再转 BF16 | 复现先写 FP32 再降精度转 BF16 的双次舍入路径 |

> 绝对值分段始终基于**写回前**的高精度 `|R0|` 划分，确保不同写回方式下对比同一批元素。

### 7.2 微架构消融开关（`mxfp8_dsv41_pt_runner.py`）

| 参数 | 可选值 / 示例 | 作用 |
|---|---|---|
| `--zero-block-scale-mode` | `legacy_0x7f`（默认） / `nvidia_0x00` | 控制 MXFP8 全零块的 E8M0 scale 编码（`0x7F = 2^0` 或 `0x00 = 2^-127`） |
| `--reference-dtype` | `fp64`（默认） / `fp32` | 反量化与参考矩阵乘精度 |
| `--b200-zero-in-align` | `true` / `false` | 控制 B200 零乘积是否参与 33 路公共指数选阶 |
| `--b200-fp32-rounding` | `rne` / `rz` | 控制 B200 每 32 项块累加后的 FP32 舍入模式 |
| `--b200-zero-diagnostics` | 布尔开关 | 额外回放 B200 有限位宽计算，统计零乘积抬高公共指数次数/最大阶差及清空旧 C 次数（增加耗时，建议仅对异常样本开启） |
| `--a5-zero-in-intra` / `--a5-zero-in-group` | `true` / `false` | 控制 A5 组内/组间零值是否参与选阶 |
| `--a5-c-base-exp-offset` | `-32` ~ `32`（如 `-3`） | 覆盖 A5 加 C 时的基准指数偏移 |
| `--a6-widths` | `16,24,27` 或 `exact,24,27` | 覆盖 A6 组内 / 组间 / 加 C 小数位宽（每项可填 `0..40` 或 `exact`） |
| `--a6-zero-in-group` | `true` / `false` | 控制 A6 零值是否参与组内及四轮选阶 |
| `--a6-bypass-c-when-partial-zero` | `true` / `false` | 控制 A6 部分和严格为零时是否旁路保留旧 C |
| `--a6-include-zero-in-c-alignment` | `true` / `false` | 控制 A6 旧 C 为零时是否参与对阶 |
| `--a6-c-rounding` | `align_rtz_then_rne` / `align_then_rne` / `single_rne` | 控制 A6 加 C 截断与舍入路径 |

---

## 8. 常见问题与避坑指南

1. **为什么 B200 在某些稀疏块上纯计算误差突然飙升、出现大量压零？**
   - 检查 `--zero-block-scale-mode`。`mxfp8_dsv41_pt_runner.py` 与 `ArchConfig` 为兼容历史配置默认采用 `legacy_0x7f`（全零块编码为 `2^0`），而 `mxfp8_overall.py` 默认采用 `nvidia_0x00`（全零块编码为 `2^-127`）。
   - 当梯度矩阵（如 `step_0030` 的 `dA*A`）含高比例全零块且采用 `legacy_0x7f` + 零值参与选阶时，零乘积会携带 `2^0` 的虚高指数参与 33 路选阶，把正常极小值（如 `2^-25`）右移出 25 位有效尾数而被截断成 0。
   - **建议**：做硬件公平对比时，统一显式传入 `--zero-block-scale-mode nvidia_0x00`。
2. **为什么跑 `rank_1..rank_7` 时报 `FileNotFoundError: .../weights.pt`？**
   - DeepSeek-V4.1 的多卡 dump 中，只有 `rank_0` 保存了 `weights.pt`，其余 rank 仅保存 `activation.pt` 与 `activation_grad.pt`。因此 `sim` 模式默认只用 `--rank rank_0`；多卡梯度聚合验证请使用 `--mode rank_accum`（自动仅加载 `dA*A` 所需文件）。
3. **MXFP8 轨迹输入（口径 A）结果怎么看？**
   - `mxfp8/module_dump` 里的张量本身已经是真机量化后的数值，再送入仿真器时**重点看 `pure`（纯计算）误差与无偏性**，用于验证真机 MXFP8 数据分布下的硬件累加器特性；真机与 BF16 的端到端轨迹偏移请看口径 B（`--mode real_traj`）。
4. **运行 `mxfp8_dsv41_report.py` 提示找不到 `summary.json`？**
   - 说明运行 `mxfp8_dsv41_pt_runner.py --mode sim` 时加了 `--no-save-per-run`。去掉该参数即可在各子目录写入轻量 `summary.json`（不保存大体积 `.npz`，占盘极小）。
5. **同一目录重复跑过实验，池化会不会把旧结果算两遍？**
   - 不会。`mxfp8_dsv41_report.py` 的 `discover_latest_summaries()` 按时间戳排序，对每个 `(step, rank, layer, module/expert, scheme)` 仅选取最新一次 `summary.json`。
6. **跨方案对比表（`fp8_error_contributions_to_results_H100.py`）报错提示输入或配置冲突？**
   - 跨方案比值会严格核对参考精度、写回方式、输入形状、输入 SHA256 哈希和分段配置；请勿把不同参数或不同输入批次的结果混放在同一个输出目录。
7. **修改硬件仿真规则或新增方案时的最小改动清单**
   - 若新增或修改微架构规则，需同步维护三处以保持三路一致：
     1. `h100_sim/mxfp8_unified_arch_sim.py`（Python 向量化实现与 `ArchConfig`）
     2. `h100_sim/mxfp8_fast_kernel.c` + `h100_sim/mxfp8_c_accel.py`（C99+OpenMP 快核与自检注册）
     3. `h100_sim/mxfp8_unified_debug.py`（独立标量参考路径）
   - 若新增全局/无偏性指标，需在 `h100_sim/mxfp8_error_metrics.py` 中增加计算，并在 `h100_sim/mxfp8_dsv41_report.py` 的池化函数与中文字典中同步添加。
   - 任何改动完成后，务必重新运行第 6 节场景 1 的全部 4 套回归测试。
