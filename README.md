# mxfp8-multi-scheme-sim

多方案 FP8 / MXFP8 矩阵乘微架构仿真与误差/无偏性分析工具，支持 H100、DeepSeek-V3、A5、A6、B200 等方案的量化、对阶截位、累加精度分解以及跨训练步 `.pt` 实测数据的无偏性评测。

## 目录结构

```text
.
├── HANDOVER.md                                 # 正式交接文档（架构、文件职责、标准操作手册与排错）
├── fp8_error_contributions_to_results_H100.py  # 误差归因结果汇总、中文报表与多 Sheet Excel 导出
└── h100_sim/
    ├── mxfp8_unified_arch_sim.py               # 统一微架构 GEMM 仿真核心
    ├── mxfp8_fast_kernel.c                     # C + OpenMP 加速内核（兼容 GCC 5.4+）
    ├── mxfp8_c_accel.py                        # 动态编译与 ctypes 调度封装
    ├── mxfp8_quant.py                          # FP8 / MXFP8 (E4M3/E5M2 + E8M0) 量化实现
    ├── mxfp8_unified_numeric.py                # 浮点 LUT、舍入与数值辅助
    ├── mxfp8_error_metrics.py                  # 全局/绝对值分段误差与无偏性统计指标
    ├── mxfp8_unified_experiments.py            # 实验调度、归因分解与 CSV/摘要写出
    ├── mxfp8_unified_arch_test.py              # 6 套方案配置与单元测试入口
    ├── mxfp8_unified_arch_test_npy.py          # 批量 .npy 模块仿真入口（Attention + MoE）
    ├── mxfp8_overall.py                        # A5、A6、B200 的全矩阵误差，无分段及无偏性统计
    ├── mxfp8_dsv41_pt_runner.py                # DeepSeek-V4.1 多步 .pt 直读与无偏性评测入口
    ├── mxfp8_dsv41_report.py                   # 全元素池化汇总、6 表组件汇报 Excel 与 4 张分段柱状图
    ├── mxfp8_inputs.py                         # 输入加载与预处理
    ├── mxfp8_reports.py                        # 报表辅助
    ├── mxfp8_unified_debug.py                  # 逐块调试、B200 零乘积诊断与三路对齐校验工具
    ├── mxfp8_unified_plots.py                  # 误差绘图工具
    ├── test_issues_regression.py               # 核心三路（Py/C/标量）回归测试集
    ├── test_a6.py                              # A6 四轮微架构专项单元测试
    ├── test_overall.py                         # mxfp8_overall.py 轻量入口专项测试
    ├── test_dsv41_report.py                    # mxfp8_dsv41_report.py 池化、Excel 与绘图测试
    └── data_gen.py                             # 合成测试数据生成
```

## 支持的仿真方案

- `h100_tensor_fp8`：H100 张量级 FP8（E4M3 + FP22 累加）
- `deepseek_v3_fp8`：DeepSeek-V3 分块 FP8（1×128 / 128×128，FP32 缩放，块内 FP22 / 块间 FP32 累加）
- `deepseek_v3_a5`：DeepSeek-V3 分块 FP8 运行于 A5 三级累加微架构
- `a5_mxfp8`：A5 端到端 MXFP8（每 32 项 E8M0 缩放 + 组内 18 / 组间 23 / 加 C 23 三级累加）
- `a6_mxfp8` 使用 E4M3FN + E8M0，每 4 项一组，8 组分 4 轮累加，默认小数位为 16 / 24 / 27。
- `b200_mxfp8`：B200 端到端 MXFP8（每 32 项 E8M0 缩放 + 统一对阶 25 位 / FP32 累加）

## A6 MXFP8

A6 复现原 A6 仿真脚本的计算规则。该模型尚未用 A6 真机输出验证。

1. **组内** 每 32 项共用一对 E8M0 scale。E4M3FN 解码成 S1P3，零元素的表示指数为 0。乘积保留 S2P6，把两侧 scale 指数并入乘积指数。每 4 项独立选阶，逐项向零截断到 P16 后相加，得到 8 个 S4P16 组和。
2. **组间** 第 1 轮合并第 0、1 组。随后每轮把前一轮的结果和下一对组共同选阶，三路各自向零截断到 P24 后相加。4 轮依次输出 S5、S6、S7、S7，保留对阶指数。
3. **加 C** 每 32 项更新一次 FP32 C。默认将最终部分和与旧 C 分别向零截断到 P27，再精确相加并按最近偶数舍入写回。旧 C 的指数偏移固定为 0。部分和严格为零时直接保留旧 C 的位模式，包括负零。

`I16_G24_C27` 中三个数字都是小数位数。组内和组间共用零值选阶开关，默认开启。零 C 选阶采用原来两个实验入口的 `False`，需要复现旧版裸 `ArchConfig()` 时设置 `include_zero_in_c_alignment=True`。全零块 scale 由仓库共用的量化器控制，默认 `legacy_0x7f`，可选 `nvidia_0x00`。这两种模式都是实验配置。

### 直接运行和复现实验

在 `h100_sim` 目录使用 `simulate_a6_matmul(a, sa, b, sb, config)`。输入为编码后的 E4M3FN 矩阵 `[M,K]`、`[K,N]`，对应 E8M0 字节矩阵 `[M,K/32]`、`[K/32,N]`。底层接口要求 K 是 32 的正整数倍。输出为 FP32。以下示例只需 NumPy，系统有 GCC 时会自动启用 C 快核。

```python
import numpy as np
from mxfp8_quant import quantize_bf16_to_mxfp8
from mxfp8_unified_arch_sim import default_a6_config, simulate_a6_matmul

a, sa = quantize_bf16_to_mxfp8(np.ones((2, 64), np.float32), axis=1)
b, sb = quantize_bf16_to_mxfp8(np.ones((64, 3), np.float32), axis=0)
out = simulate_a6_matmul(a, sa, b, sb, default_a6_config())
assert out.shape == (2, 3) and np.all(out == 64)
```

- **随机或文件输入** 在 `mxfp8_unified_arch_test.py` 设置 `ENABLED_SCHEMES = ("a5_mxfp8", "a6_mxfp8", "b200_mxfp8")`。默认仅跑一组 A6 位宽。将 `SCHEME_WIDTH_CONFIG["a6_mxfp8"]` 设为 `A6_RANDOM_JOINT` 或 `A6_NPY_JOINT` 可使用旧脚本的联合候选，设为 `a6_sweep_widths(npy=True)` 或 `a6_sweep_widths()` 可单独扫描各级。任一级填 `None` 表示精确对阶。全精确基线仍每 32 项做一次 FP32 RNE。
- **复现旧 .npy 口径** 统一入口默认保留完整 K 并补零，参考矩阵乘默认使用 FP64。复现旧逻辑时设置 `mxfp8_unified_arch_test_npy.py` 的 `K_TAIL_POLICY = "drop_block32"` 及统一配置的 `REFERENCE_DTYPE = "fp32"`。各 case 也可在 `CASE_INPUTS` 指定 `K` 前缀。所有方案与参考共用截取后的输入，原始长度和丢弃项数保存在 `input_audit.json`。例如 K=35 时，默认补齐至 64，旧模式取前 32 项。
- **调试** 设置 `RUN_MODE = "debug"` 和 `DEBUG_BLOCK`，查看 `debug/*_operands.csv`、`*_rounds.csv` 与 `*_blocks.csv`。独立标量路径用单位为 `2**-272` 的整数校验组内、组间、加 C 和 FP32 写回四段误差之和。调试 JSON 的 `stage_errors_units` 与 `ref_exact` 用于该校验。常规报表仍使用所选浮点参考。
- **跨方案比较** `scheme_comparison.csv` 中的 `*_ratio_a6_vs_gpu` 使用同一 case 的 B200 默认位宽作为分母，A5 仍使用原有列。中文合并表的比值表头统一为 NPU/GPU。

## 仅运行 A5、A6、B200 整体误差

在仓库根目录执行下列命令。默认选取每个方案的第一组位宽，全量使用三个算子的矩阵元素，三种方案共用一次 E4M3FN + E8M0 量化和 FP64 参考计算。此入口不计算分段、无偏性、精确对阶基线或位宽扫描。需要 NumPy、GCC，读取 .pt 时还需要 PyTorch。

```bash
# 10 个 .npy 模块
python3 h100_sim/mxfp8_overall.py --npy-root ../data_BF16 --threads 32

# 或 DeepSeek BF16 dump，使用 step 1/15/30、rank_0、层 0/3/6/9、四种模块、expert 0
python3 h100_sim/mxfp8_overall.py --bf16-root /dev/shm/dsv41/bf16/module_dump --threads 32
```

此入口默认以 `nvidia_0x00` 编码全零块。用 `--zero-block-scale-mode legacy_0x7f` 可复现另一种设置。K 尾块补零，输出为 FP32，不做额外写回。默认创建独立结果目录，也可指定 `--output-root`。不会覆盖已有结果。

- `detail.csv` 每个模块、算子、方案一行，逐行落盘。pure 对比反量化输入的 FP64 矩阵乘，e2e 对比原始输入的 FP64 矩阵乘。
- `median.csv` 按 step、算子和方案分别取各模块指标的中位数，n 为参与的模块数。NRMSE 默认以参考 RMS 归一化，另列标准差和极差两种口径。
- `overall.xlsx` 含中位数和明细两张表。`settings.json` 记录输入、参数和缺失的目录。10 个 .npy 模块齐全时有 90 条明细和 9 条汇总。

## 主要统计指标与评测口径

- **参考精度与写回** 默认以 FP64 反量化并计算纯计算参考 `R = X_dq64 @ Y_dq64` 和端到端参考 `R0 = X64 @ Y64`。`--reference-dtype fp32` 可复现旧参考。`sim` 与 `rank_accum` 共用参考构造逻辑，`--writeback-format` 单独控制统计前的写回。
- **基础与分布误差**：MAE、MERE、MARE、RMSE、NRMSE、KL 散度、A5/B200 和 A6/B200 误差比值，以及按高精度参考值 `|R0|` 的绝对值分段统计（百分比分位 / 绝对阈值）；对阶归因显式记录相对同舍入基线的有符号指标增量与非负直接扰动 `direct_vs_baseline_rmse` / `direct_vs_baseline_mae`。
- **无偏性与五类方向/置零分解**：`E[Δ]`、`E[Δ]/RMSE`、`t_bias`、`E[sign(R)·Δ]`、`scale_bias (α - 1)`、`signed_rel_bias`、余弦夹角 `angle_deg`、临界步数 `T_crit = Var / Bias²`，以及在非零参考上合计 100% 的五类互斥比例（`sign_flip_pct` 严格异号率、`zeroed_pct` 置零率、`same_sign_amplified_pct`、`same_sign_shrunk_pct`、`same_sign_equal_pct`）+ `n_ref_zero_nonzero_out`（`R=0 且 Y≠0` 计数）。

## 常用运行方式

### 1. 运行回归测试（Py / C / 独立标量三路逐 bit 校验与报表测试）

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 h100_sim/test_issues_regression.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 h100_sim/test_a6.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 h100_sim/test_overall.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 h100_sim/test_dsv41_report.py
```

### 2. 批量 `.npy` 数据多方案仿真与中文报表导出

```bash
cd h100_sim
python3 mxfp8_unified_arch_test_npy.py

# 生成单模块与跨模块总表（CSV + 多 Sheet XLSX）
cd ..
python3 fp8_error_contributions_to_results_H100.py h100_sim/MXFP8_unified_experiments
```

### 3. DeepSeek-V4.1 多步 `.pt` 无偏性评测与消融

```bash
cd h100_sim
python3 mxfp8_dsv41_pt_runner.py \
  --mode sim \
  --bf16-root /dev/shm/dsv41/bf16/module_dump \
  --schemes a5_mxfp8,a6_mxfp8,b200_mxfp8 \
  --steps step_0001,step_0015,step_0030 \
  --layers layer_00,layer_03,layer_06,layer_09 \
  --reference-dtype fp64 \
  --writeback-format none \
  --zero-block-scale-mode legacy_0x7f \
  --no-save-per-run

# 可选 B200 / A5 / A6 消融开关
#   --zero-block-scale-mode {legacy_0x7f,nvidia_0x00}
#   --b200-zero-in-align {true,false}
#   --b200-fp32-rounding {rne,rz}
#   --a5-zero-in-intra {true,false}
#   --a5-zero-in-group {true,false}
#   --a5-c-base-exp-offset -3  # 取值范围为 -32 至 32
#   --b200-zero-diagnostics
#   --a6-widths 16,24,27  # 每项可填 0..40 或 exact
#   --a6-zero-in-group {true,false}
#   --a6-bypass-c-when-partial-zero {true,false}
#   --a6-include-zero-in-c-alignment {true,false}
#   --a6-c-rounding {align_rtz_then_rne,align_then_rne,single_rne}
```

### 4. 全元素池化汇总、6 表组件汇报 Excel 与分段柱状图

运行 `--mode sim` 时省略 `--no-save-per-run` 以保留各 workload 的 `summary.json`，随后一条命令即可生成中文 7-Sheet 池化汇总（`pooled_all_summary_zh.xlsx`）、按 `qa/qb/down/up_gate` 四组件整理的 6-Sheet 汇报总表（`dsv41_final_report.xlsx`）及 4 张 300 DPI 分段误差柱状图（`fig1..fig4.png`）：

```bash
python3 h100_sim/mxfp8_dsv41_report.py /dev/shm/dsv41_exp
# 也可按需单独运行：--mode pooled / --mode report / --mode charts
```

### 5. 写回、跨方案对比与多 rank 统计

| `--writeback-format` | 统计前对参考和输出执行的操作 |
|---|---|
| `none`（默认） | 保留原值 |
| `fp32` | 转为 FP32 |
| `bf16` | 直接舍入至 BF16，恰好位于中点时取偶数 |
| `fp32_then_bf16` | 先转为 FP32，再舍入至 BF16，复现旧版 `apply_writeback(..., "bf16")` 的路径 |

例如 `1 + 2**-8 + 2**-25` 直接写回 BF16 为 `1.0078125`，经 FP32 中转后为 `1.0`。分段始终使用写回前的 `|R0|`。`writeback_dtype` 表示仿真器自身的输出格式，`writeback_format` 表示额外写回。随机输入和 NumPy 文件入口可在 `mxfp8_unified_arch_test.py` 设置 `WRITEBACK_FORMAT` 和 `B200_ZERO_DIAGNOSTICS`。

- 同一 case 的跨方案对比会检查参考精度、写回方式、输入形状、精度与哈希、分段配置。分段对比还会核对各段参考、边界和元素数。请把相同输入与统计配置的运行放在同一目录。新旧结果发生冲突时转换会报错。旧表缺少哈希、维度或参考精度时仍可单独读取，跨方案比值显示为 `/`。
- 使用 `--no-save-per-run` 时，跨步 CSV 和 XLSX 仍保留输入哈希、写回和对阶参数。`--b200-zero-diagnostics` 会额外回放 B200 有限位宽候选，统计零乘积抬高公共指数的次数和阶数，以及全零乘积块改变或清空旧 C 的次数。这会增加耗时，建议先对异常样本启用。计数对应整个矩阵，在 pure 和 e2e 行中相同，请勿重复相加。
- `--mode rank_accum --steps all --layers all` 按步扫描各 rank 的层目录，对同一专家实际参与的 rank 逐个写回，再用 FP64 累加并求均值。零块比例为累计零块数除以累计块数，允许不同 rank 的 K 不同。`ranks_accum` 记录参与顺序，`rank_x_sha256` 和 `rank_y_sha256` 记录本次加入的输入。单 rank 的 `x_sha256` 和 `y_sha256` 与 `sim` 一致，多 rank 则对每侧按顺序拼接的 `[rank, shape, sha256]` 紧凑 JSON 行（每行含换行符）取 SHA256。
- `ArchConfig(scheme=...)` 与对应方案工厂使用相同默认值。B200 默认 P=25，A5 默认 I18/G23/C23，A6 默认 I16/G24/C27，零 C 默认不参与选阶。仍可显式设置位宽、`include_zero_in_c_alignment=True` 等参数进行消融。

> 完整文件职责说明、六大标准操作流程及常见问题排查，请参见 [`HANDOVER.md`](HANDOVER.md)。首次运行会在 `h100_sim/` 下自动调用本地 `gcc` 编译 OpenMP 加速动态库（`.so`，已加入 `.gitignore`）。兼容 Python 3.8+ 与 GCC 5.4+。
