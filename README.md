# mxfp8-multi-scheme-sim

多方案 FP8 / MXFP8 矩阵乘微架构仿真与误差/无偏性分析工具，支持 H100、DeepSeek-V3、A5、B200 等方案的量化、对阶截位、累加精度分解以及跨训练步 `.pt` 实测数据的无偏性评测。

## 目录结构

```text
.
├── fp8_error_contributions_to_results_H100.py  # 误差归因结果汇总、中文报表与多 Sheet Excel 导出
└── h100_sim/
    ├── mxfp8_unified_arch_sim.py               # 统一微架构 GEMM 仿真核心
    ├── mxfp8_fast_kernel.c                     # C + OpenMP 加速内核（兼容 GCC 5.4+）
    ├── mxfp8_c_accel.py                        # 动态编译与 ctypes 调度封装
    ├── mxfp8_quant.py                          # FP8 / MXFP8 (E4M3/E5M2 + E8M0) 量化实现
    ├── mxfp8_unified_numeric.py                # 浮点 LUT、舍入与数值辅助
    ├── mxfp8_error_metrics.py                  # 全局/绝对值分段误差与无偏性统计指标
    ├── mxfp8_unified_experiments.py            # 实验调度、归因分解与 CSV/摘要写出
    ├── mxfp8_unified_arch_test.py              # 5 套方案配置与单元测试入口
    ├── mxfp8_unified_arch_test_npy.py          # 批量 .npy 模块仿真入口（Attention + MoE）
    ├── mxfp8_dsv41_pt_runner.py                # DeepSeek-V4.1 多步 .pt 直读与无偏性评测入口
    ├── mxfp8_inputs.py                         # 输入加载与预处理
    ├── mxfp8_reports.py                        # 报表辅助
    ├── mxfp8_unified_debug.py                  # 逐块调试、B200 零乘积诊断与三路对齐校验工具
    ├── mxfp8_unified_plots.py                  # 误差绘图工具
    ├── test_issues_regression.py               # Issues #1/#2/#3 三路（Py/C/标量）回归测试集
    └── data_gen.py                             # 合成测试数据生成
```

## 支持的仿真方案

- `h100_tensor_fp8`：H100 张量级 FP8（E4M3 + FP22 累加）
- `deepseek_v3_fp8`：DeepSeek-V3 分块 FP8（1×128 / 128×128，FP32 缩放，块内 FP22 / 块间 FP32 累加）
- `deepseek_v3_a5`：DeepSeek-V3 分块 FP8 运行于 A5 三级累加微架构
- `a5_mxfp8`：A5 端到端 MXFP8（每 32 项 E8M0 缩放 + 组内 18 / 组间 23 / 加 C 23 三级累加）
- `b200_mxfp8`：B200 端到端 MXFP8（每 32 项 E8M0 缩放 + 统一对阶 25 位 / FP32 累加）

## 主要统计指标与评测口径

- **参考精度与口径分离**：默认使用 **FP64** 反量化与矩阵乘生成纯计算参考 `R = X_dq64 @ Y_dq64` 与端到端参考 `R0 = X64 @ Y64`（保留 `--reference-dtype fp32` 复现旧口径）；`sim` 与 `rank_accum` 共用同一参考构造逻辑；支持 `writeback_format`（`none` / `fp32` / `bf16`）显式写回对照。
- **基础与分布误差**：MAE、MERE、MARE、RMSE、NRMSE、KL 散度、A5/B200 误差比值，以及按高精度参考值 `|R0|` 的绝对值分段统计（百分比分位 / 绝对阈值）；对阶归因显式记录相对同舍入基线的有符号指标增量与非负直接扰动 `direct_vs_baseline_rmse` / `direct_vs_baseline_mae`。
- **无偏性与五类方向/置零分解**：`E[Δ]`、`E[Δ]/RMSE`、`t_bias`、`E[sign(R)·Δ]`、`scale_bias (α - 1)`、`signed_rel_bias`、余弦夹角 `angle_deg`、临界步数 `T_crit = Var / Bias²`，以及在非零参考上合计 100% 的五类互斥比例（`sign_flip_pct` 严格异号率、`zeroed_pct` 置零率、`same_sign_amplified_pct`、`same_sign_shrunk_pct`、`same_sign_equal_pct`）+ `n_ref_zero_nonzero_out`（`R=0 且 Y≠0` 计数）。

## 常用运行方式

### 1. 运行回归测试（Py / C / 独立标量三路逐 bit 校验）

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 h100_sim/test_issues_regression.py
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
  --schemes a5_mxfp8,b200_mxfp8 \
  --steps step_0001,step_0015,step_0030 \
  --layers layer_00,layer_03,layer_06,layer_09 \
  --reference-dtype fp64 \
  --zero-block-scale-mode legacy_0x7f \
  --no-save-per-run

# 可选 B200 / A5 消融开关（默认保持原有硬件假设不变）：
#   --zero-block-scale-mode {legacy_0x7f,nvidia_0x00}
#   --b200-zero-in-align {true,false}
#   --b200-fp32-rounding {rne,rz}
#   --a5-zero-in-intra {true,false}
#   --a5-zero-in-group {true,false}
```

> 说明：首次运行会在 `h100_sim/` 下自动调用本地 `gcc` 编译 OpenMP 加速动态库（`.so`，已加入 `.gitignore`）。兼容 Python 3.8+ 与 GCC 5.4+。
