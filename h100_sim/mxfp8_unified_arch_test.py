#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v6 多方案统一仿真 PyCharm 入口：修改顶部参数后 Run/Debug。

支持六套端到端方案（默认全部启用，且各方案默认只跑原始位宽，所有尾块统一补 0）：
  1. h100_tensor_fp8 : 原方案，Per-Tensor FP8 + H100 33 路统一对阶 + FP22(E8M13)（默认 P=13）
  2. deepseek_v3_fp8 : DeepSeek-V3 Tile FP8（W:128x128, A/dA:1x128，默认 FP32 scale 可切 E8M0；
                       128-tile 内 H100 FP22 累加 4 轮，tile 间标准 FP32 累加，默认 P=13）
  3. deepseek_v3_a5  : DeepSeek-V3 Tile FP8（A5 架构）：量化与分块完全同 DeepSeek-V3（默认 FP32 scale 可切 E8M0），
                       128-tile 内改用 A5 三级微架构 FP32 累加 4 轮，tile 间标准 FP32 累加，默认 (18, 23, 23)
  4. a5_mxfp8        : 端到端 A5 MXFP8（Block32 E8M0 + 三级微架构 + FP32，默认 (18, 23, 23)）
  5. a6_mxfp8        : A6 MXFP8（Block32 E8M0，4 项一组，4 轮顺序累加，默认 (16, 24, 27)）
  6. b200_mxfp8      : 端到端 B200 MXFP8（Block32 E8M0 + 33 路统一对阶 + FP32，默认 P=25）
"""
from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path

from mxfp8_reports import write_csv
from mxfp8_unified_arch_sim import ArchConfig, SCHEMES, default_arch_config
from mxfp8_unified_experiments import AUDIT_FIELDS, B200_DIAG_FIELDS, ExperimentConfig, run_experiment

# ============================================================
# 1. 方案选择与各方案待测位宽（自定义位宽只需改这里）
# ============================================================
ENABLED_SCHEMES = (
    "h100_tensor_fp8",
    "deepseek_v3_fp8",
    "deepseek_v3_a5",
    "a5_mxfp8",
    "a6_mxfp8",
    "b200_mxfp8",
)

# 各方案待测位宽：默认仅跑各自原始位宽；第一项作为默认位宽，填多项即自动做多点 sweep。
#   - h100_tensor_fp8 / deepseek_v3_fp8 / b200_mxfp8: 填写整数 P（0..40）或 None（精确对阶）的元组
#   - deepseek_v3_a5 / a5_mxfp8 / a6_mxfp8: 填写 (intra_frac_bits, inter_frac_bits, c_align_frac_bits) 三元组的元组
A6_RANDOM_JOINT = ((16, 24, 27), (18, 26, 29), (20, 28, 31))
A6_NPY_JOINT = ((16, 24, 27), (22, 24, 27), (23, 24, 27))


def a6_sweep_widths(*, npy=False):
    """原 A6 的单级扫描，固定其余两级为默认值，按三元组去重。"""
    default = A6_RANDOM_JOINT[0]
    widths = (
        (12, 14, 16, 18, 20, 24, 28) if npy else (12, 14, 16, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28),
        (16, 20, 22, 24, 26, 28, 32),
        (19, 23, 25, 27, 29, 31, 35),
    )
    return tuple(dict.fromkeys([default] + [
        default[:i] + (width,) + default[i+1:] for i, axis in enumerate(widths) for width in axis
    ]))


SCHEME_WIDTH_CONFIG = {
    "h100_tensor_fp8": (13,),              # 如需扫描可改为 (13, 15, 17, 19, 21, 23, 25, 27)
    "deepseek_v3_fp8": (13,),              # 如需自定义例如只跑 15 可改为 (15,)
    "deepseek_v3_a5":  ((18, 23, 23),),    # DeepSeek-V3 分块 FP8 跑 A5 三级微架构
    "a5_mxfp8":        ((18, 23, 23),),    # 如需对比多组可改为 ((18, 23, 23), (22, 23, 26), (22, 23, 27))
    "a6_mxfp8":        ((16, 24, 27),),    # 也可填 A6_RANDOM_JOINT / A6_NPY_JOINT / a6_sweep_widths()
    "b200_mxfp8":      (25,),              # 如需扫描可改为 (13, 17, 21, 23, 25, 27)
}

# ============================================================
# 2. 通用实验参数（三个 case 与原版相同：A@W.T、W@dA.T、dA@A.T）
# ============================================================
RUN_MODE = "full"                 # full / debug
SEED = 12345
CPU_THREADS = None                # None：自动使用全部 CPU 核心（如 96 核）；也可手动设为整数如 64 / 32
USE_C_ACCEL = True                # True：启用 C99+OpenMP 逐 bit 精确多核加速（无 gcc 时自动回退 Python）
FULL_M = 64
FULL_K = 4096
RUN_CASES = ("A*W", "W*dA", "dA*A")
DEBUG_M = 8
DEBUG_K = 128
DEBUG_CASE = "all"                # A*W / W*dA / dA*A / all
DEBUG_ROW = 0
DEBUG_COL = 0
DEBUG_BLOCK = 0                   # 从 0 开始，每块 32 项
PRINT_DEBUG_PRODUCTS = True       # 选定块的 32 个乘积 + 旧 C
PRINT_DEBUG_ROUNDS = True         # 选定块的统一累加/舍入详情
CHECK_DEBUG_WITH_BATCH = True

# ============================================================
# 3. 各方案微架构与量化参数（已按原版 H100 / DeepSeek-V3 / A5 / A6 / B200 口径对齐）
# ============================================================
# H100 / DeepSeek-V3 / DeepSeek-V3 A5 共享的 FP8 格式与 FP22 累加器参数
FP22_ROUNDING = "rne"             # 待测方案加 C 后转 FP22："rne" 最近偶数或 "rz" 向零；精确对阶基线与待测方案保持同舍入
CASE_FP8_FORMATS = {
    "A*W": "e4m3",
    "W*dA": "e4m3",  # H100 / DeepSeek-V3 / DeepSeek-V3 A5 可改为 "e5m2"
    "dA*A": "e4m3",  # H100 / DeepSeek-V3 / DeepSeek-V3 A5 可改为 "e5m2"
}
ZERO_PARTICIPATES_IN_ALIGNMENT = True  # 32 个乘积中的零值仍携带 E 参与选阶
INCLUDE_ZERO_IN_C_ALIGNMENT = False    # 旧 C=0 是否以 E=0 参与选阶

# DeepSeek-V3 与 DeepSeek-V3 A5 专属分块与 scale 参数
# 默认使用 "fp32"；可改为 "e8m0" 或 ("fp32", "e8m0") 同时对比两种 scale 格式
DEEPSEEK_V3_SCALE_FORMAT = "fp32"
DEEPSEEK_V3_TILE_K = 128               # tile 内 K 长度（4 个 32 项块，须为 32 的倍数）

# A5、A6 与 B200 MXFP8 的 FP8 元素格式（标准 MXFP8 为 E4M3FN）
MXFP8_CASE_FP8_FORMATS = {
    "A*W": "e4m3",
    "W*dA": "e4m3",
    "dA*A": "e4m3",
}
# 全零块 E8M0 编码策略："legacy_0x7f"（保持旧默认 0x7F=2^0）或 "nvidia_0x00"（按原始 amax=0 编为 0x00=2^-127）
MXFP8_ZERO_BLOCK_SCALE_MODE = "legacy_0x7f"

# A5 三级微架构开关（a5_mxfp8 与 deepseek_v3_a5 共用，与 A5 原脚本默认值一致）
A5_GROUP_ALIGNMENT = "preserve"
A5_C_ROUNDING = "align_rtz_then_rne"
A5_C_BASE_EXP_OFFSET = None            # None 沿用旧口径（align_then_rne 用 -5，其余 0）；显式整数可独立控制 c_E 偏移
A5_ZERO_PARTICIPATES_IN_INTRA_ALIGNMENT = True
A5_ZERO_PARTICIPATES_IN_GROUP_ALIGNMENT = True
A5_BYPASS_C_WHEN_PARTIAL_ZERO = True
A5_INCLUDE_ZERO_IN_C_ALIGNMENT = False

# A6 两个旧实验入口的实际配置。组内与四轮选阶共用一个零值开关。
A6_C_ROUNDING = "align_rtz_then_rne"
A6_ZERO_PARTICIPATES_IN_GROUP_ALIGNMENT = True
A6_BYPASS_C_WHEN_PARTIAL_ZERO = True
A6_INCLUDE_ZERO_IN_C_ALIGNMENT = False

# B200 MXFP8 微架构开关（与 B200 原脚本默认值一致）
B200_FP32_ROUNDING = "rne"             # "rne" 或 "rz"；精确对阶基线与待测方案保持同舍入
B200_ZERO_PARTICIPATES_IN_ALIGNMENT = True
B200_INCLUDE_ZERO_IN_C_ALIGNMENT = False

# ============================================================
# 4. 扫描、误差指标、绘图与落盘设置
# ============================================================
FULL_BIT_SWEEP = True             # True：遍历 SCHEME_WIDTH_CONFIG[scheme] 中全部位宽；False：仅跑首项默认位宽
MAE_MARGIN = 0.01
ULP_FORMAT = "bf16"               # bf16 / fp32（仅规定 ULP 间隔，不隐式改变输出写回）
WRITEBACK_FORMAT = "none"         # none / fp32 / bf16（直接 RNE）/ fp32_then_bf16
B200_ZERO_DIAGNOSTICS = False     # 额外逐块回放，仅在诊断异常样本时开启
REFERENCE_DTYPE = "fp64"          # "fp64"（默认高精度参考）或 "fp32"（旧复现口径）
RATIO_EPS = 1e-30                 # NPU/GPU 对标误差比值（MARE比/MERE比/RMSE比）防除 0 下界
# 统一按原始未量化高精度真值 |R0| 分段统计（纯计算与端到端共享同一批分段元素，保证六套方案公平对标）：
#   - "quantile"  （方式 C，默认）：按 |R0| 分位数分段，突出小值尾部
#   - "rms_ratio" （方式 A）      ：按 |R0| / RMS(R0) 比例分段（=0 与各数量级区间）
BIN_MODE = "quantile"
BIN_QUANTILE_EDGES = (1.0, 5.0, 10.0, 25.0, 50.0, 90.0)
BIN_RMS_RATIO_EDGES = (1e-6, 1e-4, 1e-2, 1e-1, 1.0)
MAKE_PLOT = True
SHOW_MEAN_MAX_OVERLAY = False
PLOT_Y_LIMITS = {}                # 例如 {"A*W:unified:err_mean": (1e-6, 1e-2)}
SAVE_FULL_RESULTS = True
SAVE_OUTPUTS_NPZ = False          # False：不落盘巨型 outputs.npz（仅保留 CSV/JSON/PNG，每组 <1MB，防爆盘）；需导出矩阵时改 True
SAVE_ALL_OUTPUTS = False          # 仅在 SAVE_OUTPUTS_NPZ=True 时生效，是否额外存各候选位宽输出矩阵
SAVE_INPUT_SNAPSHOTS = False      # True 会把大输入矩阵写入 inputs.npz；多方案批量跑时建议 False
COMPRESS_NPZ = False              # 仅在保存 .npz 时生效；True 省空间但单线程 zlib 较慢
OUTPUT_ROOT = Path(__file__).resolve().parent / "MXFP8_unified_experiments"
DATA_OVERRIDES = {"W": {}, "A": {}, "dA": {}}  # 原 gen_tensor 参数/seed 覆盖


def _normalize_scalar_widths(spec, scheme):
    if spec is None or isinstance(spec, int) and not isinstance(spec, bool):
        return (spec,)
    widths = tuple(spec)
    if not widths:
        raise ValueError(f"SCHEME_WIDTH_CONFIG[{scheme!r}] 不能为空")
    return widths


def _normalize_three_stage_candidates(spec, scheme="a5_mxfp8"):
    if isinstance(spec, (tuple, list)) and len(spec) == 3 and all(
        v is None or (isinstance(v, int) and not isinstance(v, bool)) for v in spec
    ):
        return (tuple(spec),)
    candidates = tuple(tuple(item) for item in spec)
    if not candidates:
        raise ValueError(f"SCHEME_WIDTH_CONFIG[{scheme!r}] 不能为空")
    return candidates


def _normalize_deepseek_scale_formats(spec):
    from mxfp8_quant import canonical_scale_format

    raw = (spec,) if isinstance(spec, str) else tuple(spec)
    if not raw:
        raise ValueError("DEEPSEEK_V3_SCALE_FORMAT 不能为空，须为 'fp32' / 'e8m0' 或其组合")
    return tuple(dict.fromkeys(canonical_scale_format(item) for item in raw))


def _build_arch_and_widths(scheme, *, scale_format=None, zero_block_scale_mode=None):
    if scheme not in SCHEMES:
        raise ValueError(f"未知方案 {scheme!r}，可选：{SCHEMES}")
    if scheme not in SCHEME_WIDTH_CONFIG:
        raise ValueError(f"SCHEME_WIDTH_CONFIG 缺少方案 {scheme!r} 的位宽配置")
    zmode = MXFP8_ZERO_BLOCK_SCALE_MODE if zero_block_scale_mode is None else zero_block_scale_mode

    if scheme == "h100_tensor_fp8":
        widths = _normalize_scalar_widths(SCHEME_WIDTH_CONFIG[scheme], scheme)
        arch = default_arch_config(
            scheme,
            align_frac_bits=widths[0],
            zero_participates_in_alignment=ZERO_PARTICIPATES_IN_ALIGNMENT,
            include_zero_in_c_alignment=INCLUDE_ZERO_IN_C_ALIGNMENT,
            fp22_rounding=FP22_ROUNDING,
        )
        return arch, widths, (), dict(CASE_FP8_FORMATS)

    if scheme == "deepseek_v3_fp8":
        sfmt = (
            _normalize_deepseek_scale_formats(DEEPSEEK_V3_SCALE_FORMAT)[0]
            if scale_format is None
            else _normalize_deepseek_scale_formats(scale_format)[0]
        )
        width_spec = SCHEME_WIDTH_CONFIG.get(f"deepseek_v3_fp8_{sfmt}", SCHEME_WIDTH_CONFIG[scheme])
        widths = _normalize_scalar_widths(width_spec, scheme)
        arch = default_arch_config(
            scheme,
            align_frac_bits=widths[0],
            zero_participates_in_alignment=ZERO_PARTICIPATES_IN_ALIGNMENT,
            include_zero_in_c_alignment=INCLUDE_ZERO_IN_C_ALIGNMENT,
            fp22_rounding=FP22_ROUNDING,
            scale_format=sfmt,
            tile_k=DEEPSEEK_V3_TILE_K,
            zero_block_scale_mode=zmode,
        )
        return arch, widths, (), dict(CASE_FP8_FORMATS)

    if scheme == "deepseek_v3_a5":
        sfmt = (
            _normalize_deepseek_scale_formats(DEEPSEEK_V3_SCALE_FORMAT)[0]
            if scale_format is None
            else _normalize_deepseek_scale_formats(scale_format)[0]
        )
        width_spec = SCHEME_WIDTH_CONFIG.get(f"deepseek_v3_a5_{sfmt}", SCHEME_WIDTH_CONFIG[scheme])
        candidates = _normalize_three_stage_candidates(width_spec, scheme)
        intra, inter, c_align = candidates[0]
        arch = default_arch_config(
            scheme,
            scale_format=sfmt,
            tile_k=DEEPSEEK_V3_TILE_K,
            zero_block_scale_mode=zmode,
            intra_frac_bits=intra,
            inter_frac_bits=inter,
            c_align_frac_bits=c_align,
            group_alignment=A5_GROUP_ALIGNMENT,
            c_rounding=A5_C_ROUNDING,
            c_base_exp_offset=A5_C_BASE_EXP_OFFSET,
            zero_participates_in_intra_alignment=A5_ZERO_PARTICIPATES_IN_INTRA_ALIGNMENT,
            zero_participates_in_group_alignment=A5_ZERO_PARTICIPATES_IN_GROUP_ALIGNMENT,
            bypass_c_when_partial_zero=A5_BYPASS_C_WHEN_PARTIAL_ZERO,
            include_zero_in_c_alignment=A5_INCLUDE_ZERO_IN_C_ALIGNMENT,
        )
        return arch, (), candidates, dict(CASE_FP8_FORMATS)

    if scheme == "a5_mxfp8":
        candidates = _normalize_three_stage_candidates(SCHEME_WIDTH_CONFIG[scheme], scheme)
        intra, inter, c_align = candidates[0]
        arch = default_arch_config(
            scheme,
            scale_format="e8m0",
            zero_block_scale_mode=zmode,
            intra_frac_bits=intra,
            inter_frac_bits=inter,
            c_align_frac_bits=c_align,
            group_alignment=A5_GROUP_ALIGNMENT,
            c_rounding=A5_C_ROUNDING,
            c_base_exp_offset=A5_C_BASE_EXP_OFFSET,
            zero_participates_in_intra_alignment=A5_ZERO_PARTICIPATES_IN_INTRA_ALIGNMENT,
            zero_participates_in_group_alignment=A5_ZERO_PARTICIPATES_IN_GROUP_ALIGNMENT,
            bypass_c_when_partial_zero=A5_BYPASS_C_WHEN_PARTIAL_ZERO,
            include_zero_in_c_alignment=A5_INCLUDE_ZERO_IN_C_ALIGNMENT,
        )
        return arch, (), candidates, dict(MXFP8_CASE_FP8_FORMATS)

    if scheme == "a6_mxfp8":
        candidates = _normalize_three_stage_candidates(SCHEME_WIDTH_CONFIG[scheme], scheme)
        intra, inter, c_align = candidates[0]
        arch = default_arch_config(
            scheme, zero_block_scale_mode=zmode,
            intra_frac_bits=intra, inter_frac_bits=inter, c_align_frac_bits=c_align,
            c_rounding=A6_C_ROUNDING,
            zero_participates_in_group_alignment=A6_ZERO_PARTICIPATES_IN_GROUP_ALIGNMENT,
            bypass_c_when_partial_zero=A6_BYPASS_C_WHEN_PARTIAL_ZERO,
            include_zero_in_c_alignment=A6_INCLUDE_ZERO_IN_C_ALIGNMENT,
        )
        return arch, (), candidates, dict(MXFP8_CASE_FP8_FORMATS)

    if scheme != "b200_mxfp8":
        raise ValueError(f"方案 {scheme!r} 缺少架构与位宽配置")
    widths = _normalize_scalar_widths(SCHEME_WIDTH_CONFIG[scheme], scheme)
    arch = default_arch_config(
        scheme,
        align_frac_bits=widths[0],
        zero_participates_in_alignment=B200_ZERO_PARTICIPATES_IN_ALIGNMENT,
        include_zero_in_c_alignment=B200_INCLUDE_ZERO_IN_C_ALIGNMENT,
        scale_format="e8m0",
        zero_block_scale_mode=zmode,
        fp32_rounding=B200_FP32_ROUNDING,
    )
    return arch, widths, (), dict(MXFP8_CASE_FP8_FORMATS)


def build_config(scheme=None, *, scale_format=None, input_k=None, file_inputs=False,
                 reference_dtype=None, zero_block_scale_mode=None,
                 writeback_format=None, b200_zero_diagnostics=None):
    if scheme is None:
        if not ENABLED_SCHEMES:
            raise ValueError("ENABLED_SCHEMES 不能为空")
        scheme = ENABLED_SCHEMES[0]
    debug = RUN_MODE == "debug"
    cases = RUN_CASES if not debug or DEBUG_CASE == "all" else (DEBUG_CASE,)
    if file_inputs or input_k is not None:
        M, K = None, input_k
        seed, data_overrides = None, {}
    else:
        M, K = (DEBUG_M, DEBUG_K) if debug else (FULL_M, FULL_K)
        seed, data_overrides = SEED, DATA_OVERRIDES
    effective_threads = max(1, int(os.cpu_count() or 8)) if CPU_THREADS is None else CPU_THREADS
    arch, sweep_bits, triples, case_fp8_formats = _build_arch_and_widths(
        scheme, scale_format=scale_format, zero_block_scale_mode=zero_block_scale_mode
    )
    return ExperimentConfig(
        mode=RUN_MODE, M=M, K=K, seed=seed, cpu_threads=effective_threads, cases=tuple(cases),
        architecture=arch,
        case_fp8_formats=case_fp8_formats,
        full_bit_sweep=FULL_BIT_SWEEP, sweep_bits=sweep_bits,
        a5_candidates=triples if scheme != "a6_mxfp8" else (),
        a6_candidates=triples if scheme == "a6_mxfp8" else (),
        mae_margin=MAE_MARGIN, ulp_format=ULP_FORMAT,
        reference_dtype=REFERENCE_DTYPE if reference_dtype is None else reference_dtype,
        writeback_format=WRITEBACK_FORMAT if writeback_format is None else writeback_format,
        b200_zero_diagnostics=B200_ZERO_DIAGNOSTICS if b200_zero_diagnostics is None else b200_zero_diagnostics,
        bin_mode=BIN_MODE, bin_quantile_edges=BIN_QUANTILE_EDGES, bin_rms_ratio_edges=BIN_RMS_RATIO_EDGES,
        make_plot=MAKE_PLOT,
        show_mean_max_overlay=SHOW_MEAN_MAX_OVERLAY, plot_y_limits=PLOT_Y_LIMITS,
        save_results=SAVE_FULL_RESULTS, save_outputs_npz=SAVE_OUTPUTS_NPZ,
        save_all_outputs=SAVE_ALL_OUTPUTS,
        save_input_snapshots=SAVE_INPUT_SNAPSHOTS, compress_npz=COMPRESS_NPZ,
        use_c_accel=USE_C_ACCEL, output_root=Path(OUTPUT_ROOT),
        data_overrides=data_overrides, debug_row=DEBUG_ROW, debug_col=DEBUG_COL,
        debug_block=DEBUG_BLOCK, print_debug_products=PRINT_DEBUG_PRODUCTS,
        print_debug_rounds=PRINT_DEBUG_ROUNDS, check_debug_with_batch=CHECK_DEBUG_WITH_BATCH,
    )


def build_scheme_configs(schemes=None, *, input_k=None, file_inputs=False,
                         reference_dtype=None, zero_block_scale_mode=None,
                         writeback_format=None, b200_zero_diagnostics=None):
    selected = tuple(ENABLED_SCHEMES if schemes is None else schemes)
    if not selected:
        raise ValueError("至少需要启用一个仿真方案")
    configs = {}
    for scheme in selected:
        if scheme in ("deepseek_v3_fp8", "deepseek_v3_a5"):
            for sfmt in _normalize_deepseek_scale_formats(DEEPSEEK_V3_SCALE_FORMAT):
                run_key = f"{scheme}_{sfmt}"
                configs[run_key] = build_config(
                    scheme, scale_format=sfmt, input_k=input_k, file_inputs=file_inputs,
                    reference_dtype=reference_dtype, zero_block_scale_mode=zero_block_scale_mode,
                    writeback_format=writeback_format, b200_zero_diagnostics=b200_zero_diagnostics,
                )
        else:
            configs[scheme] = build_config(
                scheme, input_k=input_k, file_inputs=file_inputs,
                reference_dtype=reference_dtype, zero_block_scale_mode=zero_block_scale_mode,
                writeback_format=writeback_format, b200_zero_diagnostics=b200_zero_diagnostics,
            )
    return configs


def _safe_ratio(numerator, denominator, eps):
    if numerator is None or denominator is None:
        return None
    return float(numerator) / max(float(denominator), float(eps))


def _extract_scheme_references(scheme_results):
    """提取各方案默认位宽的纯计算与端到端 MARE/MERE/RMSE 参考值，用于 NPU/GPU 双配对比值。"""
    def _pick(rows):
        picked = {}
        for r in rows:
            metric = r.get("metric")
            if metric not in ("rel_max", "rel_mean", "err_rmse"):
                continue
            key = (r["case"], metric)
            if r.get("is_default") or key not in picked:
                picked[key] = r.get("combined")
        return picked

    refs = {}
    for rk, res in scheme_results.items():
        pair = (_pick(res.get("contributions", [])), _pick(res.get("contributions_quant", [])))
        refs[rk] = pair
        base_scheme = res.get("scheme")
        if base_scheme and base_scheme not in refs:
            refs[base_scheme] = pair
    return refs


def _resolve_ratio_reference(run_key, meta, scheme_refs):
    """配对规则：a5_mxfp8 / a6_mxfp8 -> b200_mxfp8；deepseek_v3_a5_{sfmt} -> deepseek_v3_fp8_{sfmt}。"""
    scheme = meta.get("scheme") or run_key
    if scheme in ("a5_mxfp8", "a6_mxfp8"):
        candidates = ("b200_mxfp8",)
    elif scheme == "deepseek_v3_a5" or str(run_key).startswith("deepseek_v3_a5"):
        sfmt = meta.get("scale_format") or ""
        candidates = (f"deepseek_v3_fp8_{sfmt}",) if sfmt else ("deepseek_v3_fp8",)
    else:
        return None, None, None
    for cand in candidates:
        if cand in scheme_refs:
            pure_ref, e2e_ref = scheme_refs[cand]
            return cand, pure_ref, e2e_ref
    return None, None, None


def write_scheme_comparison(scheme_results, output_file, *, ratio_eps=None):
    """汇总同一批输入下多套方案的纯计算与端到端关键指标（含 NPU/GPU 对标误差比），便于跨方案对比。"""
    eps = RATIO_EPS if ratio_eps is None else float(ratio_eps)
    if eps <= 0:
        raise ValueError(f"ratio_eps 必须为正数，实际为 {eps!r}")
    # 先核对纯计算、端到端以及各候选的原始输入，不能用方案各自的补齐形状比较。
    fields = ("reference_dtype", "writeback_format", "M", "N", "K", "input_dtype",
              "x_sha256", "y_sha256", "bin_mode", "bin_edges")
    seen = {}
    for run_key, res in scheme_results.items():
        for table in ("contributions", "contributions_quant"):
            for row in res.get(table, []):
                case = row["case"]
                other, expected = seen.setdefault(case, (run_key, row))
                for key in fields:
                    if row.get(key) is None or row[key] != expected.get(key):
                        raise ValueError(f"{case} 跨方案比较 {other} 与 {run_key} 的 {key} 缺失或不一致")
    scheme_refs = _extract_scheme_references(scheme_results)

    rows = []
    for run_key, res in scheme_results.items():
        std_index = {
            (r["case"], r["P"], r["metric"]): r
            for r in res.get("contributions", [])
        }
        quant_index = {
            (r["case"], r["P"], r["metric"]): r
            for r in res.get("contributions_quant", [])
        }
        keys = []
        for r in res.get("contributions", []):
            key = (r["case"], r["P"])
            if key not in keys:
                keys.append(key)
        for case, width in keys:
            se = std_index.get((case, width, "err_mean"), {})
            sr = std_index.get((case, width, "rel_mean"), {})
            smax = std_index.get((case, width, "rel_max"), {})
            srmse = std_index.get((case, width, "err_rmse"), {})
            sn_rms = std_index.get((case, width, "nrmse_rms"), {})
            sn_std = std_index.get((case, width, "nrmse_std"), {})
            sn_rng = std_index.get((case, width, "nrmse_range"), {})
            skl = std_index.get((case, width, "kl_bits"), {})
            qe = quant_index.get((case, width, "err_mean"), {})
            qr = quant_index.get((case, width, "rel_mean"), {})
            qmax = quant_index.get((case, width, "rel_max"), {})
            qrmse = quant_index.get((case, width, "err_rmse"), {})
            qn_rms = quant_index.get((case, width, "nrmse_rms"), {})
            qn_std = quant_index.get((case, width, "nrmse_std"), {})
            qn_rng = quant_index.get((case, width, "nrmse_range"), {})
            qkl = quant_index.get((case, width, "kl_bits"), {})
            meta = se or qe
            ref_key, pure_ref, e2e_ref = _resolve_ratio_reference(run_key, meta, scheme_refs)
            # 保留原 A5 CSV 列名，A6 比值独立输出，避免混入旧版 A5 汇总脚本。
            ratio_arch = "a6" if meta.get("scheme", run_key) == "a6_mxfp8" else "a5"
            rows.append({
                "case": case,
                "scheme": run_key,
                "ratio_ref_scheme": ref_key,
                **{key: meta.get(key) for key in AUDIT_FIELDS + B200_DIAG_FIELDS},
                "scale_format": meta.get("scale_format"),
                "format_label": meta.get("format_label"),
                "scale_granularity_label": meta.get("scale_granularity_label"),
                "accumulator_format": meta.get("accumulator_format"),
                "P": width,
                "is_default": meta.get("is_default"),
                "M": meta.get("M"),
                "N": meta.get("N"),
                "K": meta.get("K"),
                "K_padded": meta.get("K_padded"),
                "pure_err_mean": se.get("combined"),
                "pure_baseline_err_mean": se.get("baseline_contribution"),
                "pure_unified_pct_err": se.get("unified_pct"),
                "pure_baseline_pct_err": se.get("baseline_pct"),
                "pure_rel_mean": sr.get("combined"),
                "pure_baseline_rel_mean": sr.get("baseline_contribution"),
                "pure_unified_pct_rel": sr.get("unified_pct"),
                "pure_baseline_pct_rel": sr.get("baseline_pct"),
                "pure_rel_max": smax.get("combined"),
                "pure_baseline_rel_max": smax.get("baseline_contribution"),
                "pure_err_rmse": srmse.get("combined"),
                "pure_baseline_err_rmse": srmse.get("baseline_contribution"),
                "pure_nrmse_rms": sn_rms.get("combined"),
                "pure_baseline_nrmse_rms": sn_rms.get("baseline_contribution"),
                "pure_nrmse_std": sn_std.get("combined"),
                "pure_baseline_nrmse_std": sn_std.get("baseline_contribution"),
                "pure_nrmse_range": sn_rng.get("combined"),
                "pure_baseline_nrmse_range": sn_rng.get("baseline_contribution"),
                "pure_kl_bits": skl.get("combined"),
                "pure_baseline_kl_bits": skl.get("baseline_contribution"),
                f"pure_mare_ratio_{ratio_arch}_vs_gpu": (
                    _safe_ratio(smax.get("combined"), pure_ref.get((case, "rel_max")), eps) if pure_ref else None
                ),
                f"pure_mere_ratio_{ratio_arch}_vs_gpu": (
                    _safe_ratio(sr.get("combined"), pure_ref.get((case, "rel_mean")), eps) if pure_ref else None
                ),
                f"pure_rmse_ratio_{ratio_arch}_vs_gpu": (
                    _safe_ratio(srmse.get("combined"), pure_ref.get((case, "err_rmse")), eps) if pure_ref else None
                ),
                "e2e_err_mean": qe.get("combined"),
                "e2e_quant_err_mean": qe.get("quant_metric"),
                "e2e_baseline_err_mean": qe.get("baseline_total_metric"),
                "e2e_unified_pct_err": qe.get("unified_pct"),
                "e2e_baseline_pct_err": qe.get("baseline_pct"),
                "e2e_quant_pct_err": qe.get("quant_pct"),
                "e2e_rel_mean": qr.get("combined"),
                "e2e_quant_rel_mean": qr.get("quant_metric"),
                "e2e_baseline_rel_mean": qr.get("baseline_total_metric"),
                "e2e_unified_pct_rel": qr.get("unified_pct"),
                "e2e_baseline_pct_rel": qr.get("baseline_pct"),
                "e2e_quant_pct_rel": qr.get("quant_pct"),
                "e2e_rel_max": qmax.get("combined"),
                "e2e_quant_rel_max": qmax.get("quant_metric"),
                "e2e_baseline_rel_max": qmax.get("baseline_total_metric"),
                "e2e_err_rmse": qrmse.get("combined"),
                "e2e_quant_err_rmse": qrmse.get("quant_metric"),
                "e2e_baseline_err_rmse": qrmse.get("baseline_total_metric"),
                "e2e_nrmse_rms": qn_rms.get("combined"),
                "e2e_quant_nrmse_rms": qn_rms.get("quant_metric"),
                "e2e_baseline_nrmse_rms": qn_rms.get("baseline_total_metric"),
                "e2e_nrmse_std": qn_std.get("combined"),
                "e2e_quant_nrmse_std": qn_std.get("quant_metric"),
                "e2e_baseline_nrmse_std": qn_std.get("baseline_total_metric"),
                "e2e_nrmse_range": qn_rng.get("combined"),
                "e2e_quant_nrmse_range": qn_rng.get("quant_metric"),
                "e2e_baseline_nrmse_range": qn_rng.get("baseline_total_metric"),
                "e2e_kl_bits": qkl.get("combined"),
                "e2e_quant_kl_bits": qkl.get("quant_metric"),
                "e2e_baseline_kl_bits": qkl.get("baseline_total_metric"),
                f"e2e_mare_ratio_{ratio_arch}_vs_gpu": (
                    _safe_ratio(qmax.get("combined"), e2e_ref.get((case, "rel_max")), eps) if e2e_ref else None
                ),
                f"e2e_mere_ratio_{ratio_arch}_vs_gpu": (
                    _safe_ratio(qr.get("combined"), e2e_ref.get((case, "rel_mean")), eps) if e2e_ref else None
                ),
                f"e2e_rmse_ratio_{ratio_arch}_vs_gpu": (
                    _safe_ratio(qrmse.get("combined"), e2e_ref.get((case, "err_rmse")), eps) if e2e_ref else None
                ),
                "output_dir": str(res.get("output_dir", "")),
            })
    if rows:
        write_csv(Path(output_file), rows)
    return rows


def main():
    configs = build_scheme_configs()
    results = {}
    for index, (scheme, cfg) in enumerate(configs.items(), start=1):
        scheme_cfg = replace(cfg, output_root=cfg.output_root / scheme)
        print(f"\n=== [{index}/{len(configs)}] 运行方案: {scheme} ===", flush=True)
        results[scheme] = run_experiment(scheme_cfg)
    if SAVE_FULL_RESULTS and len(results) > 1:
        comparison_path = Path(OUTPUT_ROOT) / "scheme_comparison.csv"
        write_scheme_comparison(results, comparison_path)
        print(f"\nSaved cross-scheme comparison: {comparison_path}", flush=True)
    return results


if __name__ == "__main__":
    main()
