# -*- coding: utf-8 -*-
"""v6: 统一多方案实验编排（H100 Tensor FP8 / DeepSeek-V3 Tile FP8 / DeepSeek-V3 A5 / A5 MXFP8 / A6 MXFP8 / B200 MXFP8）。

所有尾块采用补 0 对齐（H100 / A5 / A6 / B200 按 32 补齐 K；DeepSeek-V3 及 DeepSeek-V3 A5 按 128 补齐 K 及边缘 M/N，算指标前裁回原 M/N）。
六套方案统一输出纯计算归因表 error_contributions.csv（vs 反量化真值 R）与
端到端归因表 error_contributions_quant.csv（vs 公共未量化真值 R0）。
"""
from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import platform
import time
import numpy as np

from mxfp8_error_metrics import (
    BINNED_METRICS,
    BINNED_UNBIASEDNESS_METRICS,
    DEFAULT_BIN_MODE,
    DEFAULT_QUANTILE_EDGES,
    DEFAULT_REFERENCE_DTYPE,
    DEFAULT_RMS_RATIO_EDGES,
    METRICS,
    UNBIASEDNESS_METRICS,
    MetricContext,
    baseline_comparison,
    apply_writeback,
    canonical_reference_dtype,
    canonical_writeback_format,
    compute_reference_matmul,
    validate_bin_config,
)
from mxfp8_inputs import CASE_OPERANDS, array_hash, basic_inputs
from mxfp8_quant import (
    canonical_fp8_format,
    deepseek_case_tile_shapes,
    dequantize_fp8_tensor,
    dequantize_fp8_tile,
    dequantize_mxfp8,
    pad_matrix_zeros,
    quantize_bf16_to_fp8_tensor,
    quantize_bf16_to_fp8_tile,
    quantize_bf16_to_mxfp8,
)
from mxfp8_reports import safe_key, write_csv, write_json
from mxfp8_unified_arch_sim import (
    BLOCK_K,
    ArchConfig,
    default_h100_config,
    MXFP8_SCHEMES, THREE_STAGE_SCHEMES, _check_a6,
    scheme_display_info,
    simulate_a5_matmul,
    simulate_a6_matmul,
    simulate_b200_matmul,
    simulate_deepseek_v3_a5_matmul,
    simulate_deepseek_v3_matmul,
    simulate_matmul,
)
from mxfp8_unified_debug import (
    diagnose_b200_zero_alignment,
    simulate_one_a5_output,
    simulate_one_a6_output,
    simulate_one_b200_output,
    simulate_one_deepseek_v3_a5_output,
    simulate_one_deepseek_v3_output,
    simulate_one_output,
)


@dataclass(frozen=True)
class ExperimentConfig:
    mode: str = "full"
    M: int | None = 128  # 文件输入时，各 case 的 M/N/K 由实际矩阵推导。
    K: int | None = 4096
    seed: int | None = 12345
    cpu_threads: int = 8
    cases: tuple = ("A*W", "W*dA", "dA*A")
    architecture: ArchConfig = field(default_factory=default_h100_config)
    case_fp8_formats: dict = field(default_factory=lambda: {case: "e4m3" for case in CASE_OPERANDS})
    full_bit_sweep: bool = True
    sweep_bits: tuple = (13,)
    a5_candidates: tuple = ()
    mae_margin: float = 0.01
    ulp_format: str = "bf16"
    reference_dtype: str = DEFAULT_REFERENCE_DTYPE  # "fp64"（默认高精度参考）或 "fp32"（旧复现口径）
    bin_mode: str = DEFAULT_BIN_MODE
    bin_quantile_edges: tuple = DEFAULT_QUANTILE_EDGES
    bin_rms_ratio_edges: tuple = DEFAULT_RMS_RATIO_EDGES
    make_plot: bool = True
    show_mean_max_overlay: bool = True
    plot_y_limits: dict = field(default_factory=dict)
    save_results: bool = True
    save_outputs_npz: bool = False
    save_all_outputs: bool = False
    save_input_snapshots: bool = False
    compress_npz: bool = False
    use_c_accel: bool = True
    output_root: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "MXFP8_unified_experiments")
    data_overrides: dict = field(default_factory=dict)
    debug_row: int = 0
    debug_col: int = 0
    debug_block: int = 0
    print_debug_products: bool = True
    print_debug_rounds: bool = True
    check_debug_with_batch: bool = True
    writeback_format: str = "none"
    b200_zero_diagnostics: bool = False
    a6_candidates: tuple = ()

    @property
    def three_stage_candidates(self):
        return self.a6_candidates if self.architecture.scheme == "a6_mxfp8" else self.a5_candidates

    def __post_init__(self):
        if (self.mode not in ("debug", "full")
                or (self.M is not None and self.M <= 0)
                or (self.K is not None and self.K <= 0)):
            raise ValueError("mode 为 debug/full，随机输入的 M > 0 且 K > 0")
        if not self.cases or any(case not in CASE_OPERANDS for case in self.cases):
            raise ValueError("case 必须为 A*W、W*dA 或 dA*A")
        for case in self.cases:
            if case not in self.case_fp8_formats:
                raise ValueError(f"Missing FP8 format for {case}")
            canonical_fp8_format(self.case_fp8_formats[case])
            if self.architecture.scheme == "a6_mxfp8":
                _check_a6(self.architecture, self.case_fp8_formats[case])
        if self.cpu_threads <= 0 or not np.isfinite(self.mae_margin) or self.mae_margin < 0:
            raise ValueError("CPU_THREADS>0，MAE_MARGIN 为有限非负数")
        if self.ulp_format not in ("bf16", "fp32"):
            raise ValueError("ULP_FORMAT 必须为 bf16 或 fp32")
        object.__setattr__(self, "writeback_format", canonical_writeback_format(self.writeback_format))
        ref_dt = canonical_reference_dtype(self.reference_dtype)
        object.__setattr__(self, "reference_dtype", ref_dt)
        validate_bin_config(self.bin_mode, self.bin_quantile_edges, self.bin_rms_ratio_edges)
        if self.full_bit_sweep:
            if self.architecture.scheme in THREE_STAGE_SCHEMES:
                for cand in self.three_stage_candidates:
                    if not isinstance(cand, tuple) or len(cand) != 3:
                        raise ValueError(f"三级位宽候选须为 (intra, inter, c) 三元组，实际为 {cand!r}")
                    for bit in cand:
                        if bit is not None and (isinstance(bit, bool) or not isinstance(bit, int) or not 0 <= bit <= 40):
                            raise ValueError(f"三级位宽须为 None 或 0..40 整数，实际为 {bit!r}")
            else:
                if not self.sweep_bits or any(
                    P is not None and (isinstance(P, bool) or not isinstance(P, int) or not 0 <= P <= 40)
                    for P in self.sweep_bits
                ):
                    raise ValueError("sweep P 列表必须是非空的 0..40 整数（或 None）列表")
        if self.mode == "debug":
            if min(self.debug_row, self.debug_col, self.debug_block) < 0:
                raise ValueError("DEBUG_ROW/COL/BLOCK 超出范围")
            if self.M is not None and max(self.debug_row, self.debug_col) >= self.M:
                raise ValueError("DEBUG_ROW/COL 超出范围")


def _baseline_architecture_for(arch: ArchConfig) -> tuple[ArchConfig, str, str]:
    """构造与待测方案保持同一最终舍入模式的精确对阶基线，避免对阶增量混入舍入模式差异。"""
    if arch.scheme == "h100_tensor_fp8":
        rnd = arch.fp22_rounding
        return (
            replace(arch, align_frac_bits=None, fp22_rounding=rnd),
            f"all_alignment_exact_block32_fp22_{rnd}",
            rnd,
        )
    if arch.scheme == "deepseek_v3_fp8":
        rnd = arch.fp22_rounding
        return (
            replace(arch, align_frac_bits=None, fp22_rounding=rnd),
            f"all_alignment_exact_tile{arch.tile_k}_fp22_{rnd}_fp32_inter",
            rnd,
        )
    if arch.scheme == "deepseek_v3_a5":
        return (
            replace(
                arch,
                intra_frac_bits=None,
                inter_frac_bits=None,
                c_align_frac_bits=None,
                c_rounding="single_rne",
            ),
            f"all_alignment_exact_tile{arch.tile_k}_a5_fp32_rne_fp32_inter",
            "rne",
        )
    if arch.scheme in ("a5_mxfp8", "a6_mxfp8"):
        return (
            replace(
                arch,
                intra_frac_bits=None,
                inter_frac_bits=None,
                c_align_frac_bits=None,
                c_rounding="single_rne",
            ),
            "all_alignment_exact_block32_fp32_rne",
            "rne",
        )
    if arch.scheme == "b200_mxfp8":
        rnd = arch.fp32_rounding
        return (
            replace(arch, align_frac_bits=None, fp32_rounding=rnd),
            f"all_alignment_exact_block32_fp32_{rnd}",
            rnd,
        )
    raise ValueError(f"Unsupported scheme: {arch.scheme!r}")


def _candidate_rounding_name(arch: ArchConfig) -> str:
    if arch.scheme in ("h100_tensor_fp8", "deepseek_v3_fp8"):
        return arch.fp22_rounding
    if arch.scheme == "b200_mxfp8":
        return arch.fp32_rounding
    return "rne"


def stable_minimum(points, baseline, margin=0.01):
    """与原 sweep 一致：所选 P 及后续全部已扫描点均达标。"""
    numeric_points = [(p, v) for p, v in points if isinstance(p, int)]
    if baseline is None or not numeric_points:
        return None
    suffix_ok, selected = True, None
    for P, value in reversed(sorted(numeric_points)):
        suffix_ok = suffix_ok and value is not None and value <= (1 + margin) * baseline
        if suffix_ok:
            selected = P
    return selected


CONTRIBUTION_METRICS = (
    "err_mean",
    "rel_mean",
    "rel_max",
    "err_rmse",
    "kl_bits",
    "nrmse_rms",
    "nrmse_std",
    "nrmse_range",
)


def error_contribution_rows(metadata, width_label, metrics, baseline_metrics, *,
                            arch: ArchConfig, is_default=False, direct_vs_baseline=None):
    """总误差 = 精确对阶基线误差 + 待测方案相对基线的有符号指标增量（可正可负）。"""
    rounding = _candidate_rounding_name(arch)
    baseline_rounding = metadata.get("baseline_rounding", rounding)
    direct = direct_vs_baseline or {}
    extra_bits = (
        {
            "align_frac_bits": width_label,
            "P": width_label,
            "intra_frac_bits": arch.intra_frac_bits,
            "inter_frac_bits": arch.inter_frac_bits,
            "c_align_frac_bits": arch.c_align_frac_bits,
        }
        if arch.scheme in THREE_STAGE_SCHEMES
        else {"align_frac_bits": width_label, "P": width_label}
    )
    rows = []
    for metric in CONTRIBUTION_METRICS:
        total, base = metrics[metric], baseline_metrics[metric]
        if total is None or base is None:
            increment = None
            base_pct = None
            uni_pct = None
            status = "undefined"
        else:
            increment = total - base
            base_pct = 100 * base / total if total != 0 else None
            uni_pct = 100 * increment / total if total != 0 else None
            status = "defined" if total != 0 else "zero_total"
        rows.append({
            **metadata, **extra_bits, "metric": metric,
            "is_default": is_default, "combined": total,
            "baseline_contribution": base, "unified_contribution": increment,
            "metric_increment_vs_baseline": increment,
            "direct_vs_baseline_rmse": direct.get("rmse"),
            "direct_vs_baseline_mae": direct.get("mae"),
            "baseline_pct": base_pct,
            "unified_pct": uni_pct,
            "ratio_status": status,
            "method": f"signed_metric_increment: metric(candidate_{rounding}, R) - metric(exact_alignment_{baseline_rounding}, R)",
        })
    return rows


def _report_metrics(output, context):
    """按与 MetricContext.evaluate 完全一致的口径计算 8 项报表指标。"""
    return context.evaluate_report_metrics(output)


def _mean_metrics(output, context):
    """兼容旧调用入口：返回 MAE/MERE 及扩展报表指标。"""
    return _report_metrics(output, context)


def error_contribution_quant_rows(metadata, width_label, metrics, baseline_metrics, quant_metrics, *,
                                  arch: ArchConfig, is_default=False, direct_vs_baseline=None):
    """Telescoping signed metric increments, ALL measured against unquantized reference R0."""
    direct = direct_vs_baseline or {}
    extra_bits = (
        {
            "align_frac_bits": width_label,
            "P": width_label,
            "intra_frac_bits": arch.intra_frac_bits,
            "inter_frac_bits": arch.inter_frac_bits,
            "c_align_frac_bits": arch.c_align_frac_bits,
        }
        if arch.scheme in THREE_STAGE_SCHEMES
        else {"align_frac_bits": width_label, "P": width_label}
    )
    rows = []
    for metric in CONTRIBUTION_METRICS:
        total, base_total, quant = metrics[metric], baseline_metrics[metric], quant_metrics[metric]
        if total is None or base_total is None or quant is None:
            base = None
            unified = None
            q_pct = None
            b_pct = None
            u_pct = None
            residual = None
            status = "undefined"
        else:
            base, unified = base_total - quant, total - base_total
            q_pct = 100 * quant / total if total != 0 else None
            b_pct = 100 * base / total if total != 0 else None
            u_pct = 100 * unified / total if total != 0 else None
            residual = total - (quant + base + unified)
            status = "defined" if total != 0 else "zero_total"
        rows.append({
            **metadata, **extra_bits, "metric": metric,
            "is_default": is_default, "combined": total,
            "quant_contribution": quant, "baseline_contribution": base, "unified_contribution": unified,
            "metric_increment_vs_baseline": unified,
            "direct_vs_baseline_rmse": direct.get("rmse"),
            "direct_vs_baseline_mae": direct.get("mae"),
            "quant_pct": q_pct,
            "baseline_pct": b_pct,
            "unified_pct": u_pct,
            "quant_metric": quant, "baseline_total_metric": base_total, "candidate_total_metric": total,
            "closure_residual": residual,
            "ratio_status": status,
            "method": "signed_metric_increment: quant=m(Rq,R0); baseline=m(B,R0)-quant; unified=m(U,R0)-m(B,R0)",
        })
    return rows


def _global_share_key(metric: str) -> str | None:
    if metric == "err_mean":
        return "global_mae_share_pct"
    if metric == "rel_mean":
        return "global_mere_share_pct"
    return None


def error_binned_contribution_rows(metadata, width_label, binned_metrics, baseline_binned, *,
                                   arch: ArchConfig, is_default=False):
    """按原始高精度真值 |R0| 分段的纯计算两项分解归因表行（误差本身仍相对反量化真值 R 计算）。"""
    rounding = _candidate_rounding_name(arch)
    baseline_rounding = metadata.get("baseline_rounding", rounding)
    default_bin_ref = f"unquantized_input_{metadata.get('reference_dtype', DEFAULT_REFERENCE_DTYPE)}_matmul"
    extra_bits = (
        {
            "align_frac_bits": width_label,
            "P": width_label,
            "intra_frac_bits": arch.intra_frac_bits,
            "inter_frac_bits": arch.inter_frac_bits,
            "c_align_frac_bits": arch.c_align_frac_bits,
        }
        if arch.scheme in THREE_STAGE_SCHEMES
        else {"align_frac_bits": width_label, "P": width_label}
    )
    rows = []
    for cand_bin, base_bin in zip(binned_metrics, baseline_binned):
        bin_meta = {
            "bin_mode": cand_bin["bin_mode"],
            "bin_reference_kind": cand_bin.get("bin_reference_kind", default_bin_ref),
            "bin_index": cand_bin["bin_index"],
            "bin_label": cand_bin["bin_label"],
            "bin_lo": cand_bin["bin_lo"],
            "bin_hi": cand_bin["bin_hi"],
            "n_bin": cand_bin["n_bin"],
            "n_total": cand_bin["n_total"],
            "element_pct": cand_bin["element_pct"],
        }
        for metric in BINNED_METRICS:
            total, base = cand_bin[metric], base_bin[metric]
            share_key = _global_share_key(metric)
            g_share = cand_bin[share_key] if share_key else None
            b_g_share = base_bin[share_key] if share_key else None
            if total is None or base is None:
                increment = None
                base_pct = None
                uni_pct = None
                status = "undefined"
            else:
                increment = total - base
                base_pct = 100 * base / total if total != 0 else None
                uni_pct = 100 * increment / total if total != 0 else None
                status = "defined" if total != 0 else "zero_total"
            rows.append({
                **metadata, **extra_bits, **bin_meta, "metric": metric,
                "is_default": is_default, "combined": total,
                "baseline_contribution": base, "unified_contribution": increment,
                "metric_increment_vs_baseline": increment,
                "baseline_pct": base_pct,
                "unified_pct": uni_pct,
                "global_share_pct": g_share,
                "baseline_global_share_pct": b_g_share,
                "ratio_status": status,
                "method": f"binned_by_R0 signed_metric_increment: metric(candidate_{rounding}, R) - metric(exact_alignment_{baseline_rounding}, R)",
            })
    return rows


def error_binned_contribution_quant_rows(metadata, width_label, binned_metrics, baseline_binned, quant_binned, *,
                                         arch: ArchConfig, is_default=False):
    """按原始高精度真值 |R0| 分段的端到端三项分解归因表行。"""
    default_bin_ref = f"unquantized_input_{metadata.get('reference_dtype', DEFAULT_REFERENCE_DTYPE)}_matmul"
    extra_bits = (
        {
            "align_frac_bits": width_label,
            "P": width_label,
            "intra_frac_bits": arch.intra_frac_bits,
            "inter_frac_bits": arch.inter_frac_bits,
            "c_align_frac_bits": arch.c_align_frac_bits,
        }
        if arch.scheme in THREE_STAGE_SCHEMES
        else {"align_frac_bits": width_label, "P": width_label}
    )
    rows = []
    for cand_bin, base_bin, quant_bin in zip(binned_metrics, baseline_binned, quant_binned):
        bin_meta = {
            "bin_mode": cand_bin["bin_mode"],
            "bin_reference_kind": cand_bin.get("bin_reference_kind", default_bin_ref),
            "bin_index": cand_bin["bin_index"],
            "bin_label": cand_bin["bin_label"],
            "bin_lo": cand_bin["bin_lo"],
            "bin_hi": cand_bin["bin_hi"],
            "n_bin": cand_bin["n_bin"],
            "n_total": cand_bin["n_total"],
            "element_pct": cand_bin["element_pct"],
        }
        for metric in BINNED_METRICS:
            total, base_total, quant = cand_bin[metric], base_bin[metric], quant_bin[metric]
            share_key = _global_share_key(metric)
            g_share = cand_bin[share_key] if share_key else None
            b_g_share = base_bin[share_key] if share_key else None
            q_g_share = quant_bin[share_key] if share_key else None
            if total is None or base_total is None or quant is None:
                base = None
                unified = None
                q_pct = None
                b_pct = None
                u_pct = None
                residual = None
                status = "undefined"
            else:
                base, unified = base_total - quant, total - base_total
                q_pct = 100 * quant / total if total != 0 else None
                b_pct = 100 * base / total if total != 0 else None
                u_pct = 100 * unified / total if total != 0 else None
                residual = total - (quant + base + unified)
                status = "defined" if total != 0 else "zero_total"
            rows.append({
                **metadata, **extra_bits, **bin_meta, "metric": metric,
                "is_default": is_default, "combined": total,
                "quant_contribution": quant, "baseline_contribution": base, "unified_contribution": unified,
                "metric_increment_vs_baseline": unified,
                "quant_pct": q_pct,
                "baseline_pct": b_pct,
                "unified_pct": u_pct,
                "quant_metric": quant, "baseline_total_metric": base_total, "candidate_total_metric": total,
                "global_share_pct": g_share,
                "baseline_global_share_pct": b_g_share,
                "quant_global_share_pct": q_g_share,
                "closure_residual": residual,
                "ratio_status": status,
                "method": "binned signed_metric_increment: quant=m(Rq,R0); baseline=m(B,R0)-quant; unified=m(U,R0)-m(B,R0)",
            })
    return rows


# 汇总表与详细归因表共用同一组复现实验所需字段。
AUDIT_FIELDS = (
    "x_sha256", "y_sha256", "input_dtype", "dequant_dtype", "reference_dtype",
    "writeback_dtype", "writeback_format", "fp8_format", "bin_mode", "bin_edges",
    "zero_block_scale_mode", "zero_participates_in_alignment", "include_zero_in_c_alignment",
    "fp22_rounding", "fp32_rounding", "group_alignment", "c_rounding", "c_base_exp_offset",
    "zero_participates_in_intra_alignment", "zero_participates_in_group_alignment",
    "bypass_c_when_partial_zero", "left_zero_block_pct", "right_zero_block_pct",
    "left_zero_block_count", "left_zero_block_total", "right_zero_block_count", "right_zero_block_total",
)
B200_DIAG_COUNTS = (
    "total_block_evals", "zero_prod_raised_common_e_count", "zero_prod_raised_common_e_sum_delta",
    "all_zero_prod_block_count", "all_zero_prod_block_changed_c_count", "all_zero_prod_block_zeroed_c_count",
)
B200_DIAG_FIELDS = B200_DIAG_COUNTS + (
    "zero_prod_raised_common_e_max_delta", "zero_prod_raised_common_e_mean_delta",
)


def architecture_metadata(arch):
    return {
        "zero_participates_in_alignment": arch.zero_participates_in_alignment,
        "include_zero_in_c_alignment": arch.include_zero_in_c_alignment,
        "fp22_rounding": arch.fp22_rounding,
        "fp32_rounding": arch.fp32_rounding,
        "zero_block_scale_mode": arch.zero_block_scale_mode,
        "group_alignment": arch.group_alignment,
        "c_rounding": arch.c_rounding,
        "c_base_exp_offset": arch.effective_c_base_exp_offset() if arch.scheme in THREE_STAGE_SCHEMES else None,
        "zero_participates_in_intra_alignment": arch.zero_participates_in_intra_alignment,
        "zero_participates_in_group_alignment": arch.zero_participates_in_group_alignment,
        "bypass_c_when_partial_zero": arch.bypass_c_when_partial_zero,
    }


def b200_diagnostics(prepared, arch, fp8_format, enabled):
    if not enabled or arch.scheme != "b200_mxfp8" or arch.align_frac_bits is None:
        return {}
    diag = diagnose_b200_zero_alignment(
        prepared["a"], prepared["sa"], prepared["b"], prepared["sb"], arch, fp8_format=fp8_format
    )
    # 原始输入全零块由量化前的值统计，不用 payload 覆盖。
    return {key: diag[key] for key in B200_DIAG_FIELDS}


def _unbiasedness_row(common, *, scope, role, width_label, metrics, is_default=False):
    """生成全局无偏性与方向偏移汇总表的一行（scope='pure'|'e2e', role='quant_only'|'baseline'|'candidate'）。"""
    row = {
        "case": common["case"],
        "scope": scope,
        "role": role,
        "scheme": common["scheme"],
        "format_label": common["format_label"],
        "scale_granularity_label": common["scale_granularity_label"],
        "scale_format": common.get("scale_format"),
        **{key: common.get(key) for key in AUDIT_FIELDS},
        **{key: common[key] for key in B200_DIAG_FIELDS if role == "candidate" and key in common},
        "width_label": width_label,
        "is_default": is_default,
        "M": common["M"],
        "N": common["N"],
        "K": common["K"],
        "err_mean": metrics.get("err_mean"),
        "rel_mean": metrics.get("rel_mean"),
        "err_rmse": metrics.get("err_rmse"),
        "nrmse_rms": metrics.get("nrmse_rms"),
    }
    for key in UNBIASEDNESS_METRICS:
        row[key] = metrics.get(key)
    return row


def _unbiasedness_binned_rows(common, *, scope, role, width_label, binned_metrics, is_default=False):
    """生成按 |R0| 分段的无偏性与符号翻转率表行。"""
    rows = []
    for item in binned_metrics:
        row = {
            "case": common["case"],
            "scope": scope,
            "role": role,
            "scheme": common["scheme"],
            "format_label": common["format_label"],
            "scale_format": common.get("scale_format"),
            **{key: common.get(key) for key in AUDIT_FIELDS},
            "width_label": width_label,
            "is_default": is_default,
            "bin_reference_kind": item["bin_reference_kind"],
            "bin_index": item["bin_index"],
            "bin_label": item["bin_label"],
            "bin_lo": item["bin_lo"],
            "bin_hi": item["bin_hi"],
            "n_bin": item["n_bin"],
            "element_pct": item["element_pct"],
            "err_mean": item.get("err_mean"),
            "rel_mean": item.get("rel_mean"),
            "err_rmse": item.get("err_rmse"),
            "global_mae_share_pct": item.get("global_mae_share_pct"),
            "global_mere_share_pct": item.get("global_mere_share_pct"),
        }
        for key in BINNED_UNBIASEDNESS_METRICS:
            row[key] = item.get(key)
        rows.append(row)
    return rows


def _debug_case(case, prepared, reference, baseline, output, context, config, destination,
                *, baseline_architecture, fp8_format):
    arch = config.architecture
    row, col = config.debug_row, config.debug_col
    a, sa, b, sb = prepared["a"], prepared["sa"], prepared["b"], prepared["sb"]
    if arch.scheme == "h100_tensor_fp8":
        trace = simulate_one_output(a[row], sa, b[:, col], sb, arch, config.debug_block, fp8_format=fp8_format)
        base_trace = simulate_one_output(a[row], sa, b[:, col], sb, baseline_architecture, config.debug_block, fp8_format=fp8_format)
        if config.check_debug_with_batch:
            if trace["output"].view(np.uint64) != output[row, col].view(np.uint64):
                raise AssertionError(f"{case}: debug 与 batch 的 restored FP64 位模式不同")
            if base_trace["output"].view(np.uint64) != baseline[row, col].view(np.uint64):
                raise AssertionError(f"{case}: 精确基线的 debug 与 batch 位模式不同")
    elif arch.scheme == "deepseek_v3_fp8":
        a_bm, b_bn = prepared["a_block_m"], prepared["b_block_n"]
        trace = simulate_one_deepseek_v3_output(
            a[row], sa[row // a_bm, :], b[:, col], sb[:, col // b_bn], arch, config.debug_block, fp8_format=fp8_format
        )
        base_trace = simulate_one_deepseek_v3_output(
            a[row], sa[row // a_bm, :], b[:, col], sb[:, col // b_bn], baseline_architecture, config.debug_block, fp8_format=fp8_format
        )
        if config.check_debug_with_batch:
            if trace["output_fp32"].view(np.uint32) != np.float32(output[row, col]).view(np.uint32):
                raise AssertionError(f"{case}: DeepSeek-V3 debug 与 batch 位模式不同")
            if base_trace["output_fp32"].view(np.uint32) != np.float32(baseline[row, col]).view(np.uint32):
                raise AssertionError(f"{case}: DeepSeek-V3 精确基线 debug 与 batch 位模式不同")
    elif arch.scheme == "deepseek_v3_a5":
        a_bm, b_bn = prepared["a_block_m"], prepared["b_block_n"]
        trace = simulate_one_deepseek_v3_a5_output(
            a[row], sa[row // a_bm, :], b[:, col], sb[:, col // b_bn], arch, config.debug_block, fp8_format=fp8_format
        )
        base_trace = simulate_one_deepseek_v3_a5_output(
            a[row], sa[row // a_bm, :], b[:, col], sb[:, col // b_bn], baseline_architecture, config.debug_block, fp8_format=fp8_format
        )
        if config.check_debug_with_batch:
            if trace["output_fp32"].view(np.uint32) != np.float32(output[row, col]).view(np.uint32):
                raise AssertionError(f"{case}: DeepSeek-V3 A5 debug 与 batch 位模式不同")
            if base_trace["output_fp32"].view(np.uint32) != np.float32(baseline[row, col]).view(np.uint32):
                raise AssertionError(f"{case}: DeepSeek-V3 A5 精确基线 debug 与 batch 位模式不同")
    else:
        scalar = {
            "a5_mxfp8": simulate_one_a5_output,
            "a6_mxfp8": simulate_one_a6_output,
            "b200_mxfp8": simulate_one_b200_output,
        }[arch.scheme]
        operands = (a[row], sa[row], b[:, col], sb[:, col])
        trace = scalar(*operands, arch, config.debug_block, fp8_format=fp8_format)
        base_trace = scalar(*operands, baseline_architecture, config.debug_block, fp8_format=fp8_format)
        if config.check_debug_with_batch:
            if trace["output_fp32"].view(np.uint32) != np.float32(output[row, col]).view(np.uint32):
                raise AssertionError(f"{case}: {arch.scheme} debug 与 batch 位模式不同")
            if base_trace["output_fp32"].view(np.uint32) != np.float32(baseline[row, col]).view(np.uint32):
                raise AssertionError(f"{case}: {arch.scheme} 精确基线 debug 与 batch 位模式不同")

    measured = apply_writeback([trace["output"], base_trace["output"]], config.writeback_format)
    measured_ref = float(context.reference[row, col])
    error = float(measured[0]) - measured_ref
    baseline_value = float(measured[1])
    trace.update(
        case=case, row=row, col=col,
        reference_dtype=config.reference_dtype,
        reference_kind=context.reference_kind,
        writeback_format=config.writeback_format, measured_output=float(measured[0]),
        measured_reference=measured_ref, R_reference_matmul=float(reference[row, col]),
        B_exact_alignment=baseline_value, error_vs_R=error,
        absolute_error_vs_R=abs(error), relative_error_vs_R=abs(error) / context.rel_denominator[row, col],
        debug_batch_checked=config.check_debug_with_batch,
    )
    print(f"debug [{arch.scheme}] {case}[{row},{col}]: R({config.reference_dtype}, wb={config.writeback_format})={measured_ref:.12e}, "
          f"B={baseline_value:.12e}, output={measured[0]:.12e}, error={error:.12e}", flush=True)
    focus = trace["focus_trace"]
    if config.print_debug_products and focus and focus.get("operands"):
        for item in focus["operands"]:
            print(f"  {item['source']}[{item['element_index']}]: M={item['source_M']} "
                  f"E={item['source_E']} P={item['source_frac_bits']} common_E={item['common_E']} "
                  f"shift={item['shift']} lost={item['lost_bits']} aligned_M={item['aligned_M']}")
    if config.print_debug_rounds and focus:
        for r in focus.get("rounds", ()):
            print(f"  round {r['round']}: E={r['common_E']}, M={r['M0']} + {r['M1']} + "
                  f"{r['previous_M']} = {r['sum_M']}, grid=2**{r['grid_lsb_exponent']}")
        print(f"  sum: M={focus['sum_M']}, grid=2**{focus['grid_lsb_exponent']}; C={focus['C_after_bits']}")
    if config.save_results:
        prefix = destination / "debug" / safe_key(case)
        write_json(prefix.with_suffix(".json"), trace)
        if focus and focus.get("operands"):
            write_csv(prefix.parent / (prefix.name + "_operands.csv"), focus["operands"])
        if focus and focus.get("rounds"):
            write_csv(prefix.parent / (prefix.name + "_rounds.csv"), focus["rounds"])
        write_csv(prefix.parent / (prefix.name + "_blocks.csv"), trace["block_history"])
    return trace


def _prepare_case_operands(case, X, Y, arch: ArchConfig, fp8_format: str, *,
                           reference_dtype: str = DEFAULT_REFERENCE_DTYPE):
    """按方案做尾块补 0 对齐与量化，并按 reference_dtype 构造反量化矩阵 X_dq / Y_dq。"""
    ref_dtype = canonical_reference_dtype(reference_dtype)
    dq_dtype = np.float64 if ref_dtype == "fp64" else np.float32
    input_dtype = str(np.asarray(X).dtype)
    M_orig, K_orig = X.shape
    N_orig = Y.shape[1]
    if arch.scheme == "h100_tensor_fp8":
        X_pad, _ = pad_matrix_zeros(X, row_align=1, col_align=BLOCK_K)
        Y_pad, _ = pad_matrix_zeros(Y, row_align=BLOCK_K, col_align=1)
        a, sa = quantize_bf16_to_fp8_tensor(X_pad, fp8_format)
        b, sb = quantize_bf16_to_fp8_tensor(Y_pad, fp8_format)
        X_dq = dequantize_fp8_tensor(a, sa, fp8_format, out_dtype=dq_dtype)
        Y_dq = dequantize_fp8_tensor(b, sb, fp8_format, out_dtype=dq_dtype)
        return {
            "a": a, "sa": sa, "b": b, "sb": sb, "X_dq": X_dq, "Y_dq": Y_dq,
            "M_orig": M_orig, "N_orig": N_orig, "K_orig": K_orig,
            "M_pad": X_pad.shape[0], "N_pad": Y_pad.shape[1], "K_pad": X_pad.shape[1],
            "left_scale_granularity": "tensor", "right_scale_granularity": "tensor",
            "gain": float(sa) * float(sb),
            "reference_dtype": ref_dtype, "dequant_dtype": ref_dtype, "input_dtype": input_dtype,
            "left_zero_block_pct": None, "right_zero_block_pct": None,
        }
    if arch.scheme in ("deepseek_v3_fp8", "deepseek_v3_a5"):
        (a_bm, a_bn), (b_bm, b_bn) = deepseek_case_tile_shapes(case, tile_k=arch.tile_k)
        X_pad, _ = pad_matrix_zeros(X, row_align=a_bm, col_align=a_bn)
        Y_pad, _ = pad_matrix_zeros(Y, row_align=b_bm, col_align=b_bn)
        a, sa = quantize_bf16_to_fp8_tile(
            X_pad, a_bm, a_bn, fp8_format=fp8_format, scale_format=arch.scale_format,
            zero_block_scale_mode=arch.zero_block_scale_mode,
        )
        b, sb = quantize_bf16_to_fp8_tile(
            Y_pad, b_bm, b_bn, fp8_format=fp8_format, scale_format=arch.scale_format,
            zero_block_scale_mode=arch.zero_block_scale_mode,
        )
        X_dq = dequantize_fp8_tile(
            a, sa, a_bm, a_bn, fp8_format=fp8_format, scale_format=arch.scale_format, out_dtype=dq_dtype
        )[:M_orig, :]
        Y_dq = dequantize_fp8_tile(
            b, sb, b_bm, b_bn, fp8_format=fp8_format, scale_format=arch.scale_format, out_dtype=dq_dtype
        )[:, :N_orig]
        return {
            "a": a, "sa": sa, "b": b, "sb": sb, "X_dq": X_dq, "Y_dq": Y_dq,
            "a_block_m": a_bm, "a_block_n": a_bn, "b_block_m": b_bm, "b_block_n": b_bn,
            "M_orig": M_orig, "N_orig": N_orig, "K_orig": K_orig,
            "M_pad": X_pad.shape[0], "N_pad": Y_pad.shape[1], "K_pad": X_pad.shape[1],
            "left_scale_granularity": f"{a_bm}x{a_bn}", "right_scale_granularity": f"{b_bm}x{b_bn}",
            "reference_dtype": ref_dtype, "dequant_dtype": ref_dtype, "input_dtype": input_dtype,
            "left_zero_block_pct": None, "right_zero_block_pct": None,
        }
    if arch.scheme in MXFP8_SCHEMES:
        if arch.scheme == "a6_mxfp8":
            _check_a6(arch, fp8_format)
        X_pad, _ = pad_matrix_zeros(X, row_align=1, col_align=BLOCK_K)
        Y_pad, _ = pad_matrix_zeros(Y, row_align=BLOCK_K, col_align=1)
        a, sa = quantize_bf16_to_mxfp8(
            X_pad, axis=1, fp8_format=fp8_format, zero_block_scale_mode=arch.zero_block_scale_mode
        )
        b, sb = quantize_bf16_to_mxfp8(
            Y_pad, axis=0, fp8_format=fp8_format, zero_block_scale_mode=arch.zero_block_scale_mode
        )
        X_dq = dequantize_mxfp8(a, sa, axis=1, fp8_format=fp8_format, out_dtype=dq_dtype)
        Y_dq = dequantize_mxfp8(b, sb, axis=0, fp8_format=fp8_format, out_dtype=dq_dtype)
        # 按原始非零性统计 32 项全零块比例（不以 scale==0x00 作为判定条件）
        k_blocks = X_pad.shape[1] // BLOCK_K
        left_zero = np.all(X_pad.reshape(M_orig, k_blocks, BLOCK_K) == 0.0, axis=2)
        right_zero = np.all(Y_pad.reshape(k_blocks, BLOCK_K, N_orig) == 0.0, axis=1)
        return {
            "a": a, "sa": sa, "b": b, "sb": sb, "X_dq": X_dq, "Y_dq": Y_dq,
            "M_orig": M_orig, "N_orig": N_orig, "K_orig": K_orig,
            "M_pad": X_pad.shape[0], "N_pad": Y_pad.shape[1], "K_pad": X_pad.shape[1],
            "left_scale_granularity": "1x32", "right_scale_granularity": "32x1",
            "reference_dtype": ref_dtype, "dequant_dtype": ref_dtype, "input_dtype": input_dtype,
            "left_zero_block_count": int(left_zero.sum()), "left_zero_block_total": int(left_zero.size),
            "right_zero_block_count": int(right_zero.sum()), "right_zero_block_total": int(right_zero.size),
            "left_zero_block_pct": float(100.0 * left_zero.mean()),
            "right_zero_block_pct": float(100.0 * right_zero.mean()),
        }
    raise ValueError(f"Unsupported scheme: {arch.scheme!r}")


def compute_reference_pair(prepared, X, Y, *, reference_dtype: str | None = None):
    """统一生成纯计算参考 R = X_dq @ Y_dq 与端到端参考 R0 = X @ Y（供普通实验与 rank_accum 复用）。"""
    ref_dtype = canonical_reference_dtype(
        prepared.get("reference_dtype", DEFAULT_REFERENCE_DTYPE) if reference_dtype is None else reference_dtype
    )
    R = compute_reference_matmul(prepared["X_dq"], prepared["Y_dq"], reference_dtype=ref_dtype)
    R0 = compute_reference_matmul(X, Y, reference_dtype=ref_dtype)
    return R, R0


def _simulate_for_scheme(prepared, architecture: ArchConfig, fp8_format: str):
    a, sa, b, sb = prepared["a"], prepared["sa"], prepared["b"], prepared["sb"]
    if architecture.scheme == "h100_tensor_fp8":
        internal = simulate_matmul(a, sa, b, sb, architecture, fp8_format=fp8_format, restore_scale=False)
        value = internal.astype(np.float64) * prepared["gain"]
        return value, internal
    if architecture.scheme == "deepseek_v3_fp8":
        out = simulate_deepseek_v3_matmul(
            a, sa, b, sb, prepared["a_block_m"], prepared["b_block_n"],
            architecture, fp8_format=fp8_format,
            orig_shape=(prepared["M_orig"], prepared["N_orig"]),
        )
        return out.astype(np.float64), out
    if architecture.scheme == "deepseek_v3_a5":
        out = simulate_deepseek_v3_a5_matmul(
            a, sa, b, sb, prepared["a_block_m"], prepared["b_block_n"],
            architecture, fp8_format=fp8_format,
            orig_shape=(prepared["M_orig"], prepared["N_orig"]),
        )
        return out.astype(np.float64), out
    if architecture.scheme == "a5_mxfp8":
        out = simulate_a5_matmul(a, sa, b, sb, architecture, fp8_format=fp8_format)
        return out.astype(np.float64), out
    if architecture.scheme == "a6_mxfp8":
        out = simulate_a6_matmul(a, sa, b, sb, architecture, fp8_format=fp8_format)
        return out.astype(np.float64), out
    if architecture.scheme == "b200_mxfp8":
        out = simulate_b200_matmul(a, sa, b, sb, architecture, fp8_format=fp8_format)
        return out.astype(np.float64), out
    raise ValueError(f"Unsupported scheme: {architecture.scheme!r}")


def run_experiment(config, *, input_batch=None):
    from threadpoolctl import threadpool_limits

    arch_default = config.architecture
    baseline_architecture, baseline_kind, baseline_rounding = _baseline_architecture_for(arch_default)
    started = time.perf_counter()
    timestamp = datetime.now(timezone(timedelta(hours=8))).strftime("%Y%m%d_%H%M%S_%f")
    scheme_tag = (
        f"{arch_default.scheme}_{arch_default.scale_format}"
        if arch_default.scheme in ("deepseek_v3_fp8", "deepseek_v3_a5")
        else arch_default.scheme
    )
    destination = Path(config.output_root) / f"{scheme_tag}_{config.mode}_{timestamp}"
    summary_rows, summary_json, sweep_rows, sweep_summary, debug = [], [], [], [], []
    contributions, contributions_quant = [], []
    binned_contributions, binned_contributions_quant = [], []
    unbiasedness_rows, unbiasedness_binned_rows = [], []
    arrays = {}
    versions = {"python": platform.python_version(), "numpy": np.__version__, "torch": None}
    display_sample = scheme_display_info(arch_default, config.case_fp8_formats[config.cases[0]])
    ref_dtype = config.reference_dtype
    pure_ref_kind = f"dequantized_{ref_dtype}_matmul"
    e2e_ref_kind = f"unquantized_input_{ref_dtype}_matmul"
    writeback_dtype = "fp64_restored_from_fp22" if arch_default.scheme == "h100_tensor_fp8" else "fp32"
    experiment_info = {
        "package_version": "v6",
        "scheme": arch_default.scheme,
        "format_label": display_sample["format_label"],
        "scale_granularity_label": display_sample["scale_granularity_label"],
        "accumulator_format": display_sample["accumulator_format"],
        "scale_restore_position": display_sample["scale_restore_position"],
        "reference_dtype": ref_dtype,
        "dequant_dtype": ref_dtype,
        "writeback_dtype": writeback_dtype,
        "writeback_format": config.writeback_format,
        "zero_block_scale_mode": arch_default.zero_block_scale_mode,
        "c_base_exp_offset": arch_default.effective_c_base_exp_offset() if arch_default.scheme in THREE_STAGE_SCHEMES else None,
        "tail_policy": input_batch.metadata.get("tail_policy", "zero_pad") if input_batch is not None else "zero_pad",
        "bin_mode": config.bin_mode,
        "configuration": config,
        "baseline_architecture": baseline_architecture,
        "versions": versions,
    }
    print(
        f"[{arch_default.scheme}] {display_sample['format_label']} | "
        f"Scale={display_sample['scale_granularity_label']} | 默认位宽={arch_default.width_label()} | "
        f"参考={ref_dtype} | 分段={config.bin_mode}",
        flush=True,
    )

    from mxfp8_c_accel import set_accel_options
    set_accel_options(enabled=config.use_c_accel, num_threads=config.cpu_threads)
    save_npz = np.savez_compressed if config.compress_npz else np.savez

    with ExitStack() as thread_settings:
        if input_batch is None:
            if config.M is None or config.K is None:
                raise ValueError("随机输入需要设置 M 和 K")
            import torch

            thread_settings.callback(torch.set_num_threads, torch.get_num_threads())
            torch.set_num_threads(config.cpu_threads)
            versions["torch"] = torch.__version__
        thread_settings.enter_context(threadpool_limits(limits=config.cpu_threads))
        batch = basic_inputs(config.M, config.K, config.seed, config.data_overrides) if input_batch is None else input_batch
        pairs = batch.pairs(config.cases)
        if config.mode == "debug":
            for case, X, Y in pairs:
                if config.debug_row >= X.shape[0] or config.debug_col >= Y.shape[1]:
                    raise ValueError(
                        f"{case} 的输出形状为 ({X.shape[0]}, {Y.shape[1]})，"
                        f"DEBUG_ROW={config.debug_row}、DEBUG_COL={config.debug_col} 超出范围"
                    )
                align_k = arch_default.tile_k if arch_default.scheme in ("deepseek_v3_fp8", "deepseek_v3_a5") else BLOCK_K
                k_padded = ((X.shape[1] + align_k - 1) // align_k) * align_k
                blocks = k_padded // BLOCK_K
                if config.debug_block >= blocks:
                    raise ValueError(f"{case} 补 0 后 K={k_padded}，DEBUG_BLOCK={config.debug_block} 超出 0..{blocks - 1}")
        if config.save_results:
            destination.mkdir(parents=True, exist_ok=True)
            write_json(destination / "experiment.json", {**experiment_info, "status": "started"})
            write_json(destination / "input_audit.json", batch.metadata)
            if config.save_input_snapshots:
                save_npz(destination / "inputs.npz", **batch.snapshots())

        for case, X, Y in pairs:
            fp8_format = canonical_fp8_format(config.case_fp8_formats[case])
            disp = scheme_display_info(arch_default, fp8_format, case=case)
            prepared = _prepare_case_operands(case, X, Y, arch_default, fp8_format, reference_dtype=ref_dtype)
            X_dq, Y_dq = prepared["X_dq"], prepared["Y_dq"]
            if not np.isfinite(X_dq).all() or not np.isfinite(Y_dq).all():
                raise ValueError(f"{case}: 反量化结果超出 {ref_dtype.upper()} 范围")
            pad_note = (
                f" (K: {prepared['K_orig']}->{prepared['K_pad']}, "
                f"M_pad={prepared['M_pad']}, N_pad={prepared['N_pad']})"
                if (prepared["K_pad"] != prepared["K_orig"]
                    or prepared["M_pad"] != prepared["M_orig"]
                    or prepared["N_pad"] != prepared["N_orig"])
                else ""
            )
            print(
                f"Prepare {case} [{arch_default.scheme}]: {disp['format_label']} | "
                f"{prepared['left_scale_granularity']} x {prepared['right_scale_granularity']}{pad_note}",
                flush=True,
            )
            bin_kwargs = {
                "writeback_format": config.writeback_format,
                "bin_mode": config.bin_mode,
                "bin_quantile_edges": config.bin_quantile_edges,
                "bin_rms_ratio_edges": config.bin_rms_ratio_edges,
            }
            R, R0 = compute_reference_pair(prepared, X, Y, reference_dtype=ref_dtype)
            # 计算完参考矩阵后及时释放临时反量化矩阵以降低大矩阵 FP64 峰值内存
            prepared.pop("X_dq", None)
            prepared.pop("Y_dq", None)
            del X_dq, Y_dq
            quant_context = MetricContext(
                R0,
                ulp_format=config.ulp_format,
                case=case,
                reference_kind=e2e_ref_kind,
                bin_reference=R0 if config.writeback_format != "none" else None,
                bin_reference_kind=e2e_ref_kind,
                **bin_kwargs,
            )
            context = MetricContext(
                R,
                ulp_format=config.ulp_format,
                case=case,
                reference_kind=pure_ref_kind,
                bin_reference_kind=e2e_ref_kind,
                prebuilt_mag_bins=(quant_context.mag_bin_specs, quant_context.mag_bin_indices),
                **bin_kwargs,
            )
            quant_metrics = _report_metrics(R, quant_context)
            quant_binned = quant_context.evaluate_binned(R)
            cache = {}

            def evaluate(architecture: ArchConfig):
                if architecture not in cache:
                    before = time.perf_counter()
                    value, raw_acc = _simulate_for_scheme(prepared, architecture, fp8_format)
                    cache[architecture] = {
                        "output": value,
                        "internal_acc": raw_acc,
                        "diagnostics": b200_diagnostics(prepared, architecture, fp8_format, config.b200_zero_diagnostics),
                        "metrics": context.evaluate(value),
                        "quant_metrics": _report_metrics(value, quant_context),
                        "binned": context.evaluate_binned(value),
                        "quant_binned": quant_context.evaluate_binned(value),
                        "elapsed_seconds": time.perf_counter() - before,
                    }
                return cache[architecture]

            baseline = evaluate(baseline_architecture)
            selected = evaluate(arch_default)
            baseline_quant_metrics = baseline["quant_metrics"]
            baseline_quant_binned = baseline["quant_binned"]

            # 在 .pt 和 .npy 入口复用按实际 GEMM 方向生成的哈希；内存批次直接计算。
            case_meta = (batch.metadata.get("cases") or {}).get(case, {})
            common = {
                "x_sha256": (case_meta.get("X") or {}).get("hash") or array_hash(X),
                "y_sha256": (case_meta.get("Y") or {}).get("hash") or array_hash(Y),
                "writeback_format": config.writeback_format,
                "bin_mode": context.bin_mode,
                "bin_edges": context.bin_quantile_edges if context.bin_mode == "quantile" else context.bin_rms_ratio_edges,
                "case": case,
                "M": prepared["M_orig"],
                "N": prepared["N_orig"],
                "K": prepared["K_orig"],
                "M_padded": prepared["M_pad"],
                "N_padded": prepared["N_pad"],
                "K_padded": prepared["K_pad"],
                "K_pad_zeros": prepared["K_pad"] - prepared["K_orig"],
                "seed": config.seed,
                **disp,
                "fp8_format": fp8_format,
                "left_scale_granularity": prepared["left_scale_granularity"],
                "right_scale_granularity": prepared["right_scale_granularity"],
                "tile_k": arch_default.tile_k if arch_default.scheme in ("deepseek_v3_fp8", "deepseek_v3_a5") else BLOCK_K,
                **architecture_metadata(arch_default),
                "X_tensor_scale": float(prepared["sa"]) if arch_default.scheme == "h100_tensor_fp8" else None,
                "Y_tensor_scale": float(prepared["sb"]) if arch_default.scheme == "h100_tensor_fp8" else None,
                "scale_ab": prepared.get("gain"),
                "input_dtype": prepared["input_dtype"],
                "dequant_dtype": ref_dtype,
                "reference_dtype": ref_dtype,
                "writeback_dtype": writeback_dtype,
                **{key: value for key, value in prepared.items() if "_zero_block_" in key},
                "reference_kind": pure_ref_kind,
                "baseline_kind": baseline_kind,
                "baseline_rounding": baseline_rounding,
                "baseline_fp22_rounding": baseline_rounding,
                "relative_floor": context.rel_floor,
                "kl_bucket_count": context.n_bins,
            }

            comparison = baseline_comparison(selected["metrics"]["err_mean"], baseline["metrics"]["err_mean"], config.mae_margin)
            selected_quant = selected["quant_metrics"]
            summary_rows.append({
                **common,
                **selected["diagnostics"],
                "P": arch_default.width_label(),
                "align_frac_bits": arch_default.width_label(),
                **selected["metrics"],
                **{f"baseline_{k}": v for k, v in baseline["metrics"].items()},
                "quant_err_mean": quant_metrics["err_mean"],
                "quant_rel_mean": quant_metrics["rel_mean"],
                "quant_rel_max": quant_metrics["rel_max"],
                "quant_err_rmse": quant_metrics["err_rmse"],
                "quant_kl_bits": quant_metrics["kl_bits"],
                "quant_nrmse_rms": quant_metrics["nrmse_rms"],
                "quant_nrmse_std": quant_metrics["nrmse_std"],
                "quant_nrmse_range": quant_metrics["nrmse_range"],
                "e2e_err_mean": selected_quant["err_mean"],
                "e2e_rel_mean": selected_quant["rel_mean"],
                "e2e_rel_max": selected_quant["rel_max"],
                "e2e_err_rmse": selected_quant["err_rmse"],
                "e2e_kl_bits": selected_quant["kl_bits"],
                "e2e_nrmse_rms": selected_quant["nrmse_rms"],
                "e2e_nrmse_std": selected_quant["nrmse_std"],
                "e2e_nrmse_range": selected_quant["nrmse_range"],
                "mae_over_baseline": comparison["over_baseline"],
                "within_mae_margin": comparison["within_margin"],
                "elapsed_seconds": selected["elapsed_seconds"],
            })
            summary_json.append({
                **common,
                "default": {k: v for k, v in selected.items() if k not in ("output", "internal_acc")},
                "baseline": {k: v for k, v in baseline.items() if k not in ("output", "internal_acc")},
                "metric_context": context.metadata(),
                "quant_metric_context": quant_context.metadata(),
            })
            print(
                f"  {arch_default.width_label()}: pure MAE={selected['metrics']['err_mean']:.6e} "
                f"(B={baseline['metrics']['err_mean']:.6e}); "
                f"e2e MAE={selected_quant['err_mean']:.6e}",
                flush=True,
            )

            if config.mode == "debug":
                debug.append(_debug_case(
                    case, prepared, R, baseline["output"], selected["output"],
                    context, config, destination, baseline_architecture=baseline_architecture, fp8_format=fp8_format,
                ))
            elif config.full_bit_sweep:
                if arch_default.scheme in THREE_STAGE_SCHEMES:
                    cand_tuples = config.three_stage_candidates or (
                        (arch_default.intra_frac_bits, arch_default.inter_frac_bits, arch_default.c_align_frac_bits),
                    )
                    sweep_archs = [
                        replace(arch_default, intra_frac_bits=i, inter_frac_bits=g, c_align_frac_bits=c)
                        for i, g, c in dict.fromkeys(cand_tuples)
                    ]
                else:
                    ordered_p = sorted(set(config.sweep_bits), key=lambda p: (p is None, p or 0))
                    sweep_archs = [replace(arch_default, align_frac_bits=P) for P in ordered_p]

                case_rows = []
                for cand_arch in sweep_archs:
                    result = evaluate(cand_arch)
                    w_label = cand_arch.width_label()
                    c = baseline_comparison(result["metrics"]["err_mean"], baseline["metrics"]["err_mean"], config.mae_margin)
                    case_rows.append({
                        **common,
                        **result["diagnostics"],
                        "stage": arch_default.scheme,
                        "P": w_label,
                        "align_frac_bits": w_label,
                        **result["metrics"],
                        **{f"baseline_{k}": v for k, v in baseline["metrics"].items()},
                        "mae_over_baseline": c["over_baseline"],
                        "mae_ratio_status": c["ratio_status"],
                        "excess_over_baseline_pct": c["excess_over_baseline_pct"],
                        "within_mae_margin": c["within_margin"],
                        "elapsed_seconds": result["elapsed_seconds"],
                    })
                    print(f"  sweep {case} / {w_label}: MAE={result['metrics']['err_mean']:.6e}", flush=True)
                annotations, selection = {}, {}
                for metric in METRICS:
                    points = [(r["P"], r[metric]) for r in case_rows]
                    base = baseline["metrics"][metric]
                    selection[metric] = stable_minimum(points, base, config.mae_margin)
                    factors = (1.01, 2, 5, 10) if metric == "rel_max" else (1.01, 1.2, 1.5, 2)
                    annotations[metric] = {str(f): stable_minimum(points, base, f - 1) for f in factors}
                sweep_rows.extend(case_rows)
                sweep_summary.append({
                    "case": case, "selection": selection, "annotations": annotations,
                    "rounding": _candidate_rounding_name(arch_default),
                    "baseline_rounding": baseline_rounding,
                    "margin": config.mae_margin, "baseline_metrics": baseline["metrics"],
                })

            # 无偏性汇总与分段表（按 case 记录 quant_only / baseline / candidate 的纯计算与端到端无偏性）
            base_w_label = baseline_architecture.width_label()
            unbiasedness_rows.append(_unbiasedness_row(
                common, scope="e2e", role="quant_only", width_label="quant_only",
                metrics=quant_metrics, is_default=False,
            ))
            unbiasedness_rows.append(_unbiasedness_row(
                common, scope="pure", role="baseline", width_label=base_w_label,
                metrics=baseline["metrics"], is_default=False,
            ))
            unbiasedness_rows.append(_unbiasedness_row(
                common, scope="e2e", role="baseline", width_label=base_w_label,
                metrics=baseline_quant_metrics, is_default=False,
            ))
            unbiasedness_binned_rows.extend(_unbiasedness_binned_rows(
                common, scope="e2e", role="quant_only", width_label="quant_only",
                binned_metrics=quant_binned, is_default=False,
            ))
            unbiasedness_binned_rows.extend(_unbiasedness_binned_rows(
                common, scope="pure", role="baseline", width_label=base_w_label,
                binned_metrics=baseline["binned"], is_default=False,
            ))
            unbiasedness_binned_rows.extend(_unbiasedness_binned_rows(
                common, scope="e2e", role="baseline", width_label=base_w_label,
                binned_metrics=baseline_quant_binned, is_default=False,
            ))

            candidate_results = [
                (arch, result) for arch, result in cache.items()
                if arch != baseline_architecture or arch == arch_default
            ]
            base_out64 = apply_writeback(baseline["output"], config.writeback_format)
            for arch, result in candidate_results:
                w_label = arch.width_label()
                is_def = arch == arch_default
                candidate_common = {**common, **result["diagnostics"]}
                diff_vs_base = apply_writeback(result["output"], config.writeback_format) - base_out64
                direct_vs_base = {
                    "rmse": float(np.sqrt(np.mean(diff_vs_base * diff_vs_base))),
                    "mae": float(np.mean(np.abs(diff_vs_base))),
                }
                del diff_vs_base
                quant_common = {
                    **candidate_common,
                    "reference_kind": e2e_ref_kind,
                    "relative_floor": quant_context.rel_floor,
                    "kl_bucket_count": quant_context.n_bins,
                }
                contributions.extend(error_contribution_rows(
                    candidate_common, w_label, result["metrics"], baseline["metrics"],
                    arch=arch, is_default=is_def, direct_vs_baseline=direct_vs_base,
                ))
                contributions_quant.extend(error_contribution_quant_rows(
                    quant_common,
                    w_label, result["quant_metrics"],
                    baseline_quant_metrics, quant_metrics,
                    arch=arch, is_default=is_def, direct_vs_baseline=direct_vs_base,
                ))
                binned_contributions.extend(error_binned_contribution_rows(
                    candidate_common, w_label, result["binned"], baseline["binned"],
                    arch=arch, is_default=is_def,
                ))
                binned_contributions_quant.extend(error_binned_contribution_quant_rows(
                    quant_common,
                    w_label, result["quant_binned"],
                    baseline_quant_binned, quant_binned,
                    arch=arch, is_default=is_def,
                ))
                unbiasedness_rows.append(_unbiasedness_row(
                    candidate_common, scope="pure", role="candidate", width_label=w_label,
                    metrics=result["metrics"], is_default=is_def,
                ))
                unbiasedness_rows.append(_unbiasedness_row(
                    candidate_common, scope="e2e", role="candidate", width_label=w_label,
                    metrics=result["quant_metrics"], is_default=is_def,
                ))
                unbiasedness_binned_rows.extend(_unbiasedness_binned_rows(
                    candidate_common, scope="pure", role="candidate", width_label=w_label,
                    binned_metrics=result["binned"], is_default=is_def,
                ))
                unbiasedness_binned_rows.extend(_unbiasedness_binned_rows(
                    candidate_common, scope="e2e", role="candidate", width_label=w_label,
                    binned_metrics=result["quant_binned"], is_default=is_def,
                ))

            if config.save_results:
                if config.save_outputs_npz:
                    prefix = safe_key(case)
                    measured = apply_writeback(selected["output"], config.writeback_format)
                    arrays.update({
                        f"{prefix}_writeback_format": np.array(config.writeback_format),
                        f"{prefix}_X_fp8_codes": prepared["a"],
                        f"{prefix}_Y_fp8_codes": prepared["b"],
                        f"{prefix}_X_scales": prepared["sa"],
                        f"{prefix}_Y_scales": prepared["sb"],
                        f"{prefix}_fp8_format": np.array(fp8_format),
                        f"{prefix}_R0": R0,
                        f"{prefix}_R_quant": R,
                        f"{prefix}_R": R,
                        f"{prefix}_B": baseline["output"],
                        f"{prefix}_output": selected["output"],
                        f"{prefix}_error_vs_R": measured - context.reference,
                        f"{prefix}_error_vs_R0": measured - quant_context.reference,
                    })
                    if config.writeback_format != "none":
                        arrays.update({
                            f"{prefix}_measured_output": measured,
                            f"{prefix}_measured_R": context.reference,
                            f"{prefix}_measured_R0": quant_context.reference,
                            f"{prefix}_measured_B": base_out64,
                        })
                    if config.save_all_outputs:
                        arrays[f"{prefix}_PNone_output"] = baseline["output"]
                        for arch, result in candidate_results:
                            tag = safe_key(arch.width_label())
                            arrays[f"{prefix}_P{tag}_output"] = result["output"]
                write_csv(destination / "summary.csv", summary_rows)
                write_json(destination / "summary.json", summary_json)
                write_csv(destination / "error_contributions.csv", contributions)
                write_csv(destination / "error_contributions_quant.csv", contributions_quant)
                write_csv(destination / "error_binned_contributions.csv", binned_contributions)
                write_csv(destination / "error_binned_contributions_quant.csv", binned_contributions_quant)
                write_csv(destination / "unbiasedness_summary.csv", unbiasedness_rows)
                write_csv(destination / "unbiasedness_binned.csv", unbiasedness_binned_rows)
                write_json(destination / "error_contributions.json", contributions)
                if sweep_rows:
                    write_csv(destination / "bit_sweep.csv", sweep_rows)

        choices = [s["selection"]["err_mean"] for s in sweep_summary]
        common_width = max(choices) if choices and all(P is not None for P in choices) else None
        if config.save_results:
            if config.save_outputs_npz and arrays:
                save_npz(destination / "outputs.npz", **arrays)
            if sweep_summary:
                write_json(destination / "bit_sweep_summary.json", {
                    "scheme": arch_default.scheme,
                    "cases": sweep_summary,
                    "baseline_rounding": baseline_rounding,
                    "common_mae_frac_bits": common_width,
                    "qualification_scope": "Only the remaining scanned points are certified, not unscanned widths",
                })
                if config.make_plot:
                    from mxfp8_unified_plots import plot_sweeps
                    plot_sweeps(sweep_rows, sweep_summary, config, destination)
            if config.make_plot and config.mode == "full":
                from mxfp8_unified_plots import plot_contributions
                plot_contributions(contributions, config, destination)
            write_json(destination / "experiment.json", {
                **experiment_info,
                "status": "complete",
                "elapsed_seconds": time.perf_counter() - started,
                "phase_order": ["debug"] if config.mode == "debug" else ["default_and_baseline"] + (["sweep"] if config.full_bit_sweep else []),
            })
            print(f"Saved: {destination}", flush=True)

        return {
            "scheme": arch_default.scheme,
            "output_dir": destination,
            "summary": summary_json,
            "sweep": sweep_summary,
            "common_mae_frac_bits": common_width,
            "debug": debug,
            "contributions": contributions,
            "contributions_quant": contributions_quant,
            "binned_contributions": binned_contributions,
            "binned_contributions_quant": binned_contributions_quant,
            "unbiasedness": unbiasedness_rows,
            "unbiasedness_binned": unbiasedness_binned_rows,
        }
