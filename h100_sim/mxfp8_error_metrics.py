# -*- coding: utf-8 -*-
"""一次按 R 准备 ULP、relative floor 和 KL 桶；所有路径复用。"""
from __future__ import annotations

import numpy as np

METRICS = ("err_mean", "err_max", "err_p99", "err_rmse", "ulp_mean", "ulp_mean_geom",
           "ulp_max", "rel_mean", "rel_mean_geom", "rel_max", "kl_bits")
NRMSE_METRICS = ("nrmse_rms", "nrmse_std", "nrmse_range")
UNBIASEDNESS_METRICS = (
    "bias_mean",
    "bias_std",
    "bias_rmse_ratio",
    "bias_rms_ratio",
    "bias_t_stat",
    "bias_mse_share_pct",
    "bias_crit_steps",
    "signed_bias_mean",
    "signed_bias_rmse_ratio",
    "signed_bias_t_stat",
    "signed_bias_crit_steps",
    "scale_bias",
    "signed_rel_bias",
    "sign_flip_pct",
    "zeroed_pct",
    "same_sign_amplified_pct",
    "same_sign_shrunk_pct",
    "same_sign_equal_pct",
    "n_ref_zero_nonzero_out",
    "cosine_angle_deg",
)
BINNED_METRICS = ("err_mean", "rel_mean", "rel_max", "err_rmse")
BINNED_UNBIASEDNESS_METRICS = (
    "bias_mean",
    "bias_rmse_ratio",
    "bias_t_stat",
    "signed_bias_mean",
    "signed_bias_rmse_ratio",
    "signed_rel_bias",
    "scale_bias",
    "sign_flip_pct",
    "zeroed_pct",
    "same_sign_amplified_pct",
    "same_sign_shrunk_pct",
    "same_sign_equal_pct",
    "n_ref_zero_nonzero_out",
)
REFERENCE_DTYPES = ("fp64", "fp32")
DEFAULT_REFERENCE_DTYPE = "fp64"
WRITEBACK_FORMATS = ("none", "fp32", "bf16", "fp32_then_bf16")
BIN_MODES = ("quantile", "rms_ratio")
DEFAULT_BIN_MODE = "quantile"
DEFAULT_QUANTILE_EDGES = (1.0, 5.0, 10.0, 25.0, 50.0, 90.0)
DEFAULT_RMS_RATIO_EDGES = (1e-6, 1e-4, 1e-2, 1e-1, 1.0)
COUNTS = ("n_valid", "n_ulp_zero", "n_rel_zero", "n_ref_zero", "n_ref_zero_mismatch",
          "n_ref_floor_covered")
LABELS = {"err_mean": "MAE", "err_max": "Top 1% mean absolute error",
          "err_p99": "Bottom 99% mean absolute error", "err_rmse": "RMSE",
          "ulp_mean": "Mean ULP error", "ulp_mean_geom": "Positive ULP geometric mean",
          "ulp_max": "Maximum ULP error", "rel_mean": "Mean relative error",
          "rel_mean_geom": "Positive relative geometric mean", "rel_max": "Maximum relative error",
          "kl_bits": "KL divergence (bits)", "nrmse_rms": "NRMSE (RMS)",
          "nrmse_std": "NRMSE (std)", "nrmse_range": "NRMSE (range)",
          "bias_mean": "Mean bias E[Δ]", "bias_std": "Error std(Δ)",
          "bias_rmse_ratio": "Bias / RMSE", "bias_rms_ratio": "Bias / RMS(R)",
          "bias_t_stat": "Bias t-stat", "bias_mse_share_pct": "Bias² / MSE (%)",
          "bias_crit_steps": "Bias-dominant steps Var/Bias²",
          "signed_bias_mean": "Sign-aligned bias E[sign(R)·Δ]",
          "signed_bias_rmse_ratio": "Sign-aligned bias / RMSE",
          "signed_bias_t_stat": "Sign-aligned bias t-stat",
          "signed_bias_crit_steps": "Sign-aligned bias-dominant steps",
          "scale_bias": "Projection scale bias (α - 1)",
          "signed_rel_bias": "Sign-aligned relative bias",
          "sign_flip_pct": "Strict opposite-sign rate (%)",
          "zeroed_pct": "Zeroed rate on nonzero ref (%)",
          "same_sign_amplified_pct": "Same-sign amplified rate (%)",
          "same_sign_shrunk_pct": "Same-sign shrunk rate (%)",
          "same_sign_equal_pct": "Same-sign exact-equal rate (%)",
          "n_ref_zero_nonzero_out": "Count(R=0 and Y≠0)",
          "cosine_angle_deg": "Cosine angular error (deg)"}


def canonical_reference_dtype(reference_dtype):
    if reference_dtype in (np.float64, float):
        return "fp64"
    if reference_dtype is np.float32:
        return "fp32"
    if not isinstance(reference_dtype, str):
        raise ValueError(f"reference_dtype 必须为 {REFERENCE_DTYPES}，实际为 {reference_dtype!r}")
    name = reference_dtype.strip().lower()
    if name in ("fp64", "float64", "f8"):
        return "fp64"
    if name in ("fp32", "float32", "f4"):
        return "fp32"
    raise ValueError(f"reference_dtype 必须为 {REFERENCE_DTYPES}，实际为 {reference_dtype!r}")


def compute_reference_matmul(X, Y, *, reference_dtype=DEFAULT_REFERENCE_DTYPE):
    """在执行矩阵乘之前统一确定参考精度（fp64 默认高精度 / fp32 兼容旧复现模式）。"""
    ref_dtype = canonical_reference_dtype(reference_dtype)
    np_dtype = np.float64 if ref_dtype == "fp64" else np.float32
    return (np.asarray(X, dtype=np_dtype) @ np.asarray(Y, dtype=np_dtype)).astype(np_dtype, copy=False)


def canonical_writeback_format(writeback_format):
    fmt = str(writeback_format).strip().lower()
    if fmt not in WRITEBACK_FORMATS:
        raise ValueError(f"writeback_format 必须为 {WRITEBACK_FORMATS}，实际为 {writeback_format!r}")
    return fmt


def apply_writeback(values, writeback_format="none"):
    """按指定路径写回，再用 FP64 载入统计。bf16 直接从原值做一次 RNE。"""
    fmt = canonical_writeback_format(writeback_format)
    arr = np.asarray(values, dtype=np.float64)
    if fmt == "none":
        return arr
    with np.errstate(over="ignore", under="ignore"):
        if fmt in ("fp32", "fp32_then_bf16"):
            arr = arr.astype(np.float32).astype(np.float64)
        if fmt in ("bf16", "fp32_then_bf16"):
            # frexp(x) = m * 2**e，0.5 <= |m| < 1。按 BF16 的 8 位有效数字
            # 缩放到整数网格后只舍入一次。非规格化区间固定使用 2**-133。
            lsb = np.maximum(np.frexp(arr)[1] - 8, -133)
            rounded = np.rint(np.ldexp(arr, -lsb))
            arr = np.ldexp(rounded, lsb)
            if np.any(np.abs(arr) >= 2.0 ** 128):
                raise ValueError(f"{fmt} 写回超出 BF16 有限范围")
    if not np.isfinite(arr).all():
        raise ValueError(f"{fmt} 写回出现 NaN/Inf")
    return np.asarray(arr, dtype=np.float64)


def _format_pct_edge(value):
    val = float(value)
    if val.is_integer():
        return f"{int(val)}%"
    return f"{val:g}%"


def _format_ratio_edge(value):
    val = float(value)
    if val == 0.0:
        return "0"
    if val.is_integer() and 1.0 <= val < 1000.0:
        return str(int(val))
    if val < 1.0:
        exp = int(np.floor(np.log10(val)))
        mant = val / (10.0 ** exp)
        if abs(mant - 1.0) < 1e-9:
            return f"1e{exp}"
    return f"{val:g}"


def validate_bin_config(bin_mode=DEFAULT_BIN_MODE, quantile_edges=DEFAULT_QUANTILE_EDGES,
                        rms_ratio_edges=DEFAULT_RMS_RATIO_EDGES):
    mode = str(bin_mode).strip().lower()
    if mode not in BIN_MODES:
        raise ValueError(f"bin_mode 必须为 {BIN_MODES} 之一，实际为 {bin_mode!r}")
    q_edges = tuple(float(x) for x in quantile_edges)
    if not q_edges or any((not np.isfinite(x)) or x <= 0.0 or x >= 100.0 for x in q_edges):
        raise ValueError(f"bin_quantile_edges 必须为 (0, 100) 内非空有限数，实际为 {quantile_edges!r}")
    if any(a >= b for a, b in zip(q_edges, q_edges[1:])):
        raise ValueError(f"bin_quantile_edges 必须严格递增，实际为 {quantile_edges!r}")
    r_edges = tuple(float(x) for x in rms_ratio_edges)
    if not r_edges or any((not np.isfinite(x)) or x <= 0.0 for x in r_edges):
        raise ValueError(f"bin_rms_ratio_edges 必须为非空正有限数，实际为 {rms_ratio_edges!r}")
    if any(a >= b for a, b in zip(r_edges, r_edges[1:])):
        raise ValueError(f"bin_rms_ratio_edges 必须严格递增，实际为 {rms_ratio_edges!r}")
    return mode, q_edges, r_edges


def build_magnitude_bins(reference, rms, *, bin_mode=DEFAULT_BIN_MODE,
                         quantile_edges=DEFAULT_QUANTILE_EDGES,
                         rms_ratio_edges=DEFAULT_RMS_RATIO_EDGES):
    """按参考真值绝对值 |r| 划分不相交且全覆盖的分段索引（支持方式 C 分位数与方式 A RMS 比例）。"""
    mode, q_edges, r_edges = validate_bin_config(bin_mode, quantile_edges, rms_ratio_edges)
    mag = np.abs(np.asarray(reference, dtype=np.float64)).ravel()
    n_total = int(mag.size)
    max_mag = float(mag.max()) if n_total else 0.0
    idx_dtype = np.int32 if n_total < (1 << 31) else np.int64

    specs = []
    if mode == "quantile":
        thresholds = [float(np.percentile(mag, q)) for q in q_edges]
        bin_idx = np.where(mag == 0.0, 0, np.searchsorted(thresholds, mag, side="right"))
        n_bins = len(q_edges) + 1
        pct_bounds = [0.0, *q_edges, 100.0]
        val_bounds = [0.0, *thresholds, max_mag]
        indices = []
        for b in range(n_bins):
            idx = np.flatnonzero(bin_idx == b).astype(idx_dtype)
            indices.append(idx)
            right_br = "]" if b == n_bins - 1 else ")"
            label = f"[{_format_pct_edge(pct_bounds[b])}, {_format_pct_edge(pct_bounds[b + 1])}{right_br}"
            n_bin = int(idx.size)
            specs.append({
                "bin_mode": mode,
                "bin_index": b,
                "bin_label": label,
                "bin_lo": float(val_bounds[b]),
                "bin_hi": float(val_bounds[b + 1]),
                "n_bin": n_bin,
                "n_total": n_total,
                "element_pct": 100.0 * n_bin / n_total if n_total else 0.0,
            })
        return specs, indices

    # mode == "rms_ratio" (方式 A)
    rms_val = float(rms)
    scaled = [e * rms_val for e in r_edges]
    if rms_val == 0.0:
        bin_idx = np.zeros(n_total, dtype=np.intp)
    else:
        bin_idx = np.where(mag == 0.0, 0, 1 + np.searchsorted(scaled, mag, side="right"))
    n_bins = len(r_edges) + 2
    ratio_strs = [_format_ratio_edge(e) for e in r_edges]
    indices = []
    for b in range(n_bins):
        idx = np.flatnonzero(bin_idx == b).astype(idx_dtype)
        indices.append(idx)
        if b == 0:
            label = "=0"
            lo, hi = 0.0, 0.0
        elif b == 1:
            label = f"(0, {ratio_strs[0]}×RMS)"
            lo, hi = 0.0, scaled[0]
        elif b == n_bins - 1:
            label = f"[{ratio_strs[-1]}, +∞)×RMS"
            lo, hi = scaled[-1], None
        else:
            label = f"[{ratio_strs[b - 2]}, {ratio_strs[b - 1]})×RMS"
            lo, hi = scaled[b - 2], scaled[b - 1]
        n_bin = int(idx.size)
        specs.append({
            "bin_mode": mode,
            "bin_index": b,
            "bin_label": label,
            "bin_lo": float(lo),
            "bin_hi": None if hi is None else float(hi),
            "n_bin": n_bin,
            "n_total": n_total,
            "element_pct": 100.0 * n_bin / n_total if n_total else 0.0,
        })
    return specs, indices


def absolute_error_summary(error):
    absolute = np.abs(np.asarray(error, dtype=np.float64)).ravel()
    if not absolute.size or not np.isfinite(absolute).all():
        raise ValueError("误差必须是非空有限数组")
    t = (absolute.size + 99) // 100
    k = absolute.size - t
    ordered = np.partition(absolute, k) if k else absolute
    return {"err_mean": float(absolute.mean()), "err_max": float(ordered[k:].mean()),
            "err_p99": float(ordered[:k].mean()) if k else None,
            "err_rmse": float(np.sqrt(np.mean(absolute * absolute))),
            "abs_max": float(absolute.max()), "abs_percentile99": float(np.percentile(absolute, 99))}


def positive_geometric_mean(values):
    positive = np.asarray(values, dtype=np.float64)
    positive = positive[positive > 0]
    return float(np.exp(np.log(positive).mean())) if positive.size else None


def fit_kl_edges(reference):
    mag = np.abs(np.asarray(reference, dtype=np.float64)).ravel()
    q90, maximum = float(np.percentile(mag, 90)), float(mag.max())
    if maximum == 0:
        finite_positive = np.empty(0)
    elif q90 == 0:
        smallest = float(mag[mag > 0].min())
        finite_positive = np.geomspace(smallest, maximum, 65)[:-1]
    else:
        body = np.linspace(0, q90, 65)[1:]
        tail = np.geomspace(q90, maximum, 65)[1:-1] if maximum > q90 else np.empty(0)
        finite_positive = np.concatenate((body, tail))
    finite_positive = np.unique(finite_positive[finite_positive > 0])
    edges = np.concatenate(([-np.inf], -finite_positive[::-1], [0.0], finite_positive, [np.inf]))
    return edges, q90


def _safe_norm(arr_flat):
    if not arr_flat.size:
        return 0.0
    scale = float(np.max(np.abs(arr_flat)))
    if scale == 0.0:
        return 0.0
    scaled = arr_flat / scale
    return scale * float(np.sqrt(np.dot(scaled, scaled)))


def compute_unbiasedness_stats(output, reference, *, rel_denominator=None, include_global_only=True):
    """计算误差 Δ = output - reference 的无偏性、向零收缩偏置与方向偏移统计（全 float64）。"""
    out_flat = np.asarray(output, dtype=np.float64).ravel()
    ref_flat = np.asarray(reference, dtype=np.float64).ravel()
    if out_flat.shape != ref_flat.shape:
        raise ValueError(f"output {out_flat.shape} 与 reference {ref_flat.shape} 形状不同")
    n = int(ref_flat.size)
    if n == 0:
        keys = UNBIASEDNESS_METRICS if include_global_only else BINNED_UNBIASEDNESS_METRICS
        return {k: None for k in keys}

    err = out_flat - ref_flat
    bias_mean = float(err.mean())
    centered = err - bias_mean
    err_scale = float(np.max(np.abs(err)))
    if err_scale > 0.0:
        e_s = err / err_scale
        c_s = centered / err_scale
        mse = (err_scale * err_scale) * float(np.mean(e_s * e_s))
        rmse = err_scale * float(np.sqrt(np.mean(e_s * e_s)))
        var = (err_scale * err_scale) * float(np.mean(c_s * c_s))
        bias_std = err_scale * float(np.sqrt(np.mean(c_s * c_s)))
    else:
        mse = 0.0
        rmse = 0.0
        var = 0.0
        bias_std = 0.0

    ref_scale = float(np.max(np.abs(ref_flat)))
    if ref_scale > 0.0:
        r_s = ref_flat / ref_scale
        ref_rms = ref_scale * float(np.sqrt(np.mean(r_s * r_s)))
    else:
        r_s = None
        ref_rms = 0.0

    bias_rmse_ratio = 0.0 if rmse == 0.0 else float(bias_mean / rmse)
    bias_rms_ratio = (0.0 if bias_mean == 0.0 else None) if ref_rms == 0.0 else float(bias_mean / ref_rms)
    if bias_std > 0.0:
        bias_t_stat = float(bias_mean / (bias_std / np.sqrt(n)))
    elif bias_mean == 0.0:
        bias_t_stat = 0.0
    else:
        bias_t_stat = None
    bias_mse_share_pct = 0.0 if mse == 0.0 else float(100.0 * (bias_mean * bias_mean) / mse)
    bias_crit_steps = float(var / (bias_mean * bias_mean)) if bias_mean != 0.0 else None

    # 符号对齐偏置与五类符号/幅值状态（在 R != 0 元素上计算，避免置零混入异号或全 0 行稀释信号）
    n_ref_zero_nonzero_out = int(np.count_nonzero((ref_flat == 0.0) & (out_flat != 0.0)))
    nz_mask = ref_flat != 0.0
    n_nz = int(np.count_nonzero(nz_mask))
    if n_nz > 0:
        ref_nz = ref_flat[nz_mask]
        out_nz = out_flat[nz_mask]
        err_nz = err[nz_mask]
        signed_err = np.where(ref_nz > 0.0, err_nz, -err_nz)
        signed_bias_mean = float(signed_err.mean())
        s_centered = signed_err - signed_bias_mean
        se_scale = float(np.max(np.abs(signed_err)))
        if se_scale > 0.0:
            se_s = signed_err / se_scale
            sc_s = s_centered / se_scale
            signed_rmse = se_scale * float(np.sqrt(np.mean(se_s * se_s)))
            signed_var = (se_scale * se_scale) * float(np.mean(sc_s * sc_s))
            signed_std = se_scale * float(np.sqrt(np.mean(sc_s * sc_s)))
        else:
            signed_rmse = 0.0
            signed_var = 0.0
            signed_std = 0.0
        signed_bias_rmse_ratio = 0.0 if signed_rmse == 0.0 else float(signed_bias_mean / signed_rmse)
        if signed_std > 0.0:
            signed_bias_t_stat = float(signed_bias_mean / (signed_std / np.sqrt(n_nz)))
        elif signed_bias_mean == 0.0:
            signed_bias_t_stat = 0.0
        else:
            signed_bias_t_stat = None
        signed_bias_crit_steps = float(signed_var / (signed_bias_mean * signed_bias_mean)) if signed_bias_mean != 0.0 else None

        if rel_denominator is not None:
            denom_nz = np.asarray(rel_denominator, dtype=np.float64).ravel()[nz_mask]
        else:
            rel_floor = max(1e-6 * ref_rms, 1e-30)
            denom_nz = np.maximum(np.abs(ref_nz), rel_floor)
        signed_rel_bias = float(np.mean(signed_err / denom_nz))

        # 严格异号、置零、同号放大、同号缩小、同号相等（五类在 R != 0 上互斥且完备，合计 100%）
        ref_pos = ref_nz > 0.0
        out_zero = out_nz == 0.0
        out_pos = out_nz > 0.0
        out_neg = out_nz < 0.0
        strict_flip = (ref_pos & out_neg) | ((~ref_pos) & out_pos)
        same_sign = (ref_pos & out_pos) | ((~ref_pos) & out_neg)
        abs_out_nz = np.abs(out_nz)
        abs_ref_nz = np.abs(ref_nz)
        inv_n_nz = 100.0 / n_nz
        sign_flip_pct = float(np.count_nonzero(strict_flip) * inv_n_nz)
        zeroed_pct = float(np.count_nonzero(out_zero) * inv_n_nz)
        same_sign_amplified_pct = float(np.count_nonzero(same_sign & (abs_out_nz > abs_ref_nz)) * inv_n_nz)
        same_sign_shrunk_pct = float(np.count_nonzero(same_sign & (abs_out_nz < abs_ref_nz)) * inv_n_nz)
        same_sign_equal_pct = float(np.count_nonzero(same_sign & (abs_out_nz == abs_ref_nz)) * inv_n_nz)
    else:
        signed_bias_mean = None
        signed_bias_rmse_ratio = None
        signed_bias_t_stat = None
        signed_bias_crit_steps = None
        signed_rel_bias = None
        sign_flip_pct = None
        zeroed_pct = None
        same_sign_amplified_pct = None
        same_sign_shrunk_pct = None
        same_sign_equal_pct = None

    # 投影比例偏差 β_scale = <Δ, R> / ||R||_2^2 = α - 1，以及高精度夹角（抗 1-cos 抵消）
    if r_s is not None:
        r_norm2 = float(np.dot(r_s, r_s))
        e_scaled_by_r = err / ref_scale
        scale_bias = float(np.dot(e_scaled_by_r, r_s) / r_norm2)
        if include_global_only:
            if np.any(out_flat != 0.0):
                perp = e_scaled_by_r - scale_bias * r_s
                perp_norm = _safe_norm(perp)
                r_norm = float(np.sqrt(r_norm2))
                par_proj = (1.0 + scale_bias) * r_norm
                cosine_angle_deg = float(np.degrees(np.arctan2(perp_norm, par_proj)))
            else:
                cosine_angle_deg = None
    else:
        scale_bias = None
        cosine_angle_deg = None

    if not include_global_only:
        return {
            "bias_mean": bias_mean,
            "bias_rmse_ratio": bias_rmse_ratio,
            "bias_t_stat": bias_t_stat,
            "signed_bias_mean": signed_bias_mean,
            "signed_bias_rmse_ratio": signed_bias_rmse_ratio,
            "signed_rel_bias": signed_rel_bias,
            "scale_bias": scale_bias,
            "sign_flip_pct": sign_flip_pct,
            "zeroed_pct": zeroed_pct,
            "same_sign_amplified_pct": same_sign_amplified_pct,
            "same_sign_shrunk_pct": same_sign_shrunk_pct,
            "same_sign_equal_pct": same_sign_equal_pct,
            "n_ref_zero_nonzero_out": n_ref_zero_nonzero_out,
        }

    return {
        "bias_mean": bias_mean,
        "bias_std": bias_std,
        "bias_rmse_ratio": bias_rmse_ratio,
        "bias_rms_ratio": bias_rms_ratio,
        "bias_t_stat": bias_t_stat,
        "bias_mse_share_pct": bias_mse_share_pct,
        "bias_crit_steps": bias_crit_steps,
        "signed_bias_mean": signed_bias_mean,
        "signed_bias_rmse_ratio": signed_bias_rmse_ratio,
        "signed_bias_t_stat": signed_bias_t_stat,
        "signed_bias_crit_steps": signed_bias_crit_steps,
        "scale_bias": scale_bias,
        "signed_rel_bias": signed_rel_bias,
        "sign_flip_pct": sign_flip_pct,
        "zeroed_pct": zeroed_pct,
        "same_sign_amplified_pct": same_sign_amplified_pct,
        "same_sign_shrunk_pct": same_sign_shrunk_pct,
        "same_sign_equal_pct": same_sign_equal_pct,
        "n_ref_zero_nonzero_out": n_ref_zero_nonzero_out,
        "cosine_angle_deg": cosine_angle_deg,
    }


class MetricContext:
    def __init__(self, reference, *, ulp_format="bf16", case="case",
                 reference_kind=None,
                 writeback_format="none",
                 bin_mode=DEFAULT_BIN_MODE,
                 bin_quantile_edges=DEFAULT_QUANTILE_EDGES,
                 bin_rms_ratio_edges=DEFAULT_RMS_RATIO_EDGES,
                 bin_reference=None,
                 bin_reference_kind=None,
                 prebuilt_mag_bins=None, prepare_bins=True):
        self.case = case
        wb = canonical_writeback_format(writeback_format)
        self.writeback_format = wb
        ref_arr = np.asarray(reference, dtype=np.float64)
        if not ref_arr.size or not np.isfinite(ref_arr).all():
            raise ValueError(f"{case}: R 包含 NaN/Inf 或为空")
        self.reference = apply_writeback(ref_arr, wb) if wb != "none" else ref_arr
        if ulp_format.lower() not in ("bf16", "fp32"):
            raise ValueError("ULP_FORMAT 必须为 bf16 或 fp32")
        self.ulp_format = ulp_format.lower()
        self.reference_kind = reference_kind or f"dequantized_{DEFAULT_REFERENCE_DTYPE}_matmul"
        self.bin_mode, self.bin_quantile_edges, self.bin_rms_ratio_edges = validate_bin_config(
            bin_mode, bin_quantile_edges, bin_rms_ratio_edges
        )
        mag = np.abs(self.reference)
        scale = float(mag.max())
        rms = scale * float(np.sqrt(np.mean((self.reference / scale) ** 2))) if scale else 0.0
        self.ref_rms = rms
        self.rel_floor = max(1e-6 * rms, 1e-30)
        self.rel_denominator = np.maximum(mag, self.rel_floor)
        fraction_bits = 7 if self.ulp_format == "bf16" else 23
        _, e = np.frexp(mag)
        normal_e = np.where(mag > 0, e - 1, -126)
        self.ulp_grid = np.ldexp(np.ones(mag.shape), np.maximum(normal_e, -126) - fraction_bits)
        self.edges, self.q90 = fit_kl_edges(self.reference)
        self.ref_counts = np.histogram(self.reference.ravel(), bins=self.edges)[0]
        self.n_bins = len(self.edges) - 1
        self.probability = (self.ref_counts + 0.5) / (self.reference.size + 0.5 * self.n_bins)
        self.n_ref_floor_covered = int(np.count_nonzero(mag < self.rel_floor))
        ref_flat = self.reference.ravel()
        ref_mean = float(ref_flat.mean())
        if scale:
            scaled_centered = (ref_flat - ref_mean) / scale
            self.ref_std = scale * float(np.sqrt(np.mean(scaled_centered * scaled_centered)))
        else:
            self.ref_std = 0.0
        self.ref_range = float(ref_flat.max() - ref_flat.min())

        if not prepare_bins:
            self.mag_bin_specs, self.mag_bin_indices = [], []
            self.bin_reference_kind = "disabled"
        elif prebuilt_mag_bins is not None:
            specs, indices = prebuilt_mag_bins
            total_indexed = sum(int(idx.size) for idx in indices)
            if total_indexed != self.reference.size:
                raise ValueError(
                    f"{case}: prebuilt_mag_bins 元素总数 {total_indexed} 与 R 元素数 {self.reference.size} 不一致"
                )
            self.mag_bin_specs = [dict(s) for s in specs]
            self.mag_bin_indices = list(indices)
            self.bin_reference_kind = bin_reference_kind or f"unquantized_input_{DEFAULT_REFERENCE_DTYPE}_matmul"
        elif bin_reference is not None:
            bin_ref = np.asarray(bin_reference, dtype=np.float64)
            if bin_ref.shape != self.reference.shape:
                raise ValueError(f"{case}: bin_reference {bin_ref.shape} 与 R {self.reference.shape} 形状不同")
            if not bin_ref.size or not np.isfinite(bin_ref).all():
                raise ValueError(f"{case}: bin_reference 包含 NaN/Inf 或为空")
            b_mag = np.abs(bin_ref)
            b_scale = float(b_mag.max())
            b_rms = b_scale * float(np.sqrt(np.mean((bin_ref / b_scale) ** 2))) if b_scale else 0.0
            self.mag_bin_specs, self.mag_bin_indices = build_magnitude_bins(
                bin_ref, b_rms,
                bin_mode=self.bin_mode,
                quantile_edges=self.bin_quantile_edges,
                rms_ratio_edges=self.bin_rms_ratio_edges,
            )
            self.bin_reference_kind = bin_reference_kind or f"unquantized_input_{DEFAULT_REFERENCE_DTYPE}_matmul"
        else:
            self.mag_bin_specs, self.mag_bin_indices = build_magnitude_bins(
                self.reference, self.ref_rms,
                bin_mode=self.bin_mode,
                quantile_edges=self.bin_quantile_edges,
                rms_ratio_edges=self.bin_rms_ratio_edges,
            )
            self.bin_reference_kind = bin_reference_kind or "self_reference"

    def metadata(self):
        return {"reference_kind": self.reference_kind, "statistics_dtype": "float64",
                "writeback_format": self.writeback_format,
                "ulp_format": self.ulp_format, "ulp_grid_rule": "FP64 magnitude exponent; BF16 P7/FP32 P23; normal min E=-126",
                "relative_floor": self.rel_floor, "n_ref_floor_covered": self.n_ref_floor_covered,
                "n_ref_zero": int(np.count_nonzero(self.reference == 0)),
                "kl_abs_reference_quantile90": self.q90, "kl_bucket_count": self.n_bins,
                "kl_edges": ["-inf" if x == -np.inf else "inf" if x == np.inf else float(x) for x in self.edges],
                "kl_interval_rule": "left-closed, right-open; final interval right-closed; zero uses interval starting at zero",
                "kl_smoothing_per_bucket": 0.5, "geometric_mean_rule": "strictly positive errors only; empty -> null",
                "err_max_definition": "ceil(L/100) largest absolute errors mean",
                "err_p99_definition": "remaining L-ceil(L/100) smallest absolute errors mean; empty -> null",
                "nrmse_rms_definition": "RMSE / RMS(r) = ||y - r||_2 / ||r||_2; RMS(r)=0 -> null",
                "nrmse_std_definition": "RMSE / std(r) (population std, ddof=0); std(r)=0 -> null",
                "nrmse_range_definition": "RMSE / (max(r) - min(r)); range(r)=0 -> null",
                "magnitude_bin_mode": self.bin_mode,
                "magnitude_bin_reference_kind": self.bin_reference_kind,
                "magnitude_bin_count": len(self.mag_bin_specs),
                "magnitude_bins": self.mag_bin_specs}

    def nrmse_metrics(self, err_rmse):
        """基于 RMSE 与参考真值尺度计算三种标准 NRMSE（分母为 0 时返回 None）。"""
        return {
            "nrmse_rms": float(err_rmse / self.ref_rms) if self.ref_rms > 0.0 else None,
            "nrmse_std": float(err_rmse / self.ref_std) if self.ref_std > 0.0 else None,
            "nrmse_range": float(err_rmse / self.ref_range) if self.ref_range > 0.0 else None,
        }

    def _prepare_output(self, output):
        arr = np.asarray(output, dtype=np.float64)
        if arr.shape != self.reference.shape:
            raise ValueError(f"{self.case}: output {arr.shape} 与 R {self.reference.shape} 形状不同")
        if not np.isfinite(arr).all():
            raise ValueError(f"{self.case}: output 在 {np.argwhere(~np.isfinite(arr))[0].tolist()} 为 NaN/Inf")
        if self.writeback_format != "none":
            arr = apply_writeback(arr, self.writeback_format)
            if not np.isfinite(arr).all():
                raise ValueError(f"{self.case}: output 经 {self.writeback_format} 写回后出现 NaN/Inf")
        return arr

    def evaluate_binned(self, output):
        """按预设绝对值分段（多方案统一为原始高精度真值 |R0|）计算各段 MAE/MERE/MARE/RMSE、全局贡献占比及无偏性指标。"""
        output = self._prepare_output(output)
        out_flat = output.ravel()
        ref_flat = self.reference.ravel()
        denom_flat = self.rel_denominator.ravel()
        abs_flat = np.abs(out_flat - ref_flat)
        rel_flat = abs_flat / denom_flat
        global_abs_sum = float(abs_flat.sum())
        global_rel_sum = float(rel_flat.sum())

        binned = []
        for spec, idx in zip(self.mag_bin_specs, self.mag_bin_indices):
            n_bin = spec["n_bin"]
            if n_bin == 0:
                binned.append({
                    **spec,
                    "bin_reference_kind": self.bin_reference_kind,
                    "err_mean": None,
                    "rel_mean": None,
                    "rel_max": None,
                    "err_rmse": None,
                    "global_mae_share_pct": None,
                    "global_mere_share_pct": None,
                    **{k: None for k in BINNED_UNBIASEDNESS_METRICS},
                })
                continue
            a_b = abs_flat[idx]
            r_b = rel_flat[idx]
            bin_abs_sum = float(a_b.sum())
            bin_rel_sum = float(r_b.sum())
            unbiased = compute_unbiasedness_stats(
                out_flat[idx],
                ref_flat[idx],
                rel_denominator=denom_flat[idx],
                include_global_only=False,
            )
            binned.append({
                **spec,
                "bin_reference_kind": self.bin_reference_kind,
                "err_mean": bin_abs_sum / n_bin,
                "rel_mean": bin_rel_sum / n_bin,
                "rel_max": float(r_b.max()),
                "err_rmse": float(np.sqrt(np.mean(a_b * a_b))),
                "global_mae_share_pct": (100.0 * bin_abs_sum / global_abs_sum) if global_abs_sum > 0.0 else None,
                "global_mere_share_pct": (100.0 * bin_rel_sum / global_rel_sum) if global_rel_sum > 0.0 else None,
                **unbiased,
            })
        return binned

    def evaluate_report_metrics(self, output, *, include_unbiasedness=True):
        """报表核心误差指标，可选附加无偏性与方向统计。"""
        output = self._prepare_output(output)
        error = output - self.reference
        absolute = np.abs(error)
        relative = absolute / self.rel_denominator
        out_counts = np.histogram(output.ravel(), bins=self.edges)[0]
        q = (out_counts + 0.5) / (output.size + 0.5 * self.n_bins)
        kl = float(np.sum(self.probability * np.log2(self.probability / q)))
        if kl < -1e-12:
            raise ArithmeticError(f"{self.case}: KL 出现显著负值 {kl}")
        err_rmse = float(np.sqrt(np.mean(absolute * absolute)))
        result = {
            "err_mean": float(absolute.mean()),
            "rel_mean": float(relative.mean()),
            "rel_max": float(relative.max()),
            "err_rmse": err_rmse,
            "kl_bits": max(kl, 0.0),
        }
        result.update(self.nrmse_metrics(err_rmse))
        if include_unbiasedness:
            result.update(compute_unbiasedness_stats(output, self.reference, rel_denominator=self.rel_denominator))
        return result

    def evaluate(self, output):
        output = self._prepare_output(output)
        error = output - self.reference
        absolute = np.abs(error)
        ulp, relative = absolute / self.ulp_grid, absolute / self.rel_denominator
        out_counts = np.histogram(output.ravel(), bins=self.edges)[0]
        q = (out_counts + 0.5) / (output.size + 0.5 * self.n_bins)
        kl = float(np.sum(self.probability * np.log2(self.probability / q)))
        if kl < -1e-12:
            raise ArithmeticError(f"{self.case}: KL 出现显著负值 {kl}")
        result = absolute_error_summary(error)
        result.update(ulp_mean=float(ulp.mean()), ulp_mean_geom=positive_geometric_mean(ulp),
                      ulp_max=float(ulp.max()), rel_mean=float(relative.mean()),
                      rel_mean_geom=positive_geometric_mean(relative), rel_max=float(relative.max()),
                      kl_bits=max(kl, 0.0), n_valid=int(output.size),
                      n_ulp_zero=int(np.count_nonzero(ulp == 0)), n_rel_zero=int(np.count_nonzero(relative == 0)),
                      n_ref_zero=int(np.count_nonzero(self.reference == 0)),
                      n_ref_zero_mismatch=int(np.count_nonzero((self.reference == 0) & (output != 0))),
                      n_ref_floor_covered=self.n_ref_floor_covered)
        result.update(self.nrmse_metrics(result["err_rmse"]))
        result.update(compute_unbiasedness_stats(output, self.reference, rel_denominator=self.rel_denominator))
        return result



def baseline_comparison(value, baseline, margin=0.01):
    if value is None or baseline is None:
        return {"over_baseline": None, "excess_over_baseline_pct": None, "ratio_status": "undefined",
                "within_margin": None}
    within = bool(value <= (1 + margin) * baseline)
    if baseline == 0:
        return {"over_baseline": None, "excess_over_baseline_pct": None,
                "ratio_status": "both_zero" if value == 0 else "positive_over_zero", "within_margin": within}
    return {"over_baseline": float(value / baseline),
            "excess_over_baseline_pct": float(100 * (value / baseline - 1)),
            "ratio_status": "finite", "within_margin": within}
