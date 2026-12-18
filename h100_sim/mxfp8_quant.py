#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v6: FP8 / MXFP8 量化与反量化（支持 Per-Tensor、DeepSeek-V3 Tile、MXFP8 Block32）。

支持三种 scale 粒度：
  1. Per-Tensor FP32：整张二维矩阵共用 1 个 FP32 scale（s = amax / max_fp8），全零矩阵 s = 1。
  2. DeepSeek-V3 Tile（1x128 / 128x1 / 128x128）：支持 FP32 scale（默认）与 E8M0 scale；
     不足整块的边缘支持补 0 对齐。
  3. MXFP8 Block32：沿 K 轴每 32 元素 1 个 E8M0 scale（s = 2**ceil(log2(amax_block / max_fp8))，
     指数裁剪到 [-127, 127]）。全零块编码由 zero_block_scale_mode 选择 0x7F 或 0x00。

元素均采用 RNE（ties-to-even）与有限饱和，支持 E4M3FN 与 E5M2。
"""
from __future__ import annotations
import numpy as np

FP8_MAX_VALUES = {"e4m3": 448.0, "e5m2": 57344.0}
FP8_UNIT_EXPONENTS = {"e4m3": -9, "e5m2": -16}
SCALE_BLOCK_SIZE = 32
DEEPSEEK_TILE_SIZE = 128
ZERO_BLOCK_SCALE_MODES = ("legacy_0x7f", "nvidia_0x00")


def canonical_fp8_format(fp8_format):
    if not isinstance(fp8_format, str):
        raise ValueError("FP8 format must be e4m3 / e4m3fn / e5m2")
    name = fp8_format.lower().replace("float8_", "")
    if name == "e4m3fn":
        name = "e4m3"
    if name not in FP8_MAX_VALUES:
        raise ValueError("FP8 format must be e4m3 / e4m3fn / e5m2")
    return name


def canonical_scale_format(scale_format):
    if not isinstance(scale_format, str):
        raise ValueError("scale_format must be fp32 / e8m0")
    name = scale_format.lower()
    if name == "ue8m0":
        name = "e8m0"
    if name not in ("fp32", "e8m0"):
        raise ValueError("scale_format must be fp32 / e8m0")
    return name


def canonical_zero_block_scale_mode(mode):
    if not isinstance(mode, str):
        raise ValueError(f"zero_block_scale_mode must be one of {ZERO_BLOCK_SCALE_MODES}")
    name = mode.strip().lower()
    if name in ("legacy", "0x7f", "legacy_0x7f"):
        return "legacy_0x7f"
    if name in ("nvidia", "0x00", "nvidia_0x00"):
        return "nvidia_0x00"
    raise ValueError(f"zero_block_scale_mode must be one of {ZERO_BLOCK_SCALE_MODES}, got {mode!r}")


def decode_e4m3_components(bits):
    """Return sign, integer magnitude, exponent; value=sign*magnitude*2**exponent."""
    bits = int(bits) & 0xFF
    sign, exponent, mantissa = (-1 if bits & 0x80 else 1), (bits >> 3) & 15, bits & 7
    if exponent == 0:
        return sign, mantissa, -9
    if exponent == 15 and mantissa == 7:
        return None, None, None
    return sign, 8 + mantissa, exponent - 10


def decode_e5m2_components(bits):
    bits = int(bits) & 0xFF
    sign, exponent, mantissa = (-1 if bits & 0x80 else 1), (bits >> 2) & 31, bits & 3
    if exponent == 0:
        return sign, mantissa, -16
    if exponent == 31:
        return None, None, None  # Inf and NaN are not valid finite simulator inputs.
    return sign, 4 + mantissa, exponent - 17


def decode_fp8_components(bits, fp8_format="e4m3"):
    return (decode_e4m3_components if canonical_fp8_format(fp8_format) == "e4m3"
            else decode_e5m2_components)(bits)


def _make_decode_lut(fp8_format):
    values = np.empty(256, dtype=np.float64)
    for code in range(256):
        sign, magnitude, exponent = decode_fp8_components(code, fp8_format)
        values[code] = np.nan if sign is None else sign * magnitude * 2.0**exponent
    return values


DECODE_LUTS = {fmt: _make_decode_lut(fmt) for fmt in FP8_MAX_VALUES}
E4M3_DECODE_LUT = DECODE_LUTS["e4m3"]
E5M2_DECODE_LUT = DECODE_LUTS["e5m2"]


def quantize_to_fp8_rne(values, fp8_format="e4m3"):
    fmt = canonical_fp8_format(fp8_format)
    x = np.asarray(values, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("FP8 quantization requires finite values")
    positive = DECODE_LUTS[fmt][:127 if fmt == "e4m3" else 124]
    mag = np.minimum(np.abs(x), FP8_MAX_VALUES[fmt])
    hi = np.minimum(np.searchsorted(positive, mag), len(positive) - 1)
    lo = np.maximum(hi - 1, 0)
    d_hi, d_lo = positive[hi] - mag, mag - positive[lo]
    take_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
    code = np.where(take_hi, hi, lo).astype(np.uint8)
    return code | (np.signbit(x).astype(np.uint8) << 7)


def quantize_to_e4m3_rne(values):
    return quantize_to_fp8_rne(values, "e4m3")


def quantize_to_e5m2_rne(values):
    return quantize_to_fp8_rne(values, "e5m2")


def decode_fp8_values(fp8_codes, fp8_format="e4m3", out_dtype=np.float64):
    fmt = canonical_fp8_format(fp8_format)
    codes = np.asarray(fp8_codes)
    if not np.issubdtype(codes.dtype, np.integer) or np.any((codes < 0) | (codes > 255)):
        raise ValueError("FP8 codes must be integers in 0..255")
    values = DECODE_LUTS[fmt][codes]
    if not np.isfinite(values).all():
        raise ValueError(f"{fmt}: Inf/NaN codes are not supported")
    return values.astype(out_dtype)


def decode_e8m0_exponents(scale_codes):
    codes = np.asarray(scale_codes)
    if (not np.issubdtype(codes.dtype, np.integer)
            or np.any((codes < 0) | (codes >= 255))):
        raise ValueError("E8M0 scale 编码必须是 0..254 的整数，255 是 NaN")
    return codes.astype(np.int16) - 127


def _compute_e8m0_scale_exp(max_abs, fp8_max, *, zero_block_scale_mode="legacy_0x7f"):
    zmode = canonical_zero_block_scale_mode(zero_block_scale_mode)
    max_abs = np.asarray(max_abs, dtype=np.float64)
    required_scale = max_abs / float(fp8_max)
    fraction, exponent = np.frexp(required_scale)
    already_power_of_two = fraction == 0.5
    ceil_exp = exponent - already_power_of_two
    limited_exp = np.clip(ceil_exp, -127, 127)
    zero_exp = -127 if zmode == "nvidia_0x00" else 0
    return np.where(max_abs == 0, zero_exp, limited_exp).astype(np.int16)


def _compute_fp32_scale(max_abs, fp8_max):
    max_abs = np.asarray(max_abs, dtype=np.float64)
    minimum = float(np.nextafter(np.float32(0), np.float32(1)))
    with np.errstate(over="ignore"):
        scaled = np.maximum(max_abs / float(fp8_max), minimum).astype(np.float32)
    result = np.where(max_abs == 0, np.float32(1.0), scaled).astype(np.float32)
    if not np.all(np.isfinite(result)) or np.any(result <= 0):
        raise ValueError("FP32 scale must be positive and finite")
    return result


def pad_matrix_zeros(matrix, *, row_align=1, col_align=1):
    """在底部和右侧补 0.0 对齐到 (row_align, col_align) 的倍数。"""
    m = np.asarray(matrix, dtype=np.float32)
    if m.ndim != 2 or not m.size:
        raise ValueError("pad_matrix_zeros requires a nonempty 2-D matrix")
    if row_align <= 0 or col_align <= 0:
        raise ValueError("row_align and col_align must be positive integers")
    rows, cols = m.shape
    pad_rows = (-rows) % row_align
    pad_cols = (-cols) % col_align
    if pad_rows == 0 and pad_cols == 0:
        return m, (rows, cols)
    padded = np.zeros((rows + pad_rows, cols + pad_cols), dtype=np.float32)
    padded[:rows, :cols] = m
    return padded, (rows, cols)


def validate_tensor_scale(scale):
    array = np.asarray(scale)
    if array.ndim != 0 or array.dtype.kind not in "fiu":
        raise ValueError("Tensor scale must be one positive finite FP32 scalar")
    with np.errstate(over="ignore"):
        result = np.float32(array)
    if not np.isfinite(result) or result <= 0:
        raise ValueError("Tensor scale must be one positive finite FP32 scalar")
    return result


def quantize_bf16_to_fp8_tensor(matrix, fp8_format="e4m3"):
    """Quantize the whole 2-D input with one FP32 scale."""
    fmt = canonical_fp8_format(fp8_format)
    m = np.asarray(matrix, dtype=np.float32)
    if m.ndim != 2 or not m.size or not np.isfinite(m).all():
        raise ValueError("Tensor FP8 quantization requires a nonempty finite 2-D matrix")
    amax = float(np.max(np.abs(m)))
    if amax == 0:
        scale = np.float32(1)
    else:
        # A positive FP32 subnormal scale is used if amax/max_fp8 underflows FP32.
        minimum = float(np.nextafter(np.float32(0), np.float32(1)))
        scale = np.float32(max(amax / FP8_MAX_VALUES[fmt], minimum))
    normalized = m.astype(np.float64) / float(scale)
    return quantize_to_fp8_rne(normalized, fmt), scale


def dequantize_fp8_tensor(fp8_codes, tensor_scale, fp8_format="e4m3", out_dtype=np.float64):
    scale = validate_tensor_scale(tensor_scale)
    return (decode_fp8_values(fp8_codes, fp8_format) * float(scale)).astype(out_dtype)


def _validate_mxfp8_layout(matrix, axis, group_size):
    if matrix.ndim != 2 or matrix.size == 0 or axis not in (0, 1):
        raise ValueError("输入须为非空二维矩阵，axis 为 0 或 1")
    if group_size != SCALE_BLOCK_SIZE or matrix.shape[axis] % SCALE_BLOCK_SIZE:
        raise ValueError("MXFP8 scale 块固定为 32，沿 K 的长度必须是 32 的倍数")


def quantize_bf16_to_mxfp8(matrix, axis, group_size=SCALE_BLOCK_SIZE, *,
                           fp8_format="e4m3", zero_block_scale_mode="legacy_0x7f"):
    """MXFP8 量化：返回 (fp8_codes, scale_codes)。A[M,K] 用 axis=1，B[K,N] 用 axis=0。"""
    fmt = canonical_fp8_format(fp8_format)
    zmode = canonical_zero_block_scale_mode(zero_block_scale_mode)
    m = np.asarray(matrix, dtype=np.float32)
    _validate_mxfp8_layout(m, axis, group_size)
    if not np.all(np.isfinite(m)):
        raise ValueError("MXFP8 量化输入必须全部为有限值")
    rows = m if axis == 1 else m.T
    row_count, K = rows.shape
    block_count = K // SCALE_BLOCK_SIZE
    groups = rows.reshape(row_count, block_count, SCALE_BLOCK_SIZE)
    block_max_abs = np.max(np.abs(groups), axis=-1).astype(np.float64)
    scale_exp = _compute_e8m0_scale_exp(block_max_abs, FP8_MAX_VALUES[fmt], zero_block_scale_mode=zmode)
    scale_codes = (scale_exp + 127).astype(np.uint8)
    normalized = np.ldexp(groups.astype(np.float64), -scale_exp[:, :, None])
    grouped_fp8_codes = quantize_to_fp8_rne(normalized, fmt)
    fp8_codes = grouped_fp8_codes.reshape(row_count, K)
    if axis == 0:
        return fp8_codes.T.copy(), scale_codes.T.copy()
    return fp8_codes, scale_codes


def dequantize_mxfp8(fp8_codes, scale_codes, axis,
                     group_size=SCALE_BLOCK_SIZE, *, fp8_format="e4m3", out_dtype=np.float64):
    codes = np.asarray(fp8_codes)
    _validate_mxfp8_layout(codes, axis, group_size)
    values = decode_fp8_values(codes, fp8_format)
    scale_exp = decode_e8m0_exponents(scale_codes)
    expected = list(codes.shape)
    expected[axis] //= SCALE_BLOCK_SIZE
    if scale_exp.shape != tuple(expected):
        raise ValueError(f"scale_codes 形状应为 {tuple(expected)}，实际为 {scale_exp.shape}")
    expanded = np.repeat(scale_exp, SCALE_BLOCK_SIZE, axis=axis)
    return np.ldexp(values, expanded).astype(out_dtype)


def deepseek_case_tile_shapes(case, tile_k=DEEPSEEK_TILE_SIZE):
    """DeepSeek-V3 各矩阵乘的左右操作数 scale 块形状 ((a_bm, a_bn), (b_bm, b_bn))。

    A*W : A[M,K] 按 1x128，W[K,N] 按 128x128
    W*dA: W[M,K] 按 128x128，dA^T[K,N] 按 128x1（即原 dA 按 1x128）
    dA*A: dA^T[M,K] 按 1x128，A[K,N] 按 128x1（均沿 K 维 128 分组）
    """
    if tile_k <= 0 or tile_k % SCALE_BLOCK_SIZE:
        raise ValueError("tile_k must be a positive multiple of 32")
    if case == "A*W":
        return (1, tile_k), (tile_k, DEEPSEEK_TILE_SIZE)
    if case == "W*dA":
        return (DEEPSEEK_TILE_SIZE, tile_k), (tile_k, 1)
    if case == "dA*A":
        return (1, tile_k), (tile_k, 1)
    raise ValueError(f"Unknown case for DeepSeek-V3 tile shapes: {case!r}")


def tile_scales_to_fp32(scales, *, scale_format="fp32"):
    sfmt = canonical_scale_format(scale_format)
    arr = np.asarray(scales)
    if sfmt == "e8m0":
        return np.ldexp(1.0, decode_e8m0_exponents(arr)).astype(np.float32)
    arr_f32 = arr.astype(np.float32, copy=False)
    if not np.all(np.isfinite(arr_f32)) or np.any(arr_f32 <= 0):
        raise ValueError("FP32 tile scales must be positive finite values")
    return arr_f32


def quantize_bf16_to_fp8_tile(matrix, block_m, block_n, *, fp8_format="e4m3",
                              scale_format="fp32", zero_block_scale_mode="legacy_0x7f"):
    """按 (block_m, block_n) 网格做 FP8 量化，支持 fp32 / e8m0 两种 scale 格式。

    输入矩阵须先补 0 对齐到 (block_m, block_n) 的整数倍。
    返回 (fp8_codes[M,N], scales[M//block_m, N//block_n])。
    """
    fmt = canonical_fp8_format(fp8_format)
    sfmt = canonical_scale_format(scale_format)
    zmode = canonical_zero_block_scale_mode(zero_block_scale_mode)
    m = np.asarray(matrix, dtype=np.float32)
    if m.ndim != 2 or not m.size or not np.all(np.isfinite(m)):
        raise ValueError("Tile FP8 quantization requires a nonempty finite 2-D matrix")
    if block_m <= 0 or block_n <= 0 or m.shape[0] % block_m or m.shape[1] % block_n:
        raise ValueError(
            f"矩阵形状 {m.shape} 须为 tile 大小 ({block_m}, {block_n}) 的整数倍（请先补 0 对齐）"
        )
    bm_count, bn_count = m.shape[0] // block_m, m.shape[1] // block_n
    blocks = m.reshape(bm_count, block_m, bn_count, block_n)
    block_max_abs = np.max(np.abs(blocks), axis=(1, 3)).astype(np.float64)
    if sfmt == "fp32":
        scales = _compute_fp32_scale(block_max_abs, FP8_MAX_VALUES[fmt])
        normalized = blocks.astype(np.float64) / scales[:, None, :, None].astype(np.float64)
    else:
        scale_exp = _compute_e8m0_scale_exp(block_max_abs, FP8_MAX_VALUES[fmt], zero_block_scale_mode=zmode)
        scales = (scale_exp + 127).astype(np.uint8)
        normalized = np.ldexp(blocks.astype(np.float64), -scale_exp[:, None, :, None])
    fp8_codes = quantize_to_fp8_rne(normalized, fmt).reshape(m.shape)
    return fp8_codes, scales


def dequantize_fp8_tile(fp8_codes, scales, block_m, block_n, *,
                        fp8_format="e4m3", scale_format="fp32", out_dtype=np.float64):
    fmt = canonical_fp8_format(fp8_format)
    sfmt = canonical_scale_format(scale_format)
    codes = np.asarray(fp8_codes)
    if codes.ndim != 2 or codes.size == 0 or codes.shape[0] % block_m or codes.shape[1] % block_n:
        raise ValueError(f"fp8_codes 形状 {codes.shape} 与 tile ({block_m}, {block_n}) 不匹配")
    expected_scale_shape = (codes.shape[0] // block_m, codes.shape[1] // block_n)
    scale_arr = np.asarray(scales)
    if scale_arr.shape != expected_scale_shape:
        raise ValueError(f"tile scales 形状应为 {expected_scale_shape}，实际为 {scale_arr.shape}")
    values = decode_fp8_values(codes, fmt)
    if sfmt == "fp32":
        s_f32 = tile_scales_to_fp32(scale_arr, scale_format="fp32")
        expanded = np.repeat(np.repeat(s_f32.astype(np.float64), block_m, axis=0), block_n, axis=1)
        return (values * expanded).astype(out_dtype)
    scale_exp = decode_e8m0_exponents(scale_arr)
    expanded = np.repeat(np.repeat(scale_exp, block_m, axis=0), block_n, axis=1)
    return np.ldexp(values, expanded).astype(out_dtype)
