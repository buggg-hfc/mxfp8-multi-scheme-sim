# -*- coding: utf-8 -*-
"""v6: 统一多方案硬件微架构仿真（H100 Tensor FP8 / DeepSeek-V3 Tile FP8 / DeepSeek-V3 A5 / A5 MXFP8 / A6 MXFP8 / B200 MXFP8）。

六套方案：
  1. h100_tensor_fp8:
       Per-Tensor FP32 scale；32 乘积 + 旧 FP22 C 一次 33 路对阶 RTZ 到 S2P{P} -> S8P{P} -> FP22；
       所有 K 块累加结束后一次性乘回 sa * sb。
  2. deepseek_v3_fp8:
       W 为 128x128、A/dA 沿 K 为 1x128（默认 FP32 scale，可切 E8M0）；
       每个 128-tile（4 个 32 项块）内 C_tile 从 0 起用 H100 FP22（位宽 P）累加 4 轮；
       128-tile 之间乘回 sa_tile * sb_tile 后用标准 IEEE-754 FP32 累加。
  3. deepseek_v3_a5:
       量化与分块完全沿用 DeepSeek-V3（W 为 128x128、A/dA 沿 K 为 1x128，默认 FP32 scale 可切 E8M0）；
       每个 128-tile（4 个 32 项块）内 C_tile 从 0 起用 A5 三级微架构 FP32（默认 I18_G23_C23）累加 4 轮；
       128-tile 之间乘回 sa_tile * sb_tile 后用标准 IEEE-754 FP32 累加。
  4. a5_mxfp8:
       MXFP8（E4M3FN + 每 32 个 K 元素 1 个 E8M0 scale）；
       A5 三级微架构：S2P6 -> S1P7（并入 E8M0 指数）-> 16 项组内 RTZ (intra) -> 2 组间 RTZ (inter)
       -> 加旧 FP32 C (c_align / c_rounding) -> FP32 RNE 回写；采用行分块 + int64 快速路径，
       并保留 Python 任意精度整数回退，与原版 A5 mxfp8_arch_sim.py 逐 bit 一致。
  5. a6_mxfp8:
       E4M3FN + E8M0，8 组 × 4 个 S2P6，四轮顺序累加，默认 I16_G24_C27。
  6. b200_mxfp8:
       MXFP8（E4M3FN + 每 32 个 K 元素 1 个 E8M0 scale）；
       B200 统一 33 路对阶：32 乘积（并入 E8M0 指数）+ 旧 FP32 C 对阶 RTZ 到 S2P{P} -> S8P{P} -> FP32。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

from mxfp8_quant import (
    DEEPSEEK_TILE_SIZE,
    FP8_UNIT_EXPONENTS,
    SCALE_BLOCK_SIZE,
    canonical_fp8_format,
    canonical_scale_format,
    canonical_zero_block_scale_mode,
    decode_e8m0_exponents,
    decode_fp8_values,
    tile_scales_to_fp32,
    validate_tensor_scale,
)
from mxfp8_unified_numeric import (
    INPUT_LUTS,
    _bit_length,
    _decode_c,
    _decode_c_fp32,
    _shift_rne,
    _shift_rz,
    _strip_zeros,
    _to_fp22,
    _to_fp32,
    round_integer_to_fp22,
    round_integer_to_fp32,
    shift_magnitude,
)

BLOCK_K = 32
A5_GROUP_SIZE = 16
_ZERO_EXP = -10000

THREE_STAGE_SCHEMES = ("a5_mxfp8", "deepseek_v3_a5", "a6_mxfp8")
MXFP8_SCHEMES = ("a5_mxfp8", "a6_mxfp8", "b200_mxfp8")

SCHEMES = (
    "h100_tensor_fp8",
    "deepseek_v3_fp8",
    "deepseek_v3_a5",
    *MXFP8_SCHEMES,
)


def format_a5_width_label(intra, inter, c_align):
    if intra is None and inter is None and c_align is None:
        return "exact"
    part = lambda v: "exact" if v is None else str(v)
    return f"I{part(intra)}_G{part(inter)}_C{part(c_align)}"


def scheme_display_info(config: ArchConfig, fp8_format: str, case: str | None = None) -> dict[str, str]:
    fmt_upper = canonical_fp8_format(fp8_format).upper()
    if config.scheme == "h100_tensor_fp8":
        return {
            "scheme": config.scheme,
            "format_label": f"FP8({fmt_upper}) + FP22",
            "scale_granularity_label": "Per-Tensor (FP32)",
            "scaling_mode": "per_tensor_fp32",
            "scale_format": "fp32",
            "accumulator_format": "FP22_E8M13",
            "inter_tile_accumulator": "none",
            "scale_restore_position": "after_all_K_blocks",
            "alignment_mode": "unified32_preserve",
        }
    if config.scheme in ("deepseek_v3_fp8", "deepseek_v3_a5"):
        sfmt = canonical_scale_format(config.scale_format)
        sfmt_upper = sfmt.upper()
        tk = config.tile_k
        if case == "A*W":
            gran_label = f"A:1x{tk}, W:{tk}x128 ({sfmt_upper})"
        elif case == "W*dA":
            gran_label = f"W:128x{tk}, dA:1x{tk} ({sfmt_upper})"
        elif case == "dA*A":
            gran_label = f"dA:1x{tk}, A:1x{tk} ({sfmt_upper})"
        else:
            gran_label = f"W:128x{tk}, A/dA:1x{tk} ({sfmt_upper})"
        if config.scheme == "deepseek_v3_fp8":
            return {
                "scheme": config.scheme,
                "format_label": f"FP8({fmt_upper}) + FP22({tk}-tile)/FP32",
                "scale_granularity_label": gran_label,
                "scaling_mode": f"deepseek_v3_tile{tk}_{sfmt}",
                "scale_format": sfmt,
                "accumulator_format": f"FP22_E8M13_tile{tk}_FP32_inter",
                "inter_tile_accumulator": "FP32",
                "scale_restore_position": f"per_{tk}_tile_fp32_acc",
                "alignment_mode": f"unified32_preserve_tile{tk}",
            }
        return {
            "scheme": config.scheme,
            "format_label": f"FP8({fmt_upper}) + A5-FP32({tk}-tile)/FP32",
            "scale_granularity_label": gran_label,
            "scaling_mode": f"deepseek_v3_tile{tk}_{sfmt}",
            "scale_format": sfmt,
            "accumulator_format": f"A5_FP32_tile{tk}_FP32_inter",
            "inter_tile_accumulator": "FP32",
            "scale_restore_position": f"per_{tk}_tile_fp32_acc",
            "alignment_mode": f"a5_3stage_{config.group_alignment}_tile{tk}",
        }
    if config.scheme in ("a5_mxfp8", "a6_mxfp8"):
        a6 = config.scheme == "a6_mxfp8"
        if a6:
            _check_a6(config, fp8_format)
        name = "A6" if a6 else "A5"
        return {
            "scheme": config.scheme,
            "format_label": f"MXFP8({fmt_upper}) + FP32 ({name})",
            "scale_granularity_label": "Per-Block32 (E8M0)",
            "scaling_mode": "mxfp8_block32_e8m0",
            "scale_format": "e8m0",
            "accumulator_format": "FP32",
            "inter_tile_accumulator": "FP32",
            "scale_restore_position": "in_block32_exponent",
            "alignment_mode": "a6_8x4_sequential4_preserve" if a6 else f"a5_3stage_{config.group_alignment}",
        }
    if config.scheme == "b200_mxfp8":
        return {
            "scheme": config.scheme,
            "format_label": f"MXFP8({fmt_upper}) + FP32 (B200)",
            "scale_granularity_label": "Per-Block32 (E8M0)",
            "scaling_mode": "mxfp8_block32_e8m0",
            "scale_format": "e8m0",
            "accumulator_format": "FP32",
            "inter_tile_accumulator": "FP32",
            "scale_restore_position": "in_block32_exponent",
            "alignment_mode": "unified32_preserve",
        }
    raise ValueError(f"Unsupported scheme: {config.scheme!r}")


@dataclass(frozen=True)
class ArchConfig:
    # None 表示精确对阶，须与未指定位宽的情况区分。
    align_frac_bits: int | None | Literal["auto"] = "auto"
    zero_participates_in_alignment: bool = True
    include_zero_in_c_alignment: bool = False
    fp22_rounding: str = "rne"
    # 多方案扩展字段（默认值 100% 兼容旧版 h100_tensor_fp8）
    scheme: str = "h100_tensor_fp8"
    scale_format: str = "auto"
    tile_k: int = DEEPSEEK_TILE_SIZE
    fp32_rounding: str = "rne"
    zero_block_scale_mode: str = "legacy_0x7f"
    # 三级对阶。auto 按架构选默认值，显式 None 始终表示精确对阶。
    intra_frac_bits: int | None | Literal["auto"] = "auto"
    inter_frac_bits: int | None | Literal["auto"] = "auto"
    c_align_frac_bits: int | None | Literal["auto"] = "auto"
    group_alignment: str = "preserve"
    c_rounding: str = "align_rtz_then_rne"
    c_base_exp_offset: int | None = None  # None 兼容旧口径（align_then_rne 用 -5，其余用 0）；显式整数独立控制 c_base = c_E + offset
    zero_participates_in_intra_alignment: bool = True
    zero_participates_in_group_alignment: bool = True
    bypass_c_when_partial_zero: bool = True

    def __post_init__(self):
        if self.scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}, got {self.scheme!r}")
        defaults = (16, 24, 27) if self.scheme == "a6_mxfp8" else (18, 23, 23)
        for name, width in zip(("intra_frac_bits", "inter_frac_bits", "c_align_frac_bits"), defaults):
            if getattr(self, name) == "auto":
                object.__setattr__(self, name, width)
        if self.align_frac_bits == "auto":
            object.__setattr__(self, "align_frac_bits", 25 if self.scheme == "b200_mxfp8" else 13)
        if self.scale_format == "auto":
            object.__setattr__(self, "scale_format", "e8m0" if self.scheme in MXFP8_SCHEMES else "fp32")
        for name in ("align_frac_bits", "intra_frac_bits", "inter_frac_bits", "c_align_frac_bits"):
            val = getattr(self, name)
            if val is not None and (isinstance(val, bool) or not isinstance(val, int) or not 0 <= val <= 40):
                raise ValueError(f"{name} must be None (exact) or an integer in 0..40")
        for name in (
            "zero_participates_in_alignment",
            "include_zero_in_c_alignment",
            "zero_participates_in_intra_alignment",
            "zero_participates_in_group_alignment",
            "bypass_c_when_partial_zero",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be bool")
        if self.scheme == "a6_mxfp8":
            if self.group_alignment != "preserve" or self.c_base_exp_offset not in (None, 0) or self.fp32_rounding != "rne":
                raise ValueError("A6 requires preserve, unshifted C exponent, and FP32 RNE")
            # 原 A6 的一个开关同时控制四项组和四轮选阶。
            object.__setattr__(self, "zero_participates_in_intra_alignment",
                               self.zero_participates_in_group_alignment)
        if self.fp22_rounding not in ("rne", "rz"):
            raise ValueError("fp22_rounding must be rne / rz")
        if self.fp32_rounding not in ("rne", "rz"):
            raise ValueError("fp32_rounding must be rne / rz")
        sfmt = canonical_scale_format(self.scale_format)
        object.__setattr__(self, "scale_format", sfmt)
        zmode = canonical_zero_block_scale_mode(self.zero_block_scale_mode)
        object.__setattr__(self, "zero_block_scale_mode", zmode)
        if self.scheme == "h100_tensor_fp8" and sfmt != "fp32":
            raise ValueError("h100_tensor_fp8 requires scale_format='fp32'")
        if self.scheme in MXFP8_SCHEMES and sfmt != "e8m0":
            raise ValueError(f"{self.scheme} requires scale_format='e8m0'")
        if isinstance(self.tile_k, bool) or not isinstance(self.tile_k, int) or self.tile_k <= 0 or self.tile_k % BLOCK_K:
            raise ValueError("tile_k must be a positive multiple of 32")
        if self.group_alignment not in ("preserve", "normalize"):
            raise ValueError("group_alignment must be preserve / normalize")
        if self.c_rounding not in ("single_rne", "align_then_rne", "align_rtz_then_rne"):
            raise ValueError("c_rounding must be single_rne / align_then_rne / align_rtz_then_rne")
        if self.c_base_exp_offset is not None and (
            isinstance(self.c_base_exp_offset, bool)
            or not isinstance(self.c_base_exp_offset, int)
            or not -32 <= self.c_base_exp_offset <= 32
        ):
            raise ValueError("c_base_exp_offset must be None or an integer in -32..32")

    def effective_c_base_exp_offset(self) -> int:
        if self.scheme == "a6_mxfp8":
            return 0
        if self.c_base_exp_offset is not None:
            return int(self.c_base_exp_offset)
        return -5 if self.c_rounding == "align_then_rne" else 0

    def width_label(self):
        if self.scheme in THREE_STAGE_SCHEMES:
            return format_a5_width_label(self.intra_frac_bits, self.inter_frac_bits, self.c_align_frac_bits)
        return self.align_frac_bits


def default_h100_config(**overrides) -> ArchConfig:
    params = dict(
        scheme="h100_tensor_fp8",
        scale_format="fp32",
        align_frac_bits=13,
        zero_participates_in_alignment=True,
        include_zero_in_c_alignment=False,
        fp22_rounding="rne",
    )
    params.update(overrides)
    return ArchConfig(**params)


def default_deepseek_v3_config(**overrides) -> ArchConfig:
    params = dict(
        scheme="deepseek_v3_fp8",
        scale_format="fp32",
        tile_k=DEEPSEEK_TILE_SIZE,
        align_frac_bits=13,
        zero_participates_in_alignment=True,
        include_zero_in_c_alignment=False,
        fp22_rounding="rne",
    )
    params.update(overrides)
    return ArchConfig(**params)


def default_deepseek_v3_a5_config(**overrides) -> ArchConfig:
    params = dict(
        scheme="deepseek_v3_a5",
        scale_format="fp32",
        tile_k=DEEPSEEK_TILE_SIZE,
        intra_frac_bits=18,
        inter_frac_bits=23,
        c_align_frac_bits=23,
        group_alignment="preserve",
        c_rounding="align_rtz_then_rne",
        c_base_exp_offset=None,
        zero_participates_in_intra_alignment=True,
        zero_participates_in_group_alignment=True,
        bypass_c_when_partial_zero=True,
        include_zero_in_c_alignment=False,
    )
    params.update(overrides)
    return ArchConfig(**params)


def default_a5_config(**overrides) -> ArchConfig:
    params = dict(
        scheme="a5_mxfp8",
        scale_format="e8m0",
        zero_block_scale_mode="legacy_0x7f",
        intra_frac_bits=18,
        inter_frac_bits=23,
        c_align_frac_bits=23,
        group_alignment="preserve",
        c_rounding="align_rtz_then_rne",
        c_base_exp_offset=None,
        zero_participates_in_intra_alignment=True,
        zero_participates_in_group_alignment=True,
        bypass_c_when_partial_zero=True,
        include_zero_in_c_alignment=False,
    )
    params.update(overrides)
    return ArchConfig(**params)


def default_a6_config(**overrides) -> ArchConfig:
    """A6 实验入口的默认值。两个实验脚本均关闭零 C 选阶。"""
    return ArchConfig(scheme="a6_mxfp8", **overrides)


def default_b200_config(**overrides) -> ArchConfig:
    params = dict(
        scheme="b200_mxfp8",
        scale_format="e8m0",
        zero_block_scale_mode="legacy_0x7f",
        align_frac_bits=25,
        zero_participates_in_alignment=True,
        include_zero_in_c_alignment=False,
        fp32_rounding="rne",
    )
    params.update(overrides)
    return ArchConfig(**params)


def default_arch_config(scheme: str = "h100_tensor_fp8", **overrides) -> ArchConfig:
    """按方案返回与正式实验一致的统一默认 ArchConfig（支持显式覆盖任意字段）。"""
    factories = {
        "h100_tensor_fp8": default_h100_config,
        "deepseek_v3_fp8": default_deepseek_v3_config,
        "deepseek_v3_a5": default_deepseek_v3_a5_config,
        "a5_mxfp8": default_a5_config,
        "a6_mxfp8": default_a6_config,
        "b200_mxfp8": default_b200_config,
    }
    if scheme not in factories:
        raise ValueError(f"scheme must be one of {SCHEMES}, got {scheme!r}")
    return factories[scheme](**overrides)


def _exact_block_dot(a_units, b_units):
    """Exact 32-term (or 16-term) dot. E5M2 can exceed int64, so split into 16-bit limbs."""
    a_max = int(np.max(np.abs(a_units))) if a_units.size else 0
    b_max = int(np.max(np.abs(b_units))) if b_units.size else 0
    width = a_max.bit_length() + b_max.bit_length() + int(a_units.shape[1]).bit_length()
    if width <= 61:
        return a_units @ b_units
    a_mag, b_mag = np.abs(a_units), np.abs(b_units)
    a_sign, b_sign = np.where(a_units < 0, -1, 1), np.where(b_units < 0, -1, 1)
    a_lo, a_hi = (a_mag & 65535) * a_sign, (a_mag >> 16) * a_sign
    b_lo, b_hi = (b_mag & 65535) * b_sign, (b_mag >> 16) * b_sign
    low = a_lo @ b_lo
    cross = (a_lo @ b_hi) + (a_hi @ b_lo)
    high = a_hi @ b_hi
    return low.astype(object) + cross.astype(object) * (1 << 16) + high.astype(object) * (1 << 32)


def _add_exact_c(partial_M, partial_lsb, C_bits, *, rounding="rne"):
    """Exactly add a block sum and old FP22, using arbitrary integers when needed."""
    partial, p_lsb, bits = np.broadcast_arrays(
        np.asarray(partial_M),
        np.asarray(partial_lsb, dtype=np.int64),
        np.asarray(C_bits, dtype=np.uint32),
    )
    C, c_lsb, _ = _decode_c(bits)
    partial, p_lsb = _strip_zeros(partial, p_lsb)
    C, c_lsb = _strip_zeros(C, c_lsb)
    grid = np.minimum(np.where(partial != 0, p_lsb, 10000), np.where(C != 0, c_lsb, 10000))
    grid = np.where(grid == 10000, 0, grid)
    p_shift, c_shift = p_lsb - grid, c_lsb - grid
    p_width = np.where(partial != 0, _bit_length(np.abs(partial)) + p_shift, 0)
    c_width = np.where(C != 0, _bit_length(np.abs(C)) + c_shift, 0)
    safe = (partial.dtype != object) & (np.maximum(p_width, c_width) <= 61)
    result = np.empty(bits.shape, dtype=np.uint32)
    if np.any(safe):
        total = (_shift_rz(np.asarray(partial[safe], dtype=np.int64), p_shift[safe])
                 + _shift_rz(C[safe], c_shift[safe]))
        result[safe] = _to_fp22(total, grid[safe], rounding=rounding)
    for index in np.flatnonzero(~safe):
        p, c = int(partial.flat[index]), int(C.flat[index])
        total = (p << int(p_shift.flat[index]) if p else 0) + (c << int(c_shift.flat[index]) if c else 0)
        result.flat[index] = round_integer_to_fp22(total, int(grid.flat[index]), rounding=rounding).view(np.uint32)
    return result


def _add_exact_c_fp32(partial_M, partial_lsb, C_bits, *, rounding="rne"):
    """Exactly add a block sum and old FP32 C, using arbitrary integers when needed."""
    partial, p_lsb, bits = np.broadcast_arrays(
        np.asarray(partial_M),
        np.asarray(partial_lsb, dtype=np.int64),
        np.asarray(C_bits, dtype=np.uint32),
    )
    C, c_lsb, _ = _decode_c_fp32(bits)
    partial, p_lsb = _strip_zeros(partial, p_lsb)
    C, c_lsb = _strip_zeros(C, c_lsb)
    grid = np.minimum(np.where(partial != 0, p_lsb, 10000), np.where(C != 0, c_lsb, 10000))
    grid = np.where(grid == 10000, 0, grid)
    p_shift, c_shift = p_lsb - grid, c_lsb - grid
    p_width = np.where(partial != 0, _bit_length(np.abs(partial)) + p_shift, 0)
    c_width = np.where(C != 0, _bit_length(np.abs(C)) + c_shift, 0)
    safe = (partial.dtype != object) & (np.maximum(p_width, c_width) <= 61)
    result = np.empty(bits.shape, dtype=np.uint32)
    if np.any(safe):
        total = (_shift_rz(np.asarray(partial[safe], dtype=np.int64), p_shift[safe])
                 + _shift_rz(C[safe], c_shift[safe]))
        result[safe] = _to_fp32(total, grid[safe], rounding=rounding)
    for index in np.flatnonzero(~safe):
        p, c = int(partial.flat[index]), int(C.flat[index])
        total = (p << int(p_shift.flat[index]) if p else 0) + (c << int(c_shift.flat[index]) if c else 0)
        result.flat[index] = round_integer_to_fp32(total, int(grid.flat[index]), rounding=rounding).view(np.uint32)
    return result


def _unified32_fp22_step(a_blk, b_blk, a_m_blk, b_m_blk, a_e_blk, b_e_blk, units, fmt, bits, config):
    """Run one 32-element unified alignment + FP22 writeback step."""
    P = config.align_frac_bits
    if P is None:
        partial = _exact_block_dot(units[a_blk], units[b_blk])
        return _add_exact_c(partial, 2 * FP8_UNIT_EXPONENTS[fmt], bits, rounding=config.fp22_rounding)
    product = a_m_blk[:, :, None] * b_m_blk[None, :, :]
    exponent = a_e_blk[:, :, None] + b_e_blk[None, :, :]
    candidates = (exponent if config.zero_participates_in_alignment
                  else np.where(product != 0, exponent, _ZERO_EXP))
    common_E = np.max(candidates, axis=1)
    C, c_lsb, c_E = _decode_c(bits)
    c_candidate = (c_E if config.include_zero_in_c_alignment
                   else np.where(C != 0, c_E, _ZERO_EXP))
    common_E = np.maximum(common_E, c_candidate)
    common_E = np.where(common_E == _ZERO_EXP, 0, common_E)
    grid = common_E - P
    # Truncate each of the 33 operands BEFORE the exact addition.
    aligned = _shift_rz(product, exponent - 6 - grid[:, None, :])
    aligned_c = _shift_rz(C, c_lsb - grid)
    total = aligned.sum(axis=1, dtype=np.int64) + aligned_c
    if (np.any(np.abs(aligned) >= (1 << (2 + P)))
            or np.any(np.abs(aligned_c) >= (1 << (2 + P)))
            or np.any(np.abs(total) >= (1 << (8 + P)))):
        raise AssertionError("Unified alignment exceeds S2/S8 capacity")
    return _to_fp22(total, grid, rounding=config.fp22_rounding)


def _simulate_matmul_py(A_fp8, A_sc, B_fp8, B_sc, config=None, *,
                        fp8_format="e4m3", restore_scale=True):
    if config is None:
        config = default_h100_config()
    fmt = canonical_fp8_format(fp8_format)
    sa, sb = validate_tensor_scale(A_sc), validate_tensor_scale(B_sc)
    A_fp8, B_fp8 = np.asarray(A_fp8), np.asarray(B_fp8)
    M, K = A_fp8.shape
    N = B_fp8.shape[1]
    m3, exp, units = INPUT_LUTS[fmt]
    a_m, b_m = m3[A_fp8], m3[B_fp8]
    a_e, b_e = exp[A_fp8], exp[B_fp8]
    output_bits = np.empty((M, N), dtype=np.uint32)
    tile_rows = max(1, min(M, 64 * 1024**2 // max(32 * N * 8 * 4, 1)))
    for row_lo in range(0, M, tile_rows):
        row_hi = min(row_lo + tile_rows, M)
        bits = np.zeros((row_hi - row_lo, N), dtype=np.uint32)
        for block in range(K // BLOCK_K):
            lo, hi = block * BLOCK_K, (block + 1) * BLOCK_K
            bits = _unified32_fp22_step(
                A_fp8[row_lo:row_hi, lo:hi], B_fp8[lo:hi, :],
                a_m[row_lo:row_hi, lo:hi], b_m[lo:hi, :],
                a_e[row_lo:row_hi, lo:hi], b_e[lo:hi, :],
                units, fmt, bits, config,
            )
        output_bits[row_lo:row_hi] = bits
    internal = output_bits.view(np.float32)
    return internal.astype(np.float64) * (float(sa) * float(sb)) if restore_scale else internal


def simulate_matmul(A_fp8, A_sc, B_fp8, B_sc, config=None, *,
                    fp8_format="e4m3", restore_scale=True):
    """Scheme 1 (h100_tensor_fp8): A[M,K] @ B[K,N]; one positive FP32 scale per entire input matrix.

    Default return: FP64 restored output = internal_FP22 * float(A_sc)*float(B_sc).
    restore_scale=False returns the internal FP22 values in exact FP32 containers.
    Row tiling never changes K order or the 32-term writeback interval.
    """
    if config is None:
        config = default_h100_config()
    fmt = canonical_fp8_format(fp8_format)
    sa, sb = validate_tensor_scale(A_sc), validate_tensor_scale(B_sc)
    A_fp8, B_fp8 = np.asarray(A_fp8), np.asarray(B_fp8)
    if A_fp8.ndim != 2 or B_fp8.ndim != 2:
        raise ValueError("A/B must be 2-D encoded matrices")
    M, K = A_fp8.shape
    K2, N = B_fp8.shape
    if M <= 0 or N <= 0 or K != K2 or K <= 0 or K % BLOCK_K:
        raise ValueError("A[M,K], B[K,N] must match; K must be a positive multiple of 32")
    decode_fp8_values(A_fp8, fmt)
    decode_fp8_values(B_fp8, fmt)

    from mxfp8_c_accel import load_c_kernel, run_h100_c
    if load_c_kernel() is not None:
        return run_h100_c(A_fp8, sa, B_fp8, sb, config, fmt, restore_scale=restore_scale)
    return _simulate_matmul_py(A_fp8, sa, B_fp8, sb, config, fp8_format=fmt, restore_scale=restore_scale)


def _simulate_deepseek_v3_matmul_py(A_fp8, A_sc, B_fp8, B_sc, a_block_m, b_block_n,
                                    config=None, *,
                                    fp8_format="e4m3", orig_shape=None):
    if config is None:
        config = default_deepseek_v3_config()
    fmt = canonical_fp8_format(fp8_format)
    tile_k = config.tile_k
    A_fp8, B_fp8 = np.asarray(A_fp8), np.asarray(B_fp8)
    M_pad, K_pad = A_fp8.shape
    N_pad = B_fp8.shape[1]
    M_out, N_out = (M_pad, N_pad) if orig_shape is None else orig_shape
    num_k_tiles = K_pad // tile_k
    sa_f32 = tile_scales_to_fp32(A_sc, scale_format=config.scale_format)
    sb_f32 = tile_scales_to_fp32(B_sc, scale_format=config.scale_format)

    m3, exp, units = INPUT_LUTS[fmt]
    a_view = A_fp8[:M_out, :]
    b_view = B_fp8[:, :N_out]
    a_m, b_m = m3[a_view], m3[b_view]
    a_e, b_e = exp[a_view], exp[b_view]
    row_tile_idx = np.arange(M_out, dtype=np.int64) // a_block_m
    col_tile_idx = np.arange(N_out, dtype=np.int64) // b_block_n
    sub_blocks = tile_k // BLOCK_K

    output = np.empty((M_out, N_out), dtype=np.float32)
    tile_rows = max(1, min(M_out, 64 * 1024**2 // max(32 * N_out * 8 * 4, 1)))
    for row_lo in range(0, M_out, tile_rows):
        row_hi = min(row_lo + tile_rows, M_out)
        acc_fp32 = np.zeros((row_hi - row_lo, N_out), dtype=np.float32)
        r_idx = row_tile_idx[row_lo:row_hi]
        for tile_idx in range(num_k_tiles):
            tile_lo = tile_idx * tile_k
            c_tile_bits = np.zeros((row_hi - row_lo, N_out), dtype=np.uint32)
            for sub in range(sub_blocks):
                lo = tile_lo + sub * BLOCK_K
                hi = lo + BLOCK_K
                c_tile_bits = _unified32_fp22_step(
                    a_view[row_lo:row_hi, lo:hi], b_view[lo:hi, :],
                    a_m[row_lo:row_hi, lo:hi], b_m[lo:hi, :],
                    a_e[row_lo:row_hi, lo:hi], b_e[lo:hi, :],
                    units, fmt, c_tile_bits, config,
                )
            c_tile = c_tile_bits.view(np.float32)
            sa_t = sa_f32[r_idx, tile_idx][:, None]
            sb_t = sb_f32[tile_idx, col_tile_idx][None, :]
            tile_scale = np.multiply(sa_t, sb_t, dtype=np.float32)
            scaled_tile = np.multiply(c_tile, tile_scale, dtype=np.float32)
            acc_fp32 = np.add(acc_fp32, scaled_tile, dtype=np.float32)
        output[row_lo:row_hi] = acc_fp32
    return output


def simulate_deepseek_v3_matmul(A_fp8, A_sc, B_fp8, B_sc, a_block_m, b_block_n,
                                config=None, *,
                                fp8_format="e4m3", orig_shape=None):
    """Scheme 2 (deepseek_v3_fp8): 128-tile 内 4x32 FP22 累加，tile 间乘 scale 后用标准 FP32 累加。

    A_fp8[M_pad, K_pad], B_fp8[K_pad, N_pad] 需按 tile 对齐补 0；
    orig_shape=(M_orig, N_orig) 指定有效输出区，不计算多余的 padding 输出行/列。
    返回标准 IEEE-754 FP32 矩阵 [M_orig, N_orig]。
    """
    if config is None:
        config = default_deepseek_v3_config()
    fmt = canonical_fp8_format(fp8_format)
    tile_k = config.tile_k
    A_fp8, B_fp8 = np.asarray(A_fp8), np.asarray(B_fp8)
    if A_fp8.ndim != 2 or B_fp8.ndim != 2:
        raise ValueError("A/B must be 2-D encoded matrices")
    M_pad, K_pad = A_fp8.shape
    K2, N_pad = B_fp8.shape
    if (M_pad <= 0 or N_pad <= 0 or K_pad != K2 or K_pad <= 0
            or K_pad % tile_k or M_pad % a_block_m or N_pad % b_block_n):
        raise ValueError("DeepSeek-V3 inputs must be aligned to tile dimensions")
    M_out, N_out = (M_pad, N_pad) if orig_shape is None else orig_shape
    if not (1 <= M_out <= M_pad and 1 <= N_out <= N_pad):
        raise ValueError(f"orig_shape {(M_out, N_out)} out of padded range {(M_pad, N_pad)}")

    decode_fp8_values(A_fp8[:M_out, :], fmt)
    decode_fp8_values(B_fp8[:, :N_out], fmt)
    num_k_tiles = K_pad // tile_k
    sa_f32 = tile_scales_to_fp32(A_sc, scale_format=config.scale_format)
    sb_f32 = tile_scales_to_fp32(B_sc, scale_format=config.scale_format)
    if sa_f32.shape != (M_pad // a_block_m, num_k_tiles):
        raise ValueError(f"A_sc shape expected {(M_pad // a_block_m, num_k_tiles)}, got {sa_f32.shape}")
    if sb_f32.shape != (num_k_tiles, N_pad // b_block_n):
        raise ValueError(f"B_sc shape expected {(num_k_tiles, N_pad // b_block_n)}, got {sb_f32.shape}")

    from mxfp8_c_accel import load_c_kernel, run_deepseek_v3_c
    if load_c_kernel() is not None:
        return run_deepseek_v3_c(
            A_fp8, A_sc, B_fp8, B_sc, a_block_m, b_block_n, config, fmt, orig_shape=orig_shape
        )
    return _simulate_deepseek_v3_matmul_py(
        A_fp8, A_sc, B_fp8, B_sc, a_block_m, b_block_n, config, fp8_format=fmt, orig_shape=orig_shape
    )


def _grouped_add_aligned_c(partial_M, partial_lsb, partial_e, C_bits, config):
    """A5/A6 Step 3: per-point bypass + align_rtz_then_rne / align_then_rne / single_rne -> FP32 RNE."""
    if config.bypass_c_when_partial_zero:
        active = partial_M != 0
        if not np.any(active):
            return C_bits
        result = C_bits.copy()
        result[active] = _grouped_add_aligned_c_active(
            partial_M[active], partial_lsb[active], partial_e[active], C_bits[active], config
        )
        return result
    return _grouped_add_aligned_c_active(partial_M, partial_lsb, partial_e, C_bits, config)


def _grouped_add_aligned_c_active(partial_M, partial_lsb, partial_e, C_bits, config):
    if config.c_rounding == "single_rne" or config.c_align_frac_bits is None:
        return _add_exact_c_fp32(partial_M, partial_lsb, C_bits, rounding="rne")

    rounding = "rz" if config.c_rounding == "align_rtz_then_rne" else "rne"
    C, c_lsb, c_E = _decode_c_fp32(C_bits)
    c_base = c_E + config.effective_c_base_exp_offset()
    c_base = np.where(C != 0, c_base, 0)
    # A6 原版在允许零 C 选阶且关闭旁路时，也保留零 partial 的携带指数。
    keep_partial_e = config.scheme == "a6_mxfp8" and config.include_zero_in_c_alignment
    common_E = np.maximum(
        np.where((partial_M != 0) | keep_partial_e, partial_e, _ZERO_EXP),
        np.where((C != 0) | config.include_zero_in_c_alignment, c_base, _ZERO_EXP),
    )
    common_E = np.where(common_E == _ZERO_EXP, 0, common_E)
    grid = common_E - config.c_align_frac_bits

    p_shift = partial_lsb - grid
    c_shift = c_lsb - grid
    p_width = np.where(partial_M != 0, _bit_length(np.abs(partial_M)) + np.maximum(p_shift, 0), 0)
    c_width = np.where(C != 0, _bit_length(np.abs(C)) + np.maximum(c_shift, 0), 0)
    safe = (partial_M.dtype != object) & (np.maximum(p_width, c_width) <= 60)

    result = np.empty(C_bits.shape, dtype=np.uint32)
    if np.any(safe):
        shift_fn = _shift_rz if rounding == "rz" else _shift_rne
        aligned_p = shift_fn(np.asarray(partial_M[safe], dtype=np.int64), p_shift[safe])
        aligned_c = shift_fn(C[safe], c_shift[safe])
        result[safe] = _to_fp32(aligned_p + aligned_c, grid[safe], rounding="rne")
    for idx in np.flatnonzero(~safe):
        pm = int(partial_M.flat[idx])
        cm = int(C.flat[idx])
        g = int(grid.flat[idx])
        kp, _ = shift_magnitude(abs(pm), int(p_shift.flat[idx]), rounding)
        kc, _ = shift_magnitude(abs(cm), int(c_shift.flat[idx]), rounding)
        ap = -kp if pm < 0 else kp
        ac = -kc if cm < 0 else kc
        result.flat[idx] = round_integer_to_fp32(ap + ac, g, rounding="rne").view(np.uint32)
    return result


def _a5_group_step1(a_blk, b_blk, a_m_blk, b_m_blk, a_e_blk, b_e_blk, units, fmt, scale_e, config):
    """A5 16-element intra-group step: returns (M, lsb, e_max, has_nonzero_product)."""
    product_s2p6 = a_m_blk[:, :, None] * b_m_blk[None, :, :]
    mag = np.abs(product_s2p6)
    has_nonzero = np.any(mag != 0, axis=1)
    exponent = a_e_blk[:, :, None] + b_e_blk[None, :, :] + scale_e[:, None, :]
    high = mag >= 128
    P7 = np.where(high, mag, mag << 1)
    exponent = exponent + high.astype(np.int64)
    selection = (exponent if config.zero_participates_in_intra_alignment
                 else np.where(mag != 0, exponent, _ZERO_EXP))
    e_max = np.max(selection, axis=1)
    e_max = np.where(e_max == _ZERO_EXP, 0, e_max)

    f0 = config.intra_frac_bits
    if f0 is None:
        exact_m = _exact_block_dot(units[a_blk], units[b_blk])
        exact_lsb = scale_e + 2 * FP8_UNIT_EXPONENTS[fmt]
        return exact_m, exact_lsb, e_max, has_nonzero

    shift = exponent - 7 - e_max[:, None, :] + f0
    signed_p7 = np.where(product_s2p6 < 0, -P7, P7)
    F = _shift_rz(signed_p7, shift)
    total = F.sum(axis=1, dtype=np.int64)
    if np.any(np.abs(F) >= (1 << (1 + f0))) or np.any(np.abs(total) >= (1 << (5 + f0))):
        raise AssertionError("A5 组内数值超出 S1/S5 幅值位宽")
    return total, e_max - f0, e_max, has_nonzero


def _a5_combine_two_groups(M0, lsb0, e0, M1, lsb1, e1, config, *, has_nz0=None, has_nz1=None):
    """A5 Step 2: align two 16-element groups -> (partial_M, partial_lsb, E_max)."""
    if config.group_alignment == "normalize":
        base0 = np.where(M0 != 0, lsb0 + _bit_length(np.abs(M0)) - 1 - 4, e0)
        base1 = np.where(M1 != 0, lsb1 + _bit_length(np.abs(M1)) - 1 - 4, e1)
    else:
        base0, base1 = e0, e1
    include = config.zero_participates_in_group_alignment
    # 仅在半组确实产生有效对阶指数时（含非零乘积，或开启组内零乘积参与）才允许零和组参与组间选阶，
    # 避免关闭组内零乘积选阶时，空 16 项组的哨兵回填值 0 抬高公共指数。
    has_exp0 = True if has_nz0 is None else (has_nz0 | config.zero_participates_in_intra_alignment)
    has_exp1 = True if has_nz1 is None else (has_nz1 | config.zero_participates_in_intra_alignment)
    E_max = np.maximum(
        np.where((M0 != 0) | (include & has_exp0), base0, _ZERO_EXP),
        np.where((M1 != 0) | (include & has_exp1), base1, _ZERO_EXP),
    )
    E_max = np.where(E_max == _ZERO_EXP, 0, E_max)

    f1 = config.inter_frac_bits
    if f1 is None:
        # 精确组间相加
        M0_s, l0 = _strip_zeros(M0, lsb0)
        M1_s, l1 = _strip_zeros(M1, lsb1)
        grid = np.minimum(np.where(M0_s != 0, l0, 10000), np.where(M1_s != 0, l1, 10000))
        grid = np.where(grid == 10000, 0, grid)
        s0, s1 = l0 - grid, l1 - grid
        w0 = np.where(M0_s != 0, _bit_length(np.abs(M0_s)) + s0, 0)
        w1 = np.where(M1_s != 0, _bit_length(np.abs(M1_s)) + s1, 0)
        if M0_s.dtype != object and M1_s.dtype != object and np.all(np.maximum(w0, w1) <= 61):
            total = _shift_rz(M0_s, s0) + _shift_rz(M1_s, s1)
            return total, grid, E_max
        out = np.empty(E_max.shape, dtype=object)
        for idx in range(out.size):
            v0 = int(M0_s.flat[idx])
            v1 = int(M1_s.flat[idx])
            out.flat[idx] = (v0 << int(s0.flat[idx]) if v0 else 0) + (v1 << int(s1.flat[idx]) if v1 else 0)
        return out, grid, E_max

    target_lsb = E_max - f1
    s0, s1 = lsb0 - target_lsb, lsb1 - target_lsb
    if config.intra_frac_bits is not None:
        F0 = _shift_rz(M0, s0)
        F1 = _shift_rz(M1, s1)
        total = F0 + F1
        if (np.any(np.abs(F0) >= (1 << (5 + f1)))
                or np.any(np.abs(F1) >= (1 << (5 + f1)))
                or np.any(np.abs(total) >= (1 << (6 + f1)))):
            raise AssertionError("A5 组间数值超出 S5/S6 幅值位宽")
        return total, target_lsb, E_max

    # 混合精确组内 + 有界组间路径
    w0 = np.where(M0 != 0, _bit_length(np.abs(M0)) + np.maximum(s0, 0), 0)
    w1 = np.where(M1 != 0, _bit_length(np.abs(M1)) + np.maximum(s1, 0), 0)
    if M0.dtype != object and M1.dtype != object and np.all(np.maximum(w0, w1) <= 60):
        return _shift_rz(M0, s0) + _shift_rz(M1, s1), target_lsb, E_max
    out = np.empty(E_max.shape, dtype=object)
    for idx in range(out.size):
        v0, v1 = int(M0.flat[idx]), int(M1.flat[idx])
        k0, _ = shift_magnitude(abs(v0), int(s0.flat[idx]), "rz")
        k1, _ = shift_magnitude(abs(v1), int(s1.flat[idx]), "rz")
        out.flat[idx] = (-k0 if v0 < 0 else k0) + (-k1 if v1 < 0 else k1)
    return out, target_lsb, E_max


def _simulate_a5_matmul_py(A_fp8, A_sc, B_fp8, B_sc, config=None, *,
                           fp8_format="e4m3"):
    if config is None:
        config = default_a5_config()
    fmt = canonical_fp8_format(fp8_format)
    A_fp8, B_fp8 = np.asarray(A_fp8), np.asarray(B_fp8)
    M, K = A_fp8.shape
    N = B_fp8.shape[1]
    A_e, B_e = decode_e8m0_exponents(A_sc), decode_e8m0_exponents(B_sc)

    m3, exp, units = INPUT_LUTS[fmt]
    a_m, b_m = m3[A_fp8], m3[B_fp8]
    a_e, b_e = exp[A_fp8], exp[B_fp8]
    output_bits = np.empty((M, N), dtype=np.uint32)
    tile_rows = max(1, min(M, 64 * 1024**2 // max(16 * N * 8 * 6, 1)))
    all_exact = (
        config.intra_frac_bits is None
        and config.inter_frac_bits is None
        and (config.c_align_frac_bits is None or config.c_rounding == "single_rne")
    )
    for row_lo in range(0, M, tile_rows):
        row_hi = min(row_lo + tile_rows, M)
        bits = np.zeros((row_hi - row_lo, N), dtype=np.uint32)
        for bi in range(K // BLOCK_K):
            lo = bi * BLOCK_K
            mid = lo + A5_GROUP_SIZE
            hi = lo + BLOCK_K
            scale_e = (A_e[row_lo:row_hi, bi, None].astype(np.int64)
                       + B_e[bi, None, :].astype(np.int64))
            if all_exact:
                # 全精确基线快速路径：32 项精确和直接加旧 C 做 FP32 RNE（与 A5 原版完全等价）。
                partial = _exact_block_dot(units[A_fp8[row_lo:row_hi, lo:hi]], units[B_fp8[lo:hi, :]])
                p_lsb = scale_e + 2 * FP8_UNIT_EXPONENTS[fmt]
                if config.bypass_c_when_partial_zero:
                    active = partial != 0
                    if np.any(active):
                        bits[active] = _add_exact_c_fp32(
                            partial[active], p_lsb[active], bits[active], rounding="rne"
                        )
                else:
                    bits = _add_exact_c_fp32(partial, p_lsb, bits, rounding="rne")
                continue

            M0, lsb0, e0, nz0 = _a5_group_step1(
                A_fp8[row_lo:row_hi, lo:mid], B_fp8[lo:mid, :],
                a_m[row_lo:row_hi, lo:mid], b_m[lo:mid, :],
                a_e[row_lo:row_hi, lo:mid], b_e[lo:mid, :],
                units, fmt, scale_e, config,
            )
            M1, lsb1, e1, nz1 = _a5_group_step1(
                A_fp8[row_lo:row_hi, mid:hi], B_fp8[mid:hi, :],
                a_m[row_lo:row_hi, mid:hi], b_m[mid:hi, :],
                a_e[row_lo:row_hi, mid:hi], b_e[mid:hi, :],
                units, fmt, scale_e, config,
            )
            partial_M, partial_lsb, E_max = _a5_combine_two_groups(
                M0, lsb0, e0, M1, lsb1, e1, config, has_nz0=nz0, has_nz1=nz1
            )
            bits = _grouped_add_aligned_c(partial_M, partial_lsb, E_max, bits, config)
        # 规范化 -0.0 -> +0.0，与 A5 Python 任意精度整数输出位模式严格一致。
        bits = np.where((bits & np.uint32(0x7FFFFFFF)) == 0, np.uint32(0), bits)
        output_bits[row_lo:row_hi] = bits
    return output_bits.view(np.float32)


def _validate_mxfp8_operands(A_fp8, A_sc, B_fp8, B_sc, fp8_format):
    """验证共用的 MXFP8 Block32 编码矩阵和每个 K 块的 E8M0 scale。"""
    fmt = canonical_fp8_format(fp8_format)
    A_fp8, B_fp8 = np.asarray(A_fp8), np.asarray(B_fp8)
    if A_fp8.ndim != 2 or B_fp8.ndim != 2:
        raise ValueError("A/B 必须为二维编码矩阵")
    M, K = A_fp8.shape
    K2, N = B_fp8.shape
    if M <= 0 or N <= 0 or K != K2 or K <= 0 or K % BLOCK_K:
        raise ValueError("A[M,K]、B[K,N] 维度须匹配，K 必须是 32 的正整数倍")
    decode_fp8_values(A_fp8, fmt)
    decode_fp8_values(B_fp8, fmt)
    A_e, B_e = decode_e8m0_exponents(A_sc), decode_e8m0_exponents(B_sc)
    if A_e.shape != (M, K // BLOCK_K) or B_e.shape != (K // BLOCK_K, N):
        raise ValueError("scale 形状应为 [M,K/32] 和 [K/32,N]")
    return A_fp8, B_fp8, fmt


def simulate_a5_matmul(A_fp8, A_sc, B_fp8, B_sc, config=None, *,
                       fp8_format="e4m3"):
    """Scheme 3 (a5_mxfp8): MXFP8 + A5 三级微架构（16 项组内 -> 2 组间 -> 加 FP32 C -> FP32 RNE）。"""
    if config is None:
        config = default_a5_config()
    A_fp8, B_fp8, fmt = _validate_mxfp8_operands(A_fp8, A_sc, B_fp8, B_sc, fp8_format)

    from mxfp8_c_accel import load_c_kernel, run_a5_c
    if load_c_kernel() is not None:
        return run_a5_c(A_fp8, A_sc, B_fp8, B_sc, config, fmt)
    return _simulate_a5_matmul_py(A_fp8, A_sc, B_fp8, B_sc, config, fp8_format=fmt)


def _simulate_deepseek_v3_a5_matmul_py(A_fp8, A_sc, B_fp8, B_sc, a_block_m, b_block_n,
                                       config=None, *,
                                       fp8_format="e4m3", orig_shape=None):
    if config is None:
        config = default_deepseek_v3_a5_config()
    fmt = canonical_fp8_format(fp8_format)
    tile_k = config.tile_k
    A_fp8, B_fp8 = np.asarray(A_fp8), np.asarray(B_fp8)
    M_pad, K_pad = A_fp8.shape
    N_pad = B_fp8.shape[1]
    M_out, N_out = (M_pad, N_pad) if orig_shape is None else orig_shape
    num_k_tiles = K_pad // tile_k
    sa_f32 = tile_scales_to_fp32(A_sc, scale_format=config.scale_format)
    sb_f32 = tile_scales_to_fp32(B_sc, scale_format=config.scale_format)

    m3, exp, units = INPUT_LUTS[fmt]
    a_view = A_fp8[:M_out, :]
    b_view = B_fp8[:, :N_out]
    a_m, b_m = m3[a_view], m3[b_view]
    a_e, b_e = exp[a_view], exp[b_view]
    row_tile_idx = np.arange(M_out, dtype=np.int64) // a_block_m
    col_tile_idx = np.arange(N_out, dtype=np.int64) // b_block_n
    sub_blocks = tile_k // BLOCK_K

    output = np.empty((M_out, N_out), dtype=np.float32)
    tile_rows = max(1, min(M_out, 64 * 1024**2 // max(16 * N_out * 8 * 6, 1)))
    all_exact = (
        config.intra_frac_bits is None
        and config.inter_frac_bits is None
        and (config.c_align_frac_bits is None or config.c_rounding == "single_rne")
    )
    for row_lo in range(0, M_out, tile_rows):
        row_hi = min(row_lo + tile_rows, M_out)
        rows = row_hi - row_lo
        scale_e = np.zeros((rows, N_out), dtype=np.int64)
        acc_fp32 = np.zeros((rows, N_out), dtype=np.float32)
        r_idx = row_tile_idx[row_lo:row_hi]
        for tile_idx in range(num_k_tiles):
            tile_lo = tile_idx * tile_k
            c_tile_bits = np.zeros((rows, N_out), dtype=np.uint32)
            for sub in range(sub_blocks):
                lo = tile_lo + sub * BLOCK_K
                mid = lo + A5_GROUP_SIZE
                hi = lo + BLOCK_K
                if all_exact:
                    partial = _exact_block_dot(units[a_view[row_lo:row_hi, lo:hi]], units[b_view[lo:hi, :]])
                    p_lsb = scale_e + 2 * FP8_UNIT_EXPONENTS[fmt]
                    if config.bypass_c_when_partial_zero:
                        active = partial != 0
                        if np.any(active):
                            c_tile_bits[active] = _add_exact_c_fp32(
                                partial[active], p_lsb[active], c_tile_bits[active], rounding="rne"
                            )
                    else:
                        c_tile_bits = _add_exact_c_fp32(partial, p_lsb, c_tile_bits, rounding="rne")
                    continue

                M0, lsb0, e0, nz0 = _a5_group_step1(
                    a_view[row_lo:row_hi, lo:mid], b_view[lo:mid, :],
                    a_m[row_lo:row_hi, lo:mid], b_m[lo:mid, :],
                    a_e[row_lo:row_hi, lo:mid], b_e[lo:mid, :],
                    units, fmt, scale_e, config,
                )
                M1, lsb1, e1, nz1 = _a5_group_step1(
                    a_view[row_lo:row_hi, mid:hi], b_view[mid:hi, :],
                    a_m[row_lo:row_hi, mid:hi], b_m[mid:hi, :],
                    a_e[row_lo:row_hi, mid:hi], b_e[mid:hi, :],
                    units, fmt, scale_e, config,
                )
                partial_M, partial_lsb, E_max = _a5_combine_two_groups(
                    M0, lsb0, e0, M1, lsb1, e1, config, has_nz0=nz0, has_nz1=nz1
                )
                c_tile_bits = _grouped_add_aligned_c(partial_M, partial_lsb, E_max, c_tile_bits, config)
            c_tile_bits = np.where((c_tile_bits & np.uint32(0x7FFFFFFF)) == 0, np.uint32(0), c_tile_bits)
            c_tile = c_tile_bits.view(np.float32)
            sa_t = sa_f32[r_idx, tile_idx][:, None]
            sb_t = sb_f32[tile_idx, col_tile_idx][None, :]
            tile_scale = np.multiply(sa_t, sb_t, dtype=np.float32)
            scaled_tile = np.multiply(c_tile, tile_scale, dtype=np.float32)
            acc_fp32 = np.add(acc_fp32, scaled_tile, dtype=np.float32)
        output[row_lo:row_hi] = acc_fp32
    return output


def simulate_deepseek_v3_a5_matmul(A_fp8, A_sc, B_fp8, B_sc, a_block_m, b_block_n,
                                   config=None, *,
                                   fp8_format="e4m3", orig_shape=None):
    """Scheme 3 (deepseek_v3_a5): 128-tile 内 4x32 A5 三级微架构 FP32 累加，tile 间乘 scale 后用标准 FP32 累加。

    A_fp8[M_pad, K_pad], B_fp8[K_pad, N_pad] 需按 tile 对齐补 0；
    orig_shape=(M_orig, N_orig) 指定有效输出区，不计算多余的 padding 输出行/列。
    返回标准 IEEE-754 FP32 矩阵 [M_orig, N_orig]。
    """
    if config is None:
        config = default_deepseek_v3_a5_config()
    fmt = canonical_fp8_format(fp8_format)
    tile_k = config.tile_k
    A_fp8, B_fp8 = np.asarray(A_fp8), np.asarray(B_fp8)
    if A_fp8.ndim != 2 or B_fp8.ndim != 2:
        raise ValueError("A/B must be 2-D encoded matrices")
    M_pad, K_pad = A_fp8.shape
    K2, N_pad = B_fp8.shape
    if (M_pad <= 0 or N_pad <= 0 or K_pad != K2 or K_pad <= 0
            or K_pad % tile_k or M_pad % a_block_m or N_pad % b_block_n):
        raise ValueError("DeepSeek-V3 A5 inputs must be aligned to tile dimensions")
    M_out, N_out = (M_pad, N_pad) if orig_shape is None else orig_shape
    if not (1 <= M_out <= M_pad and 1 <= N_out <= N_pad):
        raise ValueError(f"orig_shape {(M_out, N_out)} out of padded range {(M_pad, N_pad)}")

    decode_fp8_values(A_fp8[:M_out, :], fmt)
    decode_fp8_values(B_fp8[:, :N_out], fmt)
    num_k_tiles = K_pad // tile_k
    sa_f32 = tile_scales_to_fp32(A_sc, scale_format=config.scale_format)
    sb_f32 = tile_scales_to_fp32(B_sc, scale_format=config.scale_format)
    if sa_f32.shape != (M_pad // a_block_m, num_k_tiles):
        raise ValueError(f"A_sc shape expected {(M_pad // a_block_m, num_k_tiles)}, got {sa_f32.shape}")
    if sb_f32.shape != (num_k_tiles, N_pad // b_block_n):
        raise ValueError(f"B_sc shape expected {(num_k_tiles, N_pad // b_block_n)}, got {sb_f32.shape}")

    from mxfp8_c_accel import load_c_kernel, run_deepseek_v3_a5_c
    if load_c_kernel() is not None:
        return run_deepseek_v3_a5_c(
            A_fp8, A_sc, B_fp8, B_sc, a_block_m, b_block_n, config, fmt, orig_shape=orig_shape
        )
    return _simulate_deepseek_v3_a5_matmul_py(
        A_fp8, A_sc, B_fp8, B_sc, a_block_m, b_block_n, config, fp8_format=fmt, orig_shape=orig_shape
    )



def _check_a6(config, fp8_format):
    if config.scheme != "a6_mxfp8" or canonical_fp8_format(fp8_format) != "e4m3":
        raise ValueError("A6 要求 scheme='a6_mxfp8'，输入为 E4M3FN + E8M0")


def _a6_block32(am, ae, bm, be, scale_e, config):
    """Eight independent S4 groups, then four sequential RTZ reductions. No S1P7 normalization."""
    rows, cols = scale_e.shape
    p = am.reshape(rows, 8, 4, 1) * bm.reshape(1, 8, 4, cols)
    e = ae.reshape(rows, 8, 4, 1) + be.reshape(1, 8, 4, cols) + scale_e[:, None, None, :]
    zeros = config.zero_participates_in_group_alignment
    group_e = np.max(e if zeros else np.where(p != 0, e, _ZERO_EXP), axis=2)
    group_e = np.where(group_e == _ZERO_EXP, 0, group_e)

    # A normalized E4M3 exponent is >= -9. Every S2P6 product is therefore an
    # exact multiple of 2**(scale_e - 24). The entire block then fits in 47 bits.
    exact_grid = scale_e - 24
    f0, f1 = config.intra_frac_bits, config.inter_frac_bits
    group_lsb = exact_grid[:, None, :] if f0 is None else group_e - f0
    groups = _shift_rz(p, e - 6 - group_lsb[:, :, None, :]).sum(axis=2, dtype=np.int64)
    group_lsb = np.broadcast_to(group_lsb, groups.shape)
    acc = None
    for i in range(0, 8, 2):
        m0, m1 = groups[:, i], groups[:, i+1]
        e0, e1 = group_e[:, i], group_e[:, i+1]
        common = np.maximum(e0 if zeros else np.where(m0 != 0, e0, _ZERO_EXP),
                            e1 if zeros else np.where(m1 != 0, e1, _ZERO_EXP))
        if acc is not None:
            common = np.maximum(common, acc_e if zeros else np.where(acc != 0, acc_e, _ZERO_EXP))
        common = np.where(common == _ZERO_EXP, 0, common)
        grid = exact_grid if f1 is None else common - f1
        total = (_shift_rz(m0, group_lsb[:, i] - grid)
                 + _shift_rz(m1, group_lsb[:, i+1] - grid))
        if acc is not None:
            total += _shift_rz(acc, acc_lsb - grid)
        acc, acc_lsb, acc_e = total, grid, common
    return acc, acc_lsb, acc_e


def _simulate_a6_matmul_py(A_fp8, A_sc, B_fp8, B_sc, config=None, *, fp8_format="e4m3"):
    config = config or default_a6_config()
    _check_a6(config, fp8_format)
    m, k = A_fp8.shape
    n = B_fp8.shape[1]
    sa, sb = decode_e8m0_exponents(A_sc), decode_e8m0_exponents(B_sc)
    mant, exp, units = INPUT_LUTS["e4m3"]
    am, ae = mant[A_fp8], exp[A_fp8]
    bm, be = mant[B_fp8], exp[B_fp8]
    result = np.zeros((m, n), dtype=np.uint32)
    rows = max(1, (64 * 1024**2) // (32 * n * 8 * 8))
    all_exact = (config.intra_frac_bits is None and config.inter_frac_bits is None
                 and (config.c_align_frac_bits is None or config.c_rounding == "single_rne"))
    for start in range(0, m, rows):
        sl = slice(start, start + rows)
        bits = result[sl]
        for block in range(k // BLOCK_K):
            kk = slice(block * BLOCK_K, (block + 1) * BLOCK_K)
            se = sa[sl, block, None].astype(np.int64) + sb[block, None, :]
            if all_exact:
                partial = _exact_block_dot(units[A_fp8[sl, kk]], units[B_fp8[kk]])
                lsb, e = se - 18, se  # e is unused when C alignment is exact
            else:
                partial, lsb, e = _a6_block32(am[sl, kk], ae[sl, kk], bm[kk], be[kk], se, config)
            bits = _grouped_add_aligned_c(partial, lsb, e, bits, config)
        result[sl] = bits
    return result.view(np.float32)


def simulate_a6_matmul(A_fp8, A_sc, B_fp8, B_sc, config=None, *, fp8_format="e4m3"):
    """A6 MXFP8. Encoded operands [M,K] @ [K,N], one FP32 writeback per 32 terms."""
    config = config or default_a6_config()
    _check_a6(config, fp8_format)
    A_fp8, B_fp8, fmt = _validate_mxfp8_operands(A_fp8, A_sc, B_fp8, B_sc, fp8_format)
    from mxfp8_c_accel import load_c_kernel, run_a6_c
    if load_c_kernel() is not None:
        return run_a6_c(A_fp8, A_sc, B_fp8, B_sc, config, fmt)
    return _simulate_a6_matmul_py(A_fp8, A_sc, B_fp8, B_sc, config, fp8_format=fmt)


def _simulate_b200_matmul_py(A_fp8, A_sc, B_fp8, B_sc, config=None, *,
                             fp8_format="e4m3"):
    if config is None:
        config = default_b200_config()
    fmt = canonical_fp8_format(fp8_format)
    A_fp8, B_fp8 = np.asarray(A_fp8), np.asarray(B_fp8)
    M, K = A_fp8.shape
    N = B_fp8.shape[1]
    A_e, B_e = decode_e8m0_exponents(A_sc), decode_e8m0_exponents(B_sc)

    m3, exp, units = INPUT_LUTS[fmt]
    a_m, b_m = m3[A_fp8], m3[B_fp8]
    a_e, b_e = exp[A_fp8], exp[B_fp8]
    output_bits = np.empty((M, N), dtype=np.uint32)
    tile_rows = max(1, min(M, 64 * 1024**2 // max(32 * N * 8 * 4, 1)))
    P = config.align_frac_bits
    for row_lo in range(0, M, tile_rows):
        row_hi = min(row_lo + tile_rows, M)
        bits = np.zeros((row_hi - row_lo, N), dtype=np.uint32)
        for block in range(K // BLOCK_K):
            lo, hi = block * BLOCK_K, (block + 1) * BLOCK_K
            scale_e = (A_e[row_lo:row_hi, block, None].astype(np.int64)
                       + B_e[block, None, :].astype(np.int64))
            if P is None:
                partial = _exact_block_dot(units[A_fp8[row_lo:row_hi, lo:hi]], units[B_fp8[lo:hi, :]])
                bits = _add_exact_c_fp32(
                    partial, scale_e + 2 * FP8_UNIT_EXPONENTS[fmt], bits, rounding=config.fp32_rounding
                )
                continue
            product = a_m[row_lo:row_hi, lo:hi, None] * b_m[None, lo:hi, :]
            exponent = (a_e[row_lo:row_hi, lo:hi, None] + b_e[None, lo:hi, :]
                        + scale_e[:, None, :])
            candidates = (exponent if config.zero_participates_in_alignment
                          else np.where(product != 0, exponent, _ZERO_EXP))
            common_E = np.max(candidates, axis=1)
            C, c_lsb, c_E = _decode_c_fp32(bits)
            c_candidate = (c_E if config.include_zero_in_c_alignment
                           else np.where(C != 0, c_E, _ZERO_EXP))
            common_E = np.maximum(common_E, c_candidate)
            common_E = np.where(common_E == _ZERO_EXP, 0, common_E)
            grid = common_E - P
            aligned = _shift_rz(product, exponent - 6 - grid[:, None, :])
            aligned_c = _shift_rz(C, c_lsb - grid)
            total = aligned.sum(axis=1, dtype=np.int64) + aligned_c
            if (np.any(np.abs(aligned) >= (1 << (2 + P)))
                    or np.any(np.abs(aligned_c) >= (1 << (2 + P)))
                    or np.any(np.abs(total) >= (1 << (8 + P)))):
                raise AssertionError("B200 统一对阶结果超出 S2/S8 位宽")
            bits = _to_fp32(total, grid, rounding=config.fp32_rounding)
        output_bits[row_lo:row_hi] = bits
    return output_bits.view(np.float32)


def simulate_b200_matmul(A_fp8, A_sc, B_fp8, B_sc, config=None, *,
                         fp8_format="e4m3"):
    """Scheme 4 (b200_mxfp8): MXFP8 + B200 33 路统一对阶 RTZ -> 精确累加 -> FP32 RNE/RZ。"""
    if config is None:
        config = default_b200_config()
    A_fp8, B_fp8, fmt = _validate_mxfp8_operands(A_fp8, A_sc, B_fp8, B_sc, fp8_format)

    from mxfp8_c_accel import load_c_kernel, run_b200_c
    if load_c_kernel() is not None:
        return run_b200_c(A_fp8, A_sc, B_fp8, B_sc, config, fmt)
    return _simulate_b200_matmul_py(A_fp8, A_sc, B_fp8, B_sc, config, fp8_format=fmt)
