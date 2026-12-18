# -*- coding: utf-8 -*-
"""Independent scalar paths for all 6 schemes: H100 Tensor FP8, DeepSeek-V3 FP8, DeepSeek-V3 A5, A5 MXFP8, A6 MXFP8, B200 MXFP8."""
from __future__ import annotations

from fractions import Fraction
import numpy as np

from mxfp8_quant import (
    canonical_fp8_format,
    decode_e8m0_exponents,
    decode_fp8_components,
    decode_fp8_values,
    tile_scales_to_fp32,
    validate_tensor_scale,
)
from mxfp8_unified_arch_sim import (
    A5_GROUP_SIZE,
    ArchConfig,
    BLOCK_K,
    _ZERO_EXP,
    default_a5_config,
    default_b200_config,
    default_deepseek_v3_a5_config,
    default_deepseek_v3_config,
    default_h100_config,
)
from mxfp8_unified_numeric import (
    INPUT_LUTS,
    _decode_c_fp32,
    _shift_rz,
    _to_fp32,
    round_integer_to_fp22,
    round_integer_to_fp32,
    shift_magnitude,
)


def power_of_two(exponent):
    exponent = int(exponent)
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def multiply_one_element(a_code, b_code, fp8_format="e4m3"):
    parts = []
    for code in (a_code, b_code):
        sign, magnitude, exponent = decode_fp8_components(code, fp8_format)
        if sign is None:
            raise ValueError("Non-finite FP8 code")
        highest = magnitude.bit_length() - 1 if magnitude else 0
        parts.append((sign * (magnitude << (3 - highest)), exponent + highest if magnitude else 0))
    (a_m, a_e), (b_m, b_e) = parts
    return a_m * b_m, a_e + b_e, (a_m, a_e, b_m, b_e)


def fp22_to_s1p13(value):
    bits = int(np.float32(value).view(np.uint32))
    biased, fraction = (bits >> 23) & 255, (bits >> 10) & ((1 << 13) - 1)
    if biased == 255 or bits & 1023:
        raise ValueError("Expected a finite FP22 value in an FP32 container")
    magnitude = fraction | (1 << 13) if biased else fraction
    if not magnitude:
        return 0, 0
    lsb = biased - 140 if biased else -139
    highest = magnitude.bit_length() - 1
    M = magnitude << (13 - highest)
    return (-M if bits >> 31 else M), lsb + highest


def fp32_to_s1p23(value):
    bits = int(np.float32(value).view(np.uint32))
    biased, fraction = (bits >> 23) & 255, bits & ((1 << 23) - 1)
    if biased == 255:
        raise ValueError("Expected a finite FP32 value")
    magnitude = fraction | (1 << 23) if biased else fraction
    if not magnitude:
        return 0, 0
    lsb = biased - 150 if biased else -149
    highest = magnitude.bit_length() - 1
    M = magnitude << (23 - highest)
    return (-M if bits >> 31 else M), lsb + highest


def _scalar_unified32_block(a_codes, b_codes, start, C, config, fmt, *,
                            scale_e=0, c_format="fp22", capture_focus=False):
    products = [multiply_one_element(a_codes[k], b_codes[k], fmt) for k in range(start, start + BLOCK_K)]
    products = [(M, E + scale_e, factors) for M, E, factors in products]
    c_frac = 13 if c_format == "fp22" else 23
    c_M, c_E = fp22_to_s1p13(C) if c_format == "fp22" else fp32_to_s1p23(C)
    c_before = C
    candidates = [E for M, E, _ in products if config.zero_participates_in_alignment or M]
    if config.include_zero_in_c_alignment or c_M:
        candidates.append(c_E)
    common_E = max(candidates) if candidates else 0
    P = config.align_frac_bits
    if P is None:
        active_lsbs = [E - 6 for M, E, _ in products if M]
        if c_M:
            active_lsbs.append(c_E - c_frac)
        grid = min(active_lsbs) if active_lsbs else 0
    else:
        grid = common_E - P
    rows, total, block_exact = [], 0, Fraction(0)
    for index, (M, E, factors) in enumerate(products):
        shift = E - 6 - grid
        kept, lost = shift_magnitude(abs(M), shift, "rz")
        aligned_M = -kept if M < 0 else kept
        total += aligned_M
        exact = M * power_of_two(E - 6)
        block_exact += exact
        if capture_focus:
            a_m, a_e, b_m, b_e = factors
            rows.append({
                "source": "product", "element_index": index, "k_index": start + index,
                "a_code": int(a_codes[start + index]), "b_code": int(b_codes[start + index]),
                "a_M3": a_m, "a_E": a_e, "b_M3": b_m, "b_E": b_e, "scale_e": int(scale_e),
                "source_M": M, "source_E": E, "source_frac_bits": 6,
                "source_value": float(exact), "common_E": common_E, "grid_lsb_exponent": grid,
                "shift": shift, "lost_bits": lost, "aligned_M": aligned_M,
                "aligned_value": float(aligned_M * power_of_two(grid)),
            })
    shift = c_E - c_frac - grid
    kept, lost = shift_magnitude(abs(c_M), shift, "rz")
    aligned_c = -kept if c_M < 0 else kept
    total += aligned_c
    if P is not None and abs(total) >= (1 << (8 + P)):
        raise AssertionError("33-way sum exceeds S8 capacity")
    if c_format == "fp22":
        rnd_mode = config.fp22_rounding
        C_after = round_integer_to_fp22(total, grid, rounding=rnd_mode)
    else:
        rnd_mode = config.fp32_rounding
        C_after = round_integer_to_fp32(total, grid, rounding=rnd_mode)
    aligned_value = total * power_of_two(grid)
    rtz_error = aligned_value - block_exact - Fraction.from_float(float(c_before))
    rnd_error = Fraction.from_float(float(C_after)) - aligned_value
    if capture_focus:
        rows.append({
            "source": "old_C", "element_index": 32, "source_M": c_M,
            "source_E": c_E, "source_frac_bits": c_frac, "source_value": float(c_before),
            "common_E": common_E, "grid_lsb_exponent": grid, "shift": shift,
            "lost_bits": lost, "aligned_M": aligned_c,
            "aligned_value": float(aligned_c * power_of_two(grid)),
        })
    return {
        "C_before": c_before, "C_after": C_after, "common_E": common_E, "P": P,
        "grid": grid, "total": total, "block_exact": block_exact,
        "rtz_error": rtz_error, "rnd_error": rnd_error, "rounding_mode": rnd_mode,
        "operands": rows,
    }


def _rounding_detail(total, grid, rnd_mode, c_format):
    frac_bits = 13 if c_format == "fp22" else 23
    min_lsb = -139 if c_format == "fp22" else -149
    mag = abs(total)
    actual_E = mag.bit_length() - 1 + grid if mag else None
    drop = max((min_lsb - grid if actual_E is not None and actual_E < -126
                else mag.bit_length() - (frac_bits + 1)), 0)
    kept = mag >> drop
    lost = mag - (kept << drop)
    half = 1 << (drop - 1) if drop else 0
    return {
        "mode": rnd_mode, "actual_exponent_before_rounding": actual_E,
        "right_shift": drop, "kept_before_rounding": kept, "lost_bits": lost,
        "tie": bool(drop and lost == half),
        "round_up": bool(rnd_mode == "rne" and drop
                          and (lost > half or (lost == half and (kept & 1)))),
    }


def simulate_one_output(a_codes, a_scale, b_codes, b_scale, config=None, focus_block=0, *,
                        fp8_format="e4m3"):
    """Scheme 1 (h100_tensor_fp8): independent scalar path."""
    if config is None:
        config = default_h100_config()
    fmt = canonical_fp8_format(fp8_format)
    a_codes, b_codes = np.asarray(a_codes), np.asarray(b_codes)
    K = a_codes.size
    if a_codes.ndim != 1 or b_codes.ndim != 1 or len(b_codes) != K or K <= 0 or K % BLOCK_K:
        raise ValueError("Scalar input vectors must have equal positive lengths divisible by 32")
    decode_fp8_values(a_codes, fmt)
    decode_fp8_values(b_codes, fmt)
    sa, sb = validate_tensor_scale(a_scale), validate_tensor_scale(b_scale)
    gain = float(sa) * float(sb)
    gain_exact = Fraction.from_float(float(sa)) * Fraction.from_float(float(sb))
    if not 0 <= focus_block < K // BLOCK_K:
        raise ValueError("DEBUG_BLOCK out of range")
    C = np.float32(0)
    history, focus_trace = [], None
    exact_sum = Fraction(0)
    rtz_sum, fp22_sum = Fraction(0), Fraction(0)
    rounding_error_key = f"fp22_{config.fp22_rounding}_error"
    for block in range(K // BLOCK_K):
        start = block * BLOCK_K
        step = _scalar_unified32_block(
            a_codes, b_codes, start, C, config, fmt, scale_e=0, c_format="fp22",
            capture_focus=(block == focus_block),
        )
        c_before, C = step["C_before"], step["C_after"]
        exact_sum += step["block_exact"]
        rtz_sum += step["rtz_error"]
        fp22_sum += step["rnd_error"]
        record = {
            "block_index": block, "k_start": start, "common_E": step["common_E"], "P": step["P"],
            "grid_lsb_exponent": step["grid"], "sum_M": step["total"],
            "C_before": float(c_before), "C_after": float(C),
            "C_before_bits": f"0x{int(c_before.view(np.uint32)) >> 10:06X}",
            "C_after_bits": f"0x{int(C.view(np.uint32)) >> 10:06X}",
            "C_before_carrier_fp32_bits": f"0x{c_before.view(np.uint32):08X}",
            "C_after_carrier_fp32_bits": f"0x{C.view(np.uint32):08X}",
            "alignment_rtz_error": float(step["rtz_error"]), "fp22_rounding_mode": config.fp22_rounding,
            "fp22_rounding_error": float(step["rnd_error"]), rounding_error_key: float(step["rnd_error"]),
            "value_domain": "internal_fp8_unscaled",
        }
        history.append(record)
        if block == focus_block:
            focus_trace = {
                **record, "operands": step["operands"],
                "fp22_rounding": _rounding_detail(step["total"], step["grid"], config.fp22_rounding, "fp22"),
            }
    error_internal = Fraction.from_float(float(C)) - exact_sum
    if error_internal != rtz_sum + fp22_sum:
        raise AssertionError("Internal RTZ + FP22 rounding errors do not close")
    output = np.float64(C) * gain
    restored_exact = Fraction.from_float(float(C)) * gain_exact
    restore_error = Fraction.from_float(float(output)) - restored_exact
    error_exact = Fraction.from_float(float(output)) - exact_sum * gain_exact
    if error_exact != rtz_sum * gain_exact + fp22_sum * gain_exact + restore_error:
        raise AssertionError("Restored error components do not close")
    return {
        "scheme": "h100_tensor_fp8",
        "output": output, "output_internal_fp22": C, "fp8_format": fmt,
        "a_tensor_scale": sa, "b_tensor_scale": sb, "scale_ab": gain,
        "scale_restore_position": "after_all_K_blocks", "accumulator_format": "FP22_E8M13",
        "ref_exact": exact_sum * gain_exact, "error_exact": error_exact,
        "ref_exact_internal": exact_sum, "error_exact_internal": error_internal,
        "alignment_rtz_error": rtz_sum * gain_exact, "fp22_rounding_mode": config.fp22_rounding,
        "fp22_rounding_error": fp22_sum * gain_exact, rounding_error_key: fp22_sum * gain_exact,
        "scale_restore_error": restore_error, "focus_trace": focus_trace, "block_history": history,
    }


def simulate_one_deepseek_v3_output(a_codes, a_tile_scales, b_codes, b_tile_scales,
                                    config=None, focus_block=0, *,
                                    fp8_format="e4m3"):
    """Scheme 2 (deepseek_v3_fp8): independent scalar path."""
    if config is None:
        config = default_deepseek_v3_config()
    fmt = canonical_fp8_format(fp8_format)
    tile_k = config.tile_k
    a_codes, b_codes = np.asarray(a_codes), np.asarray(b_codes)
    K = a_codes.size
    if a_codes.ndim != 1 or b_codes.ndim != 1 or len(b_codes) != K or K <= 0 or K % tile_k:
        raise ValueError(f"Scalar input vectors must have equal positive lengths divisible by {tile_k}")
    decode_fp8_values(a_codes, fmt)
    decode_fp8_values(b_codes, fmt)
    sa_f32 = tile_scales_to_fp32(a_tile_scales, scale_format=config.scale_format).ravel()
    sb_f32 = tile_scales_to_fp32(b_tile_scales, scale_format=config.scale_format).ravel()
    num_tiles = K // tile_k
    if len(sa_f32) != num_tiles or len(sb_f32) != num_tiles:
        raise ValueError("Tile scale lengths must match K // tile_k")
    if not 0 <= focus_block < K // BLOCK_K:
        raise ValueError("DEBUG_BLOCK out of range")

    sub_blocks = tile_k // BLOCK_K
    acc_fp32 = np.float32(0)
    history, focus_trace = [], None
    exact_sum = Fraction(0)
    for tile_idx in range(num_tiles):
        c_tile = np.float32(0)
        tile_exact = Fraction(0)
        sa_t = np.float32(sa_f32[tile_idx])
        sb_t = np.float32(sb_f32[tile_idx])
        tile_scale_f32 = np.multiply(sa_t, sb_t, dtype=np.float32)
        tile_scale_exact = Fraction.from_float(float(sa_t)) * Fraction.from_float(float(sb_t))
        for sub in range(sub_blocks):
            block = tile_idx * sub_blocks + sub
            start = block * BLOCK_K
            step = _scalar_unified32_block(
                a_codes, b_codes, start, c_tile, config, fmt, scale_e=0, c_format="fp22",
                capture_focus=(block == focus_block),
            )
            c_before, c_tile = step["C_before"], step["C_after"]
            tile_exact += step["block_exact"]
            record = {
                "tile_index": tile_idx, "sub_block_index": sub, "block_index": block,
                "k_start": start, "common_E": step["common_E"], "P": step["P"],
                "grid_lsb_exponent": step["grid"], "sum_M": step["total"],
                "C_before": float(c_before), "C_after": float(c_tile),
                "C_before_bits": f"0x{int(c_before.view(np.uint32)) >> 10:06X}",
                "C_after_bits": f"0x{int(c_tile.view(np.uint32)) >> 10:06X}",
                "tile_scale_fp32": float(tile_scale_f32),
                "acc_fp32_before_tile": float(acc_fp32),
                "alignment_rtz_error": float(step["rtz_error"]),
                "fp22_rounding_error": float(step["rnd_error"]),
                "value_domain": "internal_tile_unscaled",
            }
            history.append(record)
            if block == focus_block:
                focus_trace = {
                    **record, "operands": step["operands"],
                    "fp22_rounding": _rounding_detail(step["total"], step["grid"], config.fp22_rounding, "fp22"),
                }
        scaled_tile = np.multiply(c_tile, tile_scale_f32, dtype=np.float32)
        acc_fp32 = np.add(acc_fp32, scaled_tile, dtype=np.float32)
        history[-1]["acc_fp32_after_tile"] = float(acc_fp32)
        exact_sum += tile_exact * tile_scale_exact

    return {
        "scheme": "deepseek_v3_fp8",
        "output": np.float64(acc_fp32), "output_fp32": acc_fp32, "fp8_format": fmt,
        "scale_format": config.scale_format, "tile_k": tile_k,
        "accumulator_format": f"FP22_E8M13_tile{tile_k}_FP32_inter",
        "ref_exact": exact_sum, "error_exact": Fraction.from_float(float(acc_fp32)) - exact_sum,
        "focus_trace": focus_trace, "block_history": history,
    }


def simulate_one_b200_output(a_codes, a_scale_codes, b_codes, b_scale_codes,
                             config=None,
                             focus_block=0, *, fp8_format="e4m3"):
    """Scheme 4 (b200_mxfp8): independent scalar path."""
    if config is None:
        config = default_b200_config()
    fmt = canonical_fp8_format(fp8_format)
    a_codes, b_codes = np.asarray(a_codes), np.asarray(b_codes)
    K = a_codes.size
    if a_codes.ndim != 1 or b_codes.ndim != 1 or len(b_codes) != K or K <= 0 or K % BLOCK_K:
        raise ValueError("Scalar input vectors must have equal positive lengths divisible by 32")
    decode_fp8_values(a_codes, fmt)
    decode_fp8_values(b_codes, fmt)
    a_e = decode_e8m0_exponents(a_scale_codes).ravel()
    b_e = decode_e8m0_exponents(b_scale_codes).ravel()
    if len(a_e) != K // BLOCK_K or len(b_e) != K // BLOCK_K:
        raise ValueError("E8M0 scale length must match K // 32")
    if not 0 <= focus_block < K // BLOCK_K:
        raise ValueError("DEBUG_BLOCK out of range")

    C = np.float32(0)
    history, focus_trace = [], None
    exact_sum = Fraction(0)
    rtz_sum, fp32_sum = Fraction(0), Fraction(0)
    for block in range(K // BLOCK_K):
        start = block * BLOCK_K
        se = int(a_e[block]) + int(b_e[block])
        step = _scalar_unified32_block(
            a_codes, b_codes, start, C, config, fmt, scale_e=se, c_format="fp32",
            capture_focus=(block == focus_block),
        )
        c_before, C = step["C_before"], step["C_after"]
        exact_sum += step["block_exact"]
        rtz_sum += step["rtz_error"]
        fp32_sum += step["rnd_error"]
        record = {
            "block_index": block, "k_start": start, "scale_e": se,
            "common_E": step["common_E"], "P": step["P"],
            "grid_lsb_exponent": step["grid"], "sum_M": step["total"],
            "C_before": float(c_before), "C_after": float(C),
            "C_before_bits": f"0x{c_before.view(np.uint32):08X}",
            "C_after_bits": f"0x{C.view(np.uint32):08X}",
            "alignment_rtz_error": float(step["rtz_error"]),
            "fp32_rounding_mode": config.fp32_rounding,
            "fp32_rounding_error": float(step["rnd_error"]),
        }
        history.append(record)
        if block == focus_block:
            focus_trace = {
                **record, "operands": step["operands"],
                "fp22_rounding": _rounding_detail(step["total"], step["grid"], config.fp32_rounding, "fp32"),
            }
    return {
        "scheme": "b200_mxfp8",
        "output": np.float64(C), "output_fp32": C, "fp8_format": fmt,
        "accumulator_format": "FP32",
        "ref_exact": exact_sum, "error_exact": Fraction.from_float(float(C)) - exact_sum,
        "alignment_rtz_error": rtz_sum, "fp32_rounding_error": fp32_sum,
        "focus_trace": focus_trace, "block_history": history,
    }


def _scalar_a5_block32(a_codes, b_codes, start, se, C, config, fmt, *, capture_focus=False):
    f0, f1, fc = config.intra_frac_bits, config.inter_frac_bits, config.c_align_frac_bits
    group_results = []
    focus_operands = []
    block_exact = Fraction(0)
    for g in range(2):
        g_start = start + g * A5_GROUP_SIZE
        items = []
        group_exact = Fraction(0)
        has_nonzero = False
        for idx in range(A5_GROUP_SIZE):
            M6, E6, factors = multiply_one_element(a_codes[g_start + idx], b_codes[g_start + idx], fmt)
            mag = abs(M6)
            if mag != 0:
                has_nonzero = True
            E = E6 + se
            high = mag >= 128
            P7 = mag if high else (mag << 1)
            if high:
                E += 1
            signed_p7 = -P7 if M6 < 0 else P7
            exact_term = signed_p7 * power_of_two(E - 7)
            block_exact += exact_term
            group_exact += exact_term
            items.append((signed_p7, E, factors, idx, g_start + idx))
        cands = [E for signed_p7, E, _, _, _ in items if config.zero_participates_in_intra_alignment or signed_p7 != 0]
        e_max = max(cands) if cands else 0
        if f0 is None:
            active_lsbs = [E - 7 for signed_p7, E, _, _, _ in items if signed_p7 != 0]
            g_lsb = min(active_lsbs) if active_lsbs else 0
            g_M = sum(signed_p7 << (E - 7 - g_lsb) for signed_p7, E, _, _, _ in items if signed_p7 != 0)
        else:
            g_lsb = e_max - f0
            g_M = 0
            for signed_p7, E, _, idx, k_idx in items:
                shift = E - 7 - g_lsb
                kept, lost = shift_magnitude(abs(signed_p7), shift, "rz")
                am = -kept if signed_p7 < 0 else kept
                g_M += am
                if capture_focus:
                    focus_operands.append({
                        "source": f"group{g}", "element_index": idx, "k_index": k_idx,
                        "source_M": signed_p7, "source_E": E, "source_frac_bits": 7,
                        "common_E": e_max, "grid_lsb_exponent": g_lsb,
                        "shift": shift, "lost_bits": lost, "aligned_M": am,
                    })
        if g_M != 0:
            zero_reason = "non_zero"
        elif not has_nonzero:
            zero_reason = "empty_no_nonzero_product"
        elif group_exact == 0:
            zero_reason = "canceled_to_zero"
        else:
            zero_reason = "truncated_to_zero"
        group_results.append((g_M, g_lsb, e_max, has_nonzero, zero_reason))

    (M0, lsb0, e0, nz0, reason0), (M1, lsb1, e1, nz1, reason1) = group_results
    if config.group_alignment == "normalize":
        base0 = (lsb0 + abs(M0).bit_length() - 1 - 4) if M0 else e0
        base1 = (lsb1 + abs(M1).bit_length() - 1 - 4) if M1 else e1
    else:
        base0, base1 = e0, e1
    has_exp0 = nz0 or config.zero_participates_in_intra_alignment
    has_exp1 = nz1 or config.zero_participates_in_intra_alignment
    inter_cands = []
    if M0 != 0 or (config.zero_participates_in_group_alignment and has_exp0):
        inter_cands.append(base0)
    if M1 != 0 or (config.zero_participates_in_group_alignment and has_exp1):
        inter_cands.append(base1)
    E_max = max(inter_cands) if inter_cands else 0
    if f1 is None:
        active_lsbs = [l for m, l in ((M0, lsb0), (M1, lsb1)) if m != 0]
        p_lsb = min(active_lsbs) if active_lsbs else 0
        p_M = (M0 << (lsb0 - p_lsb) if M0 else 0) + (M1 << (lsb1 - p_lsb) if M1 else 0)
    else:
        p_lsb = E_max - f1
        k0, _ = shift_magnitude(abs(M0), lsb0 - p_lsb, "rz")
        k1, _ = shift_magnitude(abs(M1), lsb1 - p_lsb, "rz")
        p_M = (-k0 if M0 < 0 else k0) + (-k1 if M1 < 0 else k1)

    c_before = C
    if config.bypass_c_when_partial_zero and p_M == 0:
        c_bypassed = True
        c_grid = p_lsb
        total_c = 0
        C_after = C
    else:
        c_bypassed = False
        c_M, c_E = fp32_to_s1p23(C)
        c_lsb = c_E - 23 if c_M else 0
        if config.c_rounding != "single_rne" and fc is not None:
            c_rnd = "rz" if config.c_rounding == "align_rtz_then_rne" else "rne"
            c_base = (c_E + config.effective_c_base_exp_offset()) if c_M else 0
            c_cands = []
            if p_M != 0:
                c_cands.append(E_max)
            if c_M != 0 or config.include_zero_in_c_alignment:
                c_cands.append(c_base)
            c_common = max(c_cands) if c_cands else 0
            c_grid = c_common - fc
            kp, _ = shift_magnitude(abs(p_M), p_lsb - c_grid, c_rnd)
            kc, _ = shift_magnitude(abs(c_M), c_lsb - c_grid, c_rnd)
            total_c = (-kp if p_M < 0 else kp) + (-kc if c_M < 0 else kc)
        else:
            active_lsbs = [l for m, l in ((p_M, p_lsb), (c_M, c_lsb)) if m != 0]
            c_grid = min(active_lsbs) if active_lsbs else 0
            total_c = (p_M << (p_lsb - c_grid) if p_M else 0) + (c_M << (c_lsb - c_grid) if c_M else 0)
        C_after = round_integer_to_fp32(total_c, c_grid, rounding="rne")
        if int(C_after.view(np.uint32)) & 0x7FFFFFFF == 0:
            C_after = np.float32(0)

    return {
        "C_before": c_before, "C_after": C_after, "E_max": E_max,
        "grid": c_grid, "total_c": total_c, "c_bypassed": c_bypassed,
        "group0_has_nonzero": nz0, "group1_has_nonzero": nz1,
        "group0_zero_reason": reason0, "group1_zero_reason": reason1,
        "block_exact": block_exact, "operands": focus_operands,
    }


def simulate_one_a5_output(a_codes, a_scale_codes, b_codes, b_scale_codes,
                           config=None,
                           focus_block=0, *, fp8_format="e4m3"):
    """Scheme 4 (a5_mxfp8): independent Python-int scalar path matching A5 mxfp8_arch_sim."""
    if config is None:
        config = default_a5_config()
    fmt = canonical_fp8_format(fp8_format)
    a_codes, b_codes = np.asarray(a_codes), np.asarray(b_codes)
    K = a_codes.size
    if a_codes.ndim != 1 or b_codes.ndim != 1 or len(b_codes) != K or K <= 0 or K % BLOCK_K:
        raise ValueError("Scalar input vectors must have equal positive lengths divisible by 32")
    decode_fp8_values(a_codes, fmt)
    decode_fp8_values(b_codes, fmt)
    a_e = decode_e8m0_exponents(a_scale_codes).ravel()
    b_e = decode_e8m0_exponents(b_scale_codes).ravel()
    if len(a_e) != K // BLOCK_K or len(b_e) != K // BLOCK_K:
        raise ValueError("E8M0 scale length must match K // 32")
    if not 0 <= focus_block < K // BLOCK_K:
        raise ValueError("DEBUG_BLOCK out of range")

    C = np.float32(0)
    history, focus_trace = [], None
    exact_sum = Fraction(0)

    for block in range(K // BLOCK_K):
        start = block * BLOCK_K
        se = int(a_e[block]) + int(b_e[block])
        step = _scalar_a5_block32(
            a_codes, b_codes, start, se, C, config, fmt, capture_focus=(block == focus_block)
        )
        c_before, C = step["C_before"], step["C_after"]
        exact_sum += step["block_exact"]
        record = {
            "block_index": block, "k_start": start, "scale_e": se, "E_max": step["E_max"],
            "grid_lsb_exponent": step["grid"], "sum_M": step["total_c"],
            "c_bypassed": step["c_bypassed"],
            "group0_has_nonzero": step["group0_has_nonzero"],
            "group1_has_nonzero": step["group1_has_nonzero"],
            "group0_zero_reason": step["group0_zero_reason"],
            "group1_zero_reason": step["group1_zero_reason"],
            "C_before": float(c_before), "C_after": float(C),
            "C_before_bits": f"0x{c_before.view(np.uint32):08X}",
            "C_after_bits": f"0x{C.view(np.uint32):08X}",
        }
        history.append(record)
        if block == focus_block:
            focus_trace = {
                **record, "operands": step["operands"],
                "fp22_rounding": _rounding_detail(step["total_c"], step["grid"], "rne", "fp32"),
            }

    return {
        "scheme": "a5_mxfp8",
        "output": np.float64(C), "output_fp32": C, "fp8_format": fmt,
        "accumulator_format": "FP32",
        "ref_exact": exact_sum, "error_exact": Fraction.from_float(float(C)) - exact_sum,
        "focus_trace": focus_trace, "block_history": history,
    }


def simulate_one_deepseek_v3_a5_output(a_codes, a_tile_scales, b_codes, b_tile_scales,
                                       config=None, focus_block=0, *,
                                       fp8_format="e4m3"):
    """Scheme 3 (deepseek_v3_a5): independent Python-int scalar path (128-tile A5 FP32 + inter-tile FP32)."""
    if config is None:
        config = default_deepseek_v3_a5_config()
    fmt = canonical_fp8_format(fp8_format)
    tile_k = config.tile_k
    a_codes, b_codes = np.asarray(a_codes), np.asarray(b_codes)
    K = a_codes.size
    if a_codes.ndim != 1 or b_codes.ndim != 1 or len(b_codes) != K or K <= 0 or K % tile_k:
        raise ValueError(f"Scalar input vectors must have equal positive lengths divisible by {tile_k}")
    decode_fp8_values(a_codes, fmt)
    decode_fp8_values(b_codes, fmt)
    sa_f32 = tile_scales_to_fp32(a_tile_scales, scale_format=config.scale_format).ravel()
    sb_f32 = tile_scales_to_fp32(b_tile_scales, scale_format=config.scale_format).ravel()
    num_tiles = K // tile_k
    if len(sa_f32) != num_tiles or len(sb_f32) != num_tiles:
        raise ValueError("Tile scale lengths must match K // tile_k")
    if not 0 <= focus_block < K // BLOCK_K:
        raise ValueError("DEBUG_BLOCK out of range")

    sub_blocks = tile_k // BLOCK_K
    acc_fp32 = np.float32(0)
    history, focus_trace = [], None
    exact_sum = Fraction(0)
    for tile_idx in range(num_tiles):
        c_tile = np.float32(0)
        tile_exact = Fraction(0)
        sa_t = np.float32(sa_f32[tile_idx])
        sb_t = np.float32(sb_f32[tile_idx])
        tile_scale_f32 = np.multiply(sa_t, sb_t, dtype=np.float32)
        tile_scale_exact = Fraction.from_float(float(sa_t)) * Fraction.from_float(float(sb_t))
        for sub in range(sub_blocks):
            block = tile_idx * sub_blocks + sub
            start = block * BLOCK_K
            step = _scalar_a5_block32(
                a_codes, b_codes, start, 0, c_tile, config, fmt, capture_focus=(block == focus_block)
            )
            c_before, c_tile = step["C_before"], step["C_after"]
            tile_exact += step["block_exact"]
            record = {
                "tile_index": tile_idx, "sub_block_index": sub, "block_index": block,
                "k_start": start, "E_max": step["E_max"],
                "grid_lsb_exponent": step["grid"], "sum_M": step["total_c"],
                "c_bypassed": step["c_bypassed"],
                "group0_has_nonzero": step["group0_has_nonzero"],
                "group1_has_nonzero": step["group1_has_nonzero"],
                "group0_zero_reason": step["group0_zero_reason"],
                "group1_zero_reason": step["group1_zero_reason"],
                "C_before": float(c_before), "C_after": float(c_tile),
                "C_before_bits": f"0x{c_before.view(np.uint32):08X}",
                "C_after_bits": f"0x{c_tile.view(np.uint32):08X}",
                "tile_scale_fp32": float(tile_scale_f32),
                "acc_fp32_before_tile": float(acc_fp32),
                "value_domain": "internal_tile_unscaled",
            }
            history.append(record)
            if block == focus_block:
                focus_trace = {
                    **record, "operands": step["operands"],
                    "fp22_rounding": _rounding_detail(step["total_c"], step["grid"], "rne", "fp32"),
                }
        if int(c_tile.view(np.uint32)) & 0x7FFFFFFF == 0:
            c_tile = np.float32(0)
        scaled_tile = np.multiply(c_tile, tile_scale_f32, dtype=np.float32)
        acc_fp32 = np.add(acc_fp32, scaled_tile, dtype=np.float32)
        history[-1]["acc_fp32_after_tile"] = float(acc_fp32)
        exact_sum += tile_exact * tile_scale_exact

    return {
        "scheme": "deepseek_v3_a5",
        "output": np.float64(acc_fp32), "output_fp32": acc_fp32, "fp8_format": fmt,
        "scale_format": config.scale_format, "tile_k": tile_k,
        "accumulator_format": f"A5_FP32_tile{tile_k}_FP32_inter",
        "ref_exact": exact_sum, "error_exact": Fraction.from_float(float(acc_fp32)) - exact_sum,
        "focus_trace": focus_trace, "block_history": history,
    }


def diagnose_b200_zero_alignment(A_fp8, A_sc, B_fp8, B_sc, config=None, *, fp8_format="e4m3"):
    """诊断 B200 MXFP8 路径中全零块与零乘积抬高 common_E 并改变/清空旧 C 的统计信息。"""
    if config is None:
        config = default_b200_config()
    if config.align_frac_bits is None:
        raise ValueError("diagnose_b200_zero_alignment 仅适用于有限对阶位宽 P（align_frac_bits 非 None）")
    fmt = canonical_fp8_format(fp8_format)
    A_fp8, B_fp8 = np.asarray(A_fp8), np.asarray(B_fp8)
    M, K = A_fp8.shape
    N = B_fp8.shape[1]
    num_blocks = K // BLOCK_K
    A_e = decode_e8m0_exponents(A_sc)
    B_e = decode_e8m0_exponents(B_sc)
    m3, exp, _ = INPUT_LUTS[fmt]
    a_m, b_m = m3[A_fp8], m3[B_fp8]
    a_e, b_e = exp[A_fp8], exp[B_fp8]

    left_blocks = a_m.reshape(M, num_blocks, BLOCK_K)
    right_blocks = b_m.reshape(num_blocks, BLOCK_K, N)
    left_zero_cnt = int(np.count_nonzero(np.all(left_blocks == 0, axis=2)))
    right_zero_cnt = int(np.count_nonzero(np.all(right_blocks == 0, axis=1)))
    left_total = M * num_blocks
    right_total = num_blocks * N

    P = config.align_frac_bits
    total_evals = M * N * num_blocks
    raised_count = 0
    raised_delta_sum = 0
    raised_max_delta = 0
    all_zero_prod_count = 0
    changed_c_count = 0
    zeroed_c_count = 0

    tile_rows = max(1, min(M, 32 * 1024**2 // max(32 * N * 8 * 4, 1)))
    for row_lo in range(0, M, tile_rows):
        row_hi = min(row_lo + tile_rows, M)
        bits = np.zeros((row_hi - row_lo, N), dtype=np.uint32)
        for block in range(num_blocks):
            lo, hi = block * BLOCK_K, (block + 1) * BLOCK_K
            scale_e = (A_e[row_lo:row_hi, block, None].astype(np.int64)
                       + B_e[block, None, :].astype(np.int64))
            product = a_m[row_lo:row_hi, lo:hi, None] * b_m[None, lo:hi, :]
            exponent = (a_e[row_lo:row_hi, lo:hi, None] + b_e[None, lo:hi, :]
                        + scale_e[:, None, :])
            C, c_lsb, c_E = _decode_c_fp32(bits)
            c_cand = c_E if config.include_zero_in_c_alignment else np.where(C != 0, c_E, _ZERO_EXP)

            cand_no_zero = np.where(product != 0, exponent, _ZERO_EXP)
            common_no_zero = np.maximum(np.max(cand_no_zero, axis=1), c_cand)
            has_ref_exp = common_no_zero != _ZERO_EXP
            common_no_zero_eff = np.where(has_ref_exp, common_no_zero, 0)

            cand_actual = exponent if config.zero_participates_in_alignment else cand_no_zero
            common_actual = np.maximum(np.max(cand_actual, axis=1), c_cand)
            common_actual_eff = np.where(common_actual == _ZERO_EXP, 0, common_actual)

            raised_mask = has_ref_exp & (common_actual_eff > common_no_zero_eff)
            if np.any(raised_mask):
                deltas = common_actual_eff[raised_mask] - common_no_zero_eff[raised_mask]
                raised_count += int(deltas.size)
                raised_delta_sum += int(deltas.sum())
                raised_max_delta = max(raised_max_delta, int(deltas.max()))

            grid = common_actual_eff - P
            aligned = _shift_rz(product, exponent - 6 - grid[:, None, :])
            aligned_c = _shift_rz(C, c_lsb - grid)
            total = aligned.sum(axis=1, dtype=np.int64) + aligned_c
            new_bits = _to_fp32(total, grid, rounding=config.fp32_rounding)

            all_zero_prod = np.all(product == 0, axis=1)
            all_zero_prod_count += int(np.count_nonzero(all_zero_prod))
            old_nz = (bits & np.uint32(0x7FFFFFFF)) != 0
            new_zero = (new_bits & np.uint32(0x7FFFFFFF)) == 0
            changed_mask = all_zero_prod & (new_bits != bits) & old_nz
            if np.any(changed_mask):
                changed_c_count += int(np.count_nonzero(changed_mask))
                zeroed_c_count += int(np.count_nonzero(changed_mask & new_zero))
            bits = new_bits

    return {
        "M": M,
        "N": N,
        "K": K,
        "num_blocks": num_blocks,
        "zero_participates_in_alignment": config.zero_participates_in_alignment,
        "include_zero_in_c_alignment": config.include_zero_in_c_alignment,
        "fp32_rounding": config.fp32_rounding,
        "left_zero_block_count": left_zero_cnt,
        "left_zero_block_total": left_total,
        "left_zero_block_pct": 100.0 * left_zero_cnt / left_total if left_total else 0.0,
        "right_zero_block_count": right_zero_cnt,
        "right_zero_block_total": right_total,
        "right_zero_block_pct": 100.0 * right_zero_cnt / right_total if right_total else 0.0,
        "total_block_evals": total_evals,
        "zero_prod_raised_common_e_count": raised_count,
        "zero_prod_raised_common_e_sum_delta": raised_delta_sum,
        "zero_prod_raised_common_e_max_delta": raised_max_delta,
        "zero_prod_raised_common_e_mean_delta": (raised_delta_sum / raised_count) if raised_count else 0.0,
        "all_zero_prod_block_count": all_zero_prod_count,
        "all_zero_prod_block_changed_c_count": changed_c_count,
        "all_zero_prod_block_zeroed_c_count": zeroed_c_count,
    }


# A6 diagnostic reference. A pair of minimum nonzero E4M3 values and minimum
# E8M0 scales has weight 2**(-9-9-127-127). All stages use this integer unit.
_A6_UNIT = -272


def _a6_snap(value, grid, *, rne=False):
    """Round signed integer units on a grid without signed right-shift bias."""
    drop = grid - _A6_UNIT
    if drop <= 0:
        return value
    kept, lost = divmod(abs(value), 1 << drop)
    if rne:
        halfway = 1 << (drop - 1)
        if lost > halfway or (lost == halfway and kept & 1):
            kept += 1
    return (-kept if value < 0 else kept) << drop


def _a6_align(inputs, width, include_zero, *, rne=False):
    """Return common E, grid, and aligned values in the original integer unit."""
    e = max((ex for val, ex in inputs if val or include_zero), default=0)
    grid = _A6_UNIT if width is None else e - width
    return e, grid, [_a6_snap(val, grid, rne=rne) for val, _ in inputs]


def _a6_grid_m(value, grid):
    return value >> (grid - _A6_UNIT) if grid >= _A6_UNIT else value << (_A6_UNIT - grid)


def simulate_one_a6_output(a_codes, a_scale_codes, b_codes, b_scale_codes,
                           config=None, focus_block=0, *, fp8_format="e4m3"):
    """Independent A6 integer model. Keep all four rounds and check loss closure."""
    from mxfp8_unified_arch_sim import _check_a6, default_a6_config
    cfg = config or default_a6_config()
    _check_a6(cfg, fp8_format)
    a, b = np.asarray(a_codes), np.asarray(b_codes)
    if a.ndim != 1 or b.shape != a.shape or not a.size or a.size % BLOCK_K:
        raise ValueError("Scalar input vectors must have equal positive lengths divisible by 32")
    decode_fp8_values(a, "e4m3")
    decode_fp8_values(b, "e4m3")
    sa = decode_e8m0_exponents(a_scale_codes).ravel()
    sb = decode_e8m0_exponents(b_scale_codes).ravel()
    if sa.size != a.size // BLOCK_K or sb.size != sa.size:
        raise ValueError("E8M0 scale length must match K // 32")
    if not 0 <= focus_block < sa.size:
        raise ValueError("DEBUG_BLOCK out of range")

    zeros = cfg.zero_participates_in_group_alignment
    losses = dict(intra=0, inter=0, c=0, fp32=0, abs_sum=0)
    history, focus = [], None
    ref = c_units = bypass_count = 0
    C = np.float32(0)

    def align(stage, inputs, width, use_zero=zeros, *, rne=False):
        e, grid, values = _a6_align(inputs, width, use_zero, rne=rne)
        for (old, _), new in zip(inputs, values):
            losses[stage] += new - old
            losses["abs_sum"] += abs(new - old)
        return e, grid, values

    for block in range(sa.size):
        start = block * BLOCK_K
        se = int(sa[block]) + int(sb[block])
        groups, operands, rounds = [], [], []
        for g in range(8):
            products = []
            for k in range(start + 4*g, start + 4*g + 4):
                m, e, _ = multiply_one_element(a[k], b[k])
                e += se
                # For subnormals the normalized mantissa has trailing zeroes.
                shift = e - 6 - _A6_UNIT
                v, remainder = divmod(m << max(shift, 0), 1 << max(-shift, 0))
                if remainder:
                    raise AssertionError("Inexact conversion to A6 product units")
                ref += v
                products.append((v, e))
            ge, grid, aligned = align("intra", products, cfg.intra_frac_bits)
            groups.append((sum(aligned), ge))
            if block == focus_block:
                for j, ((v, e), val) in enumerate(zip(products, aligned)):
                    shift = e - 6 - grid
                    raw = _a6_grid_m(v, e - 6)
                    operands.append(dict(source="product", element_index=start + 4*g + j, group=g,
                        source_M=raw, source_E=e, source_frac_bits=6, common_E=ge, shift=shift,
                        lost_bits=abs(raw) % (1 << max(0, -shift)), aligned_M=_a6_grid_m(val, grid)))

        acc = None
        for r in range(4):
            pair = groups[2*r:2*r+2]
            inputs = pair if acc is None else pair + [acc]
            e, grid, terms = align("inter", inputs, cfg.inter_frac_bits)
            if block == focus_block:
                rounds.append(dict(round=r+1, group0=2*r, group1=2*r+1,
                    E0=pair[0][1], E1=pair[1][1], previous_E=None if acc is None else acc[1],
                    common_E=e, grid_lsb_exponent=grid, M0=_a6_grid_m(terms[0], grid),
                    M1=_a6_grid_m(terms[1], grid), previous_M=_a6_grid_m(terms[2], grid) if r else 0,
                    sum_M=_a6_grid_m(sum(terms), grid)))
            acc = (sum(terms), e)

        old = C
        bypass = cfg.bypass_c_when_partial_zero and acc[0] == 0
        if bypass:
            bypass_count += 1
            common, grid, total = None, _A6_UNIT, c_units
        else:
            ce = abs(c_units).bit_length() - 1 + _A6_UNIT if c_units else 0
            width = None if cfg.c_rounding == "single_rne" else cfg.c_align_frac_bits
            common, grid, aligned = align("c", [acc, (c_units, ce)], width,
                cfg.include_zero_in_c_alignment, rne=cfg.c_rounding == "align_then_rne")
            total = sum(aligned)
            fp_grid = max(abs(total).bit_length() - 24 + _A6_UNIT, -149)
            c_units = _a6_snap(total, fp_grid, rne=True)
            if abs(c_units).bit_length() - 1 + _A6_UNIT >= 128:
                raise OverflowError("FP32 C RNE overflow to Inf")
            losses["fp32"] += c_units - total
            C = np.float32(-0.0 if not c_units and total < 0 else c_units * (2.0 ** _A6_UNIT))
        record = dict(block_index=block, k_start=start, scale_e=se, partial_E=acc[1],
            E_max=common, grid_lsb_exponent=grid, sum_M=_a6_grid_m(total, grid),
            c_bypassed=bypass, C_before=float(old), C_after=float(C),
            C_before_bits=f"0x{old.view(np.uint32):08X}", C_after_bits=f"0x{C.view(np.uint32):08X}")
        history.append(record)
        if block == focus_block:
            focus = dict(record, operands=operands, rounds=rounds,
                fp32_rounding=None if bypass else _rounding_detail(record["sum_M"], grid, "rne", "fp32"))

    if c_units - ref != sum(losses[k] for k in ("intra", "inter", "c", "fp32")):
        raise AssertionError("A6 stage errors do not sum to the final error")
    return dict(scheme=cfg.scheme, output=np.float64(C), output_fp32=C, fp8_format="e4m3",
        accumulator_format="FP32", ref_exact=ref * power_of_two(_A6_UNIT),
        error_exact=(c_units - ref) * power_of_two(_A6_UNIT), unit_exponent=_A6_UNIT,
        stage_errors_units=losses, n_c_bypassed=bypass_count, n_c_updated=sa.size-bypass_count,
        focus_trace=focus, block_history=history)
