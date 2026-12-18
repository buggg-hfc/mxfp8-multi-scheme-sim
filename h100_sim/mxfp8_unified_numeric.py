# -*- coding: utf-8 -*-
"""Exact integer alignment and FP22 (E8M13) / FP32 (E8M23) rounding.

An FP32 is an exact container for FP22 values (lowest 10 fraction bits are zero)
and directly stores FP32 accumulator values for A5 / A6 / B200 schemes.
All rounding happens in integers before creating the container.
"""
from __future__ import annotations
import struct
import numpy as np
from mxfp8_quant import decode_fp8_components, FP8_UNIT_EXPONENTS

FP22_FRAC_BITS = 13
FP22_MIN_LSB = -139
FP22_MAX_CARRIER_BITS = 0x7F7FFC00
FP22_MAX_VALUE = np.array(FP22_MAX_CARRIER_BITS, dtype=np.uint32).view(np.float32)[()]

FP32_FRAC_BITS = 23
FP32_MIN_LSB = -149
FP32_MAX_CARRIER_BITS = 0x7F7FFFFF
FP32_MAX_VALUE = np.array(FP32_MAX_CARRIER_BITS, dtype=np.uint32).view(np.float32)[()]

_POWERS = np.array([1 << k for k in range(63)], dtype=np.int64)
_BIG_BIT_LENGTH = np.frompyfunc(int.bit_length, 1, 1)


def _bit_length(magnitude):
    magnitude = np.asarray(magnitude)
    if magnitude.dtype == object:
        return np.asarray(_BIG_BIT_LENGTH(magnitude), dtype=np.int64)
    return np.searchsorted(_POWERS, magnitude, side="right")


def _shift_rz(values, shifts):
    """Shift magnitudes first, then restore the sign (negative values truncate to zero)."""
    values, shifts = np.broadcast_arrays(np.asarray(values, dtype=np.int64),
                                         np.asarray(shifts, dtype=np.int64))
    mag = np.abs(values)
    left = np.left_shift(mag, np.clip(shifts, 0, 62))
    right = np.right_shift(mag, np.clip(-shifts, 0, 62))
    right = np.where(shifts <= -63, 0, right)
    result = np.where(shifts >= 0, left, right)
    return np.where(values < 0, -result, result)


def _shift_rne(values, shifts):
    """Positive shifts left-shift; negative shifts round magnitude with RNE then restore sign."""
    values, shifts = np.broadcast_arrays(np.asarray(values, dtype=np.int64),
                                         np.asarray(shifts, dtype=np.int64))
    mag = np.abs(values)
    left = np.left_shift(mag, np.clip(shifts, 0, 62))
    right = _right_rne(mag, np.maximum(-shifts, 0))
    result = np.where(shifts >= 0, left, right)
    return np.where(values < 0, -result, result)


def _make_input_luts(fp8_format):
    m3 = np.zeros(256, dtype=np.int64)
    exponent = np.zeros(256, dtype=np.int64)
    units = np.zeros(256, dtype=np.int64)
    unit_exponent = FP8_UNIT_EXPONENTS[fp8_format]
    for code in range(256):
        sign, magnitude, e = decode_fp8_components(code, fp8_format)
        if sign is None or magnitude == 0:
            continue  # Zero-element representation exponent remains 0.
        k = magnitude.bit_length() - 1
        m3[code] = sign * (magnitude << (3 - k))
        exponent[code] = e + k
        units[code] = sign * (magnitude << (e - unit_exponent))
    return m3, exponent, units


INPUT_LUTS = {fmt: _make_input_luts(fmt) for fmt in FP8_UNIT_EXPONENTS}


def _right_rne(magnitude, drop):
    kept = np.right_shift(magnitude, np.clip(drop, 0, 62))
    kept = np.where(drop >= 63, 0, kept)
    half = np.left_shift(np.int64(1), np.clip(drop - 1, 0, 62))
    lost = magnitude - np.left_shift(kept, np.clip(drop, 0, 62))
    up = (drop > 0) & (drop <= 63) & ((lost > half) | ((lost == half) & ((kept & 1) != 0)))
    return kept + up


def _to_fp22(M, lsb, *, rounding="rne"):
    """Return FP32 carrier bits of a correctly rounded FP22; no FP32 pre-rounding."""
    if rounding not in ("rne", "rz"):
        raise ValueError("rounding must be rne / rz")
    M, lsb = np.broadcast_arrays(np.asarray(M, dtype=np.int64), np.asarray(lsb, dtype=np.int64))
    magnitude = np.abs(M)
    exponent = _bit_length(magnitude) - 1 + lsb
    target = np.maximum(exponent - FP22_FRAC_BITS, FP22_MIN_LSB)
    drop = target - lsb
    right = (_right_rne(magnitude, drop) if rounding == "rne"
             else _shift_rz(magnitude, -np.maximum(drop, 0)))
    kept = np.where(drop > 0, right, np.left_shift(magnitude, np.clip(-drop, 0, 62)))
    overflow = (kept != 0) & (_bit_length(kept) - 1 + target >= 128)
    if rounding == "rne" and np.any(overflow):
        raise OverflowError("FP22 C RNE overflow to Inf")
    with np.errstate(over="ignore", under="ignore"):
        value = np.ldexp(kept.astype(np.float64), target).astype(np.float32)
    if rounding == "rz":
        value = np.where(overflow, FP22_MAX_VALUE, value)
    return np.where(M < 0, -value, value).astype(np.float32).view(np.uint32)


def _to_fp32(M, lsb, *, rounding="rne"):
    """Return IEEE-754 FP32 bits of a correctly rounded integer M * 2**lsb."""
    if rounding not in ("rne", "rz"):
        raise ValueError("rounding must be rne / rz")
    M, lsb = np.broadcast_arrays(np.asarray(M, dtype=np.int64), np.asarray(lsb, dtype=np.int64))
    magnitude = np.abs(M)
    exponent = _bit_length(magnitude) - 1 + lsb
    target = np.maximum(exponent - FP32_FRAC_BITS, FP32_MIN_LSB)
    drop = target - lsb
    right = (_right_rne(magnitude, drop) if rounding == "rne"
             else _shift_rz(magnitude, -np.maximum(drop, 0)))
    kept = np.where(drop > 0, right, np.left_shift(magnitude, np.clip(-drop, 0, 62)))
    overflow = (kept != 0) & (_bit_length(kept) - 1 + target >= 128)
    if rounding == "rne" and np.any(overflow):
        raise OverflowError("FP32 C RNE overflow to Inf")
    with np.errstate(over="ignore", under="ignore"):
        value = np.ldexp(kept.astype(np.float64), target).astype(np.float32)
    if rounding == "rz":
        value = np.where(overflow, FP32_MAX_VALUE, value)
    return np.where(M < 0, -value, value).astype(np.float32).view(np.uint32)


def _decode_c(bits):
    """Decode FP22 from its FP32 carrier; return signed M13, LSB, true exponent."""
    bits = np.asarray(bits, dtype=np.uint32)
    if np.any(bits & np.uint32(0x3ff)):
        raise ValueError("C contains precision below FP22 (FP32 carrier low 10 bits must be zero)")
    biased = ((bits >> np.uint32(23)) & 255).astype(np.int64)
    if np.any(biased == 255):
        raise ValueError("FP22 C must be finite")
    magnitude = ((bits >> np.uint32(10)) & 0x1fff).astype(np.int64)
    magnitude = np.where(biased != 0, magnitude | (1 << FP22_FRAC_BITS), magnitude)
    M = np.where(bits >> np.uint32(31), -magnitude, magnitude)
    lsb = np.where(biased == 0, FP22_MIN_LSB, biased - 140)
    E = np.where(magnitude == 0, 0, _bit_length(magnitude) - 1 + lsb)
    return M, lsb, E


def _decode_c_fp32(bits):
    """Decode finite IEEE-754 FP32 bits; return signed M23, LSB, true exponent."""
    bits = np.asarray(bits, dtype=np.uint32)
    biased = ((bits >> np.uint32(23)) & 255).astype(np.int64)
    if np.any(biased == 255):
        raise ValueError("FP32 C must be finite")
    magnitude = (bits & np.uint32(0x7FFFFF)).astype(np.int64)
    magnitude = np.where(biased != 0, magnitude | (1 << FP32_FRAC_BITS), magnitude)
    M = np.where(bits >> np.uint32(31), -magnitude, magnitude)
    lsb = np.where(biased == 0, FP32_MIN_LSB, biased - 150)
    E = np.where(magnitude == 0, 0, _bit_length(magnitude) - 1 + lsb)
    return M, lsb, E


def _strip_zeros(M, lsb):
    M, lsb = np.broadcast_arrays(np.asarray(M), np.asarray(lsb, dtype=np.int64))
    mag = np.abs(M)
    trailing = np.maximum(_bit_length(mag & -mag) - 1, 0)
    if M.dtype == object:
        reduced = np.frompyfunc(lambda m, n: (abs(m) >> int(n)) * (-1 if m < 0 else 1), 2, 1)(M, trailing)
    else:
        reduced = _shift_rz(M, -trailing)
    return reduced, lsb + trailing


def shift_magnitude(magnitude, shift, rounding):
    magnitude, shift = int(magnitude), int(shift)
    if shift >= 0:
        return magnitude << shift, 0
    drop = -shift
    kept = magnitude >> drop
    lost = magnitude - (kept << drop)
    if rounding == "rne":
        half = 1 << (drop - 1)
        if lost > half or (lost == half and (kept & 1)):
            kept += 1
    elif rounding != "rz":
        raise ValueError("rounding must be rne / rz")
    return kept, lost


def round_integer_to_fp22(signed_integer, lsb_exponent, *, rounding="rne"):
    """Python-int path: round directly to FP22, avoiding intermediate double rounding."""
    if rounding not in ("rne", "rz"):
        raise ValueError("rounding must be rne / rz")
    signed_integer, lsb_exponent = int(signed_integer), int(lsb_exponent)
    if signed_integer == 0:
        return np.float32(0)
    sign = (1 << 31) if signed_integer < 0 else 0
    mag = abs(signed_integer)
    highest = mag.bit_length() - 1
    actual_E = highest + lsb_exponent
    if actual_E < -126:
        kept, _ = shift_magnitude(mag, lsb_exponent - FP22_MIN_LSB, rounding)
        bits = sign | (kept << 10)  # A carry to bit13 is the smallest normal FP22.
    else:
        kept, _ = shift_magnitude(mag, FP22_FRAC_BITS - highest, rounding)
        if kept == (1 << (FP22_FRAC_BITS + 1)):
            kept >>= 1
            actual_E += 1
        if actual_E > 127:
            if rounding == "rne":
                raise OverflowError("FP22 C RNE overflow to Inf")
            bits = sign | FP22_MAX_CARRIER_BITS
        else:
            bits = sign | ((actual_E + 127) << 23) | ((kept - (1 << FP22_FRAC_BITS)) << 10)
    return np.float32(struct.unpack("<f", struct.pack("<I", bits))[0])


def round_integer_to_fp32(signed_integer, lsb_exponent, *, rounding="rne"):
    """Python-int path: round directly to IEEE-754 FP32 without double rounding."""
    if rounding not in ("rne", "rz"):
        raise ValueError("rounding must be rne / rz")
    signed_integer, lsb_exponent = int(signed_integer), int(lsb_exponent)
    if signed_integer == 0:
        return np.float32(0)
    sign = (1 << 31) if signed_integer < 0 else 0
    mag = abs(signed_integer)
    highest = mag.bit_length() - 1
    actual_E = highest + lsb_exponent
    if actual_E < -126:
        kept, _ = shift_magnitude(mag, lsb_exponent - FP32_MIN_LSB, rounding)
        bits = sign | kept  # A carry to bit23 is the smallest normal FP32.
    else:
        kept, _ = shift_magnitude(mag, FP32_FRAC_BITS - highest, rounding)
        if kept == (1 << (FP32_FRAC_BITS + 1)):
            kept >>= 1
            actual_E += 1
        if actual_E > 127:
            if rounding == "rne":
                raise OverflowError("FP32 C RNE overflow to Inf")
            bits = sign | FP32_MAX_CARRIER_BITS
        else:
            bits = sign | ((actual_E + 127) << 23) | (kept - (1 << FP32_FRAC_BITS))
    return np.float32(struct.unpack("<f", struct.pack("<I", bits))[0])
