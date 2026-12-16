# -*- coding: utf-8 -*-
"""统一标准 JSON/null、UTF-8-SIG CSV 和复现 NPZ。"""
from __future__ import annotations

import csv
from dataclasses import asdict, is_dataclass
from fractions import Fraction
import json
from pathlib import Path
import re
import numpy as np


def json_default(value):
    if is_dataclass(value):
        record = asdict(value)
        if hasattr(value, "lsb_exponent"):
            record.update(lsb_exponent=value.lsb_exponent, value=value.value,
                          true_exponent=value.lsb_exponent + abs(value.M).bit_length() - 1 if value.M else None)
        return record
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Fraction):
        return {"exact": str(value), "value": float(value)}
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default, allow_nan=False), encoding="utf-8")


def write_csv(path, rows, *, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False, default=json_default, allow_nan=False)
                             if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})


def safe_key(value):
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", str(value))


def config_metadata(pair, config):
    return {"case": pair.name, "M": pair.shape[0], "N": pair.shape[1], "K": pair.shape[2],
            "intra_frac_bits": config.intra_frac_bits, "inter_frac_bits": config.inter_frac_bits,
            "c_align_frac_bits": config.c_align_frac_bits, "alignment_mode": "preserve",
            "zero_participates_in_group_alignment": config.zero_participates_in_group_alignment,
            "bypass_c_when_partial_zero": config.bypass_c_when_partial_zero,
            "include_zero_in_c_alignment": config.include_zero_in_c_alignment,
            "reference_kind": "dequantized_fp32_matmul", "baseline_kind": "all_alignment_exact_block32_fp32_rne",
            "relative_floor": pair.metrics.rel_floor, "kl_bucket_count": pair.metrics.n_bins,
            "seed": pair.metadata.get("seed"), "c_rounding": config.c_rounding}


def result_row(pair, config, result, **extra):
    return {**config_metadata(pair, config), **extra, **result["metrics"],
            "n_c_bypassed": result["n_c_bypassed"], "n_c_updated": result["n_c_updated"],
            "elapsed_seconds": result["elapsed_seconds"], **{k: v for k, v in result["diagnostics"].items()
                                                               if not isinstance(v, dict)}}


def write_reproduction_npz(path, pairs, *, include_all_outputs=True):
    arrays = {}
    for pair in pairs:
        prefix = safe_key(pair.name)
        arrays.update({f"{prefix}_X_fp8_codes": pair.a, f"{prefix}_Y_fp8_codes": pair.b,
                       f"{prefix}_X_scale_codes": pair.a_scale, f"{prefix}_Y_scale_codes": pair.b_scale,
                       f"{prefix}_R": pair.reference, f"{prefix}_B": pair.baseline()["output"]})
        for index, result in enumerate(pair._results.values()):
            if include_all_outputs or result["config"] == asdict(pair.config):
                arrays[f"{prefix}_run{index}_output"] = result["output"]
                arrays[f"{prefix}_run{index}_error_vs_R"] = result["output"].astype(np.float64) - pair.reference
        arrays[f"{prefix}_run_manifest_json"] = np.array(json.dumps(
            [{"index": i, "config": r["config"]} for i, r in enumerate(pair._results.values())],
            ensure_ascii=False, default=json_default, allow_nan=False))
    np.savez_compressed(path, **arrays)
