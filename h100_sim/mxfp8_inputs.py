# -*- coding: utf-8 -*-
"""原分布、普通 A 外扫、严格固定输入实验；统一真实 BF16 RNE 和输入审计。"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numpy as np

CASE_OPERANDS = {"A*W": ("A", "W"), "W*dA": ("W", "dA"), "dA*A": ("dA", "A")}


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@dataclass
class InputBatch:
    label: str
    W: np.ndarray
    A: np.ndarray
    dA: np.ndarray
    metadata: dict

    def pairs(self, selected):
        pairs = []
        for case in selected:
            left, right = CASE_OPERANDS[case]
            pairs.append((case, getattr(self, left), getattr(self, right).T))
        return pairs

    def snapshots(self):
        return {"W": self.W, "A": self.A, "dA": self.dA}


def _tensor(name, shape, seed, overrides, *, dtype=None):
    import torch
    from data_gen import gen_tensor
    options = dict(overrides or {})
    actual_seed = options.pop("seed", seed)
    target = dtype if dtype is not None else torch.bfloat16
    tensor, audit = gen_tensor(shape, dtype=target, preset=name, device="cpu", seed=actual_seed,
                               return_metadata=True, **options)
    values = tensor.float().numpy()
    audit["requested_overrides"] = overrides or {}
    audit["hash"] = array_hash(values)
    return values, audit


def basic_inputs(M, K, seed, overrides=None):
    overrides = overrides or {}
    W, w_info = _tensor("W", (M, K), seed, overrides.get("W"))
    A, a_info = _tensor("A", (M, K), seed + 1, overrides.get("A"))
    dA, da_info = _tensor("dA", (M, K), seed + 2, overrides.get("dA"))
    return InputBatch("base", W, A, dA, {"scenario": "base", "kind": "original_presets", "seed": seed,
                     "W": w_info, "A": a_info, "dA": da_info})


def a_outlier_batches(M, K, seed, maxima, fractions, overrides=None):
    overrides = overrides or {}
    base = basic_inputs(M, K, seed, overrides)
    batches = []
    for maximum in maxima:
        for fraction in fractions:
            options = {**overrides.get("A", {}), "outlier_max": maximum, "outlier_frac": fraction}
            A, audit = _tensor("A", (M, K), seed + 1, options)
            label = f"amax_{maximum:g}_frac_{fraction:g}"
            batches.append(InputBatch(label, base.W, A, base.dA,
                {"scenario": label, "kind": "A_outlier_grid", "seed": seed, "requested_amax": maximum,
                 "requested_outlier_frac": fraction, "W": base.metadata["W"], "A": audit, "dA": base.metadata["dA"]}))
    return batches


def fixed_outlier_batches(M, K, seed, coefficients, *, fraction=1e-4, maximum=10000.0,
                          sign_bias=0.55, include_clean=True, overrides=None, seeds=None,
                          outlier_dist="power3", outlier_min=1e-3):
    import torch
    overrides, seeds = overrides or {}, seeds or {}
    streams = {"W": seed, "A_clean": seed + 1, "dA": seed + 2,
               "positions": seed + 101, "values": seed + 202}
    for name, stream in (("W", "W"), ("A", "A_clean"), ("dA", "dA")):
        if "seed" in overrides.get(name, {}):
            streams[stream] = overrides[name]["seed"]
    streams.update(seeds)  # 独立入口的显式随机流覆盖继承的数据seed。
    options = {name: {k: v for k, v in overrides.get(name, {}).items() if k != "seed"} for name in ("W", "A", "dA")}
    W, w_audit = _tensor("W", (M, K), streams["W"], options["W"])
    dA, da_audit = _tensor("dA", (M, K), streams["dA"], options["dA"])
    clean_options = {**options["A"], "outlier_frac": 0.0}
    clean, clean_audit = _tensor("A", (M, K), streams["A_clean"], clean_options, dtype=torch.float32)
    count = int(M * K * fraction)
    if not 0 <= count <= M * K:
        raise ValueError("固定输入 outlier_frac 必须在 0..1 范围")
    pos_rng = torch.Generator(device="cpu").manual_seed(streams["positions"])
    val_rng = torch.Generator(device="cpu").manual_seed(streams["values"])
    positions = torch.randperm(M * K, generator=pos_rng)[:count].numpy()
    if outlier_dist == "power3":
        fixed_values = maximum * torch.rand(count, generator=val_rng) ** 3
    elif outlier_dist == "log_uniform" and 0 < outlier_min < maximum:
        fixed_values = torch.exp(torch.empty(count).uniform_(float(np.log(outlier_min)), float(np.log(maximum)), generator=val_rng))
    else:
        raise ValueError("固定离群值分布须为power3或满足0<min<max的log_uniform")
    signs = torch.where(torch.rand(count, generator=val_rng) < sign_bias, -1.0, 1.0)
    fixed_values = (fixed_values * signs).numpy()
    mask = np.ones(M * K, dtype=bool)
    mask[positions] = False
    body_hash = array_hash(clean.ravel()[mask])
    snapshots = {"W": W, "dA": dA, "A_clean_pre_bf16": clean, "positions": positions,
                 "fixed_outlier_values": fixed_values, "original_values": clean.ravel()[positions],
                 "row_indices": positions // K, "column_indices": positions % K}
    batches, controlled, outlier_rows = [], [], []
    for coefficient in ([None] if include_clean else []) + list(coefficients):
        if coefficient is not None and not np.isfinite(coefficient):
            raise ValueError("离群系数必须为有限值")
        raw = clean.copy()
        if coefficient is not None:
            raw.ravel()[positions] = coefficient * fixed_values
        if not np.array_equal(raw.ravel()[mask], clean.ravel()[mask]):
            raise AssertionError("非目标输入位置改变")
        A = torch.from_numpy(raw).to(torch.bfloat16).float().numpy()
        label = "clean" if coefficient is None else f"coeff_{coefficient:g}"
        snapshots[f"{label}_A_pre_bf16"], snapshots[f"{label}_A"] = raw, A
        audit = {**clean_audit, "dtype": "torch.bfloat16", "target_dtype": "torch.bfloat16",
                 "actual_injected_count": 0 if coefficient is None else count,
                 "actual_amax": float(np.abs(A).max()), "coefficient": coefficient,
                 "body_hash_pre_bf16": array_hash(raw.ravel()[mask]), "hash": array_hash(A),
                 "input_rounding": "torch.to(torch.bfloat16), RNE"}
        metadata = {"scenario": label, "kind": "strict_fixed_inputs", "seed": seed, "seeds": streams,
                    "fixed_outlier_dist": outlier_dist, "fixed_outlier_min": outlier_min,
                    "fixed_outlier_maximum": maximum, "fixed_sign_bias": sign_bias,
                    "coefficient": coefficient, "clean_is_distinct_from_zero_coefficient": True,
                    "W": w_audit, "A": audit, "dA": da_audit}
        batches.append(InputBatch(label, W, A, dA, metadata))
        controlled.append({"scenario": label, "coefficient": coefficient, "is_clean": coefficient is None,
                           "n_positions": count, "actual_amax": audit["actual_amax"], "body_hash": body_hash,
                           "non_target_input_unchanged": True})
        for index, position in enumerate(positions):
            outlier_rows.append({"scenario": label, "coefficient": coefficient, "flat_index": int(position),
                                 "row": int(position // K), "col": int(position % K),
                                 "clean_value": float(clean.ravel()[position]), "fixed_outlier_value": float(fixed_values[index]),
                                 "value_pre_bf16": float(raw.ravel()[position]), "value_bf16": float(A.ravel()[position])})
    return batches, snapshots, controlled, outlier_rows
