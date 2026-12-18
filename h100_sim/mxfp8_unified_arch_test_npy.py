#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v6：顺序仿真多份 .npy 数据与六套端到端方案；默认保留尾块并统一补 0 对齐。"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys
import traceback

import numpy as np

from mxfp8_inputs import CASE_OPERANDS, array_hash
from mxfp8_reports import safe_key
from mxfp8_unified_arch_sim import BLOCK_K
from mxfp8_unified_arch_test import (
    DEEPSEEK_V3_TILE_K,
    SAVE_FULL_RESULTS,
    build_scheme_configs,
    write_scheme_comparison,
)
from mxfp8_unified_experiments import run_experiment

PACKAGE_VERSION = "v6"

# 数据总目录与运行顺序。相对路径以本脚本所在目录为基准。
INPUT_DIR = Path("/mnt/mez/compare_test/data_BF16")
DATASET_NAMES = (
    "atten_qa",
    "atten_qb",
    "expr_down_W_1",
    "expr_down_W_2",
    "expr_down_W_3",
    "expr_down_W_4",
    "expr_up_W_1",
    "expr_up_W_2",
    "expr_up_W_3",
    "expr_up_W_4",
)
INPUT_FILES = {"W": "W.npy", "A": "A.npy", "dA": "dA.npy"}
# 按 case 指定两个原始 .npy 的 K 轴。0 为第一维，1 为第二维。
# M/N 取转置后左矩阵的前 M 行、右矩阵的前 N 列。None 表示取整维。
# K 可选，默认使用完整 K。zero_pad 保留尾块，drop_block32 复现旧 A6 入口。
# 在量化前统一选取 K 前缀，所有方案与 R0 使用同一对输入。
K_TAIL_POLICY = "zero_pad"
CASE_INPUTS = {
    "A*W":  {"left_k_axis": 1, "right_k_axis": 0, "M": None, "N": None},
    "W*dA": {"left_k_axis": 1, "right_k_axis": 1, "M": None, "N": None},
    "dA*A": {"left_k_axis": 0, "right_k_axis": 0, "M": None, "N": None},
}
# True 沿用 BF16 RNE 输入精度。False 将文件的 FP32 数值直接送入量化。
ROUND_INPUT_TO_BF16 = True


@dataclass
class NpyInputBatch:
    operands: dict
    metadata: dict

    def pairs(self, selected):
        return [(case, *self.operands[case]) for case in selected]

    def snapshots(self):
        arrays = {}
        for case, (X, Y) in self.operands.items():
            prefix = safe_key(case)
            arrays[f"{prefix}_X"] = X
            arrays[f"{prefix}_Y"] = Y
        return arrays


def _load_matrix(name, path):
    if path.suffix.lower() != ".npy":
        raise ValueError(f"{name} 须使用 .npy 文件，实际为 {path}")
    try:
        raw = np.load(path, mmap_mode="r", allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        raise ValueError(f"无法读取 {name} 的输入文件 {path}，{exc}") from exc
    if not isinstance(raw, np.ndarray):
        raw.close()
        raise ValueError(f"{name} 须使用单个 .npy 数组，文件为 {path}")
    if raw.ndim != 2 or not raw.size:
        raise ValueError(f"{name} 的输入文件须包含一个非空二维数组，文件为 {path}")
    if raw.dtype.kind != "f":
        raise ValueError(f"{name} 的输入须保存为浮点数值，实际 dtype={raw.dtype}。"
                         "BF16 张量可先转 FP32 再保存。")

    return raw


def _simulation_values(matrix, label):
    # 只复制采样后的区域，以原文件只读的方式准备实验输入。
    with np.errstate(over="ignore"):
        values = np.array(matrix, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(values).all():
        raise ValueError(f"{label} 的选取区域包含 NaN、Inf 或超出 FP32 范围的值")
    if ROUND_INPUT_TO_BF16:
        bits = values.view(np.uint32)
        # 半 ULP 以下舍去，恰在中点时由保留部分的最低位决定是否进位。
        tie_bit = (bits >> 16) & np.uint32(1)
        rounded = bits + np.uint32(0x7FFF) + tie_bit
        values = (rounded & np.uint32(0xFFFF0000)).view(np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f"{label} 的 BF16 RNE 转换发生溢出")
    return values


def _matrix_audit(values):
    return {
        "shape": values.shape, "dtype": str(values.dtype),
        "actual_amax": float(np.max(np.abs(values))), "hash": array_hash(values),
    }


def _sample_count(case, axis, requested, available):
    if requested is None:
        return available
    if type(requested) is not int or not 1 <= requested <= available:
        raise ValueError(f"{case} 的 {axis} 须在 1..{available} 范围内或设为 None，"
                         f"实际为 {requested!r}")
    return requested


def _prepare_case(case, sources, *, tail_policy="zero_pad"):
    options = CASE_INPUTS[case]
    left_name, right_name = CASE_OPERANDS[case]
    left_axis = options.get("left_k_axis")
    right_axis = options.get("right_k_axis")
    if any(type(axis) is not int or axis not in (0, 1) for axis in (left_axis, right_axis)):
        raise ValueError(f"{case} 的 left_k_axis 和 right_k_axis 须分别设为 0 或 1，"
                         f"实际为 {left_axis!r}、{right_axis!r}")

    left = sources[left_name]
    right = sources[right_name]
    if left_axis == 0:
        left = left.T
    if right_axis == 1:
        right = right.T
    original_k = left.shape[1]
    if original_k != right.shape[0]:
        raise ValueError(f"{case} 的 K 长度不匹配。{left_name} 的轴 {left_axis} 长度为 "
                         f"{original_k}，{right_name} 的轴 {right_axis} 长度为 {right.shape[0]}")
    if original_k <= 0:
        raise ValueError(f"{case} 的原始 K={original_k} 必须为正整数")

    M = _sample_count(case, "M", options.get("M"), left.shape[0])
    N = _sample_count(case, "N", options.get("N"), right.shape[1])
    requested_k = _sample_count(case, "K", options.get("K"), original_k)
    k = requested_k if tail_policy == "zero_pad" else requested_k - requested_k % BLOCK_K
    if not k:
        raise ValueError(f"{case} 的 K={requested_k} 不足一个完整 32 项块，无法使用 drop_block32")
    X = _simulation_values(left[:M, :k], f"{case} 的 {left_name}")
    Y = _simulation_values(right[:k, :N], f"{case} 的 {right_name}")
    pad_32 = (-k) % BLOCK_K
    pad_tile = (-k) % DEEPSEEK_V3_TILE_K
    audit = {
        "left_tensor": left_name, "right_tensor": right_name,
        "left_k_axis": left_axis, "right_k_axis": right_axis,
        "left_transposed": left_axis == 0, "right_transposed": right_axis == 1,
        "M": M, "N": N, "K": k, "K_original": original_k, "K_dropped": original_k - k,
        "K_before_block_trim": requested_k, "K_tail_dropped": requested_k - k,
        "tail_policy": tail_policy,
        "block_k": BLOCK_K,
        "K_pad_for_block32": pad_32,
        "K_pad_for_tile_k": pad_tile,
        "X": _matrix_audit(X), "Y": _matrix_audit(Y),
    }
    if k != original_k or pad_32 or pad_tile:
        print(
            f"{case} K={original_k}，选取 {requested_k} 项，{tail_policy} 后保留 {k} 项，"
            f"按 32 补 {pad_32} 个 0，按 {DEEPSEEK_V3_TILE_K} 补 {pad_tile} 个 0",
            flush=True,
        )
    return (X, Y), audit


def load_npy_inputs(cases=tuple(CASE_OPERANDS), *, input_dir=None, tail_policy=None):
    tail_policy = K_TAIL_POLICY if tail_policy is None else tail_policy
    if tail_policy not in ("zero_pad", "drop_block32"):
        raise ValueError("K_TAIL_POLICY 须为 zero_pad 或 drop_block32")
    folder = Path(INPUT_DIR if input_dir is None else input_dir).expanduser()
    directory = (Path(__file__).resolve().parent / folder).resolve()
    metadata = {
        "scenario": "npy", "kind": "npy", "seed": None,
        "package_version": PACKAGE_VERSION,
        "tail_policy": tail_policy,
        "dataset": directory.name, "input_dir": directory,
        "input_rounding": "FP32 to BF16 RNE" if ROUND_INPUT_TO_BF16 else "FP32 values",
        "cases": {},
    }
    sources, operands = {}, {}
    for case in cases:
        if case not in CASE_INPUTS:
            raise ValueError(f"CASE_INPUTS 缺少 {case!r} 的输入配置")
        for name in CASE_OPERANDS[case]:
            if name not in sources:
                path = (directory / Path(INPUT_FILES[name]).expanduser()).resolve()
                raw = _load_matrix(name, path)
                sources[name] = raw
                metadata[name] = {"path": path, "file_shape": raw.shape, "file_dtype": str(raw.dtype)}
        operands[case], metadata["cases"][case] = _prepare_case(case, sources, tail_policy=tail_policy)
    return NpyInputBatch(operands, metadata)


def main():
    scheme_configs = build_scheme_configs(file_inputs=True)
    schemes_str = ", ".join(scheme_configs)
    print(f"多方案统一 NPY 仿真 {PACKAGE_VERSION}（K 尾块策略 {K_TAIL_POLICY}）| 启用方案：{schemes_str}", flush=True)
    first_cfg = next(iter(scheme_configs.values()))
    input_root = (Path(__file__).resolve().parent / Path(INPUT_DIR).expanduser()).resolve()
    results = {}
    failed = []
    for index, dataset in enumerate(DATASET_NAMES, start=1):
        source = input_root / dataset
        print(f"\n[{index}/{len(DATASET_NAMES)}] 加载数据集 {dataset}，输入目录 {source}", flush=True)
        try:
            input_batch = load_npy_inputs(first_cfg.cases, input_dir=source)
        except Exception:
            failed.append(dataset)
            print(f"{dataset} 输入加载失败", file=sys.stderr, flush=True)
            traceback.print_exc()
            continue

        dataset_results = {}
        for s_idx, (scheme, cfg) in enumerate(scheme_configs.items(), start=1):
            scheme_config = replace(cfg, output_root=cfg.output_root / dataset / scheme)
            print(f"\n  [{dataset}] ({s_idx}/{len(scheme_configs)}) 运行方案: {scheme}", flush=True)
            try:
                dataset_results[scheme] = run_experiment(scheme_config, input_batch=input_batch)
            except Exception:
                failed.append(f"{dataset}/{scheme}")
                print(f"{dataset}/{scheme} 仿真失败", file=sys.stderr, flush=True)
                traceback.print_exc()

        results[dataset] = dataset_results
        if SAVE_FULL_RESULTS and len(dataset_results) > 1:
            comp_path = first_cfg.output_root / dataset / "scheme_comparison.csv"
            write_scheme_comparison(dataset_results, comp_path)
            print(f"  [{dataset}] Saved cross-scheme comparison: {comp_path}", flush=True)

    if failed:
        raise RuntimeError(f"仿真失败的任务为 {', '.join(failed)}")
    return results


if __name__ == "__main__":
    main()
