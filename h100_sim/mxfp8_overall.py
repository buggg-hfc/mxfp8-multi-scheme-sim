#!/usr/bin/env python3
"""A5/A6/B200 MXFP8 全矩阵误差。三种方案共用量化输入和两份 FP64 参考。"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import tempfile

from mxfp8_c_accel import load_c_kernel, set_accel_options
import mxfp8_dsv41_pt_runner as pt
from mxfp8_error_metrics import MetricContext
from mxfp8_reports import write_csv, write_json
from mxfp8_unified_arch_sim import MXFP8_SCHEMES
from mxfp8_unified_arch_test import build_scheme_configs
import mxfp8_unified_arch_test_npy as npy
from mxfp8_unified_experiments import (
    _prepare_case_operands, _simulate_for_scheme, compute_reference_pair,
)


METRICS = {
    "MAE": "err_mean", "MERE": "rel_mean", "MARE": "rel_max", "RMSE": "err_rmse",
    "NRMSE": "nrmse_rms", "KL_bits": "kl_bits",
    "NRMSE_std": "nrmse_std", "NRMSE_range": "nrmse_range",
}
GROUP = ("step", "case", "scheme", "width")
VALUES = tuple(f"{scope}_{name}" for scope in ("pure", "e2e") for name in METRICS)
DETAIL = ("module", "M", "K", "N", *GROUP, *VALUES)
SUMMARY = (*GROUP, "n", *VALUES)


def _inputs(args, missing):
    if args.bf16_root is None:
        for name in npy.DATASET_NAMES:
            folder = args.npy_root / name
            if not folder.is_dir():
                missing.append(str(folder))
                print(f"跳过缺失目录 {folder}", flush=True)
                continue
            yield "npy", name, npy.load_npy_inputs(input_dir=folder, tail_policy="zero_pad")
        return

    for step in pt.DEFAULT_STEPS:
        for layer in pt.DEFAULT_LAYERS:
            for module in pt.DEFAULT_MODULES:
                path = args.bf16_root / step / pt.DEFAULT_RANK / layer / module
                if not path.is_dir():
                    missing.append(str(path))
                    print(f"跳过缺失目录 {path}", flush=True)
                    continue
                for tag, _, batch in pt.load_module_batches(
                    path, step=step, rank=pt.DEFAULT_RANK, layer=layer, module=module,
                    cases=pt.DEFAULT_CASES, selected_experts=pt.DEFAULT_EXPERTS,
                ):
                    yield step, f"{pt.DEFAULT_RANK}/{layer}/{tag}", batch


def _evaluate(case, x, y, architectures):
    # All three architectures consume the same encoded bytes and scale codes.
    prepared = _prepare_case_operands(case, x, y, architectures[0], "e4m3", reference_dtype="fp64")
    r, r0 = compute_reference_pair(prepared, x, y, reference_dtype="fp64")
    del prepared["X_dq"], prepared["Y_dq"]
    contexts = {
        "pure": MetricContext(r, case=case, prepare_bins=False),
        "e2e": MetricContext(r0, case=case, prepare_bins=False, reference_kind="unquantized_input_fp64_matmul"),
    }
    for arch in architectures:
        print(f"  {case} {x.shape} @ {y.shape}  {arch.scheme} {arch.width_label()}", flush=True)
        output = _simulate_for_scheme(prepared, arch, "e4m3")[0]
        row = dict(case=case, M=x.shape[0], K=x.shape[1], N=y.shape[1],
                   scheme=arch.scheme, width=arch.width_label())
        for scope, context in contexts.items():
            metrics = context.evaluate_report_metrics(output, include_unbiasedness=False)
            row.update({f"{scope}_{name}": metrics[field] for name, field in METRICS.items()})
        del output
        yield row


def _medians(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in GROUP)].append(row)
    for key, group in grouped.items():
        result = dict(zip(GROUP, key))
        result["n"] = len(group)
        for k in VALUES:
            values = [row[k] for row in group if row[k] is not None]
            result[k] = median(values) if values else None
        yield result


def _sheet(name, columns, rows):
    return name, list(columns), [[r[k] for k in columns] for r in rows]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--npy-root", type=Path, help="包含 atten_qa 等模块的 data_BF16 目录")
    source.add_argument("--bf16-root", type=Path, help="DeepSeek BF16 module_dump 目录，使用默认步、层、rank 和专家")
    parser.add_argument("--output-root", type=Path, help="输出目录，默认在当前目录新建独立目录")
    parser.add_argument("--threads", type=int, default=32, help="C 快核的 CPU 线程数")
    parser.add_argument("--zero-block-scale-mode", choices=("nvidia_0x00", "legacy_0x7f"), default="nvidia_0x00")
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads 必须为正数")
    if args.bf16_root is None and args.npy_root is None:
        args.npy_root = Path(__file__).resolve().parents[2] / "data_BF16"
    # The .npy loader interprets relative paths against its own module.
    # CLI paths must instead be resolved relative to the caller's directory.
    root = (args.bf16_root or args.npy_root).expanduser().resolve()
    if args.bf16_root is not None:
        args.bf16_root = root
    else:
        args.npy_root = root
    if not root.is_dir():
        parser.error(f"输入目录不存在 {root}")
    out = args.output_root or Path(tempfile.mkdtemp(prefix="mxfp8-overall-", dir="."))
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for filename in ("detail.csv", "median.csv", "overall.xlsx", "settings.json"):
        if (out / filename).exists():
            parser.error(f"已有结果 {out / filename}，请换用新的输出目录")
    print(f"输入 {root}\n输出 {out}", flush=True)
    configs = build_scheme_configs(MXFP8_SCHEMES, file_inputs=True, reference_dtype="fp64",
                                    zero_block_scale_mode=args.zero_block_scale_mode)
    architectures = [cfg.architecture for cfg in configs.values()]
    set_accel_options(enabled=True, num_threads=args.threads)
    if load_c_kernel() is None:
        raise RuntimeError("C 快核加载失败，请检查 gcc 与编译日志")
    missing, rows = [], []
    settings = dict(input_root=root, input_kind="pt" if args.bf16_root else "npy",
                    architectures=architectures, cases=pt.DEFAULT_CASES, threads=args.threads,
                    reference_dtype="fp64", writeback_format="none", fp8_format="e4m3",
                    tail_policy="zero_pad", missing_directories=missing)
    if args.bf16_root:
        settings.update(steps=pt.DEFAULT_STEPS, layers=pt.DEFAULT_LAYERS, rank=pt.DEFAULT_RANK,
                        modules=pt.DEFAULT_MODULES, experts=pt.DEFAULT_EXPERTS)
    else:
        settings.update(datasets=npy.DATASET_NAMES, round_input_to_bf16=npy.ROUND_INPUT_TO_BF16)

    with (out / "detail.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=DETAIL)
        writer.writeheader()
        write_json(out / "settings.json", dict(settings, status="running"))
        for step, module, batch in _inputs(args, missing):
            print(f"[{step}] {module}", flush=True)
            for case, x, y in batch.pairs(pt.DEFAULT_CASES):
                for metrics in _evaluate(case, x, y, architectures):
                    row = dict(step=step, module=module, **metrics)
                    writer.writerow(row)
                    stream.flush()
                    rows.append(row)
    if not rows:
        write_json(out / "settings.json", dict(settings, status="no_inputs"))
        raise RuntimeError(f"没有有效输入，请检查 {root} 的模块目录与文件")
    summary = list(_medians(rows))
    write_csv(out / "median.csv", summary, fields=SUMMARY)
    pt.write_simple_xlsx(out / "overall.xlsx", [
        _sheet("跨模块中位数", SUMMARY, summary), _sheet("整体误差明细", DETAIL, rows),
    ])
    status = "completed_with_missing_directories" if missing else "completed"
    write_json(out / "settings.json", dict(settings, status=status, detail_rows=len(rows)))
    print(f"完成 {len(rows)} 条明细，跳过 {len(missing)} 个缺失目录。报告 {out / 'overall.xlsx'}", flush=True)


if __name__ == "__main__":
    main()
