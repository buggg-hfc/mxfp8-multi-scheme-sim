"""Regression suite covering GitHub Issues #1, #2, and #3.

Run from repository root:
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 python3 h100_sim/test_issues_regression.py
"""
from __future__ import annotations

import csv
import json
import zipfile
import math
import os
import subprocess
import sys
import tempfile
import types
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from mxfp8_c_accel import load_c_kernel, verify_c_kernel_bit_exact
from mxfp8_error_metrics import (
    DEFAULT_REFERENCE_DTYPE,
    MetricContext,
    apply_writeback,
    compute_reference_matmul,
    compute_unbiasedness_stats,
)
from mxfp8_quant import (
    dequantize_mxfp8,
    quantize_bf16_to_fp8_tensor,
    quantize_bf16_to_fp8_tile,
    quantize_bf16_to_mxfp8,
)
from mxfp8_unified_arch_sim import (
    ArchConfig,
    default_a5_config,
    default_a6_config,
    default_arch_config,
    default_b200_config,
    default_deepseek_v3_a5_config,
    default_deepseek_v3_config,
    default_h100_config,
    simulate_a5_matmul,
    simulate_b200_matmul,
    simulate_deepseek_v3_a5_matmul,
    simulate_deepseek_v3_matmul,
    simulate_matmul,
)
from mxfp8_unified_arch_test import build_config, write_scheme_comparison
from mxfp8_unified_debug import (
    diagnose_b200_zero_alignment,
    simulate_one_a5_output,
    simulate_one_b200_output,
    simulate_one_deepseek_v3_a5_output,
    simulate_one_deepseek_v3_output,
    simulate_one_output,
)
from mxfp8_unified_experiments import (
    ExperimentConfig,
    _baseline_architecture_for,
    _prepare_case_operands,
    _simulate_for_scheme,
    compute_reference_pair,
    run_experiment,
)


def _u32(val) -> int:
    return int(np.float32(val).view(np.uint32))


def _run_py_and_c(fn, *args, **kwargs):
    from mxfp8_c_accel import set_accel_options

    set_accel_options(enabled=False)
    try:
        py_out = fn(*args, **kwargs)
    finally:
        set_accel_options(enabled=True)
    c_out = fn(*args, **kwargs)
    return py_out, c_out


def _assert_3way_a5(A_fp8, A_sc, B_fp8, B_sc, cfg: ArchConfig, label: str, expected_u32: int | None = None):
    py_out, c_out = _run_py_and_c(simulate_a5_matmul, A_fp8, A_sc, B_fp8, B_sc, cfg)
    py_bits = py_out.view(np.uint32)
    c_bits = c_out.view(np.uint32)
    assert np.array_equal(py_bits, c_bits), (
        f"[A5 Py!=C] {label}: py=0x{int(py_bits.flat[0]):08X}, c=0x{int(c_bits.flat[0]):08X}"
    )
    M, N = py_out.shape
    for m in range(M):
        for n in range(N):
            tr = simulate_one_a5_output(A_fp8[m], A_sc[m], B_fp8[:, n], B_sc[:, n], cfg, 0)
            s_bits = _u32(tr["output_fp32"])
            # Normalize -0.0 to +0.0 as A5 kernels do for exact zero
            if (s_bits & 0x7FFFFFFF) == 0:
                s_bits = 0
            p_bits = int(py_bits[m, n])
            if (p_bits & 0x7FFFFFFF) == 0:
                p_bits = 0
            assert p_bits == s_bits, (
                f"[A5 Py!=Scalar] {label}[{m},{n}]: py=0x{p_bits:08X}, scalar=0x{s_bits:08X}"
            )
    if expected_u32 is not None:
        got = int(py_bits.flat[0])
        assert got == expected_u32, (
            f"[A5 Value] {label}: expected=0x{expected_u32:08X}, got=0x{got:08X}"
        )
    return py_out


def _assert_3way_b200(A_fp8, A_sc, B_fp8, B_sc, cfg: ArchConfig, label: str, expected_u32: int | None = None):
    py_out, c_out = _run_py_and_c(simulate_b200_matmul, A_fp8, A_sc, B_fp8, B_sc, cfg)
    py_bits = py_out.view(np.uint32)
    c_bits = c_out.view(np.uint32)
    assert np.array_equal(py_bits, c_bits), (
        f"[B200 Py!=C] {label}: py=0x{int(py_bits.flat[0]):08X}, c=0x{int(c_bits.flat[0]):08X}"
    )
    M, N = py_out.shape
    for m in range(M):
        for n in range(N):
            tr = simulate_one_b200_output(A_fp8[m], A_sc[m], B_fp8[:, n], B_sc[:, n], cfg, 0)
            s_bits = _u32(tr["output_fp32"])
            assert int(py_bits[m, n]) == s_bits, (
                f"[B200 Py!=Scalar] {label}[{m},{n}]: py=0x{int(py_bits[m,n]):08X}, scalar=0x{s_bits:08X}"
            )
    if expected_u32 is not None:
        got = int(py_bits.flat[0])
        assert got == expected_u32, (
            f"[B200 Value] {label}: expected=0x{expected_u32:08X}, got=0x{got:08X}"
        )
    return py_out


def _bf16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)).view(np.float32)


def _make_issue1_samples():
    rng = np.random.default_rng(42)
    x_dense = _bf16(rng.normal(size=(32, 4096)) * (2.0 ** -16))
    y = _bf16(rng.normal(size=(4096, 32)))
    x_zero32 = x_dense.copy()
    x_zero32.reshape(32, -1, 32)[:, 3::4, :] = 0.0
    x_zero32_16 = x_zero32.copy()
    x_zero32_16.reshape(32, -1, 32)[:, 1::4, :16] = 0.0
    return {"dense": (x_dense, y), "zero32": (x_zero32, y), "zero32+16": (x_zero32_16, y)}


# ============================================================
# Issue #1 Tests
# ============================================================


def test_issue1_unbiasedness_5way_and_writeback():
    # 1) Zeroing must NOT be counted as sign flip (Issue #1 minimal repro)
    ub_zero = compute_unbiasedness_stats(np.zeros(2), np.array([1.0, -1.0]))
    assert ub_zero["sign_flip_pct"] == 0.0
    assert ub_zero["zeroed_pct"] == 100.0
    assert ub_zero["same_sign_amplified_pct"] == 0.0
    assert ub_zero["same_sign_shrunk_pct"] == 0.0
    assert ub_zero["same_sign_equal_pct"] == 0.0
    assert ub_zero["n_ref_zero_nonzero_out"] == 0

    # 2) Strict opposite sign
    ub_flip = compute_unbiasedness_stats(np.array([-2.0, 0.5]), np.array([1.0, -1.0]))
    assert ub_flip["sign_flip_pct"] == 100.0
    assert ub_flip["zeroed_pct"] == 0.0

    # 3) Exact equal
    ub_eq = compute_unbiasedness_stats(np.array([1.0, -3.5]), np.array([1.0, -3.5]))
    assert ub_eq["same_sign_equal_pct"] == 100.0
    assert ub_eq["sign_flip_pct"] == 0.0
    assert ub_eq["zeroed_pct"] == 0.0

    # 4) All 5 classes + R=0 & Y!=0 + R=0 & Y=0
    ref = np.array([1.0, -1.0, 2.0, -2.0, 3.0, 0.0, 0.0, 0.0])
    out = np.array([-0.5, 0.0, 3.0, -1.0, 3.0, 0.25, -0.5, 0.0])
    ub_mix = compute_unbiasedness_stats(out, ref)
    assert math.isclose(ub_mix["sign_flip_pct"], 20.0)
    assert math.isclose(ub_mix["zeroed_pct"], 20.0)
    assert math.isclose(ub_mix["same_sign_amplified_pct"], 20.0)
    assert math.isclose(ub_mix["same_sign_shrunk_pct"], 20.0)
    assert math.isclose(ub_mix["same_sign_equal_pct"], 20.0)
    total_pct = (
        ub_mix["sign_flip_pct"]
        + ub_mix["zeroed_pct"]
        + ub_mix["same_sign_amplified_pct"]
        + ub_mix["same_sign_shrunk_pct"]
        + ub_mix["same_sign_equal_pct"]
    )
    assert math.isclose(total_pct, 100.0, rel_tol=1e-12)
    assert ub_mix["n_ref_zero_nonzero_out"] == 2

    # 5) Empty nonzero denominator (all-zero reference)
    ub_empty = compute_unbiasedness_stats(np.array([0.0, 1e-3, -2.0]), np.zeros(3))
    for k in (
        "sign_flip_pct",
        "zeroed_pct",
        "same_sign_amplified_pct",
        "same_sign_shrunk_pct",
        "same_sign_equal_pct",
    ):
        assert ub_empty[k] is None, f"Expected None for {k} when R==0 everywhere, got {ub_empty[k]}"
    assert ub_empty["n_ref_zero_nonzero_out"] == 2

    # 6) Explicit writeback helper (returns float64 rounded to target format)
    vals = np.array([1.0 + 2.0 ** -8, 1.0 + 3.0 * (2.0 ** -8)], dtype=np.float64)
    wb_none = apply_writeback(vals, "none")
    assert wb_none.dtype == np.float64 and np.array_equal(wb_none, vals)
    wb_fp32 = apply_writeback(vals, "fp32")
    assert wb_fp32.dtype == np.float64 and np.array_equal(wb_fp32, vals.astype(np.float32).astype(np.float64))
    wb_bf16 = apply_writeback(vals, "bf16")
    assert wb_bf16.dtype == np.float64
    # 1.0 + 2^-8 is an exact half-way tie between 1.0 (even) and 1.0+2^-7 (odd) -> RNE rounds to 1.0
    # 1.0 + 3*2^-8 is half-way between 1.0+2^-7 (odd) and 1.0+2^-6 (even) -> RNE rounds to 1.0+2^-6
    assert wb_bf16[0] == 1.0
    assert wb_bf16[1] == 1.0 + 2.0 ** -6
    ctx_bf16 = MetricContext(vals, writeback_format="bf16")
    assert ctx_bf16.evaluate(np.array([1.0, 1.0 + 2.0 ** -6]))["err_mean"] == 0.0
    print("[PASS] test_issue1_unbiasedness_5way_and_writeback")


def test_issue1_direct_bf16_writeback():
    # Every adjacent finite BF16 pair, including subnormals and exponent transitions.
    values = (np.arange(0x7F80, dtype=np.uint32) << 16).view(np.float32).astype(np.float64)
    lo, hi = values[:-1], values[1:]
    midpoint = (lo + hi) / 2
    even = np.where(np.arange(lo.size) % 2 == 0, lo, hi)
    for sign in (1, -1):
        for arr, expected in ((np.nextafter(midpoint, lo), lo), (midpoint, even),
                              (np.nextafter(midpoint, hi), hi)):
            result = apply_writeback(sign * arr, "bf16")
            np.testing.assert_array_equal(result.view(np.uint64), (sign * expected).view(np.uint64))
    with np.testing.assert_raises(ValueError):
        apply_writeback([2.0 ** 128 - 2.0 ** 119], "bf16")
    ref = np.array([1 + 2.0 ** -8 + 2.0 ** -25])
    assert apply_writeback(ref, "bf16").item() == 1.0078125
    assert apply_writeback(ref, "fp32_then_bf16").item() == 1.0
    for fmt, pct in (("bf16", 0.0), ("fp32_then_bf16", 100.0)):
        stats = MetricContext(ref, writeback_format=fmt).evaluate(np.ones(1))
        assert stats["same_sign_equal_pct"] == pct
    print("[PASS] test_issue1_direct_bf16_writeback")


def test_issue1_fp64_reference_and_same_rounding_baseline():
    assert DEFAULT_REFERENCE_DTYPE == "fp64"
    for scheme in ("h100_tensor_fp8", "deepseek_v3_fp8", "deepseek_v3_a5", "a5_mxfp8", "a6_mxfp8", "b200_mxfp8"):
        cfg = build_config(scheme)
        assert cfg.reference_dtype == "fp64", f"{scheme} default reference_dtype should be fp64"

    # Baseline rounding must match candidate rounding
    b200_rz = replace(default_b200_config(), fp32_rounding="rz")
    base_b200_rz, _, b_rnd = _baseline_architecture_for(b200_rz)
    assert b_rnd == "rz" and base_b200_rz.fp32_rounding == "rz" and base_b200_rz.align_frac_bits is None

    h100_rz = replace(default_h100_config(), fp22_rounding="rz")
    base_h100_rz, _, h_rnd = _baseline_architecture_for(h100_rz)
    assert h_rnd == "rz" and base_h100_rz.fp22_rounding == "rz" and base_h100_rz.align_frac_bits is None

    # Issue #1 dense/zero32/zero32+16 FP64 reference parity check
    samples = _make_issue1_samples()
    expected = {
        "dense": (5.807e-11, 1.9961e-10, 7.7104e-11, 3.7436e-5, 3.7436e-5),
        "zero32": (None, 1.7177e-10, 6.3684e-7, 3.1924e-5, 3.1994e-5),
        "zero32+16": (None, 1.5199e-10, 6.3339e-7, 2.8610e-5, 2.8651e-5),
    }
    a5_arch = build_config("a5_mxfp8").architecture
    b200_arch = build_config("b200_mxfp8").architecture
    for mode, (x, y) in samples.items():
        prep64 = _prepare_case_operands("dA*A", x, y, a5_arch, "e4m3", reference_dtype="fp64")
        prep32 = _prepare_case_operands("dA*A", x, y, a5_arch, "e4m3", reference_dtype="fp32")
        assert prep64["X_dq"].dtype == np.float64 and prep64["Y_dq"].dtype == np.float64
        assert prep32["X_dq"].dtype == np.float32 and prep32["Y_dq"].dtype == np.float32
        r64, r0_64 = compute_reference_pair(prep64, x, y, reference_dtype="fp64")
        r32, r0_32 = compute_reference_pair(prep32, x, y, reference_dtype="fp32")
        assert r64.dtype == np.float64 and r0_64.dtype == np.float64
        assert r32.dtype == np.float32 and r0_32.dtype == np.float32

        ref_diff = float(np.sqrt(np.mean((r32.astype(np.float64) - r64) ** 2)))
        out_a5 = _simulate_for_scheme(prep64, a5_arch, "e4m3")[0]
        out_b200 = _simulate_for_scheme(prep64, b200_arch, "e4m3")[0]
        a5_pure = float(np.sqrt(np.mean((out_a5.astype(np.float64) - r64) ** 2)))
        b200_pure = float(np.sqrt(np.mean((out_b200.astype(np.float64) - r64) ** 2)))
        a5_e2e = float(np.sqrt(np.mean((out_a5.astype(np.float64) - r0_64) ** 2)))
        b200_e2e = float(np.sqrt(np.mean((out_b200.astype(np.float64) - r0_64) ** 2)))

        exp_ref, exp_a5_p, exp_b200_p, exp_a5_e, exp_b200_e = expected[mode]
        if exp_ref is not None:
            assert math.isclose(ref_diff, exp_ref, rel_tol=1e-2), f"ref_diff={ref_diff}"
        assert math.isclose(a5_pure, exp_a5_p, rel_tol=2e-3), f"{mode} a5_pure={a5_pure}"
        assert math.isclose(b200_pure, exp_b200_p, rel_tol=2e-3), f"{mode} b200_pure={b200_pure}"
        assert math.isclose(a5_e2e, exp_a5_e, rel_tol=2e-3), f"{mode} a5_e2e={a5_e2e}"
        assert math.isclose(b200_e2e, exp_b200_e, rel_tol=2e-3), f"{mode} b200_e2e={b200_e2e}"
        if mode == "zero32":
            assert math.isclose(prep64["left_zero_block_pct"], 25.0, abs_tol=1e-9)
        elif mode == "dense":
            assert prep64["left_zero_block_pct"] == 0.0
    print("[PASS] test_issue1_fp64_reference_and_same_rounding_baseline")


def test_issue1_end_to_end_experiment_and_results_parser():
    from mxfp8_inputs import InputBatch

    rng = np.random.default_rng(7)
    A = _bf16(rng.normal(size=(16, 64)) * 0.5)
    W = _bf16(rng.normal(size=(16, 64)) * 0.5)
    dA = _bf16(rng.normal(size=(16, 64)) * 1e-3)
    for ref_dt, expected_quant_label in (("fp64", "仅量化(FP64累加)"), ("fp32", "仅量化(FP32累加)")):
        batch = InputBatch(f"tiny_{ref_dt}", W, A, dA, {"dataset": f"tiny_{ref_dt}"})
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "exp_root"
            for scheme in ("a5_mxfp8", "a6_mxfp8", "b200_mxfp8"):
                cfg = build_config(scheme, file_inputs=True, reference_dtype=ref_dt)
                cfg = replace(cfg, output_root=root / scheme, make_plot=False, save_outputs_npz=False, cpu_threads=2)
                out = run_experiment(cfg, input_batch=batch)
                run_dir = Path(out["output_dir"])
                # Check CSV metadata has dynamic reference_kind and direct_vs_baseline
                with (run_dir / "error_contributions.csv").open(encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                assert rows, "error_contributions.csv is empty"
                assert rows[0]["reference_dtype"] == ref_dt
                assert rows[0]["reference_kind"] == f"dequantized_{ref_dt}_matmul"
                assert float(rows[0]["direct_vs_baseline_rmse"]) >= 0.0
                assert float(rows[0]["direct_vs_baseline_mae"]) >= 0.0
                assert "signed_metric_increment" in rows[0]["method"]

                with (run_dir / "error_contributions_quant.csv").open(encoding="utf-8") as f:
                    qrows = list(csv.DictReader(f))
                assert qrows[0]["reference_kind"] == f"unquantized_input_{ref_dt}_matmul"

            # Run fp8_error_contributions_to_results_H100.py on root
            cmd = [
                sys.executable,
                str(REPO_ROOT / "fp8_error_contributions_to_results_H100.py"),
                str(root),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert res.returncode == 0, f"Parser failed ({ref_dt}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            merged_csv = root / "results_all_schemes_merged.csv"
            binned_csv = root / "results_all_schemes_binned.csv"
            assert merged_csv.exists(), f"Missing {merged_csv}"
            assert binned_csv.exists(), f"Missing {binned_csv}"
            text = merged_csv.read_text(encoding="utf-8-sig")
            assert expected_quant_label in text, f"Expected {expected_quant_label!r} in {merged_csv}"
            btext = binned_csv.read_text(encoding="utf-8-sig")
            assert "A6 端到端 MXFP8" in text and "A6 端到端 MXFP8" in btext
            assert expected_quant_label in btext, f"Expected {expected_quant_label!r} in {binned_csv}"
    print("[PASS] test_issue1_end_to_end_experiment_and_results_parser")


def test_issue1_reject_mixed_comparisons():
    from mxfp8_inputs import InputBatch
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import fp8_error_contributions_to_results_H100 as parser

    rng = np.random.default_rng(12)
    batch = InputBatch("tiny", *[_bf16(rng.normal(size=(5, 35))) for _ in range(3)], {})
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        results, pairs = {}, []
        for scheme, dtype in (("a5_mxfp8", "fp64"), ("b200_mxfp8", "fp32")):
            cfg = build_config(scheme, file_inputs=True, reference_dtype=dtype, writeback_format="bf16")
            cfg = replace(cfg, output_root=root / scheme, cases=("A*W",), make_plot=False,
                          save_outputs_npz=True, cpu_threads=2)
            res = results[scheme] = run_experiment(cfg, input_batch=batch)
            path = Path(res["output_dir"])
            with np.load(path / "outputs.npz") as arrays:
                measured = apply_writeback(arrays["A_W_output"], "bf16")
                np.testing.assert_array_equal(measured, arrays["A_W_measured_output"])
                np.testing.assert_array_equal(arrays["A_W_error_vs_R0"],
                                              measured - apply_writeback(arrays["A_W_R0"], "bf16"))
                delta = measured - apply_writeback(arrays["A_W_B"], "bf16")
                assert res["contributions"][0]["direct_vs_baseline_rmse"] == np.sqrt(np.mean(delta ** 2))
            pairs.append((scheme, *[parser.load_binned_dataset(path / name)[1] for name in
                                     ("error_binned_contributions.csv", "error_binned_contributions_quant.csv")]))
        target = root / "scheme_comparison.csv"
        with np.testing.assert_raises_regex(ValueError, "reference_dtype"):
            write_scheme_comparison(results, target)
        assert not target.exists()
        with np.testing.assert_raises_regex(ValueError, "reference_dtype"):
            parser.format_cross_scheme_binned_rows(pairs, parser.Config())
        proc = subprocess.run([sys.executable, parser.__file__, str(root), "--no-xlsx"],
                              capture_output=True, text=True, check=False)
        assert proc.returncode != 0 and "reference_dtype" in proc.stderr
        assert not (root / "results_all_schemes_merged.csv").exists()

        # Start from matching tables and vary just one field in both decomposition tables.
        _, std, quant = pairs[0]
        case = std.case_order[0]
        for key in ("x_sha256", "y_sha256", "writeback_format", "m", "bin_edges"):
            altered = []
            for ds in (std, quant):
                fields = list(ds.merge_contexts[case])
                fields[parser.MERGE_MATCH_FIELDS.index(key)] = "different"
                altered.append(replace(ds, merge_contexts={case: tuple(fields)}))
            with np.testing.assert_raises_regex(ValueError, key):
                parser.format_cross_scheme_binned_rows([pairs[0], ("other", *altered)], parser.Config())
        bins = dict(std.bins_by_case[case])
        first = next(iter(bins))
        bins[first] = replace(bins[first], n_bin=bins[first].n_bin + 1)
        altered = [replace(ds, bins_by_case={case: bins}) for ds in (std, quant)]
        with np.testing.assert_raises_regex(ValueError, "bin="):
            parser.format_cross_scheme_binned_rows([pairs[0], ("other", *altered)], parser.Config())
        legacy = parser._normalize_eval_fields({"reference_kind": "dequantized_fp32_matmul"}, 1)
        assert legacy["reference_dtype"] == "fp32" and legacy["writeback_format"] == "none"
    print("[PASS] test_issue1_reject_mixed_comparisons")


class _FakeTensor:
    def __init__(self, arr: np.ndarray):
        self._arr = np.ascontiguousarray(arr)
        self.shape = self._arr.shape
        self.dtype = f"torch.{self._arr.dtype}"

    def numpy(self):
        return self._arr

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        return _FakeTensor(self._arr.reshape(shape))

    def view(self, dtype):
        if dtype == "bfloat16":
            return _FakeTensor(self._arr.view(np.uint16))
        if isinstance(dtype, type) and issubclass(dtype, np.generic):
            return _FakeTensor(self._arr.view(dtype))
        raise NotImplementedError(dtype)

    def tolist(self):
        return self._arr.tolist()

    def float(self):
        if self._arr.dtype == np.uint16:
            u32 = self._arr.astype(np.uint32) << np.uint32(16)
            return _FakeTensor(u32.view(np.float32))
        return _FakeTensor(self._arr.astype(np.float32))

    def to(self, dtype):
        return self.float() if dtype == "float32" else _FakeTensor(self._arr)

    def contiguous(self):
        return _FakeTensor(np.ascontiguousarray(self._arr))

    def detach(self):
        return self

    def cpu(self):
        return self


def test_issue1_single_rank_sim_vs_rank_accum_parity():
    """Verify single-rank --mode sim and --mode rank_accum match identically under both fp64 and fp32."""
    import pickle

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float32 = "float32"
    fake_torch.uint8 = np.uint8
    fake_torch.int32 = np.int32
    fake_torch.int64 = np.int64

    def _fake_load(path, map_location="cpu", weights_only=False):
        with open(path, "rb") as f:
            return pickle.load(f)

    fake_torch.load = _fake_load

    def _pack_bf16_payload(arr_f32: np.ndarray) -> dict:
        u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
        u16 = (u32 >> np.uint32(16)).astype(np.uint16)
        raw_u8 = u16.view(np.uint8)
        return {
            "raw": _FakeTensor(raw_u8),
            "dtype": "torch.bfloat16",
            "shape": list(arr_f32.shape),
            "stride": [int(s // 2) for s in u16.strides],
            "element_size": 2,
        }

    saved_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        # Reload/import runner under fake torch if torch is absent
        import importlib
        import mxfp8_dsv41_pt_runner as runner
        importlib.reload(runner)

        rng = np.random.default_rng(123)
        act = _bf16(rng.normal(size=(64, 64)) * 0.5)
        w = _bf16(rng.normal(size=(64, 32)) * 0.5)
        dact = _bf16(rng.normal(size=(64, 32)) * 1e-3)

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            mod_dir = td_path / "bf16" / "step_0001" / "rank_0" / "layer_00" / "attn.wq_a"
            mod_dir.mkdir(parents=True, exist_ok=True)
            with (mod_dir / "activation.pt").open("wb") as f:
                pickle.dump({"records": [{"phase": "forward", "consumer_role": "forward", "payload": _pack_bf16_payload(act)}]}, f)
            with (mod_dir / "weights.pt").open("wb") as f:
                pickle.dump({"records": [{"phase": "forward", "consumer_role": "forward", "payload": _pack_bf16_payload(w)}]}, f)
            with (mod_dir / "activation_grad.pt").open("wb") as f:
                pickle.dump({"records": [{"phase": "backward", "consumer_role": "dgrad", "payload": _pack_bf16_payload(dact)}]}, f)

            for ref_dt, wb in (("fp64", "none"), ("fp32", "none"), ("fp64", "bf16"),
                               ("fp64", "fp32_then_bf16"), ("fp64", "fp32")):
                out_sim = td_path / f"out_sim_{ref_dt}"
                out_ra = td_path / f"out_ra_{ref_dt}"
                sim_args = runner.parse_args([
                    "--mode", "sim",
                    "--bf16-root", str(td_path / "bf16"),
                    "--output-root", str(out_sim),
                    "--steps", "step_0001",
                    "--rank", "rank_0",
                    "--layers", "layer_00",
                    "--modules", "attn.wq_a",
                    "--schemes", "a5_mxfp8,a6_mxfp8,b200_mxfp8",
                    "--cases", "dA*A",
                    "--reference-dtype", ref_dt,
                    "--writeback-format", wb,
                    "--no-save-per-run",
                ])
                ra_args = runner.parse_args([
                    "--mode", "rank_accum",
                    "--bf16-root", str(td_path / "bf16"),
                    "--output-root", str(out_ra),
                    "--steps", "step_0001",
                    "--layers", "layer_00",
                    "--modules", "attn.wq_a",
                    "--schemes", "a5_mxfp8,a6_mxfp8,b200_mxfp8",
                    "--reference-dtype", ref_dt,
                    "--writeback-format", wb,
                ])
                runner.run_sim_mode(sim_args)
                runner.run_rank_accum_mode(ra_args)
                with (out_sim / "dsv41_steps_unbiasedness_summary.csv").open(encoding="utf-8") as f:
                    sim_rows = {
                        (r["scheme"], r["scope"]): r
                        for r in csv.DictReader(f)
                        if r.get("role") == "candidate"
                    }
                with (out_ra / "dsv41_rank_accum_unbiasedness.csv").open(encoding="utf-8") as f:
                    ra_rows = {(r["scheme"], r["scope"]): r for r in csv.DictReader(f)}

                assert set(sim_rows.keys()) == set(ra_rows.keys()) == {
                    ("a5_mxfp8", "pure"), ("a5_mxfp8", "e2e"),
                    ("a6_mxfp8", "pure"), ("a6_mxfp8", "e2e"),
                    ("b200_mxfp8", "pure"), ("b200_mxfp8", "e2e"),
                }
                for key in sim_rows:
                    s_r = sim_rows[key]
                    r_r = ra_rows[key]
                    assert s_r["reference_dtype"] == ref_dt == r_r["reference_dtype"]
                    assert s_r["writeback_format"] == wb == r_r["writeback_format"]
                    assert "total_block_evals" not in s_r and "total_block_evals" not in r_r
                    assert s_r["x_sha256"] == r_r["x_sha256"]
                    assert s_r["y_sha256"] == r_r["y_sha256"]
                    assert math.isclose(float(s_r["err_rmse"]), float(r_r["avg_rmse"]), rel_tol=1e-12, abs_tol=1e-30), (
                        f"{ref_dt} {key} RMSE mismatch: sim={s_r['err_rmse']} vs ra={r_r['avg_rmse']}"
                    )
                    assert math.isclose(float(s_r["bias_mean"]), float(r_r["bias_mean"]), rel_tol=1e-12, abs_tol=1e-30)
                    assert math.isclose(float(s_r["signed_bias_mean"]), float(r_r["signed_bias_mean"]), rel_tol=1e-12, abs_tol=1e-30)
    finally:
        if saved_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved_torch
    print("[PASS] test_issue1_single_rank_sim_vs_rank_accum_parity")


def test_rank_accum_without_weights_pt():
    """Verify real load_module_batches + rank_accum works on ranks without weights.pt (dense & MoE)."""
    import importlib
    import pickle

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.float32 = "float32"
    fake_torch.uint8 = np.uint8
    fake_torch.int32 = np.int32
    fake_torch.int64 = np.int64

    def _fake_load(path, map_location="cpu", weights_only=False):
        with open(path, "rb") as f:
            return pickle.load(f)

    fake_torch.load = _fake_load

    def _pack_bf16_payload(arr_f32: np.ndarray) -> dict:
        u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
        u16 = (u32 >> np.uint32(16)).astype(np.uint16)
        raw_u8 = u16.view(np.uint8)
        return {
            "raw": _FakeTensor(raw_u8),
            "dtype": "torch.bfloat16",
            "shape": list(arr_f32.shape),
            "stride": [int(s // 2) for s in u16.strides],
            "element_size": 2,
        }

    def _pack_int64_payload(arr_i64: np.ndarray) -> dict:
        a = np.ascontiguousarray(arr_i64, dtype=np.int64)
        return {
            "raw": _FakeTensor(a.view(np.uint8)),
            "dtype": "torch.int64",
            "shape": list(a.shape),
            "stride": [int(s // 8) for s in a.strides],
            "element_size": 8,
        }

    saved_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        import mxfp8_dsv41_pt_runner as runner
        importlib.reload(runner)

        rng = np.random.default_rng(456)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for rank in ("rank_0", "rank_1"):
                # 1) Dense module: rank_1 omits weights.pt
                d_dir = td_path / "bf16" / "step_0001" / rank / "layer_00" / "attn.wq_a"
                d_dir.mkdir(parents=True, exist_ok=True)
                act = _bf16(rng.normal(size=(64, 64)) * 0.5)
                dact = _bf16(rng.normal(size=(64, 32)) * 1e-3)
                with (d_dir / "activation.pt").open("wb") as f:
                    pickle.dump({"identity": {"rank": rank}, "records": [{"phase": "forward", "consumer_role": "forward", "payload": _pack_bf16_payload(act)}]}, f)
                with (d_dir / "activation_grad.pt").open("wb") as f:
                    pickle.dump({"identity": {"rank": rank}, "records": [{"phase": "backward", "consumer_role": "dgrad", "payload": _pack_bf16_payload(dact)}]}, f)
                if rank == "rank_0":
                    w = _bf16(rng.normal(size=(64, 32)) * 0.5)
                    with (d_dir / "weights.pt").open("wb") as f:
                        pickle.dump({"identity": {"rank": rank}, "records": [{"phase": "forward", "consumer_role": "forward", "payload": _pack_bf16_payload(w)}]}, f)

                # 2) MoE module with 2 experts: rank_1 omits weights.pt, group_list carried by activation.pt
                m_dir = td_path / "bf16" / "step_0001" / rank / "layer_00" / "ffn.experts.down_proj"
                m_dir.mkdir(parents=True, exist_ok=True)
                g_ends = _pack_int64_payload(np.array([32, 64], dtype=np.int64))
                m_act = _bf16(rng.normal(size=(64, 32)) * 0.5)
                m_dact = _bf16(rng.normal(size=(64, 64)) * 1e-3)
                with (m_dir / "activation.pt").open("wb") as f:
                    pickle.dump({"identity": {"rank": rank}, "records": [{"phase": "forward", "consumer_role": "forward", "payload": _pack_bf16_payload(m_act), "group_list": g_ends}]}, f)
                with (m_dir / "activation_grad.pt").open("wb") as f:
                    pickle.dump({"identity": {"rank": rank}, "records": [{"phase": "backward", "consumer_role": "dgrad", "payload": _pack_bf16_payload(m_dact), "group_list": g_ends}]}, f)
                if rank == "rank_0":
                    m_w = _bf16(rng.normal(size=(2, 32, 64)) * 0.5)
                    with (m_dir / "weights.pt").open("wb") as f:
                        pickle.dump({"identity": {"rank": rank}, "records": [{"phase": "forward", "consumer_role": "forward", "payload": _pack_bf16_payload(m_w), "group_list": g_ends}]}, f)

            # Requesting A*W on rank_1 (no weights.pt) must still fail cleanly with FileNotFoundError
            with np.testing.assert_raises(FileNotFoundError):
                runner.load_module_batches(
                    td_path / "bf16" / "step_0001" / "rank_1" / "layer_00" / "attn.wq_a",
                    step="step_0001", rank="rank_1", layer="layer_00", module="attn.wq_a",
                    cases=("A*W",), selected_experts=(0,),
                )

            out_ra = td_path / "out_ra"
            args = runner.parse_args([
                "--mode", "rank_accum",
                "--bf16-root", str(td_path / "bf16"),
                "--output-root", str(out_ra),
                "--steps", "step_0001",
                "--layers", "layer_00",
                "--modules", "attn.wq_a,ffn.experts.down_proj",
                "--experts", "0",
                "--schemes", "a5_mxfp8,a6_mxfp8,b200_mxfp8",
                "--reference-dtype", "fp64",
            ])
            runner.run_rank_accum_mode(args)
            with (out_ra / "dsv41_rank_accum_unbiasedness.csv").open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            # 2 modules x 2 ranks x 3 schemes x 2 scopes = 24 rows
            assert len(rows) == 24, f"Expected 24 rows, got {len(rows)}"
            r2_mods = {(r["module"], r["expert"]) for r in rows if int(r["n_ranks_accum"]) == 2}
            assert r2_mods == {("attn.wq_a", ""), ("ffn.experts.down_proj", "0")}, f"Got {r2_mods}"
    finally:
        if saved_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved_torch
    print("[PASS] test_rank_accum_without_weights_pt")


# ============================================================
# Issue #2 Tests (B200 MXFP8)
# ============================================================


def test_issue2_multirank_audit_and_diagnostics():
    import mxfp8_dsv41_pt_runner as runner
    from mxfp8_unified_experiments import B200_DIAG_COUNTS

    samples = _make_issue1_samples()
    batches = {}
    for rank, sample, k in (("rank_0", "zero32", 128), ("rank_1", "dense", 33)):
        x, y = samples[sample]
        y = y[:k, :3].copy()
        if rank == "rank_1":
            y[32:] = 0.0
        batches[rank] = runner._build_case_batch(y, np.zeros((3, 2)), x[:2, :k].T,
                                                 cases=("dA*A",), meta_extra={})

    def load(module_dir, *, rank, **kwargs):
        return [("attn.wq_a", None, batches[rank])]

    def read(path):
        with path.open(encoding="utf-8-sig") as stream:
            return [r for r in csv.DictReader(stream) if r["scope"] == "pure"
                    and r.get("role", "candidate") == "candidate"]

    with tempfile.TemporaryDirectory() as td, patch.object(runner, "load_module_batches", load):
        root = Path(td)
        for rank, layer in (("rank_0", "layer_00"), ("rank_1", "layer_00"), ("rank_1", "layer_02")):
            (root / "step_0001" / rank / layer / "attn.wq_a").mkdir(parents=True)
        args = runner.parse_args([
            "--bf16-root", td, "--output-root", td, "--steps", "all", "--layers", "all",
            "--modules", "attn.wq_a", "--cases", "dA*A", "--schemes", "a5_mxfp8,b200_mxfp8",
            "--a5-zero-in-intra", "false", "--a5-zero-in-group", "false", "--a5-c-base-exp-offset", "-3",
            "--b200-zero-in-align", "true", "--b200-fp32-rounding", "rz", "--b200-zero-diagnostics",
            "--no-save-per-run", "--writeback-format", "bf16",
        ])
        singles = []
        for rank in batches:
            args.rank = rank
            runner.run_sim_mode(args)
            global_rows = read(root / "dsv41_steps_unbiasedness_summary.csv")
            binned = read(root / "dsv41_steps_unbiasedness_binned.csv")
            for row in global_rows + binned:
                assert row["writeback_format"] == "bf16"
                assert len(row["x_sha256"]) == len(row["y_sha256"]) == 64
                if row["scheme"] == "a5_mxfp8":
                    assert row["zero_participates_in_intra_alignment"] == "False"
                    assert row["zero_participates_in_group_alignment"] == "False"
                    assert row["c_base_exp_offset"] == "-3"
                else:
                    assert row["fp32_rounding"] == "rz" and row["zero_participates_in_alignment"] == "True"
            singles.append(next(r for r in global_rows if r["scheme"] == "b200_mxfp8"))
        with zipfile.ZipFile(root / "dsv41_steps_unbiasedness_report.xlsx") as zf:
            for i in range(1, 5):
                sheet = zf.read(f"xl/worksheets/sheet{i}.xml").decode()
                assert "C基准指数偏移" in sheet and "rz" in sheet and singles[-1]["x_sha256"] in sheet
                if i <= 2:
                    assert "zero_prod_raised_common_e_count" in sheet

        runner.run_rank_accum_mode(args)
        rows = read(root / "dsv41_rank_accum_unbiasedness.csv")
        first, total, extra = [r for r in rows if r["scheme"] == "b200_mxfp8"]
        assert extra["layer"] == "layer_02" and json.loads(extra["ranks_accum"]) == ["rank_1"]
        assert json.loads(first["ranks_accum"]) == ["rank_0"]
        assert json.loads(total["ranks_accum"]) == ["rank_0", "rank_1"]
        for key in ("x_sha256", "y_sha256"):
            assert first[key] == singles[0][key]
            assert total["rank_" + key] == singles[1][key]
            assert len(total[key]) == 64 and total[key] not in (singles[0][key], singles[1][key])
        # Four blocks per row + two (one padded), with one zero block on each side.
        for side in ("left", "right"):
            assert math.isclose(float(total[side + "_zero_block_pct"]), 100 / 6)
        assert total["fp32_rounding"] == "rz" and total["writeback_format"] == "bf16"
        assert all(r["c_base_exp_offset"] == "-3" for r in rows if r["scheme"] == "a5_mxfp8")
        for key in B200_DIAG_COUNTS:
            assert int(total[key]) == sum(int(row[key]) for row in singles)
        prefix = "zero_prod_raised_common_e_"
        assert int(total[prefix + "count"]) > 0
        assert float(total[prefix + "mean_delta"]) == int(total[prefix + "sum_delta"]) / int(total[prefix + "count"])
        assert int(total[prefix + "max_delta"]) == max(int(row[prefix + "max_delta"]) for row in singles)
        args.layers = "layer_99"
        with np.testing.assert_raises_regex(RuntimeError, "rank_accum"):
            runner.run_rank_accum_mode(args)
    print("[PASS] test_issue2_multirank_audit_and_diagnostics")


def test_issue2_zero_block_scale_modes_and_0x00_semantics():
    # Default hardware assumptions must remain unchanged
    b200_default = build_config("b200_mxfp8").architecture
    assert b200_default.zero_block_scale_mode == "legacy_0x7f"
    assert b200_default.zero_participates_in_alignment is True
    assert b200_default.fp32_rounding == "rne"
    assert b200_default.include_zero_in_c_alignment is False

    # All-zero block: legacy_0x7f -> 0x7F, nvidia_0x00 -> 0x00
    z = np.zeros((1, 32), dtype=np.float32)
    q_leg, s_leg = quantize_bf16_to_mxfp8(z, axis=1, zero_block_scale_mode="legacy_0x7f")
    q_nv, s_nv = quantize_bf16_to_mxfp8(z, axis=1, zero_block_scale_mode="nvidia_0x00")
    assert int(s_leg[0, 0]) == 0x7F and np.all(q_leg == 0)
    assert int(s_nv[0, 0]) == 0x00 and np.all(q_nv == 0)

    # Non-zero block keeps ceil rule: amax=480 -> ceil(log2(480/448)) = 1 -> 128
    nz = np.zeros((1, 32), dtype=np.float32)
    nz[0, 0] = 480.0
    _, s_nz_leg = quantize_bf16_to_mxfp8(nz, axis=1, zero_block_scale_mode="legacy_0x7f")
    _, s_nz_nv = quantize_bf16_to_mxfp8(nz, axis=1, zero_block_scale_mode="nvidia_0x00")
    assert int(s_nz_leg[0, 0]) == 128 and int(s_nz_nv[0, 0]) == 128

    # Tiny non-zero block with amax=2^-120 -> scale byte 0x00, MUST NOT be treated as all-zero!
    tiny = np.zeros((1, 32), dtype=np.float32)
    tiny[0, 0] = np.float32(2.0 ** -120)
    q_tiny, s_tiny = quantize_bf16_to_mxfp8(tiny, axis=1, zero_block_scale_mode="nvidia_0x00")
    assert int(s_tiny[0, 0]) == 0x00
    assert int(q_tiny[0, 0]) != 0, "Tiny nonzero block with scale 0x00 must keep nonzero payload!"
    dq_tiny = dequantize_mxfp8(q_tiny, s_tiny, axis=1, out_dtype=np.float64)
    assert math.isclose(float(dq_tiny[0, 0]), 2.0 ** -120, rel_tol=1e-6)

    # DeepSeek-V3 E8M0 tile quantization also supports zero_block_scale_mode
    _, s_tile_leg = quantize_bf16_to_fp8_tile(np.zeros((1, 128), dtype=np.float32), 1, 128, scale_format="e8m0", zero_block_scale_mode="legacy_0x7f")
    _, s_tile_nv = quantize_bf16_to_fp8_tile(np.zeros((1, 128), dtype=np.float32), 1, 128, scale_format="e8m0", zero_block_scale_mode="nvidia_0x00")
    assert int(s_tile_leg[0, 0]) == 0x7F and int(s_tile_nv[0, 0]) == 0x00
    print("[PASS] test_issue2_zero_block_scale_modes_and_0x00_semantics")


def test_issue2_b200_minimal_repros_3way_and_diagnostics():
    cfg = build_config("b200_mxfp8").architecture

    # 1) zero32, disjoint, cancel across 2x2 (legacy_0x7f/nvidia_0x00) x (zero_in_align True/False)
    expected_bits = {
        ("zero32", "legacy_0x7f", True): 0x00000000,
        ("zero32", "nvidia_0x00", True): 0x32800000,
        ("zero32", "legacy_0x7f", False): 0x32800000,
        ("zero32", "nvidia_0x00", False): 0x32800000,
        ("disjoint", "legacy_0x7f", True): 0x00000000,
        ("disjoint", "nvidia_0x00", True): 0x00000000,
        ("disjoint", "legacy_0x7f", False): 0x2D800000,
        ("disjoint", "nvidia_0x00", False): 0x2D800000,
        ("cancel", "legacy_0x7f", True): 0x00000000,
        ("cancel", "nvidia_0x00", True): 0x00000000,
        ("cancel", "legacy_0x7f", False): 0x00000000,
        ("cancel", "nvidia_0x00", False): 0x00000000,
    }
    for case in ("zero32", "disjoint", "cancel"):
        x = np.zeros((1, 64), dtype=np.float32)
        y = np.zeros((64, 1), dtype=np.float32)
        x[0, 0] = y[0, 0] = 2.0 ** (-18 if case == "disjoint" else -13)
        if case == "zero32":
            y[32:, 0] = 1.0
        elif case == "disjoint":
            x[0, 32] = y[33, 0] = 1.0
        else:
            x[0, 32:34] = [1.0, 1.0]
            y[32:34, 0] = [1.0, -1.0]

        for zmode in ("legacy_0x7f", "nvidia_0x00"):
            a, sa = quantize_bf16_to_mxfp8(x, axis=1, zero_block_scale_mode=zmode)
            b, sb = quantize_bf16_to_mxfp8(y, axis=0, zero_block_scale_mode=zmode)
            for keep in (True, False):
                c = replace(cfg, zero_block_scale_mode=zmode, zero_participates_in_alignment=keep)
                _assert_3way_b200(a, sa, b, sb, c, f"b200_{case}_{zmode}_{keep}", expected_bits[(case, zmode, keep)])

    # 2) Signed zeros (+0.0 = 0x00, -0.0 = 0x80) and arbitrary legal scale invariance when zero_in_align=False
    x = np.zeros((1, 64), dtype=np.float32)
    y = np.zeros((64, 1), dtype=np.float32)
    x[0, 0] = y[0, 0] = 2.0 ** -13
    y[32:, 0] = 1.0
    a, sa = quantize_bf16_to_mxfp8(x, axis=1)
    b, sb = quantize_bf16_to_mxfp8(y, axis=0)
    a_neg0 = a.copy()
    a_neg0[0, 32:] = np.uint8(0x80)  # E4M3FN -0.0
    for sc_byte in (0x00, 0x7F, 0x85):
        sa_mod = sa.copy()
        sa_mod[0, 1] = np.uint8(sc_byte)
        c_excl = replace(cfg, zero_participates_in_alignment=False)
        _assert_3way_b200(a_neg0, sa_mod, b, sb, c_excl, f"b200_neg0_scale_{sc_byte:#x}_excl", 0x32800000)
    # Also check partial zero products (block 1 has one nonzero product 2^-10 * 2^-10 and 31 zeros)
    x_part = np.zeros((1, 64), dtype=np.float32)
    y_part = np.zeros((64, 1), dtype=np.float32)
    x_part[0, 0] = y_part[0, 0] = 2.0 ** -13
    x_part[0, 32] = 2.0 ** -10
    y_part[32, 0] = 2.0 ** -10
    y_part[33:, 0] = 1.0  # makes B scale large (1.0), so zero products at 33..63 have exponent ~ -10 + 0 if kept
    a_p, sa_p = quantize_bf16_to_mxfp8(x_part, axis=1)
    b_p, sb_p = quantize_bf16_to_mxfp8(y_part, axis=0)
    for keep in (True, False):
        _assert_3way_b200(a_p, sa_p, b_p, sb_p, replace(cfg, zero_participates_in_alignment=keep), f"b200_partial_{keep}")

    # 3) FP32 writeback rounding probe: C=1, delta=3*2^-25 -> RNE 0x3F800001, RZ 0x3F800000
    a_r = np.zeros((1, 64), dtype=np.uint8)
    b_r = np.zeros((64, 1), dtype=np.uint8)
    sa_r = np.full((1, 2), 127, dtype=np.uint8)
    sb_r = np.full((2, 1), 127, dtype=np.uint8)
    # E4M3FN 1.0 = 0x38, 1.5 = 0x3C
    a_r[0, 0] = 0x38
    b_r[0, 0] = 0x38
    # Block 1: 3 * 2^-25 = 1.5 * 2^-24 => a=1.5 (0x3C), b=1.0 (0x38), sa=127-12, sb=127-12
    a_r[0, 32] = 0x3C
    b_r[32, 0] = 0x38
    sa_r[0, 1] = 127 - 12
    sb_r[1, 0] = 127 - 12
    _assert_3way_b200(a_r, sa_r, b_r, sb_r, replace(cfg, zero_participates_in_alignment=False, fp32_rounding="rne"), "b200_rne_probe", 0x3F800001)
    _assert_3way_b200(a_r, sa_r, b_r, sb_r, replace(cfg, zero_participates_in_alignment=False, fp32_rounding="rz"), "b200_rz_probe", 0x3F800000)

    # 4) Subnormal 0x01 probe: scale=1, C=2^-32, unique nonzero product 2^-9 * 1 -> 0x3B000001 under RZ + excl
    a_s = np.zeros((1, 64), dtype=np.uint8)
    b_s = np.zeros((64, 1), dtype=np.uint8)
    sa_s = np.array([[127 - 16, 127]], dtype=np.uint8)
    sb_s = np.array([[127 - 16], [127]], dtype=np.uint8)
    a_s[0, 0] = 0x38  # 1.0 * 2^-16
    b_s[0, 0] = 0x38  # 1.0 * 2^-16 => C = 2^-32
    a_s[0, 32] = 0x01  # E4M3FN subnormal 2^-9
    b_s[32, 0] = 0x38  # 1.0
    _assert_3way_b200(a_s, sa_s, b_s, sb_s, replace(cfg, zero_participates_in_alignment=False, fp32_rounding="rz"), "b200_subnormal_0x01", 0x3B000001)

    # 5) Diagnostics helper on zero32 & disjoint
    x_z = np.zeros((1, 64), dtype=np.float32)
    y_z = np.zeros((64, 1), dtype=np.float32)
    x_z[0, 0] = y_z[0, 0] = 2.0 ** -13
    y_z[32:, 0] = 1.0
    az, saz = quantize_bf16_to_mxfp8(x_z, axis=1, zero_block_scale_mode="legacy_0x7f")
    bz, sbz = quantize_bf16_to_mxfp8(y_z, axis=0, zero_block_scale_mode="legacy_0x7f")
    diag_on = diagnose_b200_zero_alignment(az, saz, bz, sbz, cfg)
    assert diag_on["left_zero_block_count"] == 1
    assert diag_on["zero_prod_raised_common_e_count"] == 1
    assert diag_on["zero_prod_raised_common_e_max_delta"] == 26
    assert diag_on["all_zero_prod_block_changed_c_count"] == 1
    assert diag_on["all_zero_prod_block_zeroed_c_count"] == 1
    diag_off = diagnose_b200_zero_alignment(az, saz, bz, sbz, replace(cfg, zero_participates_in_alignment=False))
    assert diag_off["zero_prod_raised_common_e_count"] == 0
    assert diag_off["all_zero_prod_block_changed_c_count"] == 0
    assert diag_off["all_zero_prod_block_zeroed_c_count"] == 0

    # 6) Issue #2 zero32 2x2 + RZ synthetic table check (Py==C bit-exact)
    x_z32, y_z32 = _make_issue1_samples()["zero32"]
    table_checks = [
        ("legacy_0x7f", True, "rne", 6.3684e-7),
        ("nvidia_0x00", True, "rne", 5.6597e-11),
        ("legacy_0x7f", False, "rne", 5.6597e-11),
        ("nvidia_0x00", False, "rne", 5.6597e-11),
        ("nvidia_0x00", False, "rz", 1.3549e-10),
    ]
    for zmode, keep, rnd, exp_rmse in table_checks:
        c = replace(cfg, zero_block_scale_mode=zmode, zero_participates_in_alignment=keep, fp32_rounding=rnd)
        prep = _prepare_case_operands("dA*A", x_z32, y_z32, c, "e4m3", reference_dtype="fp64")
        r64, _ = compute_reference_pair(prep, x_z32, y_z32, reference_dtype="fp64")
        out_py, out_c = _run_py_and_c(simulate_b200_matmul, prep["a"], prep["sa"], prep["b"], prep["sb"], c)
        assert np.array_equal(out_py.view(np.uint32), out_c.view(np.uint32)), f"B200 zero32 Py!=C for {zmode}/{keep}/{rnd}"
        rmse = float(np.sqrt(np.mean((out_py.astype(np.float64) - r64) ** 2)))
        assert math.isclose(rmse, exp_rmse, rel_tol=2e-3), f"B200 {zmode}/{keep}/{rnd}: rmse={rmse}, exp={exp_rmse}"
    print("[PASS] test_issue2_b200_minimal_repros_3way_and_diagnostics")


# ============================================================
# Issue #3 Tests (A5 MXFP8 & All-Scheme Default Unification)
# ============================================================


def test_issue3_direct_call_default_parity_all_schemes():
    # Default config factory check for all 6 schemes
    for scheme, fn in (
        ("h100_tensor_fp8", default_h100_config),
        ("deepseek_v3_fp8", default_deepseek_v3_config),
        ("deepseek_v3_a5", default_deepseek_v3_a5_config),
        ("a5_mxfp8", default_a5_config),
        ("a6_mxfp8", default_a6_config),
        ("b200_mxfp8", default_b200_config),
    ):
        c_fac = fn()
        c_disp = default_arch_config(scheme)
        c_exp = build_config(scheme).architecture
        assert c_fac.include_zero_in_c_alignment is False, f"{scheme} default must have include_zero_in_c_alignment=False"
        assert c_fac == c_disp == ArchConfig(scheme=scheme)
        assert c_fac.include_zero_in_c_alignment == c_exp.include_zero_in_c_alignment

    assert ExperimentConfig().architecture == default_h100_config()
    assert ArchConfig(scheme="b200_mxfp8", align_frac_bits=None).align_frac_bits is None
    assert ArchConfig(scheme="b200_mxfp8", align_frac_bits=13).align_frac_bits == 13

    # A5 direct call vs experiment config on X[0,0]=Y[0,0]=2^-12 (was 0 vs 2^-24!)
    x = np.zeros((1, 32), dtype=np.float32)
    y = np.zeros((32, 1), dtype=np.float32)
    x[0, 0] = y[0, 0] = 2.0 ** -12
    a, sa = quantize_bf16_to_mxfp8(x, axis=1)
    b, sb = quantize_bf16_to_mxfp8(y, axis=0)
    direct_a5_py, direct_a5_c = _run_py_and_c(simulate_a5_matmul, a, sa, b, sb)
    exp_a5 = simulate_a5_matmul(a, sa, b, sb, build_config("a5_mxfp8").architecture)
    tr_a5 = simulate_one_a5_output(a[0], sa[0], b[:, 0], sb[:, 0])
    assert _u32(direct_a5_c[0, 0]) == 0x33800000
    assert _u32(direct_a5_py[0, 0]) == 0x33800000
    assert _u32(exp_a5[0, 0]) == 0x33800000
    assert _u32(tr_a5["output_fp32"]) == 0x33800000
    a5 = ArchConfig(scheme="a5_mxfp8", scale_format="e8m0")
    assert simulate_a5_matmul(a, sa, b, sb, a5).item() == 2.0 ** -24
    assert simulate_a5_matmul(a, sa, b, sb, replace(a5, include_zero_in_c_alignment=True)).item() == 0.0

    # B200 direct call vs experiment config
    direct_b200 = simulate_b200_matmul(a, sa, b, sb)
    exp_b200 = simulate_b200_matmul(a, sa, b, sb, build_config("b200_mxfp8").architecture)
    tr_b200 = simulate_one_b200_output(a[0], sa[0], b[:, 0], sb[:, 0])
    assert _u32(direct_b200[0, 0]) == _u32(exp_b200[0, 0]) == _u32(tr_b200["output_fp32"])

    # H100 direct call vs experiment config (tiny 2^-12 * 2^-12 product)
    xh = np.zeros((1, 32), dtype=np.float32)
    yh = np.zeros((32, 1), dtype=np.float32)
    xh[0, 0] = yh[0, 0] = 2.0 ** -12
    ah, sah = quantize_bf16_to_fp8_tensor(xh)
    bh, sbh = quantize_bf16_to_fp8_tensor(yh)
    direct_h100 = simulate_matmul(ah, sah, bh, sbh)
    exp_h100 = simulate_matmul(ah, sah, bh, sbh, build_config("h100_tensor_fp8").architecture)
    tr_h100 = simulate_one_output(ah[0], sah, bh[:, 0], sbh)
    assert math.isclose(float(direct_h100[0, 0]), float(exp_h100[0, 0]), rel_tol=0.0, abs_tol=0.0)
    assert math.isclose(float(direct_h100[0, 0]), float(tr_h100["output"]), rel_tol=0.0, abs_tol=0.0)

    # DeepSeek-V3 and DeepSeek-V3-A5 direct call vs experiment config
    xd = np.zeros((1, 128), dtype=np.float32)
    yd = np.zeros((128, 1), dtype=np.float32)
    xd[0, 0] = yd[0, 0] = 2.0 ** -12
    ad, sad = quantize_bf16_to_fp8_tile(xd, 1, 128, scale_format="fp32")
    bd, sbd = quantize_bf16_to_fp8_tile(yd, 128, 1, scale_format="fp32")
    for sim_fn, dbg_fn, scheme in (
        (simulate_deepseek_v3_matmul, simulate_one_deepseek_v3_output, "deepseek_v3_fp8"),
        (simulate_deepseek_v3_a5_matmul, simulate_one_deepseek_v3_a5_output, "deepseek_v3_a5"),
    ):
        d_out = sim_fn(ad, sad, bd, sbd, 1, 1)
        e_out = sim_fn(ad, sad, bd, sbd, 1, 1, build_config(scheme).architecture)
        t_out = dbg_fn(ad[0], sad[0], bd[:, 0], sbd[:, 0])
        assert _u32(d_out[0, 0]) == _u32(e_out[0, 0]) == _u32(t_out["output_fp32"])
    print("[PASS] test_issue3_direct_call_default_parity_all_schemes")


def test_issue3_a5_empty16_and_4switch_matrix_3way():
    cfg = build_config("a5_mxfp8").architecture
    assert cfg.intra_frac_bits == 18 and cfg.inter_frac_bits == 23 and cfg.c_align_frac_bits == 23
    assert cfg.zero_participates_in_intra_alignment is True
    assert cfg.zero_participates_in_group_alignment is True
    assert cfg.c_rounding == "align_rtz_then_rne"
    assert cfg.c_base_exp_offset is None and cfg.effective_c_base_exp_offset() == 0

    expected = {
        # empty16: ALL 4 combos now yield 2^-24 (fixed (False, True)!)
        ("empty16", True, True): _u32(2.0 ** -24),
        ("empty16", False, True): _u32(2.0 ** -24),
        ("empty16", True, False): _u32(2.0 ** -24),
        ("empty16", False, False): _u32(2.0 ** -24),
        # intra: zero_intra=True -> 2^-28, zero_intra=False -> 2^-27
        ("intra", True, True): _u32(2.0 ** -28),
        ("intra", False, True): _u32(2.0 ** -27),
        ("intra", True, False): _u32(2.0 ** -28),
        ("intra", False, False): _u32(2.0 ** -27),
        # inter_cancel: group0 has nonzero products (+1, -1) that cancel -> zero_group=True gives 0, False gives 2^-28
        ("inter_cancel", True, True): 0x00000000,
        ("inter_cancel", False, True): 0x00000000,
        ("inter_cancel", True, False): _u32(2.0 ** -28),
        ("inter_cancel", False, False): _u32(2.0 ** -28),
    }

    for case in ("empty16", "intra", "inter_cancel"):
        x = np.zeros((1, 32), dtype=np.float32)
        y = np.zeros((32, 1), dtype=np.float32)
        if case == "empty16":
            x[0, 0] = y[0, 0] = 2.0 ** -12
        elif case == "intra":
            x[0, 0] = y[1, 0] = 1.0
            x[0, [2, 16]] = y[[2, 16], 0] = 2.0 ** -14
        else:
            x[0, :2] = [1.0, -1.0]
            y[:2, 0] = 1.0
            x[0, 16] = y[16, 0] = 2.0 ** -14
        a, sa = quantize_bf16_to_mxfp8(x, axis=1)
        b, sb = quantize_bf16_to_mxfp8(y, axis=0)
        for zi, zg in ((True, True), (False, True), (True, False), (False, False)):
            c = replace(cfg, zero_participates_in_intra_alignment=zi, zero_participates_in_group_alignment=zg)
            _assert_3way_a5(a, sa, b, sb, c, f"a5_{case}_{zi}_{zg}", expected[(case, zi, zg)])

    # Also verify empty16 with -0.0 (0x80) bytes in the empty half-group
    x_e = np.zeros((1, 32), dtype=np.float32)
    y_e = np.zeros((32, 1), dtype=np.float32)
    x_e[0, 0] = y_e[0, 0] = 2.0 ** -12
    a_e, sa_e = quantize_bf16_to_mxfp8(x_e, axis=1)
    b_e, sb_e = quantize_bf16_to_mxfp8(y_e, axis=0)
    a_e[0, 16:] = np.uint8(0x80)
    for zi, zg in ((True, True), (False, True), (True, False), (False, False)):
        c = replace(cfg, zero_participates_in_intra_alignment=zi, zero_participates_in_group_alignment=zg)
        _assert_3way_a5(a_e, sa_e, b_e, sb_e, c, f"a5_empty16_neg0_{zi}_{zg}", _u32(2.0 ** -24))

    # zero32+16 full matrix check: (False, True) must NO LONGER degrade to 1.481e-6!
    x_z, y_z = _make_issue1_samples()["zero32+16"]
    prep = _prepare_case_operands("dA*A", x_z, y_z, cfg, "e4m3", reference_dtype="fp64")
    r64, _ = compute_reference_pair(prep, x_z, y_z, reference_dtype="fp64")
    for zi, zg in ((True, True), (False, True), (True, False), (False, False)):
        c = replace(cfg, zero_participates_in_intra_alignment=zi, zero_participates_in_group_alignment=zg)
        out_py, out_c = _run_py_and_c(simulate_a5_matmul, prep["a"], prep["sa"], prep["b"], prep["sb"], c)
        assert np.array_equal(out_py.view(np.uint32), out_c.view(np.uint32)), f"A5 zero32+16 Py!=C for ({zi},{zg})"
        rmse = float(np.sqrt(np.mean((out_py.astype(np.float64) - r64) ** 2)))
        assert rmse < 5e-10, f"A5 zero32+16 ({zi},{zg}) rmse={rmse} should be ~1.52e-10, not ~1.48e-6!"
    print("[PASS] test_issue3_a5_empty16_and_4switch_matrix_3way")


def test_issue3_a5_three_stages_and_debug_trace():
    cfg = build_config("a5_mxfp8").architecture

    # Stage 1: [1, -1, 2^-20] in group 0 -> I18 gives 0, exact intra gives 2^-20
    # Use scale=1, a=[1, -1, 2^-10], b=[1, 1, 2^-10] => exact E4M3? 2^-10 is < 2^-9, so use scale=2^-1:
    # a_sc = 2^-5, b_sc = 2^-5 => products are a_q*b_q*2^-10.
    # For 1.0: a_q=32 (0x60), b_q=32 (0x60) -> 32*32*2^-10 = 1.0!
    # For -1.0: a_q=-32 (0xE0), b_q=32 (0x60) -> -1.0!
    # For 2^-20: a_q=2^-5 (0x10), b_q=2^-5 (0x10) -> 2^-10 * 2^-10 = 2^-20!
    a1 = np.zeros((1, 32), dtype=np.uint8)
    b1 = np.zeros((32, 1), dtype=np.uint8)
    sa1 = np.array([[127 - 5]], dtype=np.uint8)
    sb1 = np.array([[127 - 5]], dtype=np.uint8)
    a1[0, 0:3] = [0x60, 0xE0, 0x10]
    b1[0:3, 0] = [0x60, 0x60, 0x10]
    _assert_3way_a5(a1, sa1, b1, sb1, cfg, "a5_stage1_I18", 0x00000000)
    _assert_3way_a5(a1, sa1, b1, sb1, replace(cfg, intra_frac_bits=None), "a5_stage1_exact", _u32(2.0 ** -20))

    # Stage 2: preserve vs normalize
    # Group 0: [1, -1, 2^-16]; Group 1: [2^-28].
    # Use sa=2^-7, sb=2^-7 => total scale 2^-14:
    # 1.0 = 128*128*2^-14 (128 = 0x70, -128 = 0xF0)
    # 2^-16 = 0.5*0.5*2^-14 (0.5 = 0x30)
    # 2^-28 = 2^-7 * 2^-7 * 2^-14 (2^-7 = 0x04 subnormal in E4M3FN)
    a2 = np.zeros((1, 32), dtype=np.uint8)
    b2 = np.zeros((32, 1), dtype=np.uint8)
    sa2 = np.array([[127 - 7]], dtype=np.uint8)
    sb2 = np.array([[127 - 7]], dtype=np.uint8)
    a2[0, 0:3] = [0x70, 0xF0, 0x30]
    b2[0:3, 0] = [0x70, 0x70, 0x30]
    a2[0, 16] = 0x04
    b2[16, 0] = 0x04
    _assert_3way_a5(a2, sa2, b2, sb2, replace(cfg, group_alignment="preserve"), "a5_stage2_preserve", 0x37800000)
    _assert_3way_a5(a2, sa2, b2, sb2, replace(cfg, group_alignment="normalize"), "a5_stage2_normalize", 0x37800800)

    # Stage 3A: C=1, contrib=3*2^-25
    a3 = np.zeros((1, 64), dtype=np.uint8)
    b3 = np.zeros((64, 1), dtype=np.uint8)
    sa3 = np.array([[127, 127 - 12]], dtype=np.uint8)
    sb3 = np.array([[127], [127 - 12]], dtype=np.uint8)
    a3[0, 0] = 0x38  # 1.0
    b3[0, 0] = 0x38  # 1.0 -> C=1.0
    a3[0, 32] = 0x3C  # 1.5 * 2^-12
    b3[32, 0] = 0x38  # 1.0 * 2^-12 -> contrib = 1.5*2^-24 = 3*2^-25
    _assert_3way_a5(a3, sa3, b3, sb3, replace(cfg, c_rounding="align_rtz_then_rne", c_base_exp_offset=0), "a5_s3a_rtz_off0", 0x3F800000)
    _assert_3way_a5(a3, sa3, b3, sb3, replace(cfg, c_rounding="align_rtz_then_rne", c_base_exp_offset=-5), "a5_s3a_rtz_off-5", 0x3F800001)
    _assert_3way_a5(a3, sa3, b3, sb3, replace(cfg, c_rounding="align_then_rne", c_base_exp_offset=0), "a5_s3a_ar_off0", 0x3F800001)
    _assert_3way_a5(a3, sa3, b3, sb3, replace(cfg, c_rounding="align_then_rne", c_base_exp_offset=-5), "a5_s3a_ar_off-5", 0x3F800001)
    _assert_3way_a5(a3, sa3, b3, sb3, replace(cfg, c_rounding="single_rne", c_base_exp_offset=0), "a5_s3a_sr_off0", 0x3F800001)
    _assert_3way_a5(a3, sa3, b3, sb3, replace(cfg, c_rounding="single_rne", c_base_exp_offset=-5), "a5_s3a_sr_off-5", 0x3F800001)

    # Stage 3B: C=1, contrib = 2^-24 + 2^-30 -> distinguishes align_then_rne(off=-5) vs single_rne vs align_then_rne(off=0)
    # Block 1: scale 2^-24 = 2^-12 * 2^-12. Put 1.0*1.0 (2^-24) and 2^-3*2^-3 (2^-30):
    # E4M3FN 1.0 = 0x38, 2^-3 = 0.125 = 0x20
    a3b = np.zeros((1, 64), dtype=np.uint8)
    b3b = np.zeros((64, 1), dtype=np.uint8)
    sa3b = np.array([[127, 127 - 12]], dtype=np.uint8)
    sb3b = np.array([[127], [127 - 12]], dtype=np.uint8)
    a3b[0, 0] = 0x38
    b3b[0, 0] = 0x38
    a3b[0, 32:34] = [0x38, 0x20]
    b3b[32:34, 0] = [0x38, 0x20]
    # Exact sum = 1 + 2^-24 + 2^-30 (strictly above half-ulp 2^-24 -> single_rne rounds UP to 0x3F800001).
    # align_then_rne with off=-5 aligns at 2^-28: 2^-30 < half(2^-28) rounds away, leaving 1 + 2^-24 -> tie-to-even 0x3F800000.
    # align_then_rne with off=0 aligns at 2^-23: 2^-24 + 2^-30 > half(2^-23) rounds UP to 2^-23 -> 0x3F800001!
    # align_rtz_then_rne with off=0 or off=-5 yields 0x3F800000 (proving c_base_exp_offset and c_rounding act independently).
    _assert_3way_a5(a3b, sa3b, b3b, sb3b, replace(cfg, c_rounding="single_rne"), "a5_s3b_single_rne", 0x3F800001)
    _assert_3way_a5(a3b, sa3b, b3b, sb3b, replace(cfg, c_rounding="align_then_rne", c_base_exp_offset=-5), "a5_s3b_ar_off-5", 0x3F800000)
    _assert_3way_a5(a3b, sa3b, b3b, sb3b, replace(cfg, c_rounding="align_then_rne", c_base_exp_offset=0), "a5_s3b_ar_off0", 0x3F800001)
    _assert_3way_a5(a3b, sa3b, b3b, sb3b, replace(cfg, c_rounding="align_rtz_then_rne", c_base_exp_offset=0), "a5_s3b_rtz_off0", 0x3F800000)
    _assert_3way_a5(a3b, sa3b, b3b, sb3b, replace(cfg, c_rounding="align_rtz_then_rne", c_base_exp_offset=-5), "a5_s3b_rtz_off-5", 0x3F800000)
    # Default backward-compatible offset for align_then_rne is -5
    assert replace(cfg, c_rounding="align_then_rne").effective_c_base_exp_offset() == -5
    _assert_3way_a5(a3b, sa3b, b3b, sb3b, replace(cfg, c_rounding="align_then_rne"), "a5_s3b_ar_default", 0x3F800000)

    # Debug trace: c_bypassed and group*_zero_reason
    # 1) All-zero 32-element block (both 0x7F and 0x00) preserves C and marks c_bypassed=True
    for sc_byte in (0x7F, 0x00):
        az = np.zeros((1, 64), dtype=np.uint8)
        bz = np.zeros((64, 1), dtype=np.uint8)
        saz = np.array([[127 - 13, sc_byte]], dtype=np.uint8)
        sbz = np.array([[127 - 13], [127]], dtype=np.uint8)
        az[0, 0] = 0x38
        bz[0, 0] = 0x38  # C = 2^-26
        _assert_3way_a5(az, saz, bz, sbz, cfg, f"a5_zero32_bypass_{sc_byte:#x}", 0x32800000)
        tr = simulate_one_a5_output(az[0], saz[0], bz[:, 0], sbz[:, 0], cfg, 0)
        blk1 = tr["block_history"][1]
        assert blk1["c_bypassed"] is True
        assert blk1["group0_has_nonzero"] is False
        assert blk1["group1_has_nonzero"] is False
        assert blk1["group0_zero_reason"] == "empty_no_nonzero_product"
        assert blk1["group1_zero_reason"] == "empty_no_nonzero_product"

    # 2) Canceled-to-zero vs truncated-to-zero debug reasons
    tr_cancel = simulate_one_a5_output(a1[0], sa1[0], b1[:, 0], sb1[:, 0], cfg, 0)
    # a1 has 1, -1, 2^-20 in group 0: under I18, 2^-20 is truncated away while 1+(-1)=0 -> sum=0, exact=2^-20 != 0 -> truncated_to_zero!
    assert tr_cancel["block_history"][0]["group0_has_nonzero"] is True
    assert tr_cancel["block_history"][0]["group0_zero_reason"] == "truncated_to_zero"
    assert tr_cancel["block_history"][0]["group1_zero_reason"] == "empty_no_nonzero_product"

    # Pure exact cancellation (1, -1 only) -> canceled_to_zero
    ac = np.zeros((1, 32), dtype=np.uint8)
    bc = np.zeros((32, 1), dtype=np.uint8)
    ac[0, 0:2] = [0x38, 0xB8]
    bc[0:2, 0] = [0x38, 0x38]
    sc = np.array([[127]], dtype=np.uint8)
    tr_pure_cancel = simulate_one_a5_output(ac[0], sc[0], bc[:, 0], sc[:, 0], cfg, 0)
    assert tr_pure_cancel["block_history"][0]["group0_zero_reason"] == "canceled_to_zero"
    print("[PASS] test_issue3_a5_three_stages_and_debug_trace")


def main():
    # Ensure C kernel builds and passes built-in 5-scheme self-test
    load_c_kernel(run_self_test=True)
    verify_c_kernel_bit_exact()

    test_issue1_unbiasedness_5way_and_writeback()
    test_issue1_direct_bf16_writeback()
    test_issue1_fp64_reference_and_same_rounding_baseline()
    test_issue1_end_to_end_experiment_and_results_parser()
    test_issue1_reject_mixed_comparisons()
    test_issue1_single_rank_sim_vs_rank_accum_parity()
    test_rank_accum_without_weights_pt()

    test_issue2_multirank_audit_and_diagnostics()
    test_issue2_zero_block_scale_modes_and_0x00_semantics()
    test_issue2_b200_minimal_repros_3way_and_diagnostics()

    test_issue3_direct_call_default_parity_all_schemes()
    test_issue3_a5_empty16_and_4switch_matrix_3way()
    test_issue3_a5_three_stages_and_debug_trace()

    print("\nALL REGRESSION TESTS PASSED (Issues #1, #2, #3)!")


if __name__ == "__main__":
    main()
