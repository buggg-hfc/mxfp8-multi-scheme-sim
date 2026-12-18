"""A6 numerical boundary, integration and regression tests. No PyTorch required."""
from dataclasses import replace
from fractions import Fraction
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import mxfp8_dsv41_pt_runner as runner
from mxfp8_c_accel import load_c_kernel, run_a6_c, set_accel_options
from mxfp8_unified_arch_sim import (
    ArchConfig, default_a6_config, _simulate_a6_matmul_py, simulate_a6_matmul,
)
from mxfp8_unified_arch_test import (
    A6_NPY_JOINT, A6_RANDOM_JOINT, a6_sweep_widths, build_config, write_scheme_comparison,
)
from mxfp8_unified_arch_test_npy import load_npy_inputs
from mxfp8_unified_debug import simulate_one_a6_output
from mxfp8_unified_experiments import run_experiment


def encoded(terms, scales=((127, 127),)):
    """Single dot product given sparse triples (K index, raw A byte, raw B byte)."""
    a = np.zeros((1, len(scales)*32), dtype=np.uint8)
    b = np.zeros_like(a.T)
    for k, x, y in terms:
        a[0, k], b[k, 0] = x, y
    sa, sb = np.array(scales, dtype=np.uint8).T
    return a, sa[None, :], b, sb[:, None]


def scalar(args, cfg, i=0, j=0):
    a, sa, b, sb = args
    return simulate_one_a6_output(a[i], sa[i], b[:, j], sb[:, j], cfg)


class TestA6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        set_accel_options(enabled=True, num_threads=2)
        cls.has_c = load_c_kernel() is not None

    def compare(self, args, cfg, expected=None):
        y = _simulate_a6_matmul_py(*args, cfg).view(np.uint32)
        if self.has_c:
            fast = run_a6_c(*args, cfg, "e4m3", num_threads=2)
            np.testing.assert_array_equal(y, fast.view(np.uint32))
        for i, j in np.ndindex(y.shape):
            tr = scalar(args, cfg, i, j)
            self.assertEqual(y[i, j], tr["output_fp32"].view(np.uint32))
            losses = tr["stage_errors_units"]
            delta = sum(losses[k] for k in ("intra", "inter", "c", "fp32"))
            self.assertEqual(Fraction(delta, 1 << 272), tr["error_exact"])
        if expected is not None:
            self.assertEqual(y.item(), np.float32(expected).view(np.uint32))
        return tr

    def test_raw_product_and_four_lane_boundary(self):
        cfg = default_a6_config()
        # 1.5 * 1.5 carries E=0 in S2P6. Normalizing to E=1 would lose -2^-16.
        raw = encoded([(0, 0x3c, 0x3c), (1, 0xbc, 0x3c), (2, 0x82, 0x02)])
        tr = self.compare(raw, cfg, -2.0**-16)
        self.assertEqual(tr["focus_trace"]["operands"][0]["source_M"], 144)
        self.compare(raw, replace(cfg, intra_frac_bits=15), 0)
        for k, expected in [(3, 0), (4, 2.0**-9)]:
            terms = [(0, 0x78, 0x38), (1, 0xf8, 0x38), (k, 1, 0x38)]
            self.compare(encoded(terms), cfg, expected)

    def test_sequential_rounds_and_zero_selection(self):
        # Round 1 adds two halves before round 2 sees the units. A single
        # 8-way P0 alignment would drop both halves and return zero.
        args = encoded([(0, 0x30, 0x38), (4, 0x30, 0x38), (8, 0x38, 0x38), (12, 0xb8, 0x38)])
        cfg = default_a6_config(inter_frac_bits=0, zero_participates_in_group_alignment=False)
        tr = self.compare(args, cfg, 1)
        rounds = tr["focus_trace"]["rounds"]
        self.assertEqual([r["common_E"] for r in rounds], [-1, 0, 0, 0])
        self.assertEqual(rounds[1]["previous_M"], 1)
        self.compare(args, replace(cfg, zero_participates_in_group_alignment=True), 0)
        # A zero partial carries E=8 across rounds only when zero selection is on.
        cancel = encoded([(0, 0x78, 0x38), (4, 0xf8, 0x38), (8, 1, 0x38)])
        self.compare(cancel, default_a6_config(inter_frac_bits=16), 0)
        self.compare(cancel, replace(cfg, inter_frac_bits=16), 2.0**-9)

    def test_zero_c_and_partial_bypass(self):
        first = encoded([(0, 0x38, 0x38)], [(97, 127)])
        self.compare(first, default_a6_config(), 2.0**-30)
        cfg = default_a6_config(include_zero_in_c_alignment=True)
        self.compare(first, cfg, 0)
        args = encoded([(0, 0x38, 0x38), (32, 0x78, 0x38), (33, 0xf8, 0x38)],
                       [(102, 127), (127, 127)])
        self.assertEqual(self.compare(args, cfg, 2.0**-25)["n_c_bypassed"], 1)
        self.compare(args, replace(cfg, bypass_c_when_partial_zero=False), 0)
        self.compare(args, default_a6_config(bypass_c_when_partial_zero=False), 2.0**-25)
        for code in (0, 127):
            empty = encoded([(0, 0x38, 0x38), (32, 0x80, 0x7e)], [(97, 127), (code, 127)])
            self.compare(empty, default_a6_config(), 2.0**-30)

    def test_c_alignment_and_fp32_ties(self):
        cfg = default_a6_config(c_align_frac_bits=23)
        for code, expected in [(0x38, 1), (0x3c, 1 + 2.0**-23)]:
            args = encoded([(0, 0x38, 0x38), (32, code, 0x38)], [(127, 127), (103, 127)])
            self.compare(args, cfg, 1)
            for mode in ("align_then_rne", "single_rne"):
                self.compare(args, replace(cfg, c_rounding=mode), expected)
        # RNE is performed at each block writeback, including the exact baseline.
        args = encoded([(k, 0x38, 0x38) for k in (0, 32, 64)], [(127, 127), (103, 127), (103, 127)])
        tr = self.compare(args, replace(cfg, c_align_frac_bits=None), 1)
        self.assertEqual(tr["ref_exact"], 1 + Fraction(1, 1 << 23))

    def test_extremes_and_fallback(self):
        cfg = default_a6_config(intra_frac_bits=None, inter_frac_bits=None, c_align_frac_bits=None)
        for code, expected in ((104, -0.0), (105, -2.0**-149)):
            args = encoded([(0, 0xb8, 0x38)], [(0, code), (127, 127)])
            self.compare(args, cfg, expected)
            self.compare(args, default_a6_config(), expected)
        args = encoded([(0, 1, 1)], [(0, 0)])
        self.assertEqual(self.compare(args, cfg, 0)["ref_exact"], Fraction(1, 1 << 272))
        args = encoded([(0, 0x38, 0x38), (32, 1, 1)], [(227, 127), (0, 0)])
        self.compare(args, cfg, 2.0**100)
        args = encoded([(0, 0x38, 0x38)], [(254, 128)])
        for fn in (simulate_a6_matmul, _simulate_a6_matmul_py):
            with self.assertRaises(OverflowError):
                fn(*args, cfg)
        with self.assertRaises(OverflowError):
            scalar(args, cfg)

    def test_widths_and_random_raw_bytes(self):
        rng = np.random.default_rng(20261218)
        a, b = [rng.integers(0, 256, size=shape, dtype=np.uint8) for shape in [(3, 96), (96, 4)]]
        for x in (a, b):
            x[(x & 127) == 127] = 0
        a[0, 32:64] = 0
        b[64:, 1] = 0x80
        sa = rng.integers(0, 161, size=(3, 3), dtype=np.uint8)
        sb = rng.integers(0, 161, size=(3, 4), dtype=np.uint8)
        sa[1, :] = 120
        sb[:, 0] = 125
        widths = a6_sweep_widths() + A6_NPY_JOINT + A6_RANDOM_JOINT + (
            (0, 0, 0), (40, 40, 40), (None, 40, 27), (16, None, 23),
            (None, None, 27), (None, 24, None), (16, None, None), (None, None, None),
        )
        for index, (i, g, c) in enumerate(dict.fromkeys(widths)):
            cfg = default_a6_config(intra_frac_bits=i, inter_frac_bits=g, c_align_frac_bits=c,
                c_rounding=("align_rtz_then_rne", "align_then_rne", "single_rne")[index % 3],
                zero_participates_in_group_alignment=bool(index & 1),
                bypass_c_when_partial_zero=bool(index & 2), include_zero_in_c_alignment=bool(index & 4))
            with self.subTest(width=(i, g, c)):
                self.compare((a, sa, b, sb), cfg)

    def test_config_and_cli(self):
        cfg = build_config("a6_mxfp8")
        self.assertEqual(cfg.architecture, ArchConfig(scheme="a6_mxfp8"))
        self.assertEqual(cfg.architecture.width_label(), "I16_G24_C27")
        self.assertFalse(cfg.architecture.include_zero_in_c_alignment)
        for overrides in (dict(c_base_exp_offset=-5), dict(group_alignment="normalize"),
                          dict(scale_format="fp32"), dict(intra_frac_bits=41), dict(fp32_rounding="rz")):
            with self.assertRaises(ValueError):
                default_a6_config(**overrides)
        with self.assertRaises(ValueError):
            simulate_a6_matmul(*encoded([]), fp8_format="e5m2")
        a, sa, b, sb = encoded([])
        with self.assertRaises(ValueError):
            simulate_a6_matmul(a, sa.ravel(), b, sb)
        self.assertEqual(simulate_a6_matmul(a, sa, b, sb).item(), 0)
        args = runner.parse_args(["--schemes", "a5_mxfp8,a6_mxfp8,b200_mxfp8",
            "--a6-widths", "exact,22,25", "--a6-c-rounding", "align_then_rne",
            "--a6-zero-in-group", "false", "--a6-bypass-c-when-partial-zero", "false",
            "--a6-include-zero-in-c-alignment", "true", "--a5-c-base-exp-offset", "-3"])
        profiles = runner._runner_scheme_configs(args, "fp64", "nvidia_0x00")
        arch = profiles["a6_mxfp8"].architecture
        self.assertEqual(arch.width_label(), "Iexact_G22_C25")
        self.assertFalse(arch.zero_participates_in_intra_alignment or arch.bypass_c_when_partial_zero)
        self.assertTrue(arch.include_zero_in_c_alignment)
        self.assertEqual(arch.effective_c_base_exp_offset(), 0)
        self.assertEqual(profiles["a5_mxfp8"].architecture.effective_c_base_exp_offset(), -3)
        args.schemes += ",typo"
        with self.assertRaises(ValueError):
            runner._runner_scheme_configs(args, "fp64", "legacy_0x7f")

    def test_npy_tail_debug_sweep_and_ratios(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rng = np.random.default_rng(17)
            for name, shape in (("W", (35, 7)), ("A", (9, 35)), ("dA", (9, 7))):
                np.save(root / (name + ".npy"), rng.normal(size=shape).astype(np.float32))
            batch = load_npy_inputs(input_dir=root)
            legacy = load_npy_inputs(("A*W",), input_dir=root, tail_policy="drop_block32")
            meta = legacy.metadata["cases"]["A*W"]
            self.assertEqual((meta["K_original"], meta["K"], meta["K_tail_dropped"]), (35, 32, 3))
            x, y = batch.operands["A*W"]
            lx, ly = legacy.operands["A*W"]
            np.testing.assert_array_equal(lx, x[:, :32])
            np.testing.assert_array_equal(ly, y[:32])
            with self.assertRaises(ValueError):
                load_npy_inputs(("W*dA",), input_dir=root, tail_policy="drop_block32")
            results = {}
            for name in ("a5_mxfp8", "a6_mxfp8", "b200_mxfp8"):
                cfg = replace(build_config(name, file_inputs=True), cpu_threads=2, output_root=root / name,
                              make_plot=False, save_results=True, save_outputs_npz=False)
                if name == "a6_mxfp8":
                    cfg = replace(cfg, a6_candidates=A6_NPY_JOINT)
                    debug = replace(cfg, mode="debug", cases=("A*W",), debug_block=1,
                                    output_root=root / "trace", print_debug_products=False)
                    run = run_experiment(debug, input_batch=batch)
                    path = Path(run["output_dir"]) / "debug"
                    trace = json.loads(next(path.glob("*.json")).read_text(encoding="utf-8"))
                    self.assertTrue(trace["debug_batch_checked"])
                    self.assertEqual(len(trace["focus_trace"]["rounds"]), 4)
                    self.assertEqual(len(next(path.glob("*_rounds.csv")).read_text().splitlines()), 5)
                results[name] = run_experiment(cfg, input_batch=batch)
            target = root / "comparison.csv"
            write_scheme_comparison(results, target)
            with target.open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            a6 = [r for r in rows if r["scheme"] == "a6_mxfp8"]
            self.assertEqual(len(a6), 9)
            self.assertEqual({r["P"] for r in a6}, {"I16_G24_C27", "I22_G24_C27", "I23_G24_C27"})
            self.assertTrue(all(r["ratio_ref_scheme"] == "b200_mxfp8" for r in a6))
            self.assertTrue(all(r["pure_rmse_ratio_a6_vs_gpu"] and not r["pure_rmse_ratio_a5_vs_gpu"] for r in a6))
            self.assertTrue(all((r["K"], r["K_padded"]) == ("35", "64") for r in a6 if r["case"] == "A*W"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
