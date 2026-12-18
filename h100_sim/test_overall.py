"""Run with python3 h100_sim/test_overall.py."""
import csv
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

import mxfp8_error_metrics as metrics
import mxfp8_overall as overall


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class TestOverall(unittest.TestCase):
    def test_core_metrics_match_full_report(self):
        ref = np.array([0., 1., 2., -4., 1e-20])
        y = np.array([1e-15, 1.125, 2., -3., 0.])
        full = metrics.MetricContext(ref).evaluate_report_metrics(y)
        context = metrics.MetricContext(ref, prepare_bins=False)
        self.assertEqual(context.mag_bin_indices, [])
        result = context.evaluate_report_metrics(y, include_unbiasedness=False)
        self.assertEqual(result, {name: full[name] for name in overall.METRICS.values()})
        self.assertIn("bias_mean", full)

    def test_npy_no_bins_no_bias(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "results"
            rng = np.random.default_rng(42)
            for module in ("atten_qa", "atten_qb"):
                (root / module).mkdir()
                for name, shape in (("A", (65, 37)), ("W", (37, 16)), ("dA", (65, 16))):
                    values = rng.normal(size=shape).astype("f")
                    if name == "dA":
                        values[32:64] = 0.
                    np.save(root / module / (name + ".npy"), values)
            args = ["--npy-root", os.path.relpath(root), "--output-root", str(out), "--threads", "2"]
            with patch.object(metrics, "build_magnitude_bins", side_effect=AssertionError), \
                 patch.object(metrics, "compute_unbiasedness_stats", side_effect=AssertionError), \
                 patch.object(overall, "_simulate_for_scheme", wraps=overall._simulate_for_scheme) as run:
                overall.main(args)
                self.assertEqual(run.call_count, 18)
            detail = read_rows(out / "detail.csv")
            summary = read_rows(out / "median.csv")
            self.assertEqual(len(detail), 18)
            self.assertEqual(len(summary), 9)
            self.assertEqual({r["scheme"] for r in summary}, set(overall.MXFP8_SCHEMES))
            for row in summary:
                self.assertEqual(row["n"], "2")
                matching = [r for r in detail if all(r[k] == row[k] for k in overall.GROUP)]
                for name in overall.VALUES:
                    self.assertEqual(float(row[name]), np.median([float(r[name]) for r in matching]))
            info = json.loads((out / "settings.json").read_text(encoding="utf8"))
            self.assertEqual(info["status"], "completed_with_missing_directories")
            self.assertTrue(all(a["zero_block_scale_mode"] == "nvidia_0x00" for a in info["architectures"]))
            with zipfile.ZipFile(out / "overall.xlsx") as book:
                self.assertIsNone(book.testzip())
                self.assertIn("xl/worksheets/sheet2.xml", book.namelist())
            with self.assertRaises(SystemExit):
                overall.main(args)
            self.assertEqual(read_rows(out / "detail.csv"), detail)


if __name__ == "__main__":
    unittest.main()
