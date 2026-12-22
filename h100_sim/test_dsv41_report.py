"""Run with: python3 h100_sim/test_dsv41_report.py."""
from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

import mxfp8_dsv41_report as report
import mxfp8_error_metrics as metrics


def _make_summary_entry(case, scheme, r_pure, y_out, r_e2e, *, l_zc=0, l_zt=16, r_zc=0, r_zt=16):
    ctx_p = metrics.MetricContext(r_pure, case=case)
    ctx_e = metrics.MetricContext(r_e2e, case=case, reference_kind="unquantized_input_fp64_matmul")
    m_p = ctx_p.evaluate_report_metrics(y_out)
    b_p = ctx_p.evaluate_binned(y_out)
    m_e = ctx_e.evaluate_report_metrics(y_out)
    b_e = ctx_e.evaluate_binned(y_out)
    return {
        "case": case,
        "scheme": scheme,
        "M": int(r_pure.shape[0]),
        "N": int(r_pure.shape[1]),
        "K": 64,
        "metric_context": ctx_p.metadata(),
        "quant_metric_context": ctx_e.metadata(),
        "left_zero_block_count": l_zc,
        "left_zero_block_total": l_zt,
        "right_zero_block_count": r_zc,
        "right_zero_block_total": r_zt,
        "default": {
            "metrics": m_p,
            "binned": b_p,
            "quant_metrics": m_e,
            "quant_binned": b_e,
        },
    }


def _check_xlsx(test_case, path, expected_sheets, merged_sheets=()):
    path = Path(path)
    test_case.assertTrue(path.is_file(), f"Missing xlsx: {path}")
    with zipfile.ZipFile(path) as zf:
        test_case.assertIsNone(zf.testzip())
        names = zf.namelist()
        test_case.assertEqual(names[0], "[Content_Types].xml")
        for member in names:
            if member.endswith(".xml") or member.endswith(".rels"):
                ET.fromstring(zf.read(member))
        wb_xml = ET.fromstring(zf.read("xl/workbook.xml"))
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        sheet_names = [el.attrib["name"] for el in wb_xml.findall(".//s:sheet", ns)]
        test_case.assertEqual(sheet_names, list(expected_sheets))
        styles_txt = zf.read("xl/styles.xml").decode("utf-8")
        test_case.assertIn("<cellStyles", styles_txt)
        test_case.assertIn("bgColor", styles_txt)
        for idx, name in enumerate(sheet_names, start=1):
            ws_xml = zf.read(f"xl/worksheets/sheet{idx}.xml").decode("utf-8")
            if name in merged_sheets:
                test_case.assertIn("<mergeCells", ws_xml, f"Expected merged header in {name}")


class TestDsv41Report(unittest.TestCase):
    def test_python38_ast_compatibility(self):
        here = Path(__file__).resolve().parent
        for fname in ("mxfp8_dsv41_report.py", "test_dsv41_report.py"):
            src = (here / fname).read_text(encoding="utf-8")
            ast.parse(src, filename=fname, feature_version=(3, 8))

    def test_pool_global_entries_matches_concatenated_ground_truth(self):
        rng = np.random.default_rng(2026)
        specs = [
            ((12, 17), 1.0, 1e-4),
            ((23, 19), 1e-3, 3e-7),
            ((15, 21), 5.0, 2e-3),
        ]
        entries = []
        refs, outs = [], []
        for idx, (shape, scale, noise) in enumerate(specs):
            ref = rng.normal(0.0, scale, size=shape).astype(np.float64)
            # 构造异号、压零、精确零参考、参考为0但输出非零、以及精确相等点
            ref[0, 0] = 0.0
            ref[0, 1] = 0.0
            out = ref + rng.normal(-0.08 * noise, noise, size=shape)
            out[0, 0] = 0.0
            out[0, 1] = 0.25 * noise  # R=0 & Y!=0
            out[1, 0] = 0.0           # zeroed
            out[1, 1] = -ref[1, 1]    # sign flip
            out[1, 2] = ref[1, 2]     # exact equal
            refs.append(ref.ravel())
            outs.append(out.ravel())
            entries.append((
                _make_summary_entry(
                    "dA*A", "a5_mxfp8", ref, out, ref * 1.01,
                    l_zc=idx, l_zt=10, r_zc=idx + 1, r_zt=20,
                ),
                "pure",
            ))

        pooled = report.pool_global_entries(entries)
        cat_ref = np.concatenate(refs)
        cat_out = np.concatenate(outs)
        gt = metrics.MetricContext(cat_ref, case="dA*A").evaluate_report_metrics(cat_out)

        mapping = {
            "MAE": "err_mean",
            "RMSE": "err_rmse",
            "NRMSE_RMS": "nrmse_rms",
            "bias_mean": "bias_mean",
            "bias_rmse_ratio": "bias_rmse_ratio",
            "bias_rms_ratio": "bias_rms_ratio",
            "bias_t_stat": "bias_t_stat",
            "bias_mse_share_pct": "bias_mse_share_pct",
            "bias_crit_steps": "bias_crit_steps",
            "signed_bias_mean": "signed_bias_mean",
            "signed_bias_rmse_ratio": "signed_bias_rmse_ratio",
            "signed_bias_t_stat": "signed_bias_t_stat",
            "signed_bias_crit_steps": "signed_bias_crit_steps",
            "scale_bias": "scale_bias",
            "sign_flip_pct": "sign_flip_pct",
            "zeroed_pct": "zeroed_pct",
            "same_sign_amplified_pct": "same_sign_amplified_pct",
            "same_sign_shrunk_pct": "same_sign_shrunk_pct",
            "same_sign_equal_pct": "same_sign_equal_pct",
            "cosine_angle_deg": "cosine_angle_deg",
        }
        for pk, gk in mapping.items():
            pv, gv = pooled[pk], gt[gk]
            denom = max(abs(gv), 1e-15)
            self.assertLess(
                abs(pv - gv) / denom, 1e-10,
                f"Mismatch on {pk}: pooled={pv!r} vs gt={gv!r}",
            )
        self.assertEqual(pooled["n_ref_zero_nonzero_out"], gt["n_ref_zero_nonzero_out"])
        self.assertEqual(pooled["n_elems"], cat_ref.size)
        self.assertAlmostEqual(pooled["left_zero_block_pct"], 100.0 * (0 + 1 + 2) / 30.0)
        self.assertAlmostEqual(pooled["right_zero_block_pct"], 100.0 * (1 + 2 + 3) / 60.0)

    def test_end_to_end_all_modes_and_outputs(self):
        rng = np.random.default_rng(7)
        scheme_noise = {
            "h100_tensor_fp8": 5e-3,
            "deepseek_v3_fp8": 2e-3,
            "a5_mxfp8": 4e-6,
            "a6_mxfp8": 9e-6,
            "b200_mxfp8": 6e-7,
        }
        tags = (
            "attn.wq_a",
            "attn.wq_b",
            "ffn.experts.down_proj__e0",
            "ffn.experts.gate_up_proj__e0",
        )
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            for src_dir, schemes in (("bf16_sim", report.SCHEMES_5), ("mxfp8_sim", report.SCHEMES_3)):
                for step in ("step_0001", "step_0015"):
                    for tag in tags:
                        refs_by_case = {}
                        for case in report.CASES:
                            shape = (24, 32)
                            r0 = rng.normal(0.0, 0.5, size=shape).astype(np.float64)
                            r_pure = r0 + rng.normal(0.0, 2e-2, size=shape)
                            r0[0, 0] = 1e-6
                            r_pure[0, 0] = 1e-6
                            refs_by_case[case] = (r0, r_pure)
                        for sch in schemes:
                            entries = []
                            noise = scheme_noise[sch]
                            for case in report.CASES:
                                r0, r_pure = refs_by_case[case]
                                y = r_pure + rng.normal(-0.05 * noise, noise, size=r_pure.shape)
                                y[0, 0] = 0.0
                                entries.append(_make_summary_entry(case, sch, r_pure, y, r0))
                            # 故意写一个旧 run 目录 + 一个新 run 目录，验证去重只取最新一次
                            for run_name in (f"{sch}_e4m3_20260101_000001", f"{sch}_e4m3_20260102_000002"):
                                sdir = base / src_dir / step / "rank_0" / "layer_00" / tag / sch / run_name
                                sdir.mkdir(parents=True, exist_ok=True)
                                (sdir / "summary.json").write_text(json.dumps(entries), encoding="utf-8")

            # 写入合成 rank_accum 与 real_traj CSV
            rank_csv = base / "bf16_rank_accum" / "dsv41_rank_accum_unbiasedness.csv"
            rank_csv.parent.mkdir(parents=True, exist_ok=True)
            with rank_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "step", "layer", "module", "expert", "scheme", "scope", "n_ranks_accum",
                    "avg_rmse", "bias_mean", "signed_bias_mean", "sign_flip_pct",
                    "zeroed_pct", "same_sign_equal_pct", "n_ref_zero_nonzero_out",
                ])
                w.writeheader()
                for sch in ("a5_mxfp8", "a6_mxfp8", "b200_mxfp8"):
                    for R in (1, 2, 4, 8):
                        w.writerow({
                            "step": "step_0001", "layer": "layer_00", "module": "attn.wq_a", "expert": "",
                            "scheme": sch, "scope": "pure", "n_ranks_accum": R,
                            "avg_rmse": 1e-6 / np.sqrt(R), "bias_mean": 1e-9,
                            "signed_bias_mean": -1e-8, "sign_flip_pct": 0.0,
                            "zeroed_pct": 1e-5, "same_sign_equal_pct": 15.0 / R,
                            "n_ref_zero_nonzero_out": 0,
                        })

            traj_csv = base / "real_traj" / "dsv41_real_traj_unbiasedness.csv"
            traj_csv.parent.mkdir(parents=True, exist_ok=True)
            with traj_csv.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=[
                    "step", "tensor_name", "bf16_shape", "align_mode",
                    "err_mean", "rel_mean", "err_rmse", "nrmse_rms",
                    "bias_mean", "signed_bias_mean", "scale_bias",
                    "sign_flip_pct", "zeroed_pct", "dist_mean_diff", "dist_rms_rel_diff",
                ])
                w.writeheader()
                w.writerow({
                    "step": "step_0001", "tensor_name": "weights", "bf16_shape": "[24, 32]",
                    "align_mode": "elementwise_exact",
                    "err_mean": 1e-4, "rel_mean": 2e-2, "err_rmse": 2e-4, "nrmse_rms": 1e-2,
                    "bias_mean": 1e-6, "signed_bias_mean": -2e-6, "scale_bias": -1e-4,
                    "sign_flip_pct": 0.1, "zeroed_pct": 0.0,
                    "dist_mean_diff": 1e-6, "dist_rms_rel_diff": -1e-4,
                })
                w.writerow({
                    "step": "step_0015", "tensor_name": "activation", "bf16_shape": "[24, 32]",
                    "align_mode": "distribution_only",
                    "err_mean": "", "rel_mean": "", "err_rmse": "", "nrmse_rms": "",
                    "bias_mean": "", "signed_bias_mean": "", "scale_bias": "",
                    "sign_flip_pct": "", "zeroed_pct": "",
                    "dist_mean_diff": 5e-5, "dist_rms_rel_diff": 2e-3,
                })

            out_dir = base / "final_report"
            report.main([str(base), "--no-print-digest"])

            # 1. 验证 7-Sheet 池化 Excel、CSV 与 digest
            _check_xlsx(
                self,
                out_dir / "pooled_all_summary_zh.xlsx",
                ["BF16全量池化", "MXFP8全量池化", "分步池化", "BF16分段池化", "MXFP8分段池化", "多Rank累加池化", "真机轨迹池化"],
            )
            with (out_dir / "pooled_csv" / "pooled_global.csv").open(encoding="utf-8-sig") as f:
                g_rows = list(csv.DictReader(f))
            # 2 steps × 4 tags = 8 workloads per (case, scheme)，去重应严格为 8 而不是 16
            bf16_aw_a5 = [
                r for r in g_rows
                if r["source"] == "bf16" and r["scope"] == "pure" and r["case"] == "A*W" and r["scheme"] == "a5_mxfp8"
            ]
            self.assertEqual(len(bf16_aw_a5), 1)
            self.assertEqual(int(bf16_aw_a5[0]["n_workloads"]), 8)
            self.assertEqual(int(bf16_aw_a5[0]["n_elems"]), 8 * 24 * 32)
            self.assertGreater(float(bf16_aw_a5[0]["RMSE_vs_B200"]), 1.0)

            digest_txt = (out_dir / "terminal_digest.txt").read_text(encoding="utf-8")
            for marker in ("[1] BF16_SIM", "[2] MXFP8_SIM", "[3] BF16_RANK_ACCUM", "[4] REAL_TRAJ", "[5] BF16_SIM BINNED"):
                self.assertIn(marker, digest_txt)

            # 2. 验证 6-Sheet 组件汇报 Excel
            _check_xlsx(
                self,
                out_dir / "dsv41_final_report.xlsx",
                ["表1_纯计算_AW", "表2_纯计算_WdA", "表3_纯计算_dAA", "表4_端到端_五方案", "表5_无偏性_BF16输入", "表6_无偏性_MXFP8输入"],
                merged_sheets=("表4_端到端_五方案", "表5_无偏性_BF16输入", "表6_无偏性_MXFP8输入"),
            )

            # 3. 验证 4 张 300 DPI PNG 柱状图
            for fname in (
                "fig1_binned_mae_actual.png",
                "fig2_binned_mere_actual.png",
                "fig3_binned_mae_ratio_vs_B200.png",
                "fig4_binned_mere_ratio_vs_B200.png",
            ):
                fp = out_dir / fname
                self.assertTrue(fp.is_file(), f"Missing chart: {fp}")
                raw = fp.read_bytes()
                self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertGreater(len(raw), 10_000)

    def test_npy_layout_and_single_mode(self):
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "MXFP8_unified_experiments"
            for ds in ("atten_qa", "expr_down_W_1"):
                for sch, noise in (("a5_mxfp8", 4e-6), ("a6_mxfp8", 8e-6), ("b200_mxfp8", 5e-7)):
                    entries = []
                    for case in report.CASES:
                        r0 = rng.normal(0.0, 1.0, size=(16, 20)).astype(np.float64)
                        r_p = r0 + rng.normal(0.0, 1e-2, size=(16, 20))
                        y = r_p + rng.normal(0.0, noise, size=(16, 20))
                        entries.append(_make_summary_entry(case, sch, r_p, y, r0))
                    sdir = root / ds / sch / f"{sch}_e4m3_20260101_000001"
                    sdir.mkdir(parents=True, exist_ok=True)
                    (sdir / "summary.json").write_text(json.dumps(entries), encoding="utf-8")

            recs = report.discover_latest_summaries(root)
            self.assertEqual({comp for _, _, _, comp, _ in recs}, {"qa", "down"})

            out_rep = Path(tmp) / "rep_only"
            report.main([str(root), "--mode", "report", "--output-dir", str(out_rep), "--no-print-digest"])
            _check_xlsx(
                self,
                out_rep / "dsv41_final_report.xlsx",
                ["表1_纯计算_AW", "表2_纯计算_WdA", "表3_纯计算_dAA", "表4_端到端_五方案", "表5_无偏性_BF16输入"],
                merged_sheets=("表4_端到端_五方案", "表5_无偏性_BF16输入"),
            )
            self.assertFalse((out_rep / "pooled_all_summary_zh.xlsx").exists())
            self.assertFalse((out_rep / "fig1_binned_mae_actual.png").exists())


if __name__ == "__main__":
    unittest.main()
