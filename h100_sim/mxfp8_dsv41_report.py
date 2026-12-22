#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepSeek-V4.1 多步仿真结果全元素池化汇总、6 表 Excel 报告与分段柱状图工具。

功能：
  1. pooled : 对 bf16_sim / mxfp8_sim / bf16_rank_accum / real_traj 做严格全元素池化
              （数学等价于将跨步、跨层、跨模块/专家的全部矩阵拼接成一整份数据），
              输出中文 7-Sheet Excel（pooled_all_summary_zh.xlsx）、中/英文明细 CSV 与终端摘要。
  2. report : 按 qa / qb / down / up_gate 四种组件池化，输出 6-Sheet 汇报 Excel（dsv41_final_report.xlsx）：
                - 表1_纯计算_AW / 表2_纯计算_WdA / 表3_纯计算_dAA（A5/A6/B200 × 6 项指标）
                - 表4_端到端_五方案（H100/H100-DS/A5/A6/B200 × 3 算子 × 4 项指标）
                - 表5_无偏性_BF16输入 / 表6_无偏性_MXFP8输入（纯计算与端到端 × 3 算子 × 6 项无偏指标）
  3. charts : 绘制 4 张 300 DPI 简洁白底分段误差柱状图（自动通过 fc-list 注册系统 CJK 字体）：
                - fig1_binned_mae_actual.png          （分段绝对误差 MAE 实际值）
                - fig2_binned_mere_actual.png         （分段相对误差 MERE 实际值）
                - fig3_binned_mae_ratio_vs_B200.png   （分段绝对误差倍数 A5/B200、A6/B200）
                - fig4_binned_mere_ratio_vs_B200.png  （分段相对误差倍数 A5/B200、A6/B200）

示例：
  python3 h100_sim/mxfp8_dsv41_report.py /dev/shm/dsv41_exp_v6
  python3 h100_sim/mxfp8_dsv41_report.py /dev/shm/dsv41_exp_v6 --mode charts
  python3 h100_sim/mxfp8_dsv41_report.py --bf16-sim-dir /dev/shm/my_sim --output-dir /dev/shm/my_report
"""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent
for _p in (str(_REPO_ROOT), str(_THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fp8_error_contributions_to_results_H100 import write_xlsx_atomic

COMPONENTS = ("qa", "qb", "down", "up_gate")
CASES = ("A*W", "W*dA", "dA*A")
CASES_WITH_ALL = ("A*W", "W*dA", "dA*A", "ALL")
SCHEMES_ALL = (
    "h100_tensor_fp8",
    "deepseek_v3_fp8",
    "deepseek_v3_a5",
    "a5_mxfp8",
    "a6_mxfp8",
    "b200_mxfp8",
)
SCHEMES_3 = ("a5_mxfp8", "a6_mxfp8", "b200_mxfp8")
SCHEMES_5 = ("h100_tensor_fp8", "deepseek_v3_fp8", "a5_mxfp8", "a6_mxfp8", "b200_mxfp8")
SCHEME_SHORT = {
    "h100_tensor_fp8": "H100",
    "deepseek_v3_fp8": "H100-DS",
    "deepseek_v3_a5": "A5-DS",
    "a5_mxfp8": "A5",
    "a6_mxfp8": "A6",
    "b200_mxfp8": "B200",
}
RATIO_EPS = 1e-30

COL_ZH = {
    "source": "数据源",
    "step": "训练步(Step)",
    "scope": "误差口径",
    "case": "计算用例",
    "scheme": "方案",
    "n_workloads": "汇总样本数",
    "n_elems": "总元素数",
    "n_nonzero_ref": "非零参考元素数",
    "MAE": "平均绝对误差(MAE)",
    "MERE": "平均相对误差(MERE)",
    "MARE": "最大相对误差(MARE)",
    "RMSE": "均方根误差(RMSE)",
    "NRMSE_RMS": "归一化均方根误差(NRMSE-RMS)",
    "KL_wmean_bits": "KL散度-加权均值(bits)",
    "MARE_vs_B200": "最大相对误差比(相对B200)",
    "MERE_vs_B200": "平均相对误差比(相对B200)",
    "RMSE_vs_B200": "均方根误差比(相对B200)",
    "bias_mean": "均值偏置 E[Δ]",
    "bias_rmse_ratio": "偏置噪声比 E[Δ]/RMSE",
    "bias_rms_ratio": "相对RMS偏置 E[Δ]/RMS(R)",
    "bias_t_stat": "均值偏置 t值",
    "bias_mse_share_pct": "偏置能量占比 Bias²/MSE(%)",
    "bias_crit_steps": "均值偏置主导步数 Var/Bias²",
    "signed_bias_mean": "向零收缩偏置 E[sign(R)·Δ]",
    "signed_bias_rmse_ratio": "向零偏置/RMSE",
    "signed_bias_t_stat": "向零偏置 t值",
    "signed_bias_crit_steps": "向零偏置主导步数",
    "scale_bias": "投影比例偏差 β_scale(α-1)",
    "signed_rel_bias": "对齐相对偏置",
    "sign_flip_pct": "严格异号率(%)",
    "zeroed_pct": "置零率(%)",
    "same_sign_amplified_pct": "同号放大率(%)",
    "same_sign_shrunk_pct": "同号缩小率(%)",
    "same_sign_equal_pct": "同号相等率(%)",
    "n_ref_zero_nonzero_out": "参考为0但输出非零数",
    "cosine_angle_deg": "全局夹角误差(°)",
    "left_zero_block_pct": "左矩阵全零块占比(%)",
    "right_zero_block_pct": "右矩阵全零块占比(%)",
    "bin_index": "分段序号",
    "bin_label": "绝对值分段(|R0|)",
    "n_bin": "段内总元素数",
    "element_pct": "元素占比(%)",
    "MAE_contrib": "对全局MAE贡献值",
    "MAE_share_pct": "占全局MAE比(%)",
    "MERE_contrib": "对全局MERE贡献值",
    "MERE_share_pct": "占全局MERE比(%)",
    "R": "累加Rank数(R)",
    "avg_RMSE": "累加均值RMSE",
    "decay_vs_R1": "相对单Rank衰减比",
    "ideal_1_over_sqrtR": "理论无偏衰减 1/√R",
    "excess_ratio": "超额误差比(实测/理论)",
    "tensor_name": "张量类型",
    "n_exact_mods": "逐元素精确对齐模块数",
    "n_routing_diverged": "MoE路由分叉模块数",
    "n_elems_exact": "精确对齐总元素数",
    "dist_mean_diff_wmean": "全模块分布均值差 E[MX]-E[BF]",
    "dist_rms_rel_diff_wmean": "全模块分布RMS相对差",
}

VAL_ZH = {
    "source": {"bf16": "BF16原始输入", "mxfp8": "MXFP8轨迹输入(口径A)"},
    "scope": {"pure": "纯计算", "e2e": "端到端"},
    "case": {"ALL": "三算子合并"},
    "step": {"ALL": "全部步合并"},
    "scheme": {
        "h100_tensor_fp8": "H100 张量级 FP8",
        "deepseek_v3_fp8": "DeepSeek-V3 分块 FP8",
        "deepseek_v3_a5": "DeepSeek-V3 分块 FP8-A5",
        "a5_mxfp8": "A5 端到端 MXFP8",
        "a6_mxfp8": "A6 端到端 MXFP8",
        "b200_mxfp8": "B200 端到端 MXFP8",
    },
    "tensor_name": {
        "weights": "权重(weights)",
        "activation": "激活(activation)",
        "activation_grad": "激活梯度(activation_grad)",
    },
}

INT_COLS = {
    "n_workloads", "n_elems", "n_nonzero_ref", "n_ref_zero_nonzero_out",
    "bin_index", "n_bin", "R", "n_exact_mods", "n_routing_diverged", "n_elems_exact",
}
STR_COLS = {"source", "step", "scope", "case", "scheme", "bin_label", "tensor_name"}
PCT_COLS = {
    "bias_mse_share_pct", "sign_flip_pct", "zeroed_pct", "same_sign_amplified_pct",
    "same_sign_shrunk_pct", "same_sign_equal_pct", "left_zero_block_pct",
    "right_zero_block_pct", "element_pct", "MAE_share_pct", "MERE_share_pct",
}
RATIO_COLS = {
    "MARE_vs_B200", "MERE_vs_B200", "RMSE_vs_B200",
    "decay_vs_R1", "ideal_1_over_sqrtR", "excess_ratio",
}
DEG_COLS = {"cosine_angle_deg"}
STEP_COLS = {"bias_crit_steps", "signed_bias_crit_steps"}
TSTAT_COLS = {"bias_t_stat", "signed_bias_t_stat"}


def _rank_key(seq, value):
    return (seq.index(value) if value in seq else 99, value)


def _to_float(value):
    if value in (None, "", "/"):
        return None
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def tag_to_component(tag):
    """将模块目录名归类到 qa / qb / down / up_gate 四种组件。"""
    t = str(tag).lower()
    if "wq_a" in t or "atten_qa" in t:
        return "qa"
    if "wq_b" in t or "atten_qb" in t:
        return "qb"
    if "down_proj" in t or "expr_down" in t:
        return "down"
    if "gate_up_proj" in t or "expr_up" in t:
        return "up_gate"
    return str(tag)


def _fmt_digest(val, mode="e"):
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "/"
    if isinstance(val, int):
        return str(val)
    if mode == "e":
        return f"{val:.3e}"
    if mode == "s":
        return f"{val:+.2e}"
    if mode == "t":
        return f"{val:+.1f}"
    if mode == "f2":
        return f"{val:.2f}"
    if mode == "f4":
        return f"{val:.4f}"
    if mode == "rat":
        if val == 0.0:
            return "0.0000"
        av = abs(val)
        if av < 1e-2 or av >= 1e5:
            return f"{val:.3e}"
        return f"{val:.6f}" if 0.999 <= val <= 1.001 else f"{val:.4f}"
    return f"{val:.4g}"


def _fmt_excel(val, kind):
    """生成可被 write_xlsx_atomic 自动识别为真实数值与合适显示精度的字符串。"""
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "/"
    if kind == "int":
        return str(int(round(float(val))))
    v = float(val)
    av = abs(v)
    if kind == "sci":
        return "0.0000" if av == 0.0 else f"{v:.3E}"
    if kind == "pct":
        return f"{v:.4f}" if (av == 0.0 or av >= 0.001) else f"{v:.3E}"
    if kind == "deg":
        return f"{v:.2f}" if (av == 0.0 or av >= 0.01) else f"{v:.3E}"
    if kind == "steps":
        return f"{v:.2f}" if (0.0 < av < 1e5) else ("0.0000" if av == 0.0 else f"{v:.3E}")
    if kind == "t":
        return f"{v:.2f}" if av < 1e5 else f"{v:.3E}"
    if kind == "rat":
        if av == 0.0:
            return "0.0000"
        if av < 1e-2 or av >= 1e5:
            return f"{v:.3E}"
        return f"{v:.6f}" if 0.999 <= v <= 1.001 else f"{v:.4f}"
    return f"{v:.4g}"


def _col_kind(col):
    if col in STR_COLS:
        return "str"
    if col in INT_COLS:
        return "int"
    if col in PCT_COLS:
        return "pct"
    if col in RATIO_COLS:
        return "rat"
    if col in DEG_COLS:
        return "deg"
    if col in STEP_COLS:
        return "steps"
    if col in TSTAT_COLS:
        return "t"
    return "sci"


def _write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _write_zh_csv(path, headers, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        w.writerows(rows)


# ============================================================
# 1. 扫描 summary.json 与全元素精确池化核心
# ============================================================

def discover_latest_summaries(sim_root):
    """对每个 (step, rank, layer, tag, scheme_dir) 仅取最新一次 summary.json，避免重复运行计重。"""
    sim_root = Path(sim_root)
    if not sim_root.is_dir():
        return []
    latest = {}
    for p in sorted(sim_root.rglob("summary.json")):
        if len(p.relative_to(sim_root).parts) >= 3:
            latest[p.parent.parent] = p
    records = []
    for p in sorted(latest.values()):
        rel = p.relative_to(sim_root).parts
        if len(rel) >= 6:
            step, layer, tag = rel[0], rel[2], rel[3]
        elif len(rel) == 5:
            step, layer, tag = "all", rel[0], rel[1]
        elif len(rel) == 4:
            step, layer, tag = "npy", "layer", rel[0]
        else:
            step, layer, tag = "all", "layer", sim_root.name
        comp = tag_to_component(tag)
        for entry in json.loads(p.read_text(encoding="utf-8")):
            records.append((step, layer, tag, comp, entry))
    return records


def _recover_ref_rms(metrics, meta):
    rmse = _to_float(metrics.get("err_rmse"))
    nrmse = _to_float(metrics.get("nrmse_rms"))
    if rmse is not None and rmse > 0.0 and nrmse is not None and nrmse > 0.0:
        return rmse / nrmse
    bm = _to_float(metrics.get("bias_mean"))
    br = _to_float(metrics.get("bias_rms_ratio"))
    if bm is not None and bm != 0.0 and br is not None and br != 0.0:
        return abs(bm / br)
    rfloor = _to_float((meta or {}).get("relative_floor"))
    return (rfloor / 1e-6) if (rfloor is not None and rfloor > 1e-30) else 0.0


def pool_global_entries(items):
    """对 items=[(entry, scope), ...] 做严格全元素池化（数学等价于拼接全部矩阵求指标）。"""
    tot_n = tot_nz = sum_kl_n = tot_r0 = l_zc = l_zt = r_zc = r_zt = 0
    s_abs = s_rel = s_sq = s_rsq = s_kl = s_err = s_serr = s_ssq = s_srel = s_dot = 0.0
    s_flip = s_zero = s_amp = s_shr = s_eq = 0.0
    max_rel = None

    for e, scope in items:
        n = int(e["M"]) * int(e["N"])
        if n <= 0:
            continue
        m = e["default"]["metrics" if scope == "pure" else "quant_metrics"]
        meta = e.get("metric_context" if scope == "pure" else "quant_metric_context") or {}
        n_nz = max(0, n - int(meta.get("n_ref_zero") or 0))
        rmse_i = _to_float(m.get("err_rmse")) or 0.0
        rrms_i = _recover_ref_rms(m, meta)
        rsq_i, esq_i = n * rrms_i * rrms_i, n * rmse_i * rmse_i

        tot_n += n
        tot_nz += n_nz
        s_abs += n * (_to_float(m.get("err_mean")) or 0.0)
        s_rel += n * (_to_float(m.get("rel_mean")) or 0.0)
        s_sq += esq_i
        s_rsq += rsq_i
        rm = _to_float(m.get("rel_max"))
        if rm is not None:
            max_rel = rm if max_rel is None else max(max_rel, rm)
        kl = _to_float(m.get("kl_bits"))
        if kl is not None:
            s_kl += n * kl
            sum_kl_n += n
        s_err += n * (_to_float(m.get("bias_mean")) or 0.0)
        sb = _to_float(m.get("scale_bias"))
        if sb is not None:
            s_dot += sb * rsq_i
        r0 = int(m.get("n_ref_zero_nonzero_out") or 0)
        tot_r0 += r0

        if n_nz > 0:
            sbm = _to_float(m.get("signed_bias_mean"))
            if sbm is not None:
                s_serr += n_nz * sbm
            srat = _to_float(m.get("signed_bias_rmse_ratio"))
            if r0 == 0 or not (sbm is not None and srat and abs(srat) > 0.0):
                s_ssq += esq_i
            else:
                s_ssq += n_nz * ((sbm / srat) ** 2)
            s_srel += n_nz * (_to_float(m.get("signed_rel_bias")) or 0.0)
            s_flip += n_nz * ((_to_float(m.get("sign_flip_pct")) or 0.0) / 100.0)
            s_zero += n_nz * ((_to_float(m.get("zeroed_pct")) or 0.0) / 100.0)
            s_amp += n_nz * ((_to_float(m.get("same_sign_amplified_pct")) or 0.0) / 100.0)
            s_shr += n_nz * ((_to_float(m.get("same_sign_shrunk_pct")) or 0.0) / 100.0)
            s_eq += n_nz * ((_to_float(m.get("same_sign_equal_pct")) or 0.0) / 100.0)

        if e.get("left_zero_block_total") is not None:
            l_zc += int(e.get("left_zero_block_count") or 0)
            l_zt += int(e.get("left_zero_block_total") or 0)
        if e.get("right_zero_block_total") is not None:
            r_zc += int(e.get("right_zero_block_count") or 0)
            r_zt += int(e.get("right_zero_block_total") or 0)

    if tot_n == 0:
        return None

    mse = s_sq / tot_n
    rmse = math.sqrt(mse)
    rrms = math.sqrt(s_rsq / tot_n) if s_rsq > 0.0 else 0.0
    bm = s_err / tot_n
    vp = max(0.0, mse - bm * bm)
    bstd = math.sqrt(vp)
    sb = (s_dot / s_rsq) if s_rsq > 0.0 else None
    ang = (
        math.degrees(math.atan2(math.sqrt(max(0.0, s_sq - sb * sb * s_rsq)), (1.0 + sb) * math.sqrt(s_rsq)))
        if sb is not None
        else None
    )

    if tot_nz > 0:
        sm = s_serr / tot_nz
        smse = s_ssq / tot_nz
        srmse = math.sqrt(smse)
        sv = max(0.0, smse - sm * sm)
        sstd = math.sqrt(sv)
        srat = 0.0 if srmse == 0.0 else sm / srmse
        st = (sm / (sstd / math.sqrt(tot_nz))) if sstd > 0.0 else (0.0 if sm == 0.0 else None)
        scrit = (sv / (sm * sm)) if sm != 0.0 else None
        srel = s_srel / tot_nz
        fl, zr, am, sh, eq = [100.0 * x / tot_nz for x in (s_flip, s_zero, s_amp, s_shr, s_eq)]
    else:
        sm = srat = st = scrit = srel = fl = zr = am = sh = eq = None

    return {
        "n_workloads": len(items),
        "n_elems": tot_n,
        "n_nonzero_ref": tot_nz,
        "MAE": s_abs / tot_n,
        "MERE": s_rel / tot_n,
        "MARE": max_rel,
        "RMSE": rmse,
        "NRMSE_RMS": (rmse / rrms) if rrms > 0.0 else None,
        "KL_wmean_bits": (s_kl / sum_kl_n) if sum_kl_n > 0 else None,
        "bias_mean": bm,
        "bias_rmse_ratio": 0.0 if rmse == 0.0 else bm / rmse,
        "bias_rms_ratio": (bm / rrms) if rrms > 0.0 else None,
        "bias_t_stat": (bm / (bstd / math.sqrt(tot_n))) if bstd > 0.0 else (0.0 if bm == 0.0 else None),
        "bias_mse_share_pct": 0.0 if mse == 0.0 else 100.0 * bm * bm / mse,
        "bias_crit_steps": (vp / (bm * bm)) if bm != 0.0 else None,
        "signed_bias_mean": sm,
        "signed_bias_rmse_ratio": srat,
        "signed_bias_t_stat": st,
        "signed_bias_crit_steps": scrit,
        "scale_bias": sb,
        "signed_rel_bias": srel,
        "sign_flip_pct": fl,
        "zeroed_pct": zr,
        "same_sign_amplified_pct": am,
        "same_sign_shrunk_pct": sh,
        "same_sign_equal_pct": eq,
        "n_ref_zero_nonzero_out": tot_r0,
        "cosine_angle_deg": ang,
        "left_zero_block_pct": (100.0 * l_zc / l_zt) if l_zt > 0 else None,
        "right_zero_block_pct": (100.0 * r_zc / r_zt) if r_zt > 0 else None,
    }


def attach_b200_ratios(rows, key_fields):
    grp = defaultdict(dict)
    for r in rows:
        grp[tuple(r[k] for k in key_fields)][r["scheme"]] = r
    for r in rows:
        b = grp[tuple(r[k] for k in key_fields)].get("b200_mxfp8")
        ok = b is not None and r["scheme"] in ("a5_mxfp8", "a6_mxfp8")
        for mc, rc in (("MARE", "MARE_vs_B200"), ("MERE", "MERE_vs_B200"), ("RMSE", "RMSE_vs_B200")):
            r[rc] = (r[mc] / max(b[mc], RATIO_EPS)) if (ok and r.get(mc) is not None and b.get(mc) is not None) else None


def pool_binned_entries(items):
    by_b = defaultdict(list)
    g_n = 0
    g_abs = g_rel = 0.0
    for e, scope in items:
        n = int(e["M"]) * int(e["N"])
        if n <= 0:
            continue
        m = e["default"]["metrics" if scope == "pure" else "quant_metrics"]
        bins = e["default"].get("binned" if scope == "pure" else "quant_binned") or []
        meta = e.get("metric_context" if scope == "pure" else "quant_metric_context") or {}
        g_n += n
        g_abs += n * (_to_float(m.get("err_mean")) or 0.0)
        g_rel += n * (_to_float(m.get("rel_mean")) or 0.0)
        nz0 = int(meta.get("n_ref_zero") or 0)
        for b in bins:
            by_b[(int(b["bin_index"]), b["bin_label"])].append((b, nz0))

    out = []
    for (bi, bl), blist in sorted(by_b.items()):
        nb_t = nz_t = r0_t = 0
        s_abs = s_rel = s_sq = s_err = s_serr = s_ssq = s_fl = s_zr = 0.0
        mr = None
        for b, nz0 in blist:
            nb = int(b.get("n_bin") or 0)
            if nb <= 0:
                continue
            nz = max(0, nb - nz0) if bi == 0 else nb
            rb = _to_float(b.get("err_rmse")) or 0.0
            esq = nb * rb * rb
            nb_t += nb
            nz_t += nz
            s_abs += nb * (_to_float(b.get("err_mean")) or 0.0)
            s_rel += nb * (_to_float(b.get("rel_mean")) or 0.0)
            s_sq += esq
            rm = _to_float(b.get("rel_max"))
            if rm is not None:
                mr = rm if mr is None else max(mr, rm)
            s_err += nb * (_to_float(b.get("bias_mean")) or 0.0)
            r0 = int(b.get("n_ref_zero_nonzero_out") or 0)
            r0_t += r0
            if nz > 0:
                sbm = _to_float(b.get("signed_bias_mean"))
                srat = _to_float(b.get("signed_bias_rmse_ratio"))
                if sbm is not None:
                    s_serr += nz * sbm
                if r0 == 0 or not (sbm is not None and srat and abs(srat) > 0.0):
                    s_ssq += esq
                else:
                    s_ssq += nz * ((sbm / srat) ** 2)
                s_fl += nz * ((_to_float(b.get("sign_flip_pct")) or 0.0) / 100.0)
                s_zr += nz * ((_to_float(b.get("zeroed_pct")) or 0.0) / 100.0)
        if nb_t == 0:
            continue
        srmse = math.sqrt(s_ssq / nz_t) if nz_t > 0 else 0.0
        sm = (s_serr / nz_t) if nz_t > 0 else None
        out.append({
            "bin_index": bi,
            "bin_label": bl,
            "n_bin": nb_t,
            "element_pct": (100.0 * nb_t / g_n) if g_n else None,
            "MAE": s_abs / nb_t,
            "MAE_contrib": (s_abs / g_n) if g_n else None,
            "MAE_share_pct": (100.0 * s_abs / g_abs) if g_abs > 0.0 else None,
            "MERE": s_rel / nb_t,
            "MERE_contrib": (s_rel / g_n) if g_n else None,
            "MERE_share_pct": (100.0 * s_rel / g_rel) if g_rel > 0.0 else None,
            "MARE": mr,
            "RMSE": math.sqrt(s_sq / nb_t),
            "bias_mean": s_err / nb_t,
            "signed_bias_rmse_ratio": (0.0 if srmse == 0.0 else sm / srmse) if sm is not None else None,
            "sign_flip_pct": (100.0 * s_fl / nz_t) if nz_t else None,
            "zeroed_pct": (100.0 * s_zr / nz_t) if nz_t else None,
            "n_ref_zero_nonzero_out": r0_t,
        })
    return out


def pool_rank_accum(rank_csv, elem_lookup, mod_elem_lookup):
    rank_csv = Path(rank_csv)
    if not rank_csv.is_file():
        return []
    with rank_csv.open(encoding="utf-8-sig") as f:
        raw = list(csv.DictReader(f))
    r1_sq = {}
    grp = defaultdict(list)
    for r in raw:
        st, ly, md, ex, sc = r["step"], r["layer"], r["module"], r.get("expert", ""), r["scope"]
        sch = r["scheme"]
        if sch.startswith("deepseek_v3_fp8"):
            sch = "deepseek_v3_fp8"
        elif sch.startswith("deepseek_v3_a5"):
            sch = "deepseek_v3_a5"
        R = int(r["n_ranks_accum"])
        tag = f"{md}__e{ex}" if ex != "" else md
        n = elem_lookup.get((st, ly, tag), mod_elem_lookup.get(md, 1))
        wk = (st, ly, md, ex, sc, sch)
        if R == 1:
            v = _to_float(r.get("avg_rmse")) or 0.0
            r1_sq[wk] = n * v * v
        grp[("ALL", sc, sch, R)].append((r, n, wk))
        grp[(st, sc, sch, R)].append((r, n, wk))

    out = []
    for (sg, sc, sch, R), items in sorted(
        grp.items(), key=lambda x: (x[0][0], x[0][1], _rank_key(SCHEMES_ALL, x[0][2]), x[0][3])
    ):
        tn = r0 = 0
        sq = sr1 = se = sse = fl = zr = eq = 0.0
        for r, n, wk in items:
            v = _to_float(r.get("avg_rmse")) or 0.0
            tn += n
            sq += n * v * v
            sr1 += r1_sq.get(wk, 0.0)
            se += n * (_to_float(r.get("bias_mean")) or 0.0)
            sse += n * (_to_float(r.get("signed_bias_mean")) or 0.0)
            fl += n * ((_to_float(r.get("sign_flip_pct")) or 0.0) / 100.0)
            zr += n * ((_to_float(r.get("zeroed_pct")) or 0.0) / 100.0)
            eq += n * ((_to_float(r.get("same_sign_equal_pct")) or 0.0) / 100.0)
            r0 += int(_to_float(r.get("n_ref_zero_nonzero_out")) or 0)
        rmse = math.sqrt(sq / tn) if tn else 0.0
        r1 = math.sqrt(sr1 / tn) if (tn and sr1 > 0.0) else None
        dec = (rmse / r1) if (r1 and r1 > 0.0) else None
        ideal = 1.0 / math.sqrt(R)
        out.append({
            "step": sg,
            "scope": sc,
            "scheme": sch,
            "R": R,
            "n_workloads": len(items),
            "n_elems": tn,
            "avg_RMSE": rmse,
            "decay_vs_R1": dec,
            "ideal_1_over_sqrtR": ideal,
            "excess_ratio": (dec / ideal) if dec is not None else None,
            "bias_mean": (se / tn) if tn else None,
            "signed_bias_rmse_ratio": ((sse / tn) / rmse) if (tn and rmse > 0.0) else 0.0,
            "sign_flip_pct": (100.0 * fl / tn) if tn else None,
            "zeroed_pct": (100.0 * zr / tn) if tn else None,
            "same_sign_equal_pct": (100.0 * eq / tn) if tn else None,
            "n_ref_zero_nonzero_out": r0,
        })
    return out


def pool_real_traj(traj_csv):
    traj_csv = Path(traj_csv)
    if not traj_csv.is_file():
        return []
    with traj_csv.open(encoding="utf-8-sig") as f:
        raw = list(csv.DictReader(f))
    grp = defaultdict(list)
    for r in raw:
        grp[(r["step"], r["tensor_name"])].append(r)
        grp[("ALL", r["tensor_name"])].append(r)

    out = []
    for (st, tn), items in sorted(grp.items()):
        nex = ndiv = en = dn = 0
        sa = sr = sq = srsq = se = sse = sdot = fl = zr = sdm = sdrms = 0.0
        for r in items:
            n = 1
            for d in ast.literal_eval(r["bf16_shape"]):
                n *= int(d)
            dm, dr = _to_float(r.get("dist_mean_diff")), _to_float(r.get("dist_rms_rel_diff"))
            if dm is not None:
                dn += n
                sdm += n * dm
                sdrms += n * (dr or 0.0)
            if r.get("align_mode") != "elementwise_exact":
                ndiv += 1
                continue
            nex += 1
            ri = _to_float(r.get("err_rmse")) or 0.0
            nri = _to_float(r.get("nrmse_rms"))
            rri = (ri / nri) if (ri > 0.0 and nri and nri > 0.0) else 0.0
            rsq = n * rri * rri
            en += n
            sa += n * (_to_float(r.get("err_mean")) or 0.0)
            sr += n * (_to_float(r.get("rel_mean")) or 0.0)
            sq += n * ri * ri
            srsq += rsq
            se += n * (_to_float(r.get("bias_mean")) or 0.0)
            sse += n * (_to_float(r.get("signed_bias_mean")) or 0.0)
            sb = _to_float(r.get("scale_bias"))
            if sb is not None:
                sdot += sb * rsq
            fl += n * ((_to_float(r.get("sign_flip_pct")) or 0.0) / 100.0)
            zr += n * ((_to_float(r.get("zeroed_pct")) or 0.0) / 100.0)
        rmse = math.sqrt(sq / en) if en else None
        rrms = math.sqrt(srsq / en) if (en and srsq > 0.0) else 0.0
        sb = (sdot / srsq) if srsq > 0.0 else None
        ang = (
            math.degrees(math.atan2(math.sqrt(max(0.0, sq - sb * sb * srsq)), (1.0 + sb) * math.sqrt(srsq)))
            if sb is not None
            else None
        )
        out.append({
            "step": st,
            "tensor_name": tn,
            "n_exact_mods": nex,
            "n_routing_diverged": ndiv,
            "n_elems_exact": en,
            "MAE": (sa / en) if en else None,
            "MERE": (sr / en) if en else None,
            "RMSE": rmse,
            "NRMSE_RMS": (rmse / rrms) if (rmse is not None and rrms > 0.0) else None,
            "bias_mean": (se / en) if en else None,
            "bias_rmse_ratio": ((se / en) / rmse) if (en and rmse and rmse > 0.0) else None,
            "signed_bias_rmse_ratio": ((sse / en) / rmse) if (en and rmse and rmse > 0.0) else None,
            "scale_bias": sb,
            "sign_flip_pct": (100.0 * fl / en) if en else None,
            "zeroed_pct": (100.0 * zr / en) if en else None,
            "cosine_angle_deg": ang,
            "dist_mean_diff_wmean": (sdm / dn) if dn else None,
            "dist_rms_rel_diff_wmean": (sdrms / dn) if dn else None,
        })
    return out


# ============================================================
# 2. 导出全量池化中文 7-Sheet Excel 与 6-Sheet 汇报 Excel
# ============================================================

def _format_zh_sheet(title, fields, rows, lead_cols):
    headers = [[COL_ZH.get(c, c) for c in fields]]
    str_rows = []
    for r in rows:
        line = []
        for c in fields:
            val = r.get(c)
            if c in STR_COLS:
                s = "" if val is None else str(val)
                line.append(VAL_ZH.get(c, {}).get(s, s))
            else:
                line.append(_fmt_excel(val, _col_kind(c)))
        str_rows.append(line)
    return (title, headers, str_rows, lead_cols)


def build_component_stats(records):
    grouped = defaultdict(list)
    for _, _, _, comp, entry in records:
        c, sch = entry["case"], entry["scheme"]
        for scope in ("pure", "e2e"):
            grouped[(scope, comp, c, sch)].append((entry, scope))
    return {k: pool_global_entries(v) for k, v in grouped.items()}


def _make_pure_case_sheet(title, case, stats):
    hdr = [["组件", "格式", "MAE", "MERE", "RMSE", "KL散度(bits)", "压零率(%)", "符号翻转率(%)"]]
    rows = []
    for comp in COMPONENTS:
        for sch in SCHEMES_3:
            m = stats.get(("pure", comp, case, sch)) or {}
            rows.append([
                comp, SCHEME_SHORT[sch],
                _fmt_excel(m.get("MAE"), "sci"),
                _fmt_excel(m.get("MERE"), "sci"),
                _fmt_excel(m.get("RMSE"), "sci"),
                _fmt_excel(m.get("KL_wmean_bits"), "sci"),
                _fmt_excel(m.get("zeroed_pct"), "pct"),
                _fmt_excel(m.get("sign_flip_pct"), "pct"),
            ])
    return (title, hdr, rows, 2)


def _make_e2e_sheet(stats):
    hdr = [
        ["组件", "格式", "A*W", "", "", "", "W*dA", "", "", "", "dA*A", "", "", ""],
        ["", "", "MAE", "MERE", "RMSE", "KL散度(bits)",
         "MAE", "MERE", "RMSE", "KL散度(bits)",
         "MAE", "MERE", "RMSE", "KL散度(bits)"],
    ]
    rows = []
    for comp in COMPONENTS:
        for sch in SCHEMES_5:
            line = [comp, SCHEME_SHORT[sch]]
            for case in CASES:
                m = stats.get(("e2e", comp, case, sch)) or {}
                line.extend([
                    _fmt_excel(m.get("MAE"), "sci"),
                    _fmt_excel(m.get("MERE"), "sci"),
                    _fmt_excel(m.get("RMSE"), "sci"),
                    _fmt_excel(m.get("KL_wmean_bits"), "sci"),
                ])
            rows.append(line)
    return ("表4_端到端_五方案", hdr, rows, 2)


def _make_unbiased_sheet(title, stats):
    sub_hdr = [
        "均值偏置 E[Δ]",
        "均值偏置比 E[Δ]/RMSE",
        "向零收缩比 E[sign·Δ]/RMSE",
        "比例偏差 scale_bias",
        "夹角误差(°)",
        "向零主导步数 T_crit",
    ]
    sub_spec = [
        ("bias_mean", "sci"),
        ("bias_rmse_ratio", "sci"),
        ("signed_bias_rmse_ratio", "sci"),
        ("scale_bias", "sci"),
        ("cosine_angle_deg", "deg"),
        ("signed_bias_crit_steps", "steps"),
    ]
    k = len(sub_hdr)
    r1 = ["口径", "组件", "格式"]
    r2 = ["", "", ""]
    for case in CASES:
        r1.extend([case] + [""] * (k - 1))
        r2.extend(sub_hdr)
    rows = []
    for scope, szh in (("pure", "纯计算"), ("e2e", "端到端")):
        for comp in COMPONENTS:
            for sch in SCHEMES_3:
                line = [szh, comp, SCHEME_SHORT[sch]]
                for case in CASES:
                    m = stats.get((scope, comp, case, sch)) or {}
                    line.extend(_fmt_excel(m.get(key), kind) for key, kind in sub_spec)
                rows.append(line)
    return (title, [r1, r2], rows, 3)


def export_final_6sheet_report(out_xlsx, bf16_recs, mxfp8_recs):
    bf16_stats = build_component_stats(bf16_recs)
    mxfp8_stats = build_component_stats(mxfp8_recs) if mxfp8_recs else {}
    sheets = [
        _make_pure_case_sheet("表1_纯计算_AW", "A*W", bf16_stats),
        _make_pure_case_sheet("表2_纯计算_WdA", "W*dA", bf16_stats),
        _make_pure_case_sheet("表3_纯计算_dAA", "dA*A", bf16_stats),
        _make_e2e_sheet(bf16_stats),
        _make_unbiased_sheet("表5_无偏性_BF16输入", bf16_stats),
    ]
    if mxfp8_stats:
        sheets.append(_make_unbiased_sheet("表6_无偏性_MXFP8输入", mxfp8_stats))
    write_xlsx_atomic(out_xlsx, sheets)
    return len(sheets)


# ============================================================
# 3. 绘图：自动探测并注册系统 CJK 字体，绘制 4 张简洁 300 DPI 柱状图
# ============================================================

def setup_matplotlib_cjk():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    files = []
    try:
        out = subprocess.check_output(
            ["fc-list", ":lang=zh", "-f", "%{file}\n"], text=True, stderr=subprocess.DEVNULL
        )
        files = sorted(set(x.strip() for x in out.splitlines() if x.strip() and Path(x.strip()).is_file()))
    except Exception:
        pass
    if not files:
        for root in ("/usr/share/fonts", "/usr/local/share/fonts", str(Path.home() / ".local/share/fonts")):
            rp = Path(root)
            if rp.is_dir():
                for ext in ("*.ttf", "*.otf", "*.ttc"):
                    for p in rp.rglob(ext):
                        low = p.name.lower()
                        if any(k in low for k in ("cjk", "wqy", "hei", "song", "kai", "han", "sim", "zh", "cn", "sc")):
                            files.append(str(p))

    def _score(fpath):
        low = Path(fpath).name.lower()
        s = 0
        if low.endswith(".ttf"):
            s += 40
        elif low.endswith(".otf"):
            s += 30
        elif low.endswith(".ttc"):
            s += 20
        if "microhei" in low or "zenhei" in low or "simhei" in low:
            s += 25
        if "notosanscjk" in low or "sourcehansans" in low:
            s += 20
        if "sc" in low or "cn" in low:
            s += 10
        if "regular" in low:
            s += 8
        if "bold" in low:
            s -= 5
        if "serif" in low or "mono" in low or "unifont" in low:
            s -= 15
        return s

    chosen_name = None
    for fpath in sorted(set(files), key=_score, reverse=True):
        try:
            if hasattr(font_manager.fontManager, "addfont"):
                font_manager.fontManager.addfont(fpath)
            name = font_manager.FontProperties(fname=fpath).get_name()
            if name:
                font_manager.findfont(name, fallback_to_default=False)
                chosen_name = name
                break
        except Exception:
            continue

    plt.rcParams["font.sans-serif"] = ([chosen_name] if chosen_name else []) + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.linewidth"] = 0.8
    return plt, chosen_name


def _short_bin(label):
    return label.replace("[", "").replace(")", "").replace("]", "").replace(", ", "-")


def _plot_actual_binned(plt, has_zh, binned_map, metric_key, out_path):
    colors = {"a5_mxfp8": "#2563EB", "a6_mxfp8": "#EA580C", "b200_mxfp8": "#10B981"}
    labels = {"a5_mxfp8": "A5", "a6_mxfp8": "A6", "b200_mxfp8": "B200"}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    for ax, case in zip(axes, CASES):
        ax.set_facecolor("white")
        ref_bins = binned_map.get((case, "b200_mxfp8")) or []
        bin_labels = [_short_bin(b["bin_label"]) for b in ref_bins]
        x = list(range(len(bin_labels)))
        width = 0.26
        offsets = (-width, 0.0, width)
        all_vals = []
        for off, sch in zip(offsets, SCHEMES_3):
            bmap = {b["bin_index"]: b[metric_key] for b in binned_map.get((case, sch), [])}
            vals = [bmap.get(b["bin_index"], 0.0) for b in ref_bins]
            all_vals.extend(v for v in vals if v and v > 0.0)
            ax.bar(
                [xi + off for xi in x], vals, width=width * 0.92,
                color=colors[sch], label=labels[sch], edgecolor="none", zorder=3,
            )
        if all_vals:
            ax.set_yscale("log")
            ax.set_ylim(min(all_vals) * 0.4, max(all_vals) * 2.5)
        ax.set_xticks(x)
        ax.set_xticklabels(bin_labels, fontsize=8.5, rotation=22, ha="right")
        ax.set_title(case, fontsize=11, fontweight="bold", pad=8)
        ax.grid(axis="y", linestyle="--", linewidth=0.5, color="#E2E8F0", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax is axes[0]:
            if metric_key == "MAE":
                ax.set_ylabel("纯计算 MAE（实际值，对数坐标）" if has_zh else "Pure MAE (Actual Value, Log Scale)", fontsize=9.5)
            else:
                ax.set_ylabel("纯计算 MERE（实际值，对数坐标）" if has_zh else "Pure MERE (Actual Value, Log Scale)", fontsize=9.5)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.955))
    if metric_key == "MAE":
        title = "纯计算分段绝对误差（MAE 实际值，按 |R0| 分位段）" if has_zh else "Pure Compute Binned Absolute Error (MAE, Actual Values by |R0| Quantile)"
    else:
        title = "纯计算分段相对误差（MERE 实际值，按 |R0| 分位段）" if has_zh else "Pure Compute Binned Relative Error (MERE, Actual Values by |R0| Quantile)"
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _plot_ratio_binned(plt, has_zh, binned_map, metric_key, out_path):
    colors = {"a5_mxfp8": "#2563EB", "a6_mxfp8": "#EA580C"}
    labels = {"a5_mxfp8": "A5 / B200", "a6_mxfp8": "A6 / B200"}
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    for ax, case in zip(axes, CASES):
        ax.set_facecolor("white")
        ref_bins = binned_map.get((case, "b200_mxfp8")) or []
        b200_map = {b["bin_index"]: b[metric_key] for b in ref_bins}
        bin_labels = [_short_bin(b["bin_label"]) for b in ref_bins]
        x = list(range(len(bin_labels)))
        width = 0.36
        offsets = (-width / 2, width / 2)
        ymax = 1.0
        for off, sch in zip(offsets, ("a5_mxfp8", "a6_mxfp8")):
            smap = {b["bin_index"]: b[metric_key] for b in binned_map.get((case, sch), [])}
            ratios = []
            for b in ref_bins:
                den = b200_map.get(b["bin_index"], 0.0)
                num = smap.get(b["bin_index"], 0.0)
                ratios.append((num / max(den, RATIO_EPS)) if (den and den > 0.0) else 0.0)
            if ratios:
                ymax = max(ymax, max(ratios))
            bars = ax.bar(
                [xi + off for xi in x], ratios, width=width * 0.86,
                color=colors[sch], label=labels[sch], edgecolor="none", zorder=3,
            )
            for bar, val in zip(bars, ratios):
                if val > 0.0:
                    txt = f"{val:.1f}x" if val < 100.0 else f"{val:.0f}x"
                    ax.text(
                        bar.get_x() + bar.get_width() / 2, val + ymax * 0.015,
                        txt, ha="center", va="bottom", fontsize=6.8, color="#334155",
                    )
        ax.axhline(1.0, color="#64748B", linestyle="--", linewidth=1.0, zorder=2, label="B200 (1.0x)")
        ax.set_ylim(0.0, ymax * 1.18)
        ax.set_xticks(x)
        ax.set_xticklabels(bin_labels, fontsize=8.5, rotation=22, ha="right")
        ax.set_title(case, fontsize=11, fontweight="bold", pad=8)
        ax.grid(axis="y", linestyle="--", linewidth=0.5, color="#E2E8F0", zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax is axes[0]:
            if metric_key == "MAE":
                ax.set_ylabel("相对 B200 绝对误差倍数 (MAE / B200)" if has_zh else "MAE Multiple vs B200 (x)", fontsize=9.5)
            else:
                ax.set_ylabel("相对 B200 相对误差倍数 (MERE / B200)" if has_zh else "MERE Multiple vs B200 (x)", fontsize=9.5)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.955))
    if metric_key == "MAE":
        title = "纯计算分段绝对误差倍数（A5 / A6 相对 B200）" if has_zh else "Pure Compute Binned MAE Multiple vs B200 (A5 & A6)"
    else:
        title = "纯计算分段相对误差倍数（A5 / A6 相对 B200）" if has_zh else "Pure Compute Binned MERE Multiple vs B200 (A5 & A6)"
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def export_binned_charts(out_dir, bf16_recs):
    binned_items = defaultdict(list)
    for _, _, _, _, entry in bf16_recs:
        if entry["scheme"] in SCHEMES_3:
            binned_items[(entry["case"], entry["scheme"])].append((entry, "pure"))
    binned_map = {k: pool_binned_entries(v) for k, v in binned_items.items()}
    plt, font_name = setup_matplotlib_cjk()
    has_zh = bool(font_name)
    created = []
    for fname, fn, mkey in (
        ("fig1_binned_mae_actual.png", _plot_actual_binned, "MAE"),
        ("fig2_binned_mere_actual.png", _plot_actual_binned, "MERE"),
        ("fig3_binned_mae_ratio_vs_B200.png", _plot_ratio_binned, "MAE"),
        ("fig4_binned_mere_ratio_vs_B200.png", _plot_ratio_binned, "MERE"),
    ):
        fpath = Path(out_dir) / fname
        fn(plt, has_zh, binned_map, mkey, fpath)
        created.append(fpath)
    return created, font_name


# ============================================================
# 4. 主入口调度
# ============================================================

def _build_digest(g_rows, r_rows, t_rows, b_rows):
    lines = []
    for src, title in (
        ("bf16", "[1] BF16_SIM POOLED (all steps x layers x modules/experts)"),
        ("mxfp8", "[2] MXFP8_SIM POOLED (口径A)"),
    ):
        sub = [x for x in g_rows if x["source"] == src]
        if not sub:
            continue
        lines += [
            f"=== {title} ===",
            "scope,case,scheme,n_wk,n_elem,MAE,MERE,MARE,RMSE,NRMSE,KL_wm,MARE/B,MERE/B,RMSE/B,E[d]/R,t_b,sgn/R,t_s,s_bias,flip%,zero%,eq%,ang_deg",
        ]
        for r in sub:
            lines.append(",".join([
                r["scope"], r["case"], r["scheme"], str(r["n_workloads"]), str(r["n_elems"]),
                _fmt_digest(r["MAE"]), _fmt_digest(r["MERE"]), _fmt_digest(r["MARE"]),
                _fmt_digest(r["RMSE"]), _fmt_digest(r["NRMSE_RMS"]), _fmt_digest(r["KL_wmean_bits"]),
                _fmt_digest(r["MARE_vs_B200"], "rat"), _fmt_digest(r["MERE_vs_B200"], "rat"),
                _fmt_digest(r["RMSE_vs_B200"], "rat"), _fmt_digest(r["bias_rmse_ratio"], "s"),
                _fmt_digest(r["bias_t_stat"], "t"), _fmt_digest(r["signed_bias_rmse_ratio"], "s"),
                _fmt_digest(r["signed_bias_t_stat"], "t"), _fmt_digest(r["scale_bias"], "s"),
                _fmt_digest(r["sign_flip_pct"], "f4"), _fmt_digest(r["zeroed_pct"], "e"),
                _fmt_digest(r["same_sign_equal_pct"], "f2"), _fmt_digest(r["cosine_angle_deg"]),
            ]))
        lines.append("")

    if r_rows:
        lines += ["=== [3] BF16_RANK_ACCUM POOLED (step=ALL) ===",
                  "scope,scheme,R,n_wk,avg_RMSE,decay,ideal,excess,sgn/R,flip%,zero%,eq%,R0_Ynz"]
        for r in [x for x in r_rows if x["step"] == "ALL" and x["R"] in (1, 2, 4, 8)]:
            lines.append(",".join([
                r["scope"], r["scheme"], str(r["R"]), str(r["n_workloads"]),
                _fmt_digest(r["avg_RMSE"]), _fmt_digest(r["decay_vs_R1"], "f4"),
                _fmt_digest(r["ideal_1_over_sqrtR"], "f4"), _fmt_digest(r["excess_ratio"], "f4"),
                _fmt_digest(r["signed_bias_rmse_ratio"], "s"), _fmt_digest(r["sign_flip_pct"], "f4"),
                _fmt_digest(r["zeroed_pct"], "e"), _fmt_digest(r["same_sign_equal_pct"], "f2"),
                str(r["n_ref_zero_nonzero_out"]),
            ]))
        lines.append("")

    if t_rows:
        lines += ["=== [4] REAL_TRAJ POOLED (口径B: 真机 mxfp8 vs bf16) ===",
                  "step,tensor,n_ex,n_div,n_elem,MAE,MERE,RMSE,NRMSE,E[d]/R,sgn/R,s_bias,flip%,zero%,ang_deg,dist_dm,dist_drms"]
        for r in t_rows:
            lines.append(",".join([
                r["step"], r["tensor_name"], str(r["n_exact_mods"]), str(r["n_routing_diverged"]),
                str(r["n_elems_exact"]), _fmt_digest(r["MAE"]), _fmt_digest(r["MERE"]),
                _fmt_digest(r["RMSE"]), _fmt_digest(r["NRMSE_RMS"]),
                _fmt_digest(r["bias_rmse_ratio"], "s"), _fmt_digest(r["signed_bias_rmse_ratio"], "s"),
                _fmt_digest(r["scale_bias"], "s"), _fmt_digest(r["sign_flip_pct"], "f4"),
                _fmt_digest(r["zeroed_pct"], "e"), _fmt_digest(r["cosine_angle_deg"]),
                _fmt_digest(r["dist_mean_diff_wmean"], "s"), _fmt_digest(r["dist_rms_rel_diff_wmean"], "s"),
            ]))
        lines.append("")

    bsub = [
        x for x in b_rows
        if x["source"] == "bf16" and x["scope"] == "pure" and x["scheme"] in SCHEMES_3
    ]
    if bsub:
        lines += ["=== [5] BF16_SIM BINNED POOLED (pure, A5 vs A6 vs B200) ===",
                  "case,bin,scheme,elem%,MAE,MAE_sh%,MERE,MERE_sh%,RMSE,MERE/B,RMSE/B,sgn/R,zero%"]
        for r in bsub:
            lines.append(",".join([
                r["case"], r["bin_label"], r["scheme"].replace("_mxfp8", ""),
                _fmt_digest(r["element_pct"], "f2"), _fmt_digest(r["MAE"]),
                _fmt_digest(r["MAE_share_pct"], "f2"), _fmt_digest(r["MERE"]),
                _fmt_digest(r["MERE_share_pct"], "f2"), _fmt_digest(r["RMSE"]),
                _fmt_digest(r["MERE_vs_B200"], "rat"), _fmt_digest(r["RMSE_vs_B200"], "rat"),
                _fmt_digest(r["signed_bias_rmse_ratio"], "s"), _fmt_digest(r["zeroed_pct"], "e"),
            ]))
        lines.append("")
    return "\n".join(lines)


def export_pooled_summary(out_dir, bf16_recs, mxfp8_recs, rank_csv, traj_csv, *, print_digest=True):
    out_dir = Path(out_dir)
    en_dir = out_dir / "pooled_csv"
    zh_dir = out_dir / "pooled_zh_csv"
    g_rows, s_rows, b_rows, elook, mlook = [], [], [], {}, {}

    for src, recs in (("bf16", bf16_recs), ("mxfp8", mxfp8_recs)):
        if not recs:
            continue
        by_c, by_s = defaultdict(list), defaultdict(list)
        for st, ly, tag, _, e in recs:
            c, sch = e["case"], e["scheme"]
            if src == "bf16" and c == "dA*A":
                n = int(e["M"]) * int(e["N"])
                elook[(st, ly, tag)] = n
                mlook[tag.split("__e")[0]] = n
            for sc in ("pure", "e2e"):
                by_c[(sc, c, sch)].append((e, sc))
                by_c[(sc, "ALL", sch)].append((e, sc))
                by_s[(st, sc, c, sch)].append((e, sc))
        for (sc, c, sch), it in sorted(
            by_c.items(), key=lambda x: (x[0][0], _rank_key(CASES_WITH_ALL, x[0][1]), _rank_key(SCHEMES_ALL, x[0][2]))
        ):
            p = pool_global_entries(it)
            if p:
                g_rows.append({"source": src, "scope": sc, "case": c, "scheme": sch, **p})
            if c != "ALL":
                for br in pool_binned_entries(it):
                    b_rows.append({"source": src, "scope": sc, "case": c, "scheme": sch, **br})
        for (st, sc, c, sch), it in sorted(
            by_s.items(),
            key=lambda x: (x[0][0], x[0][1], _rank_key(CASES, x[0][2]), _rank_key(SCHEMES_ALL, x[0][3])),
        ):
            p = pool_global_entries(it)
            if p:
                s_rows.append({"source": src, "step": st, "scope": sc, "case": c, "scheme": sch, **p})

    attach_b200_ratios(g_rows, ("source", "scope", "case"))
    attach_b200_ratios(s_rows, ("source", "step", "scope", "case"))
    attach_b200_ratios(b_rows, ("source", "scope", "case", "bin_index"))
    r_rows = pool_rank_accum(rank_csv, elook, mlook) if rank_csv else []
    t_rows = pool_real_traj(traj_csv) if traj_csv else []

    gf = [
        "source", "scope", "case", "scheme", "n_workloads", "n_elems", "n_nonzero_ref",
        "MAE", "MERE", "MARE", "RMSE", "NRMSE_RMS", "KL_wmean_bits",
        "MARE_vs_B200", "MERE_vs_B200", "RMSE_vs_B200",
        "bias_mean", "bias_rmse_ratio", "bias_rms_ratio", "bias_t_stat", "bias_mse_share_pct", "bias_crit_steps",
        "signed_bias_mean", "signed_bias_rmse_ratio", "signed_bias_t_stat", "signed_bias_crit_steps",
        "scale_bias", "signed_rel_bias", "sign_flip_pct", "zeroed_pct",
        "same_sign_amplified_pct", "same_sign_shrunk_pct", "same_sign_equal_pct",
        "n_ref_zero_nonzero_out", "cosine_angle_deg", "left_zero_block_pct", "right_zero_block_pct",
    ]
    sf = ["source", "step"] + gf[1:]
    bf = [
        "source", "scope", "case", "bin_index", "bin_label", "scheme", "n_bin", "element_pct",
        "MAE", "MAE_contrib", "MAE_share_pct", "MERE", "MERE_contrib", "MERE_share_pct", "MARE", "RMSE",
        "MARE_vs_B200", "MERE_vs_B200", "RMSE_vs_B200",
        "bias_mean", "signed_bias_rmse_ratio", "sign_flip_pct", "zeroed_pct", "n_ref_zero_nonzero_out",
    ]
    rf = [
        "step", "scope", "scheme", "R", "n_workloads", "n_elems",
        "avg_RMSE", "decay_vs_R1", "ideal_1_over_sqrtR", "excess_ratio",
        "bias_mean", "signed_bias_rmse_ratio", "sign_flip_pct", "zeroed_pct",
        "same_sign_equal_pct", "n_ref_zero_nonzero_out",
    ]
    tf = [
        "step", "tensor_name", "n_exact_mods", "n_routing_diverged", "n_elems_exact",
        "MAE", "MERE", "RMSE", "NRMSE_RMS", "bias_mean", "bias_rmse_ratio",
        "signed_bias_rmse_ratio", "scale_bias", "sign_flip_pct", "zeroed_pct",
        "cosine_angle_deg", "dist_mean_diff_wmean", "dist_rms_rel_diff_wmean",
    ]

    _write_csv(en_dir / "pooled_global.csv", g_rows, gf)
    _write_csv(en_dir / "pooled_by_step.csv", s_rows, sf)
    _write_csv(en_dir / "pooled_binned.csv", b_rows, bf)
    if r_rows:
        _write_csv(en_dir / "pooled_rank_accum.csv", r_rows, rf)
    if t_rows:
        _write_csv(en_dir / "pooled_real_traj.csv", t_rows, tf)

    sheet_specs = [
        ("BF16全量池化", gf, [r for r in g_rows if r["source"] == "bf16"], 4),
        ("MXFP8全量池化", gf, [r for r in g_rows if r["source"] == "mxfp8"], 4),
        ("分步池化", sf, s_rows, 5),
        ("BF16分段池化", bf, [r for r in b_rows if r["source"] == "bf16"], 6),
        ("MXFP8分段池化", bf, [r for r in b_rows if r["source"] == "mxfp8"], 6),
        ("多Rank累加池化", rf, r_rows, 4),
        ("真机轨迹池化", tf, t_rows, 2),
    ]
    sheets = []
    for title, fields, rows, lead_cols in sheet_specs:
        if not rows:
            continue
        sh = _format_zh_sheet(title, fields, rows, lead_cols)
        sheets.append(sh)
        _write_zh_csv(zh_dir / f"{title}.csv", sh[1][0], sh[2])

    xlsx_path = out_dir / "pooled_all_summary_zh.xlsx"
    if sheets:
        write_xlsx_atomic(xlsx_path, sheets)

    digest = _build_digest(g_rows, r_rows, t_rows, b_rows)
    (out_dir / "terminal_digest.txt").write_text(digest, encoding="utf-8")
    if print_digest and digest:
        print(digest)
    return xlsx_path, len(sheets)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("exp_root", nargs="?", default="/dev/shm/dsv41_exp_v6",
                   help="实验根目录（默认含 bf16_sim/mxfp8_sim/bf16_rank_accum/real_traj，也可直接指向单次 sim 目录）")
    p.add_argument("--output-dir", default=None, help="输出目录（默认 <exp_root>/final_report）")
    p.add_argument("--mode", choices=("all", "pooled", "report", "charts"), default="all",
                   help="生成内容：all(全部) / pooled(7表全量池化) / report(6表组件汇报) / charts(4张柱状图)")
    p.add_argument("--bf16-sim-dir", default=None, help="显式指定 BF16 sim 输出目录")
    p.add_argument("--mxfp8-sim-dir", default=None, help="显式指定 MXFP8 sim 输出目录（可选）")
    p.add_argument("--rank-accum-csv", default=None, help="显式指定 dsv41_rank_accum_unbiasedness.csv 路径（可选）")
    p.add_argument("--real-traj-csv", default=None, help="显式指定 dsv41_real_traj_unbiasedness.csv 路径（可选）")
    p.add_argument("--no-print-digest", action="store_true", help="不在终端打印紧凑摘要（仍写入 terminal_digest.txt）")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    exp_root = Path(args.exp_root).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else (exp_root / "final_report")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.bf16_sim_dir:
        bf16_dir = Path(args.bf16_sim_dir).expanduser().resolve()
    elif (exp_root / "bf16_sim").is_dir():
        bf16_dir = exp_root / "bf16_sim"
    else:
        bf16_dir = exp_root

    mxfp8_dir = (
        Path(args.mxfp8_sim_dir).expanduser().resolve()
        if args.mxfp8_sim_dir
        else (exp_root / "mxfp8_sim" if (exp_root / "mxfp8_sim").is_dir() else None)
    )
    rank_csv = (
        Path(args.rank_accum_csv).expanduser().resolve()
        if args.rank_accum_csv
        else (exp_root / "bf16_rank_accum" / "dsv41_rank_accum_unbiasedness.csv")
    )
    traj_csv = (
        Path(args.real_traj_csv).expanduser().resolve()
        if args.real_traj_csv
        else (exp_root / "real_traj" / "dsv41_real_traj_unbiasedness.csv")
    )

    bf16_recs = discover_latest_summaries(bf16_dir)
    mxfp8_recs = discover_latest_summaries(mxfp8_dir) if mxfp8_dir else []
    if not bf16_recs:
        raise RuntimeError(f"未在 {bf16_dir} 下找到任何 summary.json，请确认仿真运行时未加 --no-save-per-run")

    if args.mode in ("all", "pooled"):
        xlsx_p, n_sh = export_pooled_summary(
            out_dir, bf16_recs, mxfp8_recs, rank_csv, traj_csv, print_digest=not args.no_print_digest
        )
        print(f"已生成全量池化汇总 Excel（{n_sh} 个 Sheet）：{xlsx_p}")

    if args.mode in ("all", "report"):
        report_xlsx = out_dir / "dsv41_final_report.xlsx"
        n_sh = export_final_6sheet_report(report_xlsx, bf16_recs, mxfp8_recs)
        print(f"已生成组件汇报总表 Excel（{n_sh} 个 Sheet）：{report_xlsx}")

    if args.mode in ("all", "charts"):
        created, font_name = export_binned_charts(out_dir, bf16_recs)
        for fp in created:
            print(f"已生成分段柱状图：{fp}")
        if font_name:
            print(f"图表已使用中文字体：{font_name}")
        else:
            print("[提示] 未检测到可用中文字体，图表已自动回退为英文。可安装 fonts-wqy-microhei 后重跑 --mode charts。")


if __name__ == "__main__":
    main()
