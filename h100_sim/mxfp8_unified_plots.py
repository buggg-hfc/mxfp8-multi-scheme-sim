# -*- coding: utf-8 -*-
"""v6: 适配多方案（H100 / DeepSeek-V3 / DeepSeek-V3 A5 / A5 / A6 / B200）及单点位宽/三级组合位宽绘图。"""
from collections import defaultdict
from pathlib import Path
import numpy as np
from mxfp8_error_metrics import LABELS
from mxfp8_reports import safe_key


def _scale_axis(ax, values):
    finite = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not finite.size:
        ax.text(0.5, 0.5, "N/A", ha="center", transform=ax.transAxes)
    elif np.all(finite > 0):
        ax.set_yscale("log")
    elif np.any(finite != 0):
        positive = np.abs(finite[finite != 0])
        ax.set_yscale("symlog", linthresh=float(positive.min()) / 10)


def _rounding_labels(row, config):
    scheme = row.get("scheme") or config.architecture.scheme
    if scheme == "b200_mxfp8":
        mode = row.get("fp32_rounding") or config.architecture.fp32_rounding
    elif scheme in ("a5_mxfp8", "a6_mxfp8", "deepseek_v3_a5"):
        mode = "rne"
    else:
        mode = row.get("fp22_rounding") or config.architecture.fp22_rounding
    baseline_mode = row.get("baseline_rounding") or row.get("baseline_fp22_rounding") or "rne"
    return str(mode).upper(), str(baseline_mode).upper()


def _matrix_dimensions(row):
    M, N, K = row["M"], row["N"], row["K"]
    dimensions = f"M=N={M}" if M == N else f"M={M}, N={N}"
    k_pad = row.get("K_padded")
    if k_pad is not None and k_pad != K:
        return f"{dimensions}, K={K}(pad->{k_pad})"
    return f"{dimensions}, K={K}"


def _width_sort_key(value):
    if value is None:
        return (2, 0, "")
    if isinstance(value, (int, np.integer)):
        return (0, int(value), "")
    return (1, 0, str(value))


def _width_tick_label(value):
    if value is None:
        return "exact"
    if isinstance(value, (int, np.integer)):
        return f"P{value}"
    return str(value)


def plot_sweeps(rows, summaries, config, output_dir):
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output_dir = Path(output_dir)
    by_case = {s["case"]: s for s in summaries}
    bundles = {
        "absolute": ("err_mean", "err_max", "err_p99", "err_rmse"),
        "ulp": ("ulp_mean", "ulp_mean_geom", "ulp_max"),
        "relative": ("rel_mean", "rel_mean_geom", "rel_max"),
        "kl": ("kl_bits",),
    }
    mode, baseline_mode = _rounding_labels(rows[0], config)
    scheme_label = rows[0].get("format_label") or config.architecture.scheme
    scale_label = rows[0].get("scale_granularity_label") or ""
    acc_name = rows[0].get("accumulator_format") or "FP22"
    if config.M is None:
        input_label = ".npy inputs"
        case_labels = {row["case"]: f"{row['case']} ({_matrix_dimensions(row)})" for row in rows}
    else:
        input_label = f"{_matrix_dimensions(rows[0])}; seed={config.seed}"
        case_labels = {case: case for case in by_case}
    caption = (
        f"{input_label} | {scheme_label} | Scale={scale_label}\n"
        f"R=dequant {config.reference_dtype.upper()} @ | Candidate {acc_name} {mode} | B=exact alignment + {baseline_mode}"
    )

    for bundle, metrics in bundles.items():
        fig, axes = plt.subplots(
            len(by_case), len(metrics), squeeze=False,
            figsize=(4.6 * len(metrics), 3.6 * len(by_case)),
        )
        for i, (case, summary) in enumerate(by_case.items()):
            selected = sorted((r for r in rows if r["case"] == case), key=lambda r: _width_sort_key(r["P"]))
            raw_x = [r["P"] for r in selected]
            numeric_x = all(isinstance(v, (int, np.integer)) for v in raw_x)
            x = list(raw_x) if numeric_x else list(range(len(raw_x)))
            for j, metric in enumerate(metrics):
                ax = axes[i, j]
                y = [r[metric] for r in selected]
                ax.plot(x, [np.nan if v is None else v for v in y], marker="o", label="candidate vs R")
                baseline = summary["baseline_metrics"][metric]
                values = list(y)
                if baseline is not None:
                    ax.axhline(baseline, color="black", linestyle="--", label=f"B vs R (exact + {baseline_mode})")
                    values.append(baseline)
                default_w = config.architecture.width_label()
                if numeric_x and isinstance(default_w, int) and len(x) > 1:
                    ax.axvline(default_w, color="gray", linestyle=":", label=f"default P{default_w}")
                if numeric_x:
                    marks = defaultdict(list)
                    for factor, P in summary["annotations"][metric].items():
                        if P is not None:
                            marks[P].append(f"{float(factor):g}x")
                    value_by_p = dict(zip(raw_x, y))
                    for index, (P, labels) in enumerate(marks.items()):
                        if P in value_by_p and value_by_p[P] is not None:
                            ax.annotate(
                                "/".join(labels) + f" P{P}", (P, value_by_p[P]),
                                xytext=(0, 9 + 11 * (index % 2)), textcoords="offset points",
                                fontsize=6, ha="center",
                            )
                _scale_axis(ax, values)
                limits = config.plot_y_limits.get(f"{case}:unified:{metric}", config.plot_y_limits.get(metric))
                if limits:
                    ax.set_ylim(*limits)
                ax.set_title(f"{case_labels[case]} [{selected[0]['fp8_format'].upper()}]: {LABELS[metric]}", fontsize=9)
                ax.set_xlabel("alignment width")
                ax.set_xticks(x)
                ax.set_xticklabels([_width_tick_label(v) for v in raw_x])
                ax.grid(alpha=0.25)
                ax.legend(fontsize=6)
        fig.suptitle(caption, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(output_dir / f"unified_{bundle}.png", dpi=150)
        plt.close(fig)

    if config.show_mean_max_overlay:
        fig, axes = plt.subplots(len(by_case), 1, squeeze=False, figsize=(8, 3.3 * len(by_case)))
        for i, (case, summary) in enumerate(by_case.items()):
            selected = sorted((r for r in rows if r["case"] == case), key=lambda r: _width_sort_key(r["P"]))
            raw_x = [r["P"] for r in selected]
            numeric_x = all(isinstance(v, (int, np.integer)) for v in raw_x)
            x = list(raw_x) if numeric_x else list(range(len(raw_x)))
            values = []
            ax = axes[i, 0]
            for metric in ("err_mean", "err_max"):
                y = [r[metric] for r in selected]
                baseline = summary["baseline_metrics"][metric]
                ax.plot(x, y, marker="o", label=LABELS[metric])
                ax.axhline(baseline, linestyle="--", alpha=0.5)
                values.extend(y + [baseline])
            _scale_axis(ax, values)
            ax.set_title(f"{case_labels[case]}: mean / Top 1% mean")
            ax.set_xlabel("alignment width")
            ax.set_xticks(x)
            ax.set_xticklabels([_width_tick_label(v) for v in raw_x])
            ax.grid(alpha=0.25)
            ax.legend()
        fig.suptitle(caption, fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(output_dir / "unified_mean_top1_overlay.png", dpi=150)
        plt.close(fig)


def plot_contributions(rows, config, output_dir):
    """每 case 比较 MAE、平均相对误差的基线与待测方案增量占比。"""
    if not rows:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mode, baseline_mode = _rounding_labels(rows[0], config)
    acc_name = rows[0].get("accumulator_format") or "FP22"
    scheme_label = rows[0].get("format_label") or config.architecture.scheme
    increment_label = "Alignment RTZ increment" if mode == baseline_mode else "Alignment & writeback increment"
    for case, case_row in {row["case"]: row for row in rows}.items():
        scale_label = case_row.get("scale_granularity_label") or ""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), squeeze=False)
        for column, metric in enumerate(("err_mean", "rel_mean")):
            selected = sorted(
                (row for row in rows if row["case"] == case and row["metric"] == metric),
                key=lambda row: _width_sort_key(row["P"]),
            )
            x = np.arange(len(selected))
            ax = axes[0, column]
            for offset, field, label, color in (
                (-.2, "baseline_pct", f"{acc_name} {baseline_mode} baseline", "#64748b"),
                (.2, "unified_pct", increment_label, "#7c3aed"),
            ):
                values = [np.nan if row[field] is None else row[field] for row in selected]
                ax.bar(x + offset, values, .38, label=label, color=color)
            for i, row in enumerate(selected):
                if row["ratio_status"] == "zero_total":
                    ax.annotate("N/A (total=0)", (i, 0), xytext=(0, 5), textcoords="offset points",
                                fontsize=7, ha="center")
            ax.axhline(0, color="black", linewidth=.6)
            ax.axhline(100, color="gray", linewidth=.6, linestyle="--")
            ax.set_xticks(x)
            ax.set_xticklabels([_width_tick_label(row["P"]) for row in selected])
            ax.set_title(f"{case}: {LABELS[metric]}")
            ax.set_ylabel("Contribution (%)")
            ax.set_xlabel("Alignment width")
            ax.legend(fontsize=8)
            ax.grid(axis="y", alpha=.2)
        fig.suptitle(
            f"{_matrix_dimensions(case_row)} | {scheme_label} | Scale={scale_label}\n"
            f"Both metrics vs R=dequant {config.reference_dtype.upper()} @ | Candidate {mode} | Baseline {baseline_mode}",
            fontsize=9,
        )
        fig.tight_layout(rect=(0, 0, 1, .86))
        fig.savefig(Path(output_dir) / f"{safe_key(case)}_error_contributions.png", dpi=150)
        plt.close(fig)
