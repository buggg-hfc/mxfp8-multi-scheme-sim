#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""将多方案 FP8 / MXFP8 误差归因表整理为结果 CSV 与多 Sheet Excel (.xlsx)，仅依赖 Python 标准库。

兼容六套方案（以及旧版 H100 v5 源表）：
  - H100 Tensor FP8（Per-Tensor FP32 scale + FP22_E8M13）
  - DeepSeek-V3 Tile FP8（W:128x128, A/dA:1x128，FP32/E8M0 scale + tile 内 FP22 / tile 间 FP32）
  - DeepSeek-V3 Tile FP8-A5（W:128x128, A/dA:1x128，FP32/E8M0 scale + tile 内 A5 三级 FP32 / tile 间 FP32）
  - A5 MXFP8（Per-Block32 E8M0 + A5 三级微架构 + FP32）
  - A6 MXFP8（E4M3FN + E8M0，4 项一组，4 轮顺序累加 + FP32）
  - B200 MXFP8（Per-Block32 E8M0 + 33 路统一对阶 + FP32）

支持五类输出（含全局 8 项指标、按绝对值分段统计、跨方案 NPU/GPU 对标误差比及各模块总表）：
  1. error_contributions.csv / error_contributions_quant.csv
     -> 单表 results_H100.csv（17 列）/ results_H100_quant.csv（19 列）及合并表 results_H100_merged.csv（31 列）
  2. 同目录存在 error_binned_contributions.csv + error_binned_contributions_quant.csv 时：
     -> 自动生成单方案分段表 results_H100_binned_merged.csv（31 列，纯计算与端到端统一按原始高精度 |R0| 分段），
        并在 results_H100_merged.xlsx 中以独立 Sheet 呈现
  3. 同一模块/数据集目录下存在多个方案时：
     -> 生成跨方案对比表 results_all_schemes_merged.csv（37 列）、results_all_schemes_binned.csv（37 列）
        以及多 Sheet 工作簿 results_all_schemes_merged.xlsx（Sheet 1：全局误差对比；Sheet 2：绝对值分段统计）
  4. 根目录批量扫描发现多个模块/数据集（如 atten_qa、atten_qb、expr_down_W_1..4、expr_up_W_1..4）时：
     -> 在公共父目录自动导出总表：
        * results_all_modules_summary.xlsx（Sheet 1：各模块全局总表；Sheet 2：各模块绝对值分段）
        * results_all_modules_summary.csv（38 列）与 results_all_modules_binned.csv（38 列）

使用方式：
  PyCharm：修改下方 INPUT_PATH（可填单文件或结果目录）后直接运行；相对路径以本脚本所在目录为基准。
  命令行：
    python fp8_error_contributions_to_results_H100.py 仿真结果根目录
    python fp8_error_contributions_to_results_H100.py 仿真结果根目录 --merged-only
    python fp8_error_contributions_to_results_H100.py 仿真结果根目录 --no-xlsx
    python fp8_error_contributions_to_results_H100.py 仿真结果根目录 --no-master-summary
    python fp8_error_contributions_to_results_H100.py error_contributions.csv --merge-with error_contributions_quant.csv -o merged.csv
    python fp8_error_contributions_to_results_H100.py 仿真结果根目录 --single-header
    python fp8_error_contributions_to_results_H100.py 仿真结果根目录 --ratio-eps 1e-30

说明：
  - 误差指标（MAE/MERE/MARE/RMSE/NRMSE(RMS)/NRMSE(std)/NRMSE(极差)/KL）默认采用 "auto" 自适应科学计数法有效小数位：
    在各列内自动寻找能够区分全部不同数值的最小小数位 d，再多保留 AUTO_ERROR_EXTRA_DIGITS（默认 1）位余量。
  - NPU/GPU 对标误差比（最大相对误差比、平均相对误差比、均方根误差比）默认采用 "auto" 自适应显示精度：
    在 [0.01, 1e6) 区间采用定点小数位（默认 4 位，极接近 1 时自动定位首个非零偏离位并多留 2 位有效数字，上限 12 位），
    小于 0.01（例如 DeepSeek-V3 A5 相对 DeepSeek-V3 FP22 的纯计算比值）或 >= 1e6 时自动切换科学计数法。
  - 双配对规则（分母取同 Case 下对应 GPU 方案默认位宽行，按 NPU / max(GPU, RATIO_EPS) 计算，RATIO_EPS 默认 1e-30）：
    * A5 或 A6 端到端 MXFP8 候选行 ÷ B200 端到端 MXFP8 默认位宽行（如 P=25）
    * DeepSeek-V3 分块 FP8-A5 候选行 ÷ 同 scale 格式的 DeepSeek-V3 分块 FP8 默认位宽行（如 P=13）
    其余方案与基线行均填 “/”。
  - Excel (.xlsx) 导出纯标准库实现（zipfile + OOXML），自动合并两行分组表头、冻结表头、自适应列宽并写入真实数值格式，
    无需安装 openpyxl / pandas。
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
import sys
import tempfile
from typing import Optional, Union
from xml.sax.saxutils import escape as xml_escape
import zipfile

# ---------------- 修改这里即可在 PyCharm 直接运行 ----------------
# 可填写包含源 CSV 的结果目录（自动递归处理并合并），也可填写单个 CSV / TSV / Markdown 文件。
INPUT_PATH = Path(__file__).resolve().parent
OUTPUT_PATH = None                 # None：保存到源文件旁；单文件或 --merge-with 时也可指定完整输出路径。
STANDARD_FILENAME = "error_contributions.csv"
QUANT_FILENAME = "error_contributions_quant.csv"
BINNED_STANDARD_FILENAME = "error_binned_contributions.csv"
BINNED_QUANT_FILENAME = "error_binned_contributions_quant.csv"
SOURCE_FILENAMES = (STANDARD_FILENAME, QUANT_FILENAME)
RECURSIVE = True                   # 目录输入时是否递归子目录。

OUTPUT_NAME = "results_H100.csv"
QUANT_OUTPUT_NAME = "results_H100_quant.csv"
MERGED_OUTPUT_NAME = "results_H100_merged.csv"
MERGED_XLSX_NAME = "results_H100_merged.xlsx"
BINNED_MERGED_OUTPUT_NAME = "results_H100_binned_merged.csv"
CROSS_SCHEME_MERGED_NAME = "results_all_schemes_merged.csv"
CROSS_SCHEME_BINNED_NAME = "results_all_schemes_binned.csv"
CROSS_SCHEME_XLSX_NAME = "results_all_schemes_merged.xlsx"
MASTER_SUMMARY_CSV_NAME = "results_all_modules_summary.csv"
MASTER_BINNED_CSV_NAME = "results_all_modules_binned.csv"
MASTER_SUMMARY_XLSX_NAME = "results_all_modules_summary.xlsx"
WRITE_MERGED = True                # True：同目录同时存在普通表与 quant 表时，自动额外生成 31 列合并表。
MERGED_ONLY = False                # True：同目录成对出现时仅输出合并表，不再单独输出两张分表。
WRITE_CROSS_SCHEME = True          # True：同父目录下存在多个方案时，额外生成跨方案合并对比表（37 列，含 NPU/GPU 对标误差比）。
WRITE_BINNED = True                # True：存在绝对值分段源表时，生成分段统计表及 Excel 分段 Sheet。
WRITE_XLSX = True                  # True：同时导出多 Sheet Excel 工作簿（Sheet1 全局误差对比 + Sheet2 绝对值分段统计）。
WRITE_MASTER_SUMMARY = True        # True：存在多个模块目录时，在公共父目录导出各模块汇总总表（CSV + 多 Sheet Excel）。

# 误差、占比与比值小数位：可设为 "auto"（自适应最小可区分位数 + 余量）或非负整数（如 2、4、6）。
ERROR_DECIMALS: int | str = "auto"         # 普通表/合并表纯计算侧各误差指标小数位。
PERCENT_DECIMALS: int | str = 2            # 普通表/合并表纯计算侧占比小数位，例如 86.93%。
QUANT_ERROR_DECIMALS: int | str = "auto"   # quant 表/合并表端到端侧各误差指标小数位。
QUANT_PERCENT_DECIMALS: int | str = 4      # quant 表/合并表端到端侧占比小数位（默认 4 位）。
RATIO_EPS = Decimal("1e-30")               # NPU/GPU 对标误差比值（MARE比/MERE比/RMSE比）防除 0 下界。
RATIO_DECIMALS: int | str = "auto"         # NPU/GPU 对标误差比值小数位，默认自适应（4..12位）。
AUTO_ERROR_MIN_DECIMALS = 2                # "auto" 时的最少小数位（至少保留 2 位，如 5.37E-05）。
AUTO_ERROR_EXTRA_DIGITS = 1                # 找到最小可区分小数位 d 后额外多保留的余量位数（如第 6 位区分则留 7 位）。
AUTO_ERROR_MAX_DECIMALS = 9                # "auto" 时的最大小数位上限。
AUTO_PERCENT_MIN_DECIMALS = 2
AUTO_PERCENT_MAX_DECIMALS = 6
AUTO_RATIO_MIN_DECIMALS = 4
AUTO_RATIO_EXTRA_DIGITS = 2                # 近 1 数值定位到首个非零偏离位后再额外保留的有效数字位数。
AUTO_RATIO_MAX_DECIMALS = 12

TWO_HEADER_ROWS = True             # True：两行分组表头；False：单行唯一列名。
USE_CHINESE_LABELS = True          # True：表格表头、方案、格式、缩放粒度与三级位宽均使用中文；False：使用原英文/简写标签。
ADD_BASELINE_ROW = True            # True：每个 case 首部增加基线行。
ADD_QUANT_ONLY_BASELINE_ROW = True # True：quant 表与合并表在“无对阶截位(...)”之前额外增加“仅量化(FP32累加)”行。
SORT_BY_WIDTH = True               # True：按对阶截位位宽升序排列；False：保持源表出现顺序。

MODULE_ORDER = (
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
CASE_ORDER = ("A*W", "W*dA", "dA*A")
CASE_LABELS = {"A*W": "AW^T", "W*dA": "WdA^T", "dA*A": "dAA^T"}
SCHEME_ORDER = (
    "h100_tensor_fp8",
    "deepseek_v3_fp8",
    "deepseek_v3_fp8_fp32",
    "deepseek_v3_fp8_e8m0",
    "deepseek_v3_a5",
    "deepseek_v3_a5_fp32",
    "deepseek_v3_a5_e8m0",
    "a5_mxfp8",
    "a6_mxfp8",
    "b200_mxfp8",
)
SCHEME_LABELS_ZH = {
    "h100_tensor_fp8": "H100 张量级 FP8",
    "deepseek_v3_fp8": "DeepSeek-V3 分块 FP8",
    "deepseek_v3_fp8_fp32": "DeepSeek-V3 分块 FP8（FP32缩放）",
    "deepseek_v3_fp8_e8m0": "DeepSeek-V3 分块 FP8（E8M0缩放）",
    "deepseek_v3_a5": "DeepSeek-V3 分块 FP8-A5",
    "deepseek_v3_a5_fp32": "DeepSeek-V3 分块 FP8-A5（FP32缩放）",
    "deepseek_v3_a5_e8m0": "DeepSeek-V3 分块 FP8-A5（E8M0缩放）",
    "a5_mxfp8": "A5 端到端 MXFP8",
    "a6_mxfp8": "A6 端到端 MXFP8",
    "b200_mxfp8": "B200 端到端 MXFP8",
}
SCHEME_LABELS_EN = {
    "h100_tensor_fp8": "H100 Tensor FP8",
    "deepseek_v3_fp8": "DeepSeek-V3 Tile FP8",
    "deepseek_v3_fp8_fp32": "DeepSeek-V3 Tile FP8 (FP32)",
    "deepseek_v3_fp8_e8m0": "DeepSeek-V3 Tile FP8 (E8M0)",
    "deepseek_v3_a5": "DeepSeek-V3 Tile FP8 A5",
    "deepseek_v3_a5_fp32": "DeepSeek-V3 Tile FP8 A5 (FP32)",
    "deepseek_v3_a5_e8m0": "DeepSeek-V3 Tile FP8 A5 (E8M0)",
    "a5_mxfp8": "A5 MXFP8",
    "a6_mxfp8": "A6 MXFP8",
    "b200_mxfp8": "B200 MXFP8",
}
RATIO_REF_VARIANTS = {
    "a5_mxfp8": ("b200_mxfp8",),
    "a6_mxfp8": ("b200_mxfp8",),
    "deepseek_v3_a5_fp32": ("deepseek_v3_fp8_fp32",),
    "deepseek_v3_a5_e8m0": ("deepseek_v3_fp8_e8m0",),
    "deepseek_v3_a5": ("deepseek_v3_fp8_fp32", "deepseek_v3_fp8"),
}
QUANT_BASELINE_LABEL = "仅量化(FP32累加)"
QUANT_BASELINE_LABEL_FP64 = "仅量化(FP64累加)"
EXACT_ALIGN_CANDIDATE_LABEL = "无对阶截位(待测)"
# ----------------------------------------------------------------

METRICS = ("err_mean", "rel_mean")
EXTRA_METRICS = (
    "rel_max",
    "err_rmse",
    "nrmse_rms",
    "nrmse_std",
    "nrmse_range",
    "kl_bits",
)
ALL_METRICS = (*METRICS, *EXTRA_METRICS)
BINNED_EXTRA_METRICS = ("rel_max", "err_rmse")
BINNED_ALL_METRICS = (*METRICS, *BINNED_EXTRA_METRICS)
RATIO_METRIC_KEYS = ("rel_max", "rel_mean", "err_rmse")
WIDTH_FIELDS = ("p", "align_frac_bits")
STANDARD_SHARE_FIELDS = ("unified_pct", "baseline_pct")
QUANT_SHARE_FIELDS = ("unified_pct", "baseline_pct", "quant_pct")
STANDARD_REQUIRED = {
    "case", "metric", "combined", "baseline_contribution", "unified_pct", "baseline_pct",
}
BINNED_REQUIRED_EXTRA = {"bin_index", "bin_label", "n_bin", "element_pct"}
QUANT_MARKERS = {"quant_contribution", "quant_pct"}
QUANT_REQUIRED = STANDARD_REQUIRED | QUANT_MARKERS
# 两张表合并时要求同 case 严格一致的实验配置字段（不含因参考真值不同而必然变化的 reference_kind/relative_floor/method，
# 也不含随候选位宽变化的 align_frac_bits / intra_frac_bits / inter_frac_bits / c_align_frac_bits）。
MERGE_MATCH_FIELDS = (
    "dataset", "dataset_name",
    "scheme",
    "m", "n", "k", "m_padded", "n_padded", "k_padded", "seed",
    "reference_dtype", "input_dtype", "dequant_dtype", "writeback_dtype", "writeback_format",
    "x_sha256", "y_sha256", "bin_mode", "bin_edges",
    "alignment_mode",
    "zero_participates_in_alignment",
    "include_zero_in_c_alignment",
    "zero_participates_in_intra_alignment",
    "zero_participates_in_group_alignment",
    "bypass_c_when_partial_zero",
    "group_alignment",
    "c_rounding",
    "c_base_exp_offset",
    "fp22_rounding",
    "fp32_rounding",
    "fp8_format",
    "scaling_mode",
    "scale_format",
    "zero_block_scale_mode",
    "left_scale_granularity",
    "right_scale_granularity",
    "tile_k",
    "accumulator_format",
    "x_tensor_scale", "y_tensor_scale", "scale_ab",
    "scale_restore_position",
    "baseline_kind",
    "baseline_rounding",
    "baseline_fp22_rounding",
)
# 只比较各方案应当共享的输入和统计口径。硬件输出精度与补齐形状可以不同。
CROSS_SCHEME_FIELDS = (
    "reference_dtype", "writeback_format", "m", "n", "k", "input_dtype",
    "x_sha256", "y_sha256", "bin_mode", "bin_edges",
)
CONTEXT_FIELDS = (*MERGE_MATCH_FIELDS, "reference_kind", "relative_floor", "kl_bucket_count", "method")
MISSING = {"", "/", "none", "null", "n/a", "na", "nan"}
EXACT_WIDTH_TOKENS = {"无误差", "精确", "无对阶截位", "exact"}
A5_WIDTH_PATTERN = re.compile(r"^I(\d+|exact)_G(\d+|exact)_C(\d+|exact)$", re.IGNORECASE)
REL_TOL = Decimal("1e-12")
RATIO_FIXED_MIN = Decimal("1e-2")
RATIO_FIXED_MAX = Decimal("1e6")
SCRIPT_DIR = Path(__file__).resolve().parent

WidthKey = Optional[Union[int, str]]


@dataclass(frozen=True)
class Config:
    error_decimals: int | str = ERROR_DECIMALS
    percent_decimals: int | str = PERCENT_DECIMALS
    quant_error_decimals: int | str = QUANT_ERROR_DECIMALS
    quant_percent_decimals: int | str = QUANT_PERCENT_DECIMALS
    ratio_eps: Decimal = RATIO_EPS
    ratio_decimals: int | str = RATIO_DECIMALS
    auto_error_min_decimals: int = AUTO_ERROR_MIN_DECIMALS
    auto_error_extra_digits: int = AUTO_ERROR_EXTRA_DIGITS
    auto_error_max_decimals: int = AUTO_ERROR_MAX_DECIMALS
    auto_percent_min_decimals: int = AUTO_PERCENT_MIN_DECIMALS
    auto_percent_max_decimals: int = AUTO_PERCENT_MAX_DECIMALS
    auto_ratio_min_decimals: int = AUTO_RATIO_MIN_DECIMALS
    auto_ratio_extra_digits: int = AUTO_RATIO_EXTRA_DIGITS
    auto_ratio_max_decimals: int = AUTO_RATIO_MAX_DECIMALS
    two_header_rows: bool = TWO_HEADER_ROWS
    use_chinese_labels: bool = USE_CHINESE_LABELS
    add_baseline_row: bool = ADD_BASELINE_ROW
    add_quant_only_baseline_row: bool = ADD_QUANT_ONLY_BASELINE_ROW
    sort_by_width: bool = SORT_BY_WIDTH
    output_name: str = OUTPUT_NAME
    quant_output_name: str = QUANT_OUTPUT_NAME
    merged_output_name: str = MERGED_OUTPUT_NAME
    merged_xlsx_name: str = MERGED_XLSX_NAME
    binned_merged_output_name: str = BINNED_MERGED_OUTPUT_NAME
    cross_scheme_merged_name: str = CROSS_SCHEME_MERGED_NAME
    cross_scheme_binned_name: str = CROSS_SCHEME_BINNED_NAME
    cross_scheme_xlsx_name: str = CROSS_SCHEME_XLSX_NAME
    master_summary_csv_name: str = MASTER_SUMMARY_CSV_NAME
    master_binned_csv_name: str = MASTER_BINNED_CSV_NAME
    master_summary_xlsx_name: str = MASTER_SUMMARY_XLSX_NAME
    write_merged: bool = WRITE_MERGED
    merged_only: bool = MERGED_ONLY
    write_cross_scheme: bool = WRITE_CROSS_SCHEME
    write_binned: bool = WRITE_BINNED
    write_xlsx: bool = WRITE_XLSX
    write_master_summary: bool = WRITE_MASTER_SUMMARY


@dataclass(frozen=True)
class CaseMeta:
    scheme: str
    variant_key: str
    scheme_label_zh: str
    scheme_label_en: str
    format_label_zh: str
    format_label_en: str
    scale_granularity_label_zh: str
    scale_granularity_label_en: str
    accumulator_format: str
    acc_share_label: str
    quant_share_label: str
    exact_baseline_label: str
    quant_baseline_label: str = QUANT_BASELINE_LABEL

    def display_columns(self, chinese: bool) -> tuple[str, str, str]:
        if chinese:
            return self.scheme_label_zh, self.format_label_zh, self.scale_granularity_label_zh
        return self.scheme_label_en, self.format_label_en, self.scale_granularity_label_en


@dataclass(frozen=True)
class ParsedDataset:
    mode: str
    case_order: tuple[str, ...]
    groups: dict[str, dict[WidthKey, dict[str, tuple[Decimal, tuple[Decimal | None, ...]]]]]
    baselines: dict[tuple[str, str], Decimal]
    quant_baselines: dict[tuple[str, str], Decimal]
    default_widths: dict[str, WidthKey]
    merge_contexts: dict[str, tuple[str, ...]]
    case_meta: dict[str, CaseMeta]


def clean(value) -> str:
    return str(value or "").strip().strip("`").replace("\\*", "*").replace("\\|", "|")


def canonical_case(value: str) -> str:
    text = clean(value).replace("\\", "").replace(" ", "").replace("×", "*")
    return {
        "AW^T": "A*W",
        "WdA^T": "W*dA",
        "W(dA)^T": "W*dA",
        "dAA^T": "dA*A",
        "(dA)A^T": "dA*A",
    }.get(text, text)


def parse_decimals_spec(raw: str | int, name: str) -> int | str:
    if isinstance(raw, int) and not isinstance(raw, bool):
        if raw < 0:
            raise ValueError(f"{name} 必须为 'auto' 或非负整数，实际为 {raw!r}")
        return raw
    text = str(raw).strip().casefold()
    if text == "auto":
        return "auto"
    try:
        val = int(text)
    except ValueError as exc:
        raise ValueError(f"{name} 必须为 'auto' 或非负整数，实际为 {raw!r}") from exc
    if val < 0:
        raise ValueError(f"{name} 必须为 'auto' 或非负整数，实际为 {raw!r}")
    return val


def parse_number(value, *, optional: bool = False, description: str = "数值") -> Decimal | None:
    text = clean(value).replace("−", "-")
    if text.casefold() in MISSING:
        if optional:
            return None
        raise ValueError(f"{description} 缺失")
    if text.endswith("%"):
        text = text[:-1].strip()
    try:
        result = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"{description} 不是有效数值：{value!r}") from exc
    if not result.is_finite():
        raise ValueError(f"{description} 必须为有限数值：{value!r}")
    return result


def parse_single_width(value, description: str) -> WidthKey:
    token = clean(value)
    if token.casefold() in MISSING or token.casefold() in EXACT_WIDTH_TOKENS:
        return None
    match = A5_WIDTH_PATTERN.fullmatch(token)
    if match:
        parts = [p.lower() if p.lower() == "exact" else str(int(p)) for p in match.groups()]
        return f"I{parts[0]}_G{parts[1]}_C{parts[2]}"
    result = parse_number(token, description=description)
    assert result is not None
    if result != result.to_integral_value() or result < 0:
        raise ValueError(f"{description} 必须为非负整数、三级组合位宽 (如 I18_G23_C23) 或空值：{value!r}")
    return int(result)


def read_width(row: dict[str, str], line_number: int) -> WidthKey:
    p_val = parse_single_width(row.get("p"), f"第 {line_number} 行的 P") if "p" in row else None
    a_val = (
        parse_single_width(row.get("align_frac_bits"), f"第 {line_number} 行的 align_frac_bits")
        if "align_frac_bits" in row
        else None
    )
    if p_val is not None and a_val is not None and p_val != a_val:
        raise ValueError(f"第 {line_number} 行的 P ({p_val}) 与 align_frac_bits ({a_val}) 不一致")
    return p_val if p_val is not None else a_val


def is_close(a: Decimal, b: Decimal, rel_tol: Decimal = REL_TOL, *, scale: Decimal | None = None) -> bool:
    if a == b:
        return True
    ref_scale = max(abs(a), abs(b)) if scale is None else max(abs(a), abs(b), abs(scale))
    return abs(a - b) <= ref_scale * rel_tol


def parse_ratio_eps(raw: Decimal | float | str, name: str = "ratio_eps") -> Decimal:
    if isinstance(raw, Decimal):
        val = raw
    else:
        parsed = parse_number(str(raw), description=name)
        assert parsed is not None
        val = parsed
    if not val.is_finite() or val <= 0:
        raise ValueError(f"{name} 必须为有限正数，实际为 {raw!r}")
    return val


def validate_config(cfg: Config) -> None:
    for name, spec in (
        ("error_decimals", cfg.error_decimals),
        ("percent_decimals", cfg.percent_decimals),
        ("quant_error_decimals", cfg.quant_error_decimals),
        ("quant_percent_decimals", cfg.quant_percent_decimals),
        ("ratio_decimals", cfg.ratio_decimals),
    ):
        parse_decimals_spec(spec, name)
    parse_ratio_eps(cfg.ratio_eps, "ratio_eps")
    if cfg.auto_error_min_decimals < 0 or cfg.auto_error_extra_digits < 0:
        raise ValueError("auto_error_min_decimals / auto_error_extra_digits 必须为非负整数")
    if cfg.auto_error_max_decimals < cfg.auto_error_min_decimals:
        raise ValueError("auto_error_max_decimals 不能小于 auto_error_min_decimals")
    if cfg.auto_percent_min_decimals < 0 or cfg.auto_percent_max_decimals < cfg.auto_percent_min_decimals:
        raise ValueError("auto_percent_min/max_decimals 配置不合法")
    if cfg.auto_ratio_min_decimals < 0 or cfg.auto_ratio_extra_digits < 0 or cfg.auto_ratio_max_decimals < cfg.auto_ratio_min_decimals:
        raise ValueError("auto_ratio_min/extra/max_decimals 配置不合法")
    if cfg.merged_only and not cfg.write_merged:
        raise ValueError("merged_only=True 与 write_merged=False 不能同时生效")


def infer_case_meta(row: dict[str, str], case: str) -> CaseMeta:
    raw_scheme = clean(row.get("scheme")).casefold()
    scaling_mode = clean(row.get("scaling_mode")).casefold()
    alignment_mode = clean(row.get("alignment_mode")).casefold()
    acc_fmt = clean(row.get("accumulator_format")) or "FP22_E8M13"
    fp8_fmt = (clean(row.get("fp8_format")) or "e4m3").upper()
    scale_fmt = (clean(row.get("scale_format")) or "").upper()

    if raw_scheme:
        scheme = raw_scheme
    elif "deepseek" in scaling_mode:
        scheme = "deepseek_v3_a5" if "a5" in alignment_mode else "deepseek_v3_fp8"
    elif "a6" in alignment_mode:
        scheme = "a6_mxfp8"
    elif "a5" in alignment_mode:
        scheme = "a5_mxfp8"
    elif "mxfp8" in scaling_mode:
        scheme = "b200_mxfp8"
    else:
        scheme = "h100_tensor_fp8"

    if scheme in ("deepseek_v3_fp8", "deepseek_v3_a5"):
        ds_sf = (scale_fmt or ("E8M0" if "e8m0" in scaling_mode else "FP32")).lower()
        variant_key = f"{scheme}_{ds_sf}"
    else:
        variant_key = scheme

    scheme_label_zh = SCHEME_LABELS_ZH.get(variant_key, SCHEME_LABELS_ZH.get(scheme, scheme))
    scheme_label_en = SCHEME_LABELS_EN.get(variant_key, SCHEME_LABELS_EN.get(scheme, scheme))

    tk = clean(row.get("tile_k")) or "128"
    raw_format_label = clean(row.get("format_label"))
    if scheme == "h100_tensor_fp8":
        format_label_zh = f"FP8({fp8_fmt}) + FP22累加"
        format_label_en = raw_format_label or f"FP8({fp8_fmt}) + FP22"
    elif scheme == "deepseek_v3_fp8":
        format_label_zh = f"FP8({fp8_fmt}) + {tk}块内FP22/块间FP32累加"
        format_label_en = raw_format_label or f"FP8({fp8_fmt}) + FP22({tk}-tile)/FP32"
    elif scheme == "deepseek_v3_a5":
        format_label_zh = f"FP8({fp8_fmt}) + {tk}块内A5三级/块间FP32累加"
        format_label_en = raw_format_label or f"FP8({fp8_fmt}) + A5-FP32({tk}-tile)/FP32"
    elif scheme == "a5_mxfp8":
        format_label_zh = f"MXFP8({fp8_fmt}) + A5三级/FP32累加"
        format_label_en = raw_format_label or f"MXFP8({fp8_fmt}) + FP32 (A5)"
    elif scheme == "a6_mxfp8":
        format_label_zh = f"MXFP8({fp8_fmt}) + A6四轮/{acc_fmt}累加"
        format_label_en = raw_format_label or f"MXFP8({fp8_fmt}) + {acc_fmt} (A6)"
    elif scheme == "b200_mxfp8":
        format_label_zh = f"MXFP8({fp8_fmt}) + B200统一对阶/FP32累加"
        format_label_en = raw_format_label or f"MXFP8({fp8_fmt}) + FP32 (B200)"
    else:
        format_label_en = raw_format_label or f"FP8({fp8_fmt}) + {acc_fmt}"
        format_label_zh = format_label_en

    raw_scale_label = clean(row.get("scale_granularity_label"))
    left_g = clean(row.get("left_scale_granularity"))
    right_g = clean(row.get("right_scale_granularity"))
    if scheme == "h100_tensor_fp8":
        scale_gran_zh = "整张量（FP32）"
        scale_gran_en = raw_scale_label or "Per-Tensor (FP32)"
    elif scheme in ("a5_mxfp8", "a6_mxfp8", "b200_mxfp8"):
        scale_gran_zh = "每32项分块（E8M0）"
        scale_gran_en = raw_scale_label or "Per-Block32 (E8M0)"
    elif scheme in ("deepseek_v3_fp8", "deepseek_v3_a5"):
        sf = scale_fmt or ("E8M0" if "e8m0" in scaling_mode else "FP32")
        if case == "A*W":
            scale_gran_zh = f"A按1×{tk}、W按{tk}×128（{sf}）"
            scale_gran_en = raw_scale_label or f"A:1x{tk}, W:{tk}x128 ({sf})"
        elif case == "W*dA":
            scale_gran_zh = f"W按128×{tk}、dA按1×{tk}（{sf}）"
            scale_gran_en = raw_scale_label or f"W:128x{tk}, dA:1x{tk} ({sf})"
        elif case == "dA*A":
            scale_gran_zh = f"dA按1×{tk}、A按1×{tk}（{sf}）"
            scale_gran_en = raw_scale_label or f"dA:1x{tk}, A:1x{tk} ({sf})"
        else:
            scale_gran_zh = f"W按128×{tk}、A/dA按1×{tk}（{sf}）"
            scale_gran_en = raw_scale_label or f"W:128x{tk}, A/dA:1x{tk} ({sf})"
    elif left_g and right_g:
        sf_part_en = f" ({scale_fmt})" if scale_fmt else ""
        sf_part_zh = f"（{scale_fmt}）" if scale_fmt else ""
        scale_gran_en = raw_scale_label or f"{left_g} x {right_g}{sf_part_en}"
        scale_gran_zh = f"{left_g.replace('x', '×')} 与 {right_g.replace('x', '×')}{sf_part_zh}"
    else:
        scale_gran_en = raw_scale_label or scaling_mode or "Per-Tensor (FP32)"
        scale_gran_zh = scale_gran_en

    acc_upper = acc_fmt.upper()
    if "FP22" in acc_upper and "FP32" in acc_upper:
        acc_share_label = "FP22+FP32占比"
        exact_baseline_label = "无对阶截位(FP22/FP32累加)"
    elif "FP32" in acc_upper:
        acc_share_label = "FP32占比"
        exact_baseline_label = "无对阶截位(FP32累加)"
    else:
        acc_share_label = "FP22占比"
        exact_baseline_label = "无对阶截位(FP22累加)"

    is_mxfp8 = "mxfp8" in scheme or "mxfp8" in scaling_mode or "MXFP8" in format_label_en.upper()
    quant_share_label = "MXFP8量化占比" if is_mxfp8 else "FP8量化占比"

    ref_dtype = clean(row.get("reference_dtype")).casefold()
    ref_kind = clean(row.get("reference_kind")).casefold()
    is_fp64_ref = ref_dtype == "fp64" or ("fp64" in ref_kind)
    quant_baseline_label = QUANT_BASELINE_LABEL_FP64 if is_fp64_ref else QUANT_BASELINE_LABEL

    return CaseMeta(
        scheme=scheme,
        variant_key=variant_key,
        scheme_label_zh=scheme_label_zh,
        scheme_label_en=scheme_label_en,
        format_label_zh=format_label_zh,
        format_label_en=format_label_en,
        scale_granularity_label_zh=scale_gran_zh,
        scale_granularity_label_en=scale_gran_en,
        accumulator_format=acc_fmt,
        acc_share_label=acc_share_label,
        quant_share_label=quant_share_label,
        exact_baseline_label=exact_baseline_label,
        quant_baseline_label=quant_baseline_label,
    )


def decode_bytes(data: bytes) -> str:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("gb18030")


def read_table(path: Path) -> tuple[str, list[dict[str, str]]]:
    text = decode_bytes(path.read_bytes())
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"输入文件为空：{path}")

    if any(line.lstrip().startswith("|") for line in lines):
        table: list[list[str]] = []
        for line in lines:
            if not line.lstrip().startswith("|"):
                continue
            cells = [clean(cell) for cell in re.split(r"(?<!\\)\|", line.strip())]
            if cells and not cells[0]:
                cells.pop(0)
            if cells and not cells[-1]:
                cells.pop()
            if cells and all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in cells):
                continue
            table.append(cells)
    else:
        try:
            dialect = csv.Sniffer().sniff(text[:32768], delimiters=",\t;")
        except csv.Error:
            dialect = csv.excel_tab if "\t" in lines[0] else csv.excel
        table = [row for row in csv.reader(text.splitlines(), dialect) if any(c.strip() for c in row)]

    header_index = next(
        (
            i
            for i, row in enumerate(table)
            if {"case", "metric", "combined"}.issubset({clean(c).casefold() for c in row})
        ),
        None,
    )
    if header_index is None:
        raise ValueError(f"未找到 case / metric / combined 表头，请确认是否为误差归因表：{path}")

    headers = [clean(c).casefold() for c in table[header_index]]
    if len(headers) != len(set(headers)):
        raise ValueError(f"输入表头包含重复列名：{path}")
    header_set = set(headers)
    if not header_set.intersection(WIDTH_FIELDS):
        raise ValueError(f"输入文件缺少位宽列（需要 P 或 align_frac_bits）：{path}")

    mode = "quant" if header_set.intersection(QUANT_MARKERS) else "standard"
    required = QUANT_REQUIRED if mode == "quant" else STANDARD_REQUIRED
    missing = required - header_set
    if missing:
        raise ValueError(f"{path.name}（识别为 {mode} 模式）缺少列：{', '.join(sorted(missing))}")

    records: list[dict[str, str]] = []
    for index, row in enumerate(table[header_index + 1 :], header_index + 2):
        if [clean(c).casefold() for c in row] == headers:
            continue
        if len(row) != len(headers):
            raise ValueError(
                f"{path.name} 第 {index} 条记录列数为 {len(row)}，表头为 {len(headers)}；请检查分隔符或 CSV 引号"
            )
        record = {key: clean(value) for key, value in zip(headers, row)}
        record["_line"] = str(index)
        records.append(record)
    return mode, records


def _normalize_eval_fields(row, line_no):
    """兼容旧表中只用 reference_kind 记录精度、没有附加写回的情况。"""
    kind = clean(row.get("reference_kind")).casefold()
    dtype = clean(row.get("reference_dtype")).casefold()
    inferred = next((d for d in ("fp32", "fp64") if d in kind), "")
    if dtype and inferred and dtype != inferred:
        raise ValueError(f"第 {line_no} 行的 reference_dtype={dtype} 与 reference_kind={kind} 冲突")
    return {
        **row,
        "reference_dtype": dtype or inferred,
        "writeback_format": clean(row.get("writeback_format")).casefold() or "none",
    }


def parse_dataset(mode: str, records: list[dict[str, str]]) -> ParsedDataset:
    share_fields = QUANT_SHARE_FIELDS if mode == "quant" else STANDARD_SHARE_FIELDS
    groups: dict[str, dict[WidthKey, dict[str, tuple[Decimal, tuple[Decimal | None, ...]]]]] = {}
    baselines: dict[tuple[str, str], Decimal] = {}
    quant_baselines: dict[tuple[str, str], Decimal] = {}
    default_widths: dict[str, WidthKey] = {}
    contexts: dict[str, tuple[str, ...]] = {}
    merge_contexts: dict[str, tuple[str, ...]] = {}
    case_meta: dict[str, CaseMeta] = {}
    case_seen: list[str] = []
    reference_kinds: set[str] = set()

    for row in records:
        line_no = int(row["_line"])
        metric = clean(row.get("metric")).casefold()
        if metric not in ALL_METRICS:
            continue

        case = canonical_case(row.get("case", ""))
        if not case:
            raise ValueError(f"第 {line_no} 行的 case 为空")
        if case not in case_seen:
            case_seen.append(case)

        row = _normalize_eval_fields(row, line_no)
        ref_kind = clean(row.get("reference_kind")).casefold()
        if ref_kind:
            reference_kinds.add(ref_kind)
            if len(reference_kinds) > 1:
                raise ValueError(f"同一文件混入了不同的 reference_kind：{sorted(reference_kinds)}")

        context = tuple(clean(row.get(key)).casefold() for key in CONTEXT_FIELDS)
        if case in contexts and contexts[case] != context:
            raise ValueError(f"{case} 混入了不同的 M/N/K、量化/累加器配置或其他实验设置；请将不同实验分别转换")
        contexts[case] = context
        merge_contexts[case] = tuple(clean(row.get(key)).casefold() for key in MERGE_MATCH_FIELDS)
        if case not in case_meta:
            case_meta[case] = infer_case_meta(row, case)

        width = read_width(row, line_no)
        if clean(row.get("is_default")).casefold() in ("true", "1", "yes"):
            default_widths.setdefault(case, width)
        is_extra = metric in EXTRA_METRICS
        combined = parse_number(
            row.get("combined"),
            optional=is_extra,
            description=f"第 {line_no} 行 {case}/P={width}/{metric} 的 combined",
        )
        if combined is None:
            continue

        if mode == "quant":
            quant_contrib = parse_number(
                row.get("quant_contribution"),
                optional=is_extra,
                description=f"第 {line_no} 行 {case}/{metric} 的 quant_contribution",
            )
            base_contrib = parse_number(
                row.get("baseline_contribution"),
                optional=is_extra,
                description=f"第 {line_no} 行 {case}/{metric} 的 baseline_contribution",
            )

            quant_metric = parse_number(
                row.get("quant_metric"),
                optional=True,
                description=f"第 {line_no} 行 {case}/{metric} 的 quant_metric",
            )
            if quant_metric is None:
                quant_metric = quant_contrib
            elif quant_contrib is not None and not is_close(quant_metric, quant_contrib):
                raise ValueError(
                    f"第 {line_no} 行 {case}/{metric} 的 quant_metric ({quant_metric}) "
                    f"与 quant_contribution ({quant_contrib}) 不一致"
                )

            baseline_total = parse_number(
                row.get("baseline_total_metric"),
                optional=True,
                description=f"第 {line_no} 行 {case}/{metric} 的 baseline_total_metric",
            )
            expected_baseline_total = (
                quant_contrib + base_contrib
                if quant_contrib is not None and base_contrib is not None
                else None
            )
            if baseline_total is None:
                baseline_total = expected_baseline_total
            elif expected_baseline_total is not None and not is_close(
                baseline_total,
                expected_baseline_total,
                scale=max(abs(quant_contrib), abs(base_contrib)),
            ):
                raise ValueError(
                    f"第 {line_no} 行 {case}/{metric} 的 baseline_total_metric ({baseline_total}) "
                    f"与 quant_contribution + baseline_contribution ({expected_baseline_total}) 不一致"
                )

            cand_total = parse_number(
                row.get("candidate_total_metric"),
                optional=True,
                description=f"第 {line_no} 行 {case}/{metric} 的 candidate_total_metric",
            )
            if cand_total is not None and not is_close(cand_total, combined):
                raise ValueError(
                    f"第 {line_no} 行 {case}/{metric} 的 candidate_total_metric ({cand_total}) "
                    f"与 combined ({combined}) 不一致"
                )

            if quant_metric is not None:
                if (case, metric) in quant_baselines and not is_close(quant_baselines[case, metric], quant_metric):
                    raise ValueError(f"{case}/{metric} 的 quant_metric 随位宽发生变化，请检查是否混入了不同实验")
                quant_baselines[case, metric] = quant_metric
            exact_baseline = baseline_total
        else:
            exact_baseline = parse_number(
                row.get("baseline_contribution"),
                optional=is_extra,
                description=f"第 {line_no} 行 {case}/{metric} 的 baseline_contribution",
            )

        if exact_baseline is not None:
            if (case, metric) in baselines and not is_close(baselines[case, metric], exact_baseline):
                raise ValueError(f"{case}/{metric} 的无对阶截位基线随位宽发生变化，请检查是否混入了不同实验")
            baselines[case, metric] = exact_baseline

        ratio_status = clean(row.get("ratio_status")).casefold()
        ratio_undefined = bool(ratio_status) and ratio_status != "defined"
        percentages = tuple(
            None
            if ratio_undefined
            else parse_number(
                row.get(field),
                optional=True,
                description=f"第 {line_no} 行 {case}/P={width}/{metric} 的 {field}",
            )
            for field in share_fields
        )

        pair = groups.setdefault(case, {}).setdefault(width, {})
        if metric in pair:
            raise ValueError(f"第 {line_no} 行重复出现 {case}、P={width}、{metric}")
        pair[metric] = (combined, percentages)

    if not groups:
        raise ValueError("输入文件中没有 err_mean 或 rel_mean 数据")

    ordered_cases = tuple(
        sorted(
            case_seen,
            key=lambda c: (CASE_ORDER.index(c) if c in CASE_ORDER else len(CASE_ORDER), case_seen.index(c)),
        )
    )
    for case in ordered_cases:
        for metric in METRICS:
            if (case, metric) not in baselines:
                raise ValueError(f"{case} 缺少 {metric}，无法合并绝对/相对误差")
        for width, pair in groups[case].items():
            missing_metrics = set(METRICS) - pair.keys()
            if missing_metrics:
                raise ValueError(f"{case}、P={width} 缺少配对指标：{', '.join(sorted(missing_metrics))}")
        if case not in default_widths:
            default_widths[case] = next(iter(groups[case]))

    return ParsedDataset(
        mode=mode,
        case_order=ordered_cases,
        groups=groups,
        baselines=baselines,
        quant_baselines=quant_baselines,
        default_widths=default_widths,
        merge_contexts=merge_contexts,
        case_meta=case_meta,
    )


def format_error(value: Decimal, decimals: int) -> str:
    if value == 0:
        return f"{Decimal(0):.{decimals}f}E+00"
    mantissa, exponent = f"{value:.{decimals}E}".split("E")
    return f"{mantissa}E{int(exponent):+03d}"


def format_optional_error(value: Decimal | None, decimals: int) -> str:
    if value is None:
        return "/"
    return format_error(value, decimals)


def format_pct(value: Decimal | None, decimals: int) -> str:
    if value is None:
        return "/"
    text = f"{value:.{decimals}f}"
    # 极小负数按显示精度舍入为 0 时，显示 0.00% / 0.0000%，不显示负零。
    if Decimal(text) == 0:
        text = text.lstrip("-")
    return text + "%"


def compute_ratio(num: Decimal | None, den: Decimal | None, eps: Decimal) -> Decimal | None:
    if num is None or den is None:
        return None
    denom = den if den > eps else eps
    return num / denom


def format_ratio(value: Decimal | None, decimals: int) -> str:
    if value is None:
        return "/"
    if value == 0:
        return f"{Decimal(0):.{decimals}f}"
    mag = abs(value)
    if mag < RATIO_FIXED_MIN or mag >= RATIO_FIXED_MAX:
        return format_error(value, decimals)
    text = f"{value:.{decimals}f}"
    if Decimal(text) == 0:
        text = text.lstrip("-")
    return text


def _distinct_values(values: list[Decimal], rel_tol: Decimal = REL_TOL) -> list[Decimal]:
    unique: list[Decimal] = []
    for val in values:
        if not any(is_close(val, existing, rel_tol) for existing in unique):
            unique.append(val)
    return unique


def choose_error_decimals(
    value_groups: list[list[Decimal]],
    spec: int | str,
    cfg: Config,
) -> int:
    parsed = parse_decimals_spec(spec, "error_decimals")
    if isinstance(parsed, int):
        return parsed
    needed = 0
    has_comparable = False
    for group in value_groups:
        uniq = _distinct_values(group)
        if len(uniq) < 2:
            continue
        has_comparable = True
        group_d = cfg.auto_error_max_decimals
        for d in range(0, cfg.auto_error_max_decimals + 1):
            if len({format_error(v, d) for v in uniq}) == len(uniq):
                group_d = d
                break
        needed = max(needed, group_d)
    if not has_comparable:
        return cfg.auto_error_min_decimals
    return min(cfg.auto_error_max_decimals, max(cfg.auto_error_min_decimals, needed + cfg.auto_error_extra_digits))


def choose_percent_decimals(
    value_groups: list[list[Decimal]],
    spec: int | str,
    cfg: Config,
) -> int:
    parsed = parse_decimals_spec(spec, "percent_decimals")
    if isinstance(parsed, int):
        return parsed
    needed = 0
    has_comparable = False
    for group in value_groups:
        uniq = _distinct_values(group)
        if len(uniq) < 2:
            continue
        has_comparable = True
        group_d = cfg.auto_percent_max_decimals
        for d in range(0, cfg.auto_percent_max_decimals + 1):
            if len({format_pct(v, d) for v in uniq}) == len(uniq):
                group_d = d
                break
        needed = max(needed, group_d)
    if not has_comparable:
        return cfg.auto_percent_min_decimals
    return min(cfg.auto_percent_max_decimals, max(cfg.auto_percent_min_decimals, needed + 1))


def _near_one_needed_decimals(values: list[Decimal], cfg: Config) -> int:
    """若存在接近 1 的数值（REL_TOL < |v - 1| < 1），定位首个非零偏离位并多留有效数字。"""
    needed = 0
    one = Decimal(1)
    for val in values:
        mag = abs(val)
        if val == 0 or mag < RATIO_FIXED_MIN or mag >= RATIO_FIXED_MAX:
            continue
        diff = abs(val - one)
        if REL_TOL < diff < one:
            first_pos = -int(diff.adjusted())
            needed = max(needed, first_pos + cfg.auto_ratio_extra_digits)
    return needed


def choose_ratio_decimals(
    value_groups: list[list[Decimal]],
    spec: int | str,
    cfg: Config,
) -> int:
    parsed = parse_decimals_spec(spec, "ratio_decimals")
    if isinstance(parsed, int):
        return parsed
    needed = 0
    for group in value_groups:
        needed = max(needed, _near_one_needed_decimals(group, cfg))
        uniq = _distinct_values(group)
        if len(uniq) < 2:
            continue
        group_d = cfg.auto_ratio_max_decimals
        for d in range(0, cfg.auto_ratio_max_decimals + 1):
            if len({format_ratio(v, d) for v in uniq}) == len(uniq):
                group_d = d
                break
        needed = max(needed, group_d + 1)
    if needed == 0:
        return cfg.auto_ratio_min_decimals
    return min(cfg.auto_ratio_max_decimals, max(cfg.auto_ratio_min_decimals, needed))


def _choose_metric_decimals(
    metric: str,
    value_groups: list[list[Decimal]],
    err_spec: int | str,
    cfg: Config,
) -> int:
    del metric
    return choose_error_decimals(value_groups, err_spec, cfg)


def _format_extra_metric_value(metric: str, value: Decimal | None, decimals: int) -> str:
    del metric
    return format_optional_error(value, decimals)


def width_sort_key(width: WidthKey) -> tuple:
    if width is None:
        return (2, 0, 0, 0, "")
    if isinstance(width, int):
        return (0, width, 0, 0, "")
    match = A5_WIDTH_PATTERN.fullmatch(width)
    if match:
        nums = [10**9 if p.lower() == "exact" else int(p) for p in match.groups()]
        return (1, nums[0], nums[1], nums[2], width)
    return (1, 0, 0, 0, width)


def ordered_widths_for(widths_map: dict[WidthKey, object], sort_by_width: bool) -> list[WidthKey]:
    if sort_by_width:
        return sorted(widths_map, key=width_sort_key)
    return list(widths_map)


def scheme_sort_key(scheme: str) -> tuple[int, str]:
    idx = SCHEME_ORDER.index(scheme) if scheme in SCHEME_ORDER else len(SCHEME_ORDER)
    return (idx, scheme)


def _resolved_share_labels(metas: list[CaseMeta]) -> tuple[str, str]:
    acc_labels = {m.acc_share_label for m in metas}
    quant_labels = {m.quant_share_label for m in metas}
    acc_label = next(iter(acc_labels)) if len(acc_labels) == 1 else "累加器占比"
    quant_label = next(iter(quant_labels)) if len(quant_labels) == 1 else "量化占比"
    return acc_label, quant_label


def format_width_label(width: WidthKey, *, chinese: bool = True) -> str:
    if width is None:
        return EXACT_ALIGN_CANDIDATE_LABEL
    if isinstance(width, str):
        match = A5_WIDTH_PATTERN.fullmatch(width)
        if match and chinese:
            parts = ["精确" if p.lower() == "exact" else p for p in match.groups()]
            return f"组内{parts[0]}/组间{parts[1]}/加C{parts[2]}"
    return str(width)


def _extra_metric_headers(chinese: bool) -> list[str]:
    if chinese:
        return [
            "最大相对误差(MARE)",
            "均方根误差(RMSE)",
            "NRMSE(RMS)",
            "NRMSE(std)",
            "NRMSE(极差)",
            "KL散度(bits)",
        ]
    return [
        "MARE(rel_max)",
        "RMSE(err_rmse)",
        "NRMSE(RMS)",
        "NRMSE(std)",
        "NRMSE(range)",
        "KL(kl_bits)",
    ]


def _ratio_metric_headers(chinese: bool, *, single_header: bool = False) -> list[str]:
    if chinese:
        if single_header:
            return ["最大相对误差比(NPU/GPU)", "平均相对误差比(NPU/GPU)", "均方根误差比(NPU/GPU)"]
        return ["最大相对误差比", "平均相对误差比", "均方根误差比"]
    if single_header:
        return ["MARE_ratio(NPU/GPU)", "MERE_ratio(NPU/GPU)", "RMSE_ratio(NPU/GPU)"]
    return ["MARE比(NPU/GPU)", "MERE比(NPU/GPU)", "RMSE比(NPU/GPU)"]


def build_headers(
    mode: str,
    two_header_rows: bool,
    *,
    acc_label: str,
    quant_label: str,
    chinese: bool = True,
) -> list[list[str]]:
    share_labels = (
        ["对阶截位占比", acc_label, quant_label]
        if mode == "quant"
        else ["对阶截位占比", acc_label]
    )
    extra_cols = _extra_metric_headers(chinese)
    if chinese:
        lead = ["计算用例", "方案", "数据与累加格式", "缩放因子粒度", "对阶截位位宽"]
        err_col, rel_col = "平均绝对误差(MAE)", "平均相对误差(MERE)"
    else:
        lead = ["Case", "方案", "格式", "Scale粒度", "对阶截位位宽"]
        err_col, rel_col = "err_mean", "rel_mean"
    if two_header_rows:
        pad = [""] * len(share_labels)
        extra_pad = [""] * (len(extra_cols) - 1)
        top = [*lead, "绝对误差", *pad, "相对误差", *pad, "扩展误差指标", *extra_pad]
        bottom = [""] * len(lead) + [err_col, *share_labels, rel_col, *share_labels, *extra_cols]
        return [top, bottom]
    return [[
        *lead,
        err_col, *("绝对_" + label for label in share_labels),
        rel_col, *("相对_" + label for label in share_labels),
        *extra_cols,
    ]]


def build_merged_headers(
    two_header_rows: bool,
    *,
    acc_label: str,
    quant_label: str,
    chinese: bool = True,
    include_ratios: bool = False,
    include_module: bool = False,
) -> list[list[str]]:
    std_labels = ["对阶截位占比", acc_label]
    quant_labels = ["对阶截位占比", acc_label, quant_label]
    extra_cols = _extra_metric_headers(chinese)
    ratio_cols_two = _ratio_metric_headers(chinese, single_header=False)
    ratio_cols_single = _ratio_metric_headers(chinese, single_header=True)
    if chinese:
        lead = ["计算用例", "方案", "数据与累加格式", "缩放因子粒度", "对阶截位位宽"]
        if include_module:
            lead = ["模块", *lead]
        err_col, rel_col = "平均绝对误差(MAE)", "平均相对误差(MERE)"
        pure_ratio_group, e2e_ratio_group = "纯计算-对标误差比(NPU/GPU)", "端到端-对标误差比(NPU/GPU)"
    else:
        lead = ["Case", "方案", "格式", "Scale粒度", "对阶截位位宽"]
        if include_module:
            lead = ["Module", *lead]
        err_col, rel_col = "err_mean", "rel_mean"
        pure_ratio_group, e2e_ratio_group = "纯计算-NPU/GPU比值", "端到端-NPU/GPU比值"
    if two_header_rows:
        std_pad = [""] * len(std_labels)
        quant_pad = [""] * len(quant_labels)
        extra_pad = [""] * (len(extra_cols) - 1)
        ratio_pad = [""] * (len(ratio_cols_two) - 1)
        top = [
            *lead,
            "纯计算-绝对误差", *std_pad, "纯计算-相对误差", *std_pad,
            "纯计算-扩展指标", *extra_pad,
            *([pure_ratio_group, *ratio_pad] if include_ratios else []),
            "端到端-绝对误差", *quant_pad, "端到端-相对误差", *quant_pad,
            "端到端-扩展指标", *extra_pad,
            *([e2e_ratio_group, *ratio_pad] if include_ratios else []),
        ]
        bottom = [
            *([""] * len(lead)),
            err_col, *std_labels, rel_col, *std_labels,
            *extra_cols,
            *(ratio_cols_two if include_ratios else []),
            err_col, *quant_labels, rel_col, *quant_labels,
            *extra_cols,
            *(ratio_cols_two if include_ratios else []),
        ]
        return [top, bottom]
    return [[
        *lead,
        f"纯计算_{err_col}", *("纯计算_绝对_" + label for label in std_labels),
        f"纯计算_{rel_col}", *("纯计算_相对_" + label for label in std_labels),
        *("纯计算_" + label for label in extra_cols),
        *(("纯计算_" + label for label in ratio_cols_single) if include_ratios else ()),
        f"端到端_{err_col}", *("端到端_绝对_" + label for label in quant_labels),
        f"端到端_{rel_col}", *("端到端_相对_" + label for label in quant_labels),
        *("端到端_" + label for label in extra_cols),
        *(("端到端_" + label for label in ratio_cols_single) if include_ratios else ()),
    ]]


def _collect_dataset_values(
    dataset: ParsedDataset,
    cfg: Config,
) -> tuple[dict[str, list[list[Decimal]]], list[list[Decimal]]]:
    err_groups: dict[str, list[list[Decimal]]] = {m: [] for m in ALL_METRICS}
    pct_groups: list[list[Decimal]] = []
    for case in dataset.case_order:
        widths_map = dataset.groups[case]
        ordered_widths = ordered_widths_for(widths_map, cfg.sort_by_width)
        for metric in ALL_METRICS:
            vals: list[Decimal] = []
            if cfg.add_baseline_row:
                if dataset.mode == "quant" and cfg.add_quant_only_baseline_row:
                    q_base = dataset.quant_baselines.get((case, metric))
                    if q_base is not None:
                        vals.append(q_base)
                b_val = dataset.baselines.get((case, metric))
                if b_val is not None:
                    vals.append(b_val)
            for width in ordered_widths:
                entry = widths_map[width].get(metric)
                if entry is not None:
                    vals.append(entry[0])
            if vals:
                err_groups[metric].append(vals)
            if metric in METRICS:
                pcts = [
                    p
                    for width in ordered_widths
                    for p in widths_map[width][metric][1]
                    if p is not None
                ]
                if pcts:
                    pct_groups.append(pcts)
    return err_groups, pct_groups


def format_metric_block(
    pair: dict[str, tuple[Decimal, tuple[Decimal | None, ...]]],
    err_decimals_by_metric: dict[str, int],
    pct_decimals: int,
) -> list[str]:
    cells: list[str] = []
    for metric in METRICS:
        value, percentages = pair[metric]
        cells.append(format_error(value, err_decimals_by_metric[metric]))
        cells.extend(format_pct(p, pct_decimals) for p in percentages)
    for metric in EXTRA_METRICS:
        entry = pair.get(metric)
        val = None if entry is None else entry[0]
        cells.append(_format_extra_metric_value(metric, val, err_decimals_by_metric[metric]))
    return cells


def format_baseline_block(
    metric_values: dict[str, Decimal | None],
    share_count: int,
    err_decimals_by_metric: dict[str, int],
) -> list[str]:
    blank_shares = ["/"] * share_count
    cells = [
        format_optional_error(metric_values.get("err_mean"), err_decimals_by_metric["err_mean"]), *blank_shares,
        format_optional_error(metric_values.get("rel_mean"), err_decimals_by_metric["rel_mean"]), *blank_shares,
    ]
    for metric in EXTRA_METRICS:
        cells.append(_format_extra_metric_value(metric, metric_values.get(metric), err_decimals_by_metric[metric]))
    return cells


def _baseline_metric_map(
    source: dict[tuple[str, str], Decimal],
    case: str,
) -> dict[str, Decimal | None]:
    return {metric: source.get((case, metric)) for metric in ALL_METRICS}


def format_single_rows(dataset: ParsedDataset, cfg: Config) -> tuple[list[list[str]], dict[str, int]]:
    share_count = len(QUANT_SHARE_FIELDS if dataset.mode == "quant" else STANDARD_SHARE_FIELDS)
    err_spec = cfg.quant_error_decimals if dataset.mode == "quant" else cfg.error_decimals
    pct_spec = cfg.quant_percent_decimals if dataset.mode == "quant" else cfg.percent_decimals

    err_groups, pct_groups = _collect_dataset_values(dataset, cfg)
    err_decimals = {m: _choose_metric_decimals(m, err_groups[m], err_spec, cfg) for m in ALL_METRICS}
    pct_decimals = choose_percent_decimals(pct_groups, pct_spec, cfg)

    output: list[list[str]] = []
    for case in dataset.case_order:
        meta = dataset.case_meta[case]
        scheme_lbl, fmt_lbl, scale_lbl = meta.display_columns(cfg.use_chinese_labels)
        lead_prefix = [
            CASE_LABELS.get(case, case),
            scheme_lbl,
            fmt_lbl,
            scale_lbl,
        ]
        widths_map = dataset.groups[case]
        ordered_widths = ordered_widths_for(widths_map, cfg.sort_by_width)

        if cfg.add_baseline_row:
            if dataset.mode == "quant" and cfg.add_quant_only_baseline_row:
                output.append([
                    *lead_prefix, meta.quant_baseline_label,
                    *format_baseline_block(
                        _baseline_metric_map(dataset.quant_baselines, case),
                        share_count,
                        err_decimals,
                    ),
                ])
            output.append([
                *lead_prefix, meta.exact_baseline_label,
                *format_baseline_block(
                    _baseline_metric_map(dataset.baselines, case),
                    share_count,
                    err_decimals,
                ),
            ])

        for width in ordered_widths:
            width_label = format_width_label(width, chinese=cfg.use_chinese_labels)
            output.append([
                *lead_prefix, width_label,
                *format_metric_block(widths_map[width], err_decimals, pct_decimals),
            ])
    return output, err_decimals


def _validate_merge_pair(std_ds: ParsedDataset, quant_ds: ParsedDataset) -> None:
    if std_ds.mode != "standard" or quant_ds.mode != "quant":
        raise ValueError("合并表必须由一份标准两项分解表与一份 quant 三项分解表组成")
    if set(std_ds.case_order) != set(quant_ds.case_order):
        raise ValueError(
            f"两份表的 case 不一致，无法合并：标准表={list(std_ds.case_order)}，quant表={list(quant_ds.case_order)}"
        )
    for case in std_ds.case_order:
        if std_ds.merge_contexts[case] != quant_ds.merge_contexts[case]:
            diffs = [
                f"{field}: {a!r} vs {b!r}"
                for field, a, b in zip(
                    MERGE_MATCH_FIELDS, std_ds.merge_contexts[case], quant_ds.merge_contexts[case]
                )
                if a != b
            ]
            raise ValueError(f"无法合并 {case}：两份表的实验配置不一致（{'; '.join(diffs)}）")
        std_widths = set(std_ds.groups[case])
        quant_widths = set(quant_ds.groups[case])
        if std_widths != quant_widths:
            raise ValueError(
                f"无法合并 {case}：两份表的位宽集合不一致（标准表={sorted(std_widths, key=width_sort_key)}，"
                f"quant表={sorted(quant_widths, key=width_sort_key)}）"
            )


def _validate_cross_scheme_inputs(pairs, *, binned=False):
    """对同一 case 的最新结果逐项核对，返回缺少可验证输入的旧版 case。"""
    seen = {}
    unverified = set()
    for scheme, std, quant in pairs:
        for case in std.case_order:
            fields = dict(zip(MERGE_MATCH_FIELDS, std.merge_contexts[case]))
            if case not in seen:
                seen[case] = (scheme, fields, std, quant)
                continue
            other, expected, prev_std, prev_quant = seen[case]
            where = f"{case} 跨方案比较 {other} 与 {scheme}"
            for key in CROSS_SCHEME_FIELDS:
                if fields[key] != expected[key]:
                    raise ValueError(
                        f"{where} 的 {key} 不一致（{expected[key]!r} vs {fields[key]!r}），"
                        "请将相同输入和统计配置的结果放在同一目录"
                    )
            if not all(fields[k] for k in ("reference_dtype", "m", "n", "k", "x_sha256", "y_sha256")):
                unverified.add(case)
            if binned:
                for old, new in ((prev_std, std), (prev_quant, quant)):
                    before, after = old.bins_by_case[case], new.bins_by_case[case]
                    if before.keys() != after.keys():
                        raise ValueError(f"{where} 的分段编号不一致")
                    for index, a in before.items():
                        b = after[index]
                        if a.bin_reference_kind != b.bin_reference_kind or not _bin_info_matches(a, b):
                            raise ValueError(f"{where} 的 bin={index} 分段参考、区间或元素数不一致")
    if unverified:
        print(f"警告：{sorted(unverified)} 缺少输入哈希、维度或参考精度，已跳过跨方案比值", file=sys.stderr)
    return unverified


def _extract_ratio_default_refs(
    ordered_pairs: list[tuple[str, ParsedDataset, ParsedDataset]],
    cfg: Config,
) -> tuple[
    dict[str, dict[str, dict[str, Decimal | None]]],
    dict[str, dict[str, dict[str, Decimal | None]]],
]:
    """提取跨方案表中各方案默认位宽的纯计算与端到端 MARE/MERE/RMSE 值，用作 NPU/GPU 对标比值分母。"""
    pure_by_variant: dict[str, dict[str, dict[str, Decimal | None]]] = {}
    e2e_by_variant: dict[str, dict[str, dict[str, Decimal | None]]] = {}
    unverified = _validate_cross_scheme_inputs(ordered_pairs)
    for variant_key, std_ds, quant_ds in ordered_pairs:
        pure_refs: dict[str, dict[str, Decimal | None]] = {}
        e2e_refs: dict[str, dict[str, Decimal | None]] = {}
        for case in std_ds.case_order:
            if case in unverified:
                continue
            widths_map = std_ds.groups[case]
            ref_width = std_ds.default_widths.get(case)
            if ref_width not in widths_map:
                ref_width = ordered_widths_for(widths_map, cfg.sort_by_width)[0]
            pure_refs[case] = {
                m: widths_map[ref_width][m][0] if m in widths_map[ref_width] else None
                for m in RATIO_METRIC_KEYS
            }
            q_map = quant_ds.groups[case][ref_width]
            e2e_refs[case] = {
                m: q_map[m][0] if m in q_map else None
                for m in RATIO_METRIC_KEYS
            }
        pure_by_variant[variant_key] = pure_refs
        e2e_by_variant[variant_key] = e2e_refs
        if std_ds.case_order:
            meta_vkey = std_ds.case_meta[std_ds.case_order[0]].variant_key
            if meta_vkey not in pure_by_variant:
                pure_by_variant[meta_vkey] = pure_refs
                e2e_by_variant[meta_vkey] = e2e_refs
    return pure_by_variant, e2e_by_variant


def _resolve_ratio_refs(
    meta: CaseMeta,
    case: str,
    pure_by_variant: dict[str, dict[str, dict[str, Decimal | None]]],
    e2e_by_variant: dict[str, dict[str, dict[str, Decimal | None]]],
) -> tuple[dict[str, Decimal | None] | None, dict[str, Decimal | None] | None]:
    candidates = RATIO_REF_VARIANTS.get(meta.variant_key) or RATIO_REF_VARIANTS.get(meta.scheme)
    if not candidates:
        return None, None
    for ref_key in candidates:
        pure_case = pure_by_variant.get(ref_key, {}).get(case)
        e2e_case = e2e_by_variant.get(ref_key, {}).get(case)
        if pure_case is not None or e2e_case is not None:
            return pure_case, e2e_case
    return None, None


def _format_ratio_block(
    pair: dict[str, tuple[Decimal, tuple[Decimal | None, ...]]],
    ref_map: dict[str, Decimal | None] | None,
    eps: Decimal,
    ratio_dec_by_metric: dict[str, int] | None,
) -> list[str]:
    if not ref_map:
        return ["/"] * len(RATIO_METRIC_KEYS)
    cells: list[str] = []
    for metric in RATIO_METRIC_KEYS:
        entry = pair.get(metric)
        num = None if entry is None else entry[0]
        den = ref_map.get(metric)
        dec = 4 if ratio_dec_by_metric is None else ratio_dec_by_metric[metric]
        cells.append(format_ratio(compute_ratio(num, den, eps), dec))
    return cells


def _append_merged_case_rows(
    output: list[list[str]],
    case: str,
    std_ds: ParsedDataset,
    quant_ds: ParsedDataset,
    cfg: Config,
    std_err_dec: dict[str, int],
    std_pct_dec: int,
    quant_err_dec: dict[str, int],
    quant_pct_dec: int,
    *,
    include_ratios: bool = False,
    pure_ratio_ref: dict[str, Decimal | None] | None = None,
    e2e_ratio_ref: dict[str, Decimal | None] | None = None,
    std_ratio_dec: dict[str, int] | None = None,
    quant_ratio_dec: dict[str, int] | None = None,
) -> None:
    std_share_count = len(STANDARD_SHARE_FIELDS)
    quant_share_count = len(QUANT_SHARE_FIELDS)
    ratio_blank = ["/"] * len(RATIO_METRIC_KEYS) if include_ratios else []
    std_blank_block = ["/"] * (
        2 * (1 + std_share_count)
        + len(EXTRA_METRICS)
        + (len(RATIO_METRIC_KEYS) if include_ratios else 0)
    )

    meta = std_ds.case_meta[case]
    scheme_lbl, fmt_lbl, scale_lbl = meta.display_columns(cfg.use_chinese_labels)
    lead_prefix = [
        CASE_LABELS.get(case, case),
        scheme_lbl,
        fmt_lbl,
        scale_lbl,
    ]
    std_widths_map = std_ds.groups[case]
    quant_widths_map = quant_ds.groups[case]
    ordered_widths = ordered_widths_for(std_widths_map, cfg.sort_by_width)

    if cfg.add_baseline_row:
        if cfg.add_quant_only_baseline_row:
            output.append([
                *lead_prefix, quant_ds.case_meta[case].quant_baseline_label,
                *std_blank_block,
                *format_baseline_block(
                    _baseline_metric_map(quant_ds.quant_baselines, case),
                    quant_share_count,
                    quant_err_dec,
                ),
                *ratio_blank,
            ])
        output.append([
            *lead_prefix, meta.exact_baseline_label,
            *format_baseline_block(
                _baseline_metric_map(std_ds.baselines, case),
                std_share_count,
                std_err_dec,
            ),
            *ratio_blank,
            *format_baseline_block(
                _baseline_metric_map(quant_ds.baselines, case),
                quant_share_count,
                quant_err_dec,
            ),
            *ratio_blank,
        ])

    for width in ordered_widths:
        width_label = format_width_label(width, chinese=cfg.use_chinese_labels)
        std_ratios = (
            _format_ratio_block(std_widths_map[width], pure_ratio_ref, cfg.ratio_eps, std_ratio_dec)
            if include_ratios
            else []
        )
        quant_ratios = (
            _format_ratio_block(quant_widths_map[width], e2e_ratio_ref, cfg.ratio_eps, quant_ratio_dec)
            if include_ratios
            else []
        )
        output.append([
            *lead_prefix, width_label,
            *format_metric_block(std_widths_map[width], std_err_dec, std_pct_dec),
            *std_ratios,
            *format_metric_block(quant_widths_map[width], quant_err_dec, quant_pct_dec),
            *quant_ratios,
        ])


def format_merged_rows(
    std_ds: ParsedDataset,
    quant_ds: ParsedDataset,
    cfg: Config,
) -> tuple[list[list[str]], dict[str, int], dict[str, int]]:
    _validate_merge_pair(std_ds, quant_ds)
    std_err_groups, std_pct_groups = _collect_dataset_values(std_ds, cfg)
    quant_err_groups, quant_pct_groups = _collect_dataset_values(quant_ds, cfg)

    std_err_dec = {m: _choose_metric_decimals(m, std_err_groups[m], cfg.error_decimals, cfg) for m in ALL_METRICS}
    std_pct_dec = choose_percent_decimals(std_pct_groups, cfg.percent_decimals, cfg)
    quant_err_dec = {m: _choose_metric_decimals(m, quant_err_groups[m], cfg.quant_error_decimals, cfg) for m in ALL_METRICS}
    quant_pct_dec = choose_percent_decimals(quant_pct_groups, cfg.quant_percent_decimals, cfg)

    output: list[list[str]] = []
    for case in std_ds.case_order:
        _append_merged_case_rows(
            output, case, std_ds, quant_ds, cfg,
            std_err_dec, std_pct_dec, quant_err_dec, quant_pct_dec,
        )
    return output, std_err_dec, quant_err_dec


def format_cross_scheme_merged_rows(
    scheme_pairs: list[tuple[str, ParsedDataset, ParsedDataset]],
    cfg: Config,
) -> tuple[list[list[str]], list[list[str]], dict[str, int], dict[str, int]]:
    ordered_pairs = sorted(scheme_pairs, key=lambda item: scheme_sort_key(item[0]))
    for _, std_ds, quant_ds in ordered_pairs:
        _validate_merge_pair(std_ds, quant_ds)

    all_cases_seen: list[str] = []
    all_metas: list[CaseMeta] = []
    for _, std_ds, _ in ordered_pairs:
        for case in std_ds.case_order:
            if case not in all_cases_seen:
                all_cases_seen.append(case)
            all_metas.append(std_ds.case_meta[case])
    ordered_cases = tuple(
        sorted(
            all_cases_seen,
            key=lambda c: (CASE_ORDER.index(c) if c in CASE_ORDER else len(CASE_ORDER), all_cases_seen.index(c)),
        )
    )

    pure_refs_by_variant, e2e_refs_by_variant = _extract_ratio_default_refs(ordered_pairs, cfg)

    # 按 Case 合并全部方案的数值池，确保同一 Case 下跨方案与基线的微小差异都能被自适应精度区分开。
    std_err_groups: dict[str, list[list[Decimal]]] = {m: [] for m in ALL_METRICS}
    quant_err_groups: dict[str, list[list[Decimal]]] = {m: [] for m in ALL_METRICS}
    std_pct_groups: list[list[Decimal]] = []
    quant_pct_groups: list[list[Decimal]] = []
    std_ratio_groups: dict[str, list[list[Decimal]]] = {m: [] for m in RATIO_METRIC_KEYS}
    quant_ratio_groups: dict[str, list[list[Decimal]]] = {m: [] for m in RATIO_METRIC_KEYS}
    for case in ordered_cases:
        for metric in ALL_METRICS:
            s_vals: list[Decimal] = []
            q_vals: list[Decimal] = []
            s_pcts: list[Decimal] = []
            q_pcts: list[Decimal] = []
            for _, std_ds, quant_ds in ordered_pairs:
                if case not in std_ds.groups:
                    continue
                widths = ordered_widths_for(std_ds.groups[case], cfg.sort_by_width)
                if cfg.add_baseline_row:
                    s_base = std_ds.baselines.get((case, metric))
                    if s_base is not None:
                        s_vals.append(s_base)
                    if cfg.add_quant_only_baseline_row:
                        q_only = quant_ds.quant_baselines.get((case, metric))
                        if q_only is not None:
                            q_vals.append(q_only)
                    q_base = quant_ds.baselines.get((case, metric))
                    if q_base is not None:
                        q_vals.append(q_base)
                for w in widths:
                    s_entry = std_ds.groups[case][w].get(metric)
                    q_entry = quant_ds.groups[case][w].get(metric)
                    if s_entry is not None:
                        s_vals.append(s_entry[0])
                        if metric in METRICS:
                            s_pcts.extend(p for p in s_entry[1] if p is not None)
                    if q_entry is not None:
                        q_vals.append(q_entry[0])
                        if metric in METRICS:
                            q_pcts.extend(p for p in q_entry[1] if p is not None)
            if s_vals:
                std_err_groups[metric].append(s_vals)
            if q_vals:
                quant_err_groups[metric].append(q_vals)
            if s_pcts:
                std_pct_groups.append(s_pcts)
            if q_pcts:
                quant_pct_groups.append(q_pcts)

        for metric in RATIO_METRIC_KEYS:
            s_ratios: list[Decimal] = []
            q_ratios: list[Decimal] = []
            for _, std_ds, quant_ds in ordered_pairs:
                if case not in std_ds.groups:
                    continue
                pure_ref, e2e_ref = _resolve_ratio_refs(
                    std_ds.case_meta[case], case, pure_refs_by_variant, e2e_refs_by_variant
                )
                if pure_ref is None and e2e_ref is None:
                    continue
                for w in ordered_widths_for(std_ds.groups[case], cfg.sort_by_width):
                    s_entry = std_ds.groups[case][w].get(metric)
                    q_entry = quant_ds.groups[case][w].get(metric)
                    sr = compute_ratio(
                        None if s_entry is None else s_entry[0],
                        None if pure_ref is None else pure_ref.get(metric),
                        cfg.ratio_eps,
                    )
                    qr = compute_ratio(
                        None if q_entry is None else q_entry[0],
                        None if e2e_ref is None else e2e_ref.get(metric),
                        cfg.ratio_eps,
                    )
                    if sr is not None:
                        s_ratios.append(sr)
                    if qr is not None:
                        q_ratios.append(qr)
            if s_ratios:
                std_ratio_groups[metric].append(s_ratios)
            if q_ratios:
                quant_ratio_groups[metric].append(q_ratios)

    std_err_dec = {m: _choose_metric_decimals(m, std_err_groups[m], cfg.error_decimals, cfg) for m in ALL_METRICS}
    std_pct_dec = choose_percent_decimals(std_pct_groups, cfg.percent_decimals, cfg)
    quant_err_dec = {m: _choose_metric_decimals(m, quant_err_groups[m], cfg.quant_error_decimals, cfg) for m in ALL_METRICS}
    quant_pct_dec = choose_percent_decimals(quant_pct_groups, cfg.quant_percent_decimals, cfg)
    std_ratio_dec = {
        m: choose_ratio_decimals(std_ratio_groups[m], cfg.ratio_decimals, cfg)
        for m in RATIO_METRIC_KEYS
    }
    quant_ratio_dec = {
        m: choose_ratio_decimals(quant_ratio_groups[m], cfg.ratio_decimals, cfg)
        for m in RATIO_METRIC_KEYS
    }

    acc_label, quant_label = _resolved_share_labels(all_metas)
    headers = build_merged_headers(
        cfg.two_header_rows,
        acc_label=acc_label,
        quant_label=quant_label,
        chinese=cfg.use_chinese_labels,
        include_ratios=True,
    )
    output: list[list[str]] = []
    for case in ordered_cases:
        for _, std_ds, quant_ds in ordered_pairs:
            if case not in std_ds.groups:
                continue
            pure_ref, e2e_ref = _resolve_ratio_refs(
                std_ds.case_meta[case], case, pure_refs_by_variant, e2e_refs_by_variant
            )
            _append_merged_case_rows(
                output, case, std_ds, quant_ds, cfg,
                std_err_dec, std_pct_dec, quant_err_dec, quant_pct_dec,
                include_ratios=True,
                pure_ratio_ref=pure_ref,
                e2e_ratio_ref=e2e_ref,
                std_ratio_dec=std_ratio_dec,
                quant_ratio_dec=quant_ratio_dec,
            )
    return headers, output, std_err_dec, quant_err_dec


# ============================================================================
# 绝对值分段统计（Binned Error Attribution）解析与格式化
# ============================================================================

@dataclass(frozen=True)
class BinInfo:
    bin_mode: str
    bin_index: int
    bin_label: str
    bin_lo: Optional[Decimal]
    bin_hi: Optional[Decimal]
    n_bin: int
    n_total: int
    element_pct: Decimal
    bin_reference_kind: str = ""


@dataclass(frozen=True)
class BinnedEntry:
    value: Optional[Decimal]
    shares: tuple[Optional[Decimal], ...]
    global_share_pct: Optional[Decimal]


@dataclass(frozen=True)
class ParsedBinnedDataset:
    mode: str
    case_order: tuple[str, ...]
    bin_order_by_case: dict[str, tuple[int, ...]]
    bins_by_case: dict[str, dict[int, BinInfo]]
    groups: dict[str, dict[int, dict[WidthKey, dict[str, BinnedEntry]]]]
    baselines: dict[tuple[str, int, str], tuple[Optional[Decimal], Optional[Decimal]]]
    quant_baselines: dict[tuple[str, int, str], tuple[Optional[Decimal], Optional[Decimal]]]
    default_widths: dict[str, WidthKey]
    merge_contexts: dict[str, tuple[str, ...]]
    case_meta: dict[str, CaseMeta]


def module_sort_key(name: str) -> tuple:
    if name in MODULE_ORDER:
        return (0, MODULE_ORDER.index(name), ())
    parts = [
        (0, int(tok), "") if tok.isdigit() else (1, 0, tok.casefold())
        for tok in re.split(r"(\d+)", name)
        if tok
    ]
    return (1, len(MODULE_ORDER), tuple(parts))


def _parse_non_neg_int(raw: str | None, description: str) -> int:
    text = clean(raw)
    if not text:
        raise ValueError(f"{description} 不能为空")
    try:
        dec = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"{description} 无法解析为整数：{raw!r}") from exc
    if not dec.is_finite() or dec != int(dec) or int(dec) < 0:
        raise ValueError(f"{description} 必须为非负整数：{raw!r}")
    return int(dec)


def read_binned_table(path: Path) -> tuple[str, list[dict[str, str]]]:
    mode, records = read_table(path)
    if not records:
        raise ValueError(f"分段误差归因表为空：{path}")
    missing = BINNED_REQUIRED_EXTRA - set(records[0].keys())
    if missing:
        raise ValueError(f"{path.name} 缺少分段统计必要列：{', '.join(sorted(missing))}")
    return mode, records


def _bin_info_matches(a: BinInfo, b: BinInfo) -> bool:
    if (
        a.bin_mode != b.bin_mode
        or a.bin_index != b.bin_index
        or a.bin_label != b.bin_label
        or a.n_bin != b.n_bin
        or a.n_total != b.n_total
    ):
        return False
    if (a.bin_lo is None) != (b.bin_lo is None):
        return False
    if a.bin_lo is not None and b.bin_lo is not None and not is_close(a.bin_lo, b.bin_lo):
        return False
    if (a.bin_hi is None) != (b.bin_hi is None):
        return False
    if a.bin_hi is not None and b.bin_hi is not None and not is_close(a.bin_hi, b.bin_hi):
        return False
    return is_close(a.element_pct, b.element_pct)


def parse_binned_dataset(mode: str, records: list[dict[str, str]]) -> ParsedBinnedDataset:
    share_fields = QUANT_SHARE_FIELDS if mode == "quant" else STANDARD_SHARE_FIELDS
    bins_by_case: dict[str, dict[int, BinInfo]] = {}
    groups: dict[str, dict[int, dict[WidthKey, dict[str, BinnedEntry]]]] = {}
    baselines: dict[tuple[str, int, str], tuple[Optional[Decimal], Optional[Decimal]]] = {}
    quant_baselines: dict[tuple[str, int, str], tuple[Optional[Decimal], Optional[Decimal]]] = {}
    default_widths: dict[str, WidthKey] = {}
    contexts: dict[str, tuple[str, ...]] = {}
    merge_contexts: dict[str, tuple[str, ...]] = {}
    case_meta: dict[str, CaseMeta] = {}
    case_seen: list[str] = []
    reference_kinds: set[str] = set()

    for row in records:
        line_no = int(row["_line"])
        metric = clean(row.get("metric")).casefold()
        if metric not in BINNED_ALL_METRICS:
            continue

        case = canonical_case(row.get("case", ""))
        if not case:
            raise ValueError(f"第 {line_no} 行的 case 为空")
        if case not in case_seen:
            case_seen.append(case)

        row = _normalize_eval_fields(row, line_no)
        ref_kind = clean(row.get("reference_kind")).casefold()
        if ref_kind:
            reference_kinds.add(ref_kind)
            if len(reference_kinds) > 1:
                raise ValueError(f"同一分段文件混入了不同的 reference_kind：{sorted(reference_kinds)}")

        bin_mode = clean(row.get("bin_mode")).casefold() or "quantile"
        bin_ref_kind = clean(row.get("bin_reference_kind")).casefold()
        context = (*tuple(clean(row.get(key)).casefold() for key in CONTEXT_FIELDS), bin_mode, bin_ref_kind)
        if case in contexts and contexts[case] != context:
            raise ValueError(f"{case} 分段表混入了不同的实验配置或分段模式，请分别转换")
        contexts[case] = context
        merge_contexts[case] = tuple(clean(row.get(key)).casefold() for key in MERGE_MATCH_FIELDS)
        if case not in case_meta:
            case_meta[case] = infer_case_meta(row, case)

        bin_index = _parse_non_neg_int(row.get("bin_index"), f"第 {line_no} 行 {case} 的 bin_index")
        bin_label = clean(row.get("bin_label"))
        if not bin_label:
            raise ValueError(f"第 {line_no} 行 {case}/bin={bin_index} 的 bin_label 为空")
        n_bin = _parse_non_neg_int(row.get("n_bin"), f"第 {line_no} 行 {case}/bin={bin_index} 的 n_bin")
        n_total_raw = clean(row.get("n_total"))
        n_total = (
            _parse_non_neg_int(n_total_raw, f"第 {line_no} 行 {case}/bin={bin_index} 的 n_total")
            if n_total_raw
            else 0
        )
        element_pct = parse_number(
            row.get("element_pct"),
            optional=False,
            description=f"第 {line_no} 行 {case}/bin={bin_index} 的 element_pct",
        )
        assert element_pct is not None
        bin_lo = parse_number(
            row.get("bin_lo"),
            optional=True,
            description=f"第 {line_no} 行 {case}/bin={bin_index} 的 bin_lo",
        )
        bin_hi = parse_number(
            row.get("bin_hi"),
            optional=True,
            description=f"第 {line_no} 行 {case}/bin={bin_index} 的 bin_hi",
        )
        info = BinInfo(
            bin_mode=bin_mode,
            bin_index=bin_index,
            bin_label=bin_label,
            bin_lo=bin_lo,
            bin_hi=bin_hi,
            n_bin=n_bin,
            n_total=n_total,
            element_pct=element_pct,
            bin_reference_kind=bin_ref_kind,
        )
        case_bins = bins_by_case.setdefault(case, {})
        if bin_index in case_bins and not _bin_info_matches(case_bins[bin_index], info):
            raise ValueError(f"{case}/bin={bin_index} 的分段元数据在不同位宽或指标间不一致")
        case_bins[bin_index] = info

        width = read_width(row, line_no)
        if clean(row.get("is_default")).casefold() in ("true", "1", "yes"):
            default_widths.setdefault(case, width)

        is_empty = n_bin == 0
        is_extra = metric in BINNED_EXTRA_METRICS
        allow_none = is_empty or is_extra

        combined = parse_number(
            row.get("combined"),
            optional=allow_none,
            description=f"第 {line_no} 行 {case}/bin={bin_index}/P={width}/{metric} 的 combined",
        )
        global_share = parse_number(
            row.get("global_share_pct"),
            optional=True,
            description=f"第 {line_no} 行 {case}/bin={bin_index}/P={width}/{metric} 的 global_share_pct",
        )
        base_global_share = parse_number(
            row.get("baseline_global_share_pct"),
            optional=True,
            description=f"第 {line_no} 行 {case}/bin={bin_index}/{metric} 的 baseline_global_share_pct",
        )

        if mode == "quant":
            quant_contrib = parse_number(
                row.get("quant_contribution"),
                optional=allow_none,
                description=f"第 {line_no} 行 {case}/bin={bin_index}/{metric} 的 quant_contribution",
            )
            base_contrib = parse_number(
                row.get("baseline_contribution"),
                optional=allow_none,
                description=f"第 {line_no} 行 {case}/bin={bin_index}/{metric} 的 baseline_contribution",
            )
            quant_metric = parse_number(
                row.get("quant_metric"),
                optional=True,
                description=f"第 {line_no} 行 {case}/bin={bin_index}/{metric} 的 quant_metric",
            )
            if quant_metric is None:
                quant_metric = quant_contrib
            elif quant_contrib is not None and not is_close(quant_metric, quant_contrib):
                raise ValueError(
                    f"第 {line_no} 行 {case}/bin={bin_index}/{metric} 的 quant_metric 与 quant_contribution 不一致"
                )
            baseline_total = parse_number(
                row.get("baseline_total_metric"),
                optional=True,
                description=f"第 {line_no} 行 {case}/bin={bin_index}/{metric} 的 baseline_total_metric",
            )
            expected_baseline_total = (
                quant_contrib + base_contrib
                if quant_contrib is not None and base_contrib is not None
                else None
            )
            if baseline_total is None:
                baseline_total = expected_baseline_total
            elif expected_baseline_total is not None and not is_close(
                baseline_total,
                expected_baseline_total,
                scale=max(abs(quant_contrib), abs(base_contrib)),
            ):
                raise ValueError(
                    f"第 {line_no} 行 {case}/bin={bin_index}/{metric} 的 baseline_total_metric 与分项之和不一致"
                )
            cand_total = parse_number(
                row.get("candidate_total_metric"),
                optional=True,
                description=f"第 {line_no} 行 {case}/bin={bin_index}/{metric} 的 candidate_total_metric",
            )
            if cand_total is not None and combined is not None and not is_close(cand_total, combined):
                raise ValueError(
                    f"第 {line_no} 行 {case}/bin={bin_index}/{metric} 的 candidate_total_metric 与 combined 不一致"
                )
            quant_global_share = parse_number(
                row.get("quant_global_share_pct"),
                optional=True,
                description=f"第 {line_no} 行 {case}/bin={bin_index}/{metric} 的 quant_global_share_pct",
            )
            qb_key = (case, bin_index, metric)
            if qb_key in quant_baselines:
                prev_val, _ = quant_baselines[qb_key]
                if prev_val is not None and quant_metric is not None and not is_close(prev_val, quant_metric):
                    raise ValueError(f"{case}/bin={bin_index}/{metric} 的 quant_metric 随位宽变化")
            else:
                quant_baselines[qb_key] = (quant_metric, quant_global_share)
            exact_baseline = baseline_total
        else:
            exact_baseline = parse_number(
                row.get("baseline_contribution"),
                optional=allow_none,
                description=f"第 {line_no} 行 {case}/bin={bin_index}/{metric} 的 baseline_contribution",
            )

        b_key = (case, bin_index, metric)
        if b_key in baselines:
            prev_val, _ = baselines[b_key]
            if prev_val is not None and exact_baseline is not None and not is_close(prev_val, exact_baseline):
                raise ValueError(f"{case}/bin={bin_index}/{metric} 的无对阶截位基线随位宽变化")
        else:
            baselines[b_key] = (exact_baseline, base_global_share)

        ratio_status = clean(row.get("ratio_status")).casefold()
        ratio_undefined = combined is None or (bool(ratio_status) and ratio_status != "defined")
        percentages = tuple(
            None
            if ratio_undefined
            else parse_number(
                row.get(field),
                optional=True,
                description=f"第 {line_no} 行 {case}/bin={bin_index}/P={width}/{metric} 的 {field}",
            )
            for field in share_fields
        )

        pair = groups.setdefault(case, {}).setdefault(bin_index, {}).setdefault(width, {})
        if metric in pair:
            raise ValueError(f"第 {line_no} 行重复出现 {case}、bin={bin_index}、P={width}、{metric}")
        pair[metric] = BinnedEntry(
            value=combined,
            shares=percentages,
            global_share_pct=global_share,
        )

    if not groups:
        raise ValueError("分段输入文件中没有 err_mean 或 rel_mean 数据")

    ordered_cases = tuple(
        sorted(
            case_seen,
            key=lambda c: (CASE_ORDER.index(c) if c in CASE_ORDER else len(CASE_ORDER), case_seen.index(c)),
        )
    )
    bin_order_by_case: dict[str, tuple[int, ...]] = {}
    for case in ordered_cases:
        ordered_bins = tuple(sorted(bins_by_case[case]))
        bin_order_by_case[case] = ordered_bins
        expected_widths: set[WidthKey] | None = None
        for b in ordered_bins:
            b_widths = groups[case][b]
            if expected_widths is None:
                expected_widths = set(b_widths)
            elif set(b_widths) != expected_widths:
                raise ValueError(f"{case} 不同分段间的位宽集合不一致")
            for width, pair in b_widths.items():
                missing_metrics = set(METRICS) - pair.keys()
                if missing_metrics:
                    raise ValueError(
                        f"{case}、bin={b}、P={width} 缺少配对指标：{', '.join(sorted(missing_metrics))}"
                    )
        if case not in default_widths and ordered_bins:
            default_widths[case] = next(iter(groups[case][ordered_bins[0]]))

    return ParsedBinnedDataset(
        mode=mode,
        case_order=ordered_cases,
        bin_order_by_case=bin_order_by_case,
        bins_by_case=bins_by_case,
        groups=groups,
        baselines=baselines,
        quant_baselines=quant_baselines,
        default_widths=default_widths,
        merge_contexts=merge_contexts,
        case_meta=case_meta,
    )


def load_binned_dataset(input_file: Path) -> tuple[Path, ParsedBinnedDataset]:
    source = Path(input_file).expanduser().resolve()
    mode, records = read_binned_table(source)
    return source, parse_binned_dataset(mode, records)


def _validate_binned_merge_pair(std_ds: ParsedBinnedDataset, quant_ds: ParsedBinnedDataset) -> None:
    if std_ds.mode != "standard" or quant_ds.mode != "quant":
        raise ValueError("分段合并表必须由一份标准两项分解分段表与一份 quant 三项分解分段表组成")
    if set(std_ds.case_order) != set(quant_ds.case_order):
        raise ValueError(
            f"两份分段表的 case 不一致：标准表={list(std_ds.case_order)}，quant表={list(quant_ds.case_order)}"
        )
    for case in std_ds.case_order:
        if std_ds.merge_contexts[case] != quant_ds.merge_contexts[case]:
            diffs = [
                f"{field}: {a!r} vs {b!r}"
                for field, a, b in zip(
                    MERGE_MATCH_FIELDS, std_ds.merge_contexts[case], quant_ds.merge_contexts[case]
                )
                if a != b
            ]
            raise ValueError(f"无法合并分段表 {case}：实验配置不一致（{'; '.join(diffs)}）")
        if std_ds.bin_order_by_case[case] != quant_ds.bin_order_by_case[case]:
            raise ValueError(f"无法合并分段表 {case}：两份表的分段编号不一致")
        for b in std_ds.bin_order_by_case[case]:
            s_info = std_ds.bins_by_case[case][b]
            q_info = quant_ds.bins_by_case[case][b]
            if s_info.bin_mode != q_info.bin_mode or s_info.bin_label != q_info.bin_label:
                raise ValueError(
                    f"无法合并分段表 {case}/bin={b}：分段定义不一致（{s_info.bin_mode}:{s_info.bin_label} vs "
                    f"{q_info.bin_mode}:{q_info.bin_label}）"
                )
            if (
                s_info.bin_reference_kind.startswith("unquantized_input_")
                and q_info.bin_reference_kind.startswith("unquantized_input_")
            ):
                if s_info.bin_reference_kind != q_info.bin_reference_kind:
                    raise ValueError(
                        f"无法合并分段表 {case}/bin={b}：纯计算与端到端的 bin_reference_kind 不一致"
                        f"（{s_info.bin_reference_kind} vs {q_info.bin_reference_kind}）"
                    )
                if not _bin_info_matches(s_info, q_info):
                    raise ValueError(
                        f"无法合并分段表 {case}/bin={b}：纯计算与端到端均标明按 |R0| 分段，但区间或元素数不一致"
                    )
            if set(std_ds.groups[case][b]) != set(quant_ds.groups[case][b]):
                raise ValueError(f"无法合并分段表 {case}/bin={b}：两份表的位宽集合不一致")


def _fmt_bound(value: Optional[Decimal]) -> str:
    if value is None:
        return "+∞"
    if value == 0:
        return "0"
    return format_error(value, 2)


def format_bin_range(info: BinInfo, total_bins: int) -> str:
    if info.bin_mode == "rms_ratio":
        if info.bin_index == 0:
            return "=0"
        if info.bin_index == 1:
            return f"(0, {_fmt_bound(info.bin_hi)})"
        if info.bin_hi is None:
            return f"[{_fmt_bound(info.bin_lo)}, +∞)"
        return f"[{_fmt_bound(info.bin_lo)}, {_fmt_bound(info.bin_hi)})"
    right_br = "]" if info.bin_index == total_bins - 1 else ")"
    return f"[{_fmt_bound(info.bin_lo)}, {_fmt_bound(info.bin_hi)}{right_br}"


def _choose_share_col_decimals(values: list[Decimal]) -> int:
    if any(Decimal(0) < abs(v) < Decimal("0.01") for v in values):
        return 4
    return 2


def build_binned_merged_headers(
    two_header_rows: bool,
    *,
    acc_label: str,
    quant_label: str,
    chinese: bool = True,
    include_ratios: bool = False,
    include_module: bool = False,
) -> list[list[str]]:
    std_labels = ["对阶截位占比", acc_label]
    quant_labels = ["对阶截位占比", acc_label, quant_label]
    ratio_cols_two = _ratio_metric_headers(chinese, single_header=False)
    ratio_cols_single = _ratio_metric_headers(chinese, single_header=True)
    if chinese:
        lead = ["计算用例", "绝对值分段", "方案", "数据与累加格式", "缩放因子粒度", "对阶截位位宽"]
        if include_module:
            lead = ["模块", *lead]
        info_group = "分段信息(|R0|)"
        info_cols = ["幅值区间(|R0|)", "元素数", "元素占比"]
        err_col, rel_col = "平均绝对误差(MAE)", "平均相对误差(MERE)"
        g_mae_col, g_mere_col = "占全局MAE比", "占全局MERE比"
        extra_cols = ["最大相对误差(MARE)", "均方根误差(RMSE)"]
        pure_ratio_group, e2e_ratio_group = "纯计算-对标误差比(NPU/GPU)", "端到端-对标误差比(NPU/GPU)"
    else:
        lead = ["Case", "MagBin", "方案", "格式", "Scale粒度", "对阶截位位宽"]
        if include_module:
            lead = ["Module", *lead]
        info_group = "Bin Info(|R0|)"
        info_cols = ["Range(|R0|)", "Count", "Elem%"]
        err_col, rel_col = "err_mean", "rel_mean"
        g_mae_col, g_mere_col = "GlobalMAE%", "GlobalMERE%"
        extra_cols = ["MARE(rel_max)", "RMSE(err_rmse)"]
        pure_ratio_group, e2e_ratio_group = "纯计算-NPU/GPU比值", "端到端-NPU/GPU比值"

    if two_header_rows:
        info_pad = [""] * (len(info_cols) - 1)
        std_pad = [""] * (1 + len(std_labels))      # g_share + std_labels
        quant_pad = [""] * (1 + len(quant_labels))  # g_share + quant_labels
        extra_pad = [""] * (len(extra_cols) - 1)
        ratio_pad = [""] * (len(ratio_cols_two) - 1)
        top = [
            *lead,
            info_group, *info_pad,
            "纯计算-绝对误差", *std_pad,
            "纯计算-相对误差", *std_pad,
            "纯计算-扩展指标", *extra_pad,
            *([pure_ratio_group, *ratio_pad] if include_ratios else []),
            "端到端-绝对误差", *quant_pad,
            "端到端-相对误差", *quant_pad,
            "端到端-扩展指标", *extra_pad,
            *([e2e_ratio_group, *ratio_pad] if include_ratios else []),
        ]
        bottom = [
            *([""] * len(lead)),
            *info_cols,
            err_col, g_mae_col, *std_labels,
            rel_col, g_mere_col, *std_labels,
            *extra_cols,
            *(ratio_cols_two if include_ratios else []),
            err_col, g_mae_col, *quant_labels,
            rel_col, g_mere_col, *quant_labels,
            *extra_cols,
            *(ratio_cols_two if include_ratios else []),
        ]
        return [top, bottom]

    return [[
        *lead,
        *("分段_" + c for c in info_cols),
        f"纯计算_{err_col}", f"纯计算_{g_mae_col}", *("纯计算_绝对_" + l for l in std_labels),
        f"纯计算_{rel_col}", f"纯计算_{g_mere_col}", *("纯计算_相对_" + l for l in std_labels),
        *("纯计算_" + c for c in extra_cols),
        *(("纯计算_" + c for c in ratio_cols_single) if include_ratios else ()),
        f"端到端_{err_col}", f"端到端_{g_mae_col}", *("端到端_绝对_" + l for l in quant_labels),
        f"端到端_{rel_col}", f"端到端_{g_mere_col}", *("端到端_相对_" + l for l in quant_labels),
        *("端到端_" + c for c in extra_cols),
        *(("端到端_" + c for c in ratio_cols_single) if include_ratios else ()),
    ]]


def _format_binned_info_block(info: BinInfo, total_bins: int, elem_pct_dec: int) -> list[str]:
    return [
        format_bin_range(info, total_bins),
        str(info.n_bin),
        format_pct(info.element_pct, elem_pct_dec),
    ]


def _format_binned_metric_block(
    pair: dict[str, BinnedEntry],
    err_dec: dict[str, int],
    pct_dec: int,
    share_col_dec: int,
    share_count: int,
) -> list[str]:
    cells: list[str] = []
    for metric in METRICS:
        entry = pair.get(metric)
        if entry is None:
            cells.extend(["/"] * (2 + share_count))
        else:
            cells.append(format_optional_error(entry.value, err_dec[metric]))
            cells.append(format_pct(entry.global_share_pct, share_col_dec))
            cells.extend(format_pct(p, pct_dec) for p in entry.shares)
    for metric in BINNED_EXTRA_METRICS:
        entry = pair.get(metric)
        val = None if entry is None else entry.value
        cells.append(format_optional_error(val, err_dec[metric]))
    return cells


def _format_binned_baseline_block(
    source: dict[tuple[str, int, str], tuple[Optional[Decimal], Optional[Decimal]]],
    case: str,
    bin_index: int,
    share_count: int,
    err_dec: dict[str, int],
    share_col_dec: int,
) -> list[str]:
    blank_shares = ["/"] * share_count
    cells: list[str] = []
    for metric in METRICS:
        val, g_share = source.get((case, bin_index, metric), (None, None))
        cells.append(format_optional_error(val, err_dec[metric]))
        cells.append(format_pct(g_share, share_col_dec))
        cells.extend(blank_shares)
    for metric in BINNED_EXTRA_METRICS:
        val, _ = source.get((case, bin_index, metric), (None, None))
        cells.append(format_optional_error(val, err_dec[metric]))
    return cells


def _extract_binned_ratio_default_refs(
    ordered_pairs: list[tuple[str, ParsedBinnedDataset, ParsedBinnedDataset]],
    cfg: Config,
) -> tuple[
    dict[str, dict[tuple[str, int], dict[str, Decimal | None]]],
    dict[str, dict[tuple[str, int], dict[str, Decimal | None]]],
]:
    pure_by_variant: dict[str, dict[tuple[str, int], dict[str, Decimal | None]]] = {}
    e2e_by_variant: dict[str, dict[tuple[str, int], dict[str, Decimal | None]]] = {}
    unverified = _validate_cross_scheme_inputs(ordered_pairs, binned=True)
    for variant_key, std_ds, quant_ds in ordered_pairs:
        pure_refs: dict[tuple[str, int], dict[str, Decimal | None]] = {}
        e2e_refs: dict[tuple[str, int], dict[str, Decimal | None]] = {}
        for case in std_ds.case_order:
            if case in unverified:
                continue
            for b in std_ds.bin_order_by_case[case]:
                s_widths = std_ds.groups[case][b]
                ref_width = std_ds.default_widths.get(case)
                if ref_width not in s_widths:
                    ref_width = ordered_widths_for(s_widths, cfg.sort_by_width)[0]
                s_pair = s_widths[ref_width]
                q_pair = quant_ds.groups[case][b][ref_width]
                pure_refs[(case, b)] = {
                    m: None if m not in s_pair else s_pair[m].value
                    for m in RATIO_METRIC_KEYS
                }
                e2e_refs[(case, b)] = {
                    m: None if m not in q_pair else q_pair[m].value
                    for m in RATIO_METRIC_KEYS
                }
        pure_by_variant[variant_key] = pure_refs
        e2e_by_variant[variant_key] = e2e_refs
        if std_ds.case_order:
            meta_vkey = std_ds.case_meta[std_ds.case_order[0]].variant_key
            if meta_vkey not in pure_by_variant:
                pure_by_variant[meta_vkey] = pure_refs
                e2e_by_variant[meta_vkey] = e2e_refs
    return pure_by_variant, e2e_by_variant


def _resolve_binned_ratio_refs(
    meta: CaseMeta,
    case: str,
    bin_index: int,
    pure_by_variant: dict[str, dict[tuple[str, int], dict[str, Decimal | None]]],
    e2e_by_variant: dict[str, dict[tuple[str, int], dict[str, Decimal | None]]],
) -> tuple[dict[str, Decimal | None] | None, dict[str, Decimal | None] | None]:
    candidates = RATIO_REF_VARIANTS.get(meta.variant_key) or RATIO_REF_VARIANTS.get(meta.scheme)
    if not candidates:
        return None, None
    key = (case, bin_index)
    for ref_key in candidates:
        pure_ref = pure_by_variant.get(ref_key, {}).get(key)
        e2e_ref = e2e_by_variant.get(ref_key, {}).get(key)
        if pure_ref is not None or e2e_ref is not None:
            return pure_ref, e2e_ref
    return None, None


def _format_binned_ratio_block(
    pair: dict[str, BinnedEntry],
    ref_map: dict[str, Decimal | None] | None,
    eps: Decimal,
    ratio_dec_by_metric: dict[str, int] | None,
) -> list[str]:
    if not ref_map:
        return ["/"] * len(RATIO_METRIC_KEYS)
    cells: list[str] = []
    for metric in RATIO_METRIC_KEYS:
        entry = pair.get(metric)
        num = None if entry is None else entry.value
        den = ref_map.get(metric)
        dec = 4 if ratio_dec_by_metric is None else ratio_dec_by_metric[metric]
        cells.append(format_ratio(compute_ratio(num, den, eps), dec))
    return cells


def _append_binned_case_bin_rows(
    output: list[list[str]],
    case: str,
    bin_index: int,
    std_ds: ParsedBinnedDataset,
    quant_ds: ParsedBinnedDataset,
    cfg: Config,
    std_err_dec: dict[str, int],
    std_pct_dec: int,
    quant_err_dec: dict[str, int],
    quant_pct_dec: int,
    elem_pct_dec: int,
    pure_share_col_dec: int,
    e2e_share_col_dec: int,
    *,
    include_ratios: bool = False,
    pure_ratio_ref: dict[str, Decimal | None] | None = None,
    e2e_ratio_ref: dict[str, Decimal | None] | None = None,
    std_ratio_dec: dict[str, int] | None = None,
    quant_ratio_dec: dict[str, int] | None = None,
) -> None:
    std_share_count = len(STANDARD_SHARE_FIELDS)
    quant_share_count = len(QUANT_SHARE_FIELDS)
    ratio_blank = ["/"] * len(RATIO_METRIC_KEYS) if include_ratios else []
    pure_blank_len = (
        2 * (2 + std_share_count)
        + len(BINNED_EXTRA_METRICS)
        + (len(RATIO_METRIC_KEYS) if include_ratios else 0)
    )
    pure_blank_block = ["/"] * pure_blank_len

    meta = std_ds.case_meta[case]
    scheme_lbl, fmt_lbl, scale_lbl = meta.display_columns(cfg.use_chinese_labels)
    # 统一采用原始未量化高精度真值 |R0| 的分段信息（纯计算与端到端完全一致）
    q_info = quant_ds.bins_by_case[case][bin_index]
    total_bins = len(quant_ds.bin_order_by_case[case])
    info_cells = _format_binned_info_block(q_info, total_bins, elem_pct_dec)

    lead_prefix = [
        CASE_LABELS.get(case, case),
        q_info.bin_label,
        scheme_lbl,
        fmt_lbl,
        scale_lbl,
    ]
    s_widths_map = std_ds.groups[case][bin_index]
    q_widths_map = quant_ds.groups[case][bin_index]
    ordered_widths = ordered_widths_for(s_widths_map, cfg.sort_by_width)

    if cfg.add_baseline_row:
        if cfg.add_quant_only_baseline_row:
            output.append([
                *lead_prefix, quant_ds.case_meta[case].quant_baseline_label,
                *info_cells,
                *pure_blank_block,
                *_format_binned_baseline_block(
                    quant_ds.quant_baselines, case, bin_index, quant_share_count, quant_err_dec, e2e_share_col_dec
                ),
                *ratio_blank,
            ])
        output.append([
            *lead_prefix, meta.exact_baseline_label,
            *info_cells,
            *_format_binned_baseline_block(
                std_ds.baselines, case, bin_index, std_share_count, std_err_dec, pure_share_col_dec
            ),
            *ratio_blank,
            *_format_binned_baseline_block(
                quant_ds.baselines, case, bin_index, quant_share_count, quant_err_dec, e2e_share_col_dec
            ),
            *ratio_blank,
        ])

    for width in ordered_widths:
        width_label = format_width_label(width, chinese=cfg.use_chinese_labels)
        std_ratios = (
            _format_binned_ratio_block(s_widths_map[width], pure_ratio_ref, cfg.ratio_eps, std_ratio_dec)
            if include_ratios
            else []
        )
        quant_ratios = (
            _format_binned_ratio_block(q_widths_map[width], e2e_ratio_ref, cfg.ratio_eps, quant_ratio_dec)
            if include_ratios
            else []
        )
        output.append([
            *lead_prefix, width_label,
            *info_cells,
            *_format_binned_metric_block(s_widths_map[width], std_err_dec, std_pct_dec, pure_share_col_dec, std_share_count),
            *std_ratios,
            *_format_binned_metric_block(q_widths_map[width], quant_err_dec, quant_pct_dec, e2e_share_col_dec, quant_share_count),
            *quant_ratios,
        ])


def _collect_binned_values(
    ordered_pairs: list[tuple[str, ParsedBinnedDataset, ParsedBinnedDataset]],
    ordered_cases: tuple[str, ...],
    bins_by_case_all: dict[str, tuple[int, ...]],
    cfg: Config,
    include_ratios: bool,
    pure_refs_by_variant: dict[str, dict[tuple[str, int], dict[str, Decimal | None]]] | None = None,
    e2e_refs_by_variant: dict[str, dict[tuple[str, int], dict[str, Decimal | None]]] | None = None,
) -> tuple[
    dict[str, int],
    int,
    dict[str, int],
    int,
    int,
    int,
    int,
    dict[str, int] | None,
    dict[str, int] | None,
]:
    std_err_groups: dict[str, list[list[Decimal]]] = {m: [] for m in BINNED_ALL_METRICS}
    quant_err_groups: dict[str, list[list[Decimal]]] = {m: [] for m in BINNED_ALL_METRICS}
    std_pct_groups: list[list[Decimal]] = []
    quant_pct_groups: list[list[Decimal]] = []
    elem_pcts: list[Decimal] = []
    pure_g_shares: list[Decimal] = []
    e2e_g_shares: list[Decimal] = []
    std_ratio_groups: dict[str, list[list[Decimal]]] = {m: [] for m in RATIO_METRIC_KEYS}
    quant_ratio_groups: dict[str, list[list[Decimal]]] = {m: [] for m in RATIO_METRIC_KEYS}

    for case in ordered_cases:
        for b in bins_by_case_all[case]:
            for _, std_ds, quant_ds in ordered_pairs:
                if case not in quant_ds.bins_by_case or b not in quant_ds.bins_by_case[case]:
                    continue
                elem_pcts.append(quant_ds.bins_by_case[case][b].element_pct)

            for metric in BINNED_ALL_METRICS:
                s_vals: list[Decimal] = []
                q_vals: list[Decimal] = []
                s_pcts: list[Decimal] = []
                q_pcts: list[Decimal] = []
                for _, std_ds, quant_ds in ordered_pairs:
                    if case not in std_ds.groups or b not in std_ds.groups[case]:
                        continue
                    widths = ordered_widths_for(std_ds.groups[case][b], cfg.sort_by_width)
                    if cfg.add_baseline_row:
                        sb_val, sb_gs = std_ds.baselines.get((case, b, metric), (None, None))
                        if sb_val is not None:
                            s_vals.append(sb_val)
                        if sb_gs is not None:
                            pure_g_shares.append(sb_gs)
                        if cfg.add_quant_only_baseline_row:
                            qo_val, qo_gs = quant_ds.quant_baselines.get((case, b, metric), (None, None))
                            if qo_val is not None:
                                q_vals.append(qo_val)
                            if qo_gs is not None:
                                e2e_g_shares.append(qo_gs)
                        qb_val, qb_gs = quant_ds.baselines.get((case, b, metric), (None, None))
                        if qb_val is not None:
                            q_vals.append(qb_val)
                        if qb_gs is not None:
                            e2e_g_shares.append(qb_gs)
                    for w in widths:
                        s_entry = std_ds.groups[case][b][w].get(metric)
                        q_entry = quant_ds.groups[case][b][w].get(metric)
                        if s_entry is not None:
                            if s_entry.value is not None:
                                s_vals.append(s_entry.value)
                            if s_entry.global_share_pct is not None:
                                pure_g_shares.append(s_entry.global_share_pct)
                            if metric in METRICS:
                                s_pcts.extend(p for p in s_entry.shares if p is not None)
                        if q_entry is not None:
                            if q_entry.value is not None:
                                q_vals.append(q_entry.value)
                            if q_entry.global_share_pct is not None:
                                e2e_g_shares.append(q_entry.global_share_pct)
                            if metric in METRICS:
                                q_pcts.extend(p for p in q_entry.shares if p is not None)
                if s_vals:
                    std_err_groups[metric].append(s_vals)
                if q_vals:
                    quant_err_groups[metric].append(q_vals)
                if s_pcts:
                    std_pct_groups.append(s_pcts)
                if q_pcts:
                    quant_pct_groups.append(q_pcts)

            if include_ratios and pure_refs_by_variant is not None and e2e_refs_by_variant is not None:
                for metric in RATIO_METRIC_KEYS:
                    s_ratios: list[Decimal] = []
                    q_ratios: list[Decimal] = []
                    for _, std_ds, quant_ds in ordered_pairs:
                        if case not in std_ds.groups or b not in std_ds.groups[case]:
                            continue
                        pure_ref, e2e_ref = _resolve_binned_ratio_refs(
                            std_ds.case_meta[case], case, b, pure_refs_by_variant, e2e_refs_by_variant
                        )
                        if pure_ref is None and e2e_ref is None:
                            continue
                        for w in ordered_widths_for(std_ds.groups[case][b], cfg.sort_by_width):
                            s_entry = std_ds.groups[case][b][w].get(metric)
                            q_entry = quant_ds.groups[case][b][w].get(metric)
                            sr = compute_ratio(
                                None if s_entry is None else s_entry.value,
                                None if pure_ref is None else pure_ref.get(metric),
                                cfg.ratio_eps,
                            )
                            qr = compute_ratio(
                                None if q_entry is None else q_entry.value,
                                None if e2e_ref is None else e2e_ref.get(metric),
                                cfg.ratio_eps,
                            )
                            if sr is not None:
                                s_ratios.append(sr)
                            if qr is not None:
                                q_ratios.append(qr)
                    if s_ratios:
                        std_ratio_groups[metric].append(s_ratios)
                    if q_ratios:
                        quant_ratio_groups[metric].append(q_ratios)

    std_err_dec = {m: _choose_metric_decimals(m, std_err_groups[m], cfg.error_decimals, cfg) for m in BINNED_ALL_METRICS}
    std_pct_dec = choose_percent_decimals(std_pct_groups, cfg.percent_decimals, cfg)
    quant_err_dec = {
        m: _choose_metric_decimals(m, quant_err_groups[m], cfg.quant_error_decimals, cfg) for m in BINNED_ALL_METRICS
    }
    quant_pct_dec = choose_percent_decimals(quant_pct_groups, cfg.quant_percent_decimals, cfg)
    elem_pct_dec = _choose_share_col_decimals(elem_pcts)
    pure_share_col_dec = _choose_share_col_decimals(pure_g_shares)
    e2e_share_col_dec = _choose_share_col_decimals(e2e_g_shares)
    std_ratio_dec = (
        {m: choose_ratio_decimals(std_ratio_groups[m], cfg.ratio_decimals, cfg) for m in RATIO_METRIC_KEYS}
        if include_ratios
        else None
    )
    quant_ratio_dec = (
        {m: choose_ratio_decimals(quant_ratio_groups[m], cfg.ratio_decimals, cfg) for m in RATIO_METRIC_KEYS}
        if include_ratios
        else None
    )
    return (
        std_err_dec,
        std_pct_dec,
        quant_err_dec,
        quant_pct_dec,
        elem_pct_dec,
        pure_share_col_dec,
        e2e_share_col_dec,
        std_ratio_dec,
        quant_ratio_dec,
    )


def format_binned_merged_rows(
    std_ds: ParsedBinnedDataset,
    quant_ds: ParsedBinnedDataset,
    cfg: Config,
) -> tuple[list[list[str]], list[list[str]], dict[str, int], dict[str, int]]:
    _validate_binned_merge_pair(std_ds, quant_ds)
    vkey = std_ds.case_meta[std_ds.case_order[0]].variant_key
    ordered_pairs = [(vkey, std_ds, quant_ds)]
    (
        std_err_dec,
        std_pct_dec,
        quant_err_dec,
        quant_pct_dec,
        elem_pct_dec,
        pure_share_col_dec,
        e2e_share_col_dec,
        _,
        _,
    ) = _collect_binned_values(
        ordered_pairs, std_ds.case_order, std_ds.bin_order_by_case, cfg, include_ratios=False
    )
    acc_label, quant_label = _resolved_share_labels(list(std_ds.case_meta.values()))
    headers = build_binned_merged_headers(
        cfg.two_header_rows,
        acc_label=acc_label,
        quant_label=quant_label,
        chinese=cfg.use_chinese_labels,
        include_ratios=False,
    )
    output: list[list[str]] = []
    for case in std_ds.case_order:
        for b in std_ds.bin_order_by_case[case]:
            _append_binned_case_bin_rows(
                output,
                case,
                b,
                std_ds,
                quant_ds,
                cfg,
                std_err_dec,
                std_pct_dec,
                quant_err_dec,
                quant_pct_dec,
                elem_pct_dec,
                pure_share_col_dec,
                e2e_share_col_dec,
                include_ratios=False,
            )
    return headers, output, std_err_dec, quant_err_dec


def format_cross_scheme_binned_rows(
    scheme_pairs: list[tuple[str, ParsedBinnedDataset, ParsedBinnedDataset]],
    cfg: Config,
) -> tuple[list[list[str]], list[list[str]], dict[str, int], dict[str, int]]:
    ordered_pairs = sorted(scheme_pairs, key=lambda item: scheme_sort_key(item[0]))
    for _, std_ds, quant_ds in ordered_pairs:
        _validate_binned_merge_pair(std_ds, quant_ds)

    all_cases_seen: list[str] = []
    all_metas: list[CaseMeta] = []
    bins_by_case_set: dict[str, set[int]] = {}
    for _, std_ds, _ in ordered_pairs:
        for case in std_ds.case_order:
            if case not in all_cases_seen:
                all_cases_seen.append(case)
            all_metas.append(std_ds.case_meta[case])
            bins_by_case_set.setdefault(case, set()).update(std_ds.bin_order_by_case[case])
    ordered_cases = tuple(
        sorted(
            all_cases_seen,
            key=lambda c: (CASE_ORDER.index(c) if c in CASE_ORDER else len(CASE_ORDER), all_cases_seen.index(c)),
        )
    )
    bins_by_case_all = {c: tuple(sorted(bins_by_case_set[c])) for c in ordered_cases}

    pure_refs_by_variant, e2e_refs_by_variant = _extract_binned_ratio_default_refs(ordered_pairs, cfg)
    (
        std_err_dec,
        std_pct_dec,
        quant_err_dec,
        quant_pct_dec,
        elem_pct_dec,
        pure_share_col_dec,
        e2e_share_col_dec,
        std_ratio_dec,
        quant_ratio_dec,
    ) = _collect_binned_values(
        ordered_pairs,
        ordered_cases,
        bins_by_case_all,
        cfg,
        include_ratios=True,
        pure_refs_by_variant=pure_refs_by_variant,
        e2e_refs_by_variant=e2e_refs_by_variant,
    )

    acc_label, quant_label = _resolved_share_labels(all_metas)
    headers = build_binned_merged_headers(
        cfg.two_header_rows,
        acc_label=acc_label,
        quant_label=quant_label,
        chinese=cfg.use_chinese_labels,
        include_ratios=True,
    )
    output: list[list[str]] = []
    for case in ordered_cases:
        for b in bins_by_case_all[case]:
            for _, std_ds, quant_ds in ordered_pairs:
                if case not in std_ds.groups or b not in std_ds.groups[case]:
                    continue
                pure_ref, e2e_ref = _resolve_binned_ratio_refs(
                    std_ds.case_meta[case], case, b, pure_refs_by_variant, e2e_refs_by_variant
                )
                _append_binned_case_bin_rows(
                    output,
                    case,
                    b,
                    std_ds,
                    quant_ds,
                    cfg,
                    std_err_dec,
                    std_pct_dec,
                    quant_err_dec,
                    quant_pct_dec,
                    elem_pct_dec,
                    pure_share_col_dec,
                    e2e_share_col_dec,
                    include_ratios=True,
                    pure_ratio_ref=pure_ref,
                    e2e_ratio_ref=e2e_ref,
                    std_ratio_dec=std_ratio_dec,
                    quant_ratio_dec=quant_ratio_dec,
                )
    return headers, output, std_err_dec, quant_err_dec


def build_master_global_table(
    module_entries: list[tuple[str, list[CaseMeta], list[list[str]]]],
    cfg: Config,
) -> tuple[list[list[str]], list[list[str]]]:
    ordered = sorted(module_entries, key=lambda item: module_sort_key(item[0]))
    all_metas = [m for _, metas, _ in ordered for m in metas]
    acc_label, quant_label = _resolved_share_labels(all_metas)
    headers = build_merged_headers(
        cfg.two_header_rows,
        acc_label=acc_label,
        quant_label=quant_label,
        chinese=cfg.use_chinese_labels,
        include_ratios=True,
        include_module=True,
    )
    rows: list[list[str]] = []
    for mod_name, _, mod_rows in ordered:
        for row in mod_rows:
            rows.append([mod_name, *row])
    return headers, rows


def build_master_binned_table(
    module_entries: list[tuple[str, list[CaseMeta], list[list[str]]]],
    cfg: Config,
) -> tuple[list[list[str]], list[list[str]]]:
    ordered = sorted(module_entries, key=lambda item: module_sort_key(item[0]))
    all_metas = [m for _, metas, _ in ordered for m in metas]
    acc_label, quant_label = _resolved_share_labels(all_metas)
    headers = build_binned_merged_headers(
        cfg.two_header_rows,
        acc_label=acc_label,
        quant_label=quant_label,
        chinese=cfg.use_chinese_labels,
        include_ratios=True,
        include_module=True,
    )
    rows: list[list[str]] = []
    for mod_name, _, mod_rows in ordered:
        for row in mod_rows:
            rows.append([mod_name, *row])
    return headers, rows


# ============================================================================
# 纯标准库多 Sheet Excel (.xlsx / OOXML) 导出器（零第三方依赖）
# ============================================================================

_XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_XLSX_SCI_RE = re.compile(r"^[+-]?\d+(?:\.(\d+))?[Ee][+-]\d+$")
_XLSX_PCT_RE = re.compile(r"^([+-]?\d+(?:\.(\d+))?)%$")
_XLSX_INT_RE = re.compile(r"^[+-]?\d+$")
_XLSX_FIX_RE = re.compile(r"^[+-]?\d+\.(\d+)$")
_XLSX_SHEET_INVALID_RE = re.compile(r"[\[\]:*?/\\]")


def _excel_col_letter(col_idx: int) -> str:
    n = col_idx + 1
    chars: list[str] = []
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(65 + rem))
    return "".join(reversed(chars))


def _clean_xml_text(text: str) -> str:
    return _XML_ILLEGAL_RE.sub("", text)


def _sanitize_sheet_name(name: str, used: set[str]) -> str:
    base = _XLSX_SHEET_INVALID_RE.sub("_", _clean_xml_text(name).strip()) or "Sheet"
    base = base[:31]
    candidate = base
    suffix = 2
    while candidate.casefold() in used:
        tag = f"_{suffix}"
        candidate = f"{base[: 31 - len(tag)]}{tag}"
        suffix += 1
    used.add(candidate.casefold())
    return candidate


def _display_width(text: str) -> float:
    width = 0.0
    for ch in text:
        width += 2.0 if ord(ch) > 127 else 1.0
    return width


def _parse_excel_cell(text: str, is_lead: bool) -> tuple[str, str, Optional[str]]:
    cleaned = _clean_xml_text(text)
    if is_lead:
        return "str_left", cleaned, None
    stripped = cleaned.strip()
    if stripped == "/" or not stripped:
        return "str_center", stripped, None

    m_sci = _XLSX_SCI_RE.fullmatch(stripped)
    if m_sci:
        try:
            dec = Decimal(stripped)
            fval = float(dec)
        except (InvalidOperation, OverflowError):
            dec = None
            fval = float("nan")
        if dec is not None and dec.is_finite() and fval == fval and abs(fval) != float("inf"):
            d = len(m_sci.group(1)) if m_sci.group(1) else 0
            fmt = ("0." + "0" * d if d > 0 else "0") + "E+00"
            return "num", str(fval), fmt

    m_pct = _XLSX_PCT_RE.fullmatch(stripped)
    if m_pct:
        try:
            dec = Decimal(m_pct.group(1)) / Decimal(100)
        except InvalidOperation:
            dec = None
        if dec is not None and dec.is_finite():
            d = len(m_pct.group(2)) if m_pct.group(2) else 0
            fmt = ("0." + "0" * d if d > 0 else "0") + "%"
            return "num", format(dec, "f"), fmt

    if _XLSX_INT_RE.fullmatch(stripped):
        return "num", stripped, "#,##0"

    m_fix = _XLSX_FIX_RE.fullmatch(stripped)
    if m_fix:
        try:
            dec = Decimal(stripped)
        except InvalidOperation:
            dec = None
        if dec is not None and dec.is_finite():
            d = len(m_fix.group(1))
            return "num", stripped, "0." + "0" * d

    if stripped.startswith(("[", "(", "=")):
        return "str_center", stripped, None
    return "str_left", cleaned, None


def _compute_header_merges(header_rows: list[list[str]]) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, str]]]:
    merges: list[tuple[int, int, int, int]] = []
    horiz_groups: list[tuple[int, int, str]] = []
    if len(header_rows) != 2 or not header_rows[0]:
        return merges, horiz_groups
    top, bot = header_rows[0], header_rows[1]
    ncols = len(top)
    c = 0
    while c < ncols:
        if top[c] and not bot[c]:
            merges.append((1, c, 2, c))
            c += 1
        elif top[c] and bot[c]:
            end = c
            while end + 1 < ncols and not top[end + 1] and bot[end + 1]:
                end += 1
            if end > c:
                merges.append((1, c, 1, end))
                horiz_groups.append((c, end, top[c]))
            c = end + 1
        else:
            c += 1
    return merges, horiz_groups


def _inline_str_cell(ref: str, text: str, style_id: int) -> str:
    safe = xml_escape(_clean_xml_text(text))
    preserve = ' xml:space="preserve"' if (text.startswith(" ") or text.endswith(" ")) else ""
    return f'<c r="{ref}" t="inlineStr" s="{style_id}"><is><t{preserve}>{safe}</t></is></c>'


def _build_styles_xml(num_fmts: list[tuple[int, str]], num_style_fmt_ids: list[int]) -> str:
    if num_fmts:
        nf_items = "".join(
            f'<numFmt numFmtId="{fid}" formatCode="{xml_escape(code)}"/>'
            for fid, code in num_fmts
        )
        num_fmts_xml = f'<numFmts count="{len(num_fmts)}">{nf_items}</numFmts>'
    else:
        num_fmts_xml = ""

    cell_xfs = [
        # 0: 左对齐文本（导引列/普通文本）
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1">'
        '<alignment horizontal="left" vertical="center"/></xf>',
        # 1: 居中文本（"/"、区间字符串）
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0" applyBorder="1" applyAlignment="1">'
        '<alignment horizontal="center" vertical="center"/></xf>',
        # 2: 第一行分组表头（粗体 + 浅蓝底 + 居中换行）
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1">'
        '<alignment horizontal="center" vertical="center" wrapText="1"/></xf>',
        # 3: 第二行子表头（粗体 + 更浅蓝底 + 居中换行）
        '<xf numFmtId="0" fontId="1" fillId="3" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1">'
        '<alignment horizontal="center" vertical="center" wrapText="1"/></xf>',
    ]
    for fid in num_style_fmt_ids:
        cell_xfs.append(
            f'<xf numFmtId="{fid}" fontId="0" fillId="0" borderId="1" xfId="0" '
            f'applyNumberFormat="1" applyBorder="1" applyAlignment="1">'
            f'<alignment horizontal="right" vertical="center"/></xf>'
        )

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{num_fmts_xml}"
        '<fonts count="2">'
        '<font><sz val="10"/><color rgb="FF000000"/><name val="Microsoft YaHei"/></font>'
        '<font><b/><sz val="10"/><color rgb="FF1F2937"/><name val="Microsoft YaHei"/></font>'
        "</fonts>"
        # OOXML 强制要求 index 0=none, index 1=gray125，自定义底色须从 index 2 开始
        '<fills count="4">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFD9E1F2"/><bgColor indexed="64"/></patternFill></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFEDF2F8"/><bgColor indexed="64"/></patternFill></fill>'
        "</fills>"
        '<borders count="2">'
        "<border><left/><right/><top/><bottom/><diagonal/></border>"
        '<border>'
        '<left style="thin"><color rgb="FFBFBFBF"/></left>'
        '<right style="thin"><color rgb="FFBFBFBF"/></right>'
        '<top style="thin"><color rgb="FFBFBFBF"/></top>'
        '<bottom style="thin"><color rgb="FFBFBFBF"/></bottom>'
        "<diagonal/>"
        "</border>"
        "</borders>"
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        f'<cellXfs count="{len(cell_xfs)}">{"".join(cell_xfs)}</cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        "</styleSheet>"
    )


def _build_worksheet_xml(
    header_rows: list[list[str]],
    data_rows: list[list[str]],
    lead_cols: int,
    *,
    is_first: bool,
    fmt_to_style: dict[str, int],
    num_fmts: list[tuple[int, str]],
    num_style_fmt_ids: list[int],
) -> str:
    ncols = len(header_rows[0]) if header_rows else (len(data_rows[0]) if data_rows else 0)
    col_letters = [_excel_col_letter(c) for c in range(ncols)]
    merges, horiz_groups = _compute_header_merges(header_rows)

    # 自适应列宽计算（CJK 字符按双倍宽度计，合并分组头在组内分摊宽度）
    col_widths = [8.0] * ncols
    if len(header_rows) == 2:
        top, bot = header_rows[0], header_rows[1]
        for c in range(ncols):
            label = bot[c] if bot[c] else top[c]
            col_widths[c] = max(col_widths[c], _display_width(label) + 3.0)
    elif len(header_rows) == 1:
        for c, text in enumerate(header_rows[0]):
            col_widths[c] = max(col_widths[c], _display_width(text) + 3.0)

    for row in data_rows:
        for c, val in enumerate(row):
            if c < ncols:
                col_widths[c] = max(col_widths[c], _display_width(val) + 2.5)

    for c_start, c_end, group_text in horiz_groups:
        needed = _display_width(group_text) + 4.0
        current = sum(col_widths[c_start : c_end + 1])
        if needed > current:
            add = (needed - current) / (c_end - c_start + 1)
            for c in range(c_start, c_end + 1):
                col_widths[c] += add

    col_widths = [min(44.0, max(8.0, round(w, 1))) for w in col_widths]

    def _style_for_fmt(fmt_code: str) -> int:
        style_id = fmt_to_style.get(fmt_code)
        if style_id is None:
            fmt_id = 164 + len(num_fmts)
            num_fmts.append((fmt_id, fmt_code))
            style_id = 4 + len(num_style_fmt_ids)
            num_style_fmt_ids.append(fmt_id)
            fmt_to_style[fmt_code] = style_id
        return style_id

    row_xml_parts: list[str] = []
    n_hdr = len(header_rows)
    for r_idx, hrow in enumerate(header_rows, start=1):
        style_id = 2 if r_idx == 1 else 3
        ht = 22 if r_idx == 1 else 24
        cells = [
            _inline_str_cell(f"{col_letters[c]}{r_idx}", hrow[c] if c < len(hrow) else "", style_id)
            for c in range(ncols)
        ]
        row_xml_parts.append(f'<row r="{r_idx}" ht="{ht}" customHeight="1">{"".join(cells)}</row>')

    for offset, drow in enumerate(data_rows, start=1):
        r_idx = n_hdr + offset
        cells = []
        for c in range(ncols):
            raw = drow[c] if c < len(drow) else ""
            kind, val_str, num_fmt = _parse_excel_cell(raw, is_lead=(c < lead_cols))
            ref = f"{col_letters[c]}{r_idx}"
            if kind == "num" and num_fmt is not None:
                s_id = _style_for_fmt(num_fmt)
                cells.append(f'<c r="{ref}" s="{s_id}"><v>{val_str}</v></c>')
            else:
                s_id = 1 if kind == "str_center" else 0
                cells.append(_inline_str_cell(ref, val_str, s_id))
        row_xml_parts.append(f'<row r="{r_idx}">{"".join(cells)}</row>')

    tab_attr = ' tabSelected="1"' if is_first else ""
    if n_hdr > 0:
        freeze_row = n_hdr + 1
        view_inner = (
            f'<pane ySplit="{n_hdr}" topLeftCell="A{freeze_row}" activePane="bottomLeft" state="frozen"/>'
            f'<selection pane="bottomLeft" activeCell="A{freeze_row}" sqref="A{freeze_row}"/>'
        )
        sheet_views_xml = f'<sheetViews><sheetView{tab_attr} workbookViewId="0">{view_inner}</sheetView></sheetViews>'
    else:
        sheet_views_xml = f'<sheetViews><sheetView{tab_attr} workbookViewId="0"/></sheetViews>'

    cols_xml = (
        "<cols>"
        + "".join(
            f'<col min="{c + 1}" max="{c + 1}" width="{col_widths[c]:.1f}" customWidth="1"/>'
            for c in range(ncols)
        )
        + "</cols>"
        if ncols > 0
        else ""
    )

    if merges:
        merge_items = "".join(
            f'<mergeCell ref="{col_letters[c1]}{r1}:{col_letters[c2]}{r2}"/>'
            for r1, c1, r2, c2 in merges
        )
        merge_xml = f'<mergeCells count="{len(merges)}">{merge_items}</mergeCells>'
    else:
        merge_xml = ""

    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{sheet_views_xml}"
        '<sheetFormatPr defaultRowHeight="18"/>'
        f"{cols_xml}"
        f'<sheetData>{"".join(row_xml_parts)}</sheetData>'
        f"{merge_xml}"
        "</worksheet>"
    )


def write_xlsx_atomic(
    target: Path,
    sheets: list[tuple[str, list[list[str]], list[list[str]], int]],
) -> None:
    """将多张表格写入标准 OOXML .xlsx 工作簿（纯 Python 标准库，原子落盘）。

    sheets 每项为 (sheet_name, header_rows, data_rows, lead_cols)。
    """
    if not sheets:
        raise ValueError("write_xlsx_atomic 至少需要一个工作表")
    target.parent.mkdir(parents=True, exist_ok=True)

    used_names: set[str] = set()
    clean_names = [_sanitize_sheet_name(name, used_names) for name, _, _, _ in sheets]

    fmt_to_style: dict[str, int] = {}
    num_fmts: list[tuple[int, str]] = []
    num_style_fmt_ids: list[int] = []
    sheet_xmls: list[str] = []
    for idx, (_, header_rows, data_rows, lead_cols) in enumerate(sheets):
        sheet_xmls.append(
            _build_worksheet_xml(
                header_rows,
                data_rows,
                lead_cols,
                is_first=(idx == 0),
                fmt_to_style=fmt_to_style,
                num_fmts=num_fmts,
                num_style_fmt_ids=num_style_fmt_ids,
            )
        )

    styles_xml = _build_styles_xml(num_fmts, num_style_fmt_ids)
    n_sheets = len(sheets)

    ct_overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
        f'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for i in range(1, n_sheets + 1)
    )
    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        f"{ct_overrides}"
        "</Types>"
    )
    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
        'Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    wb_sheets_xml = "".join(
        f'<sheet name="{xml_escape(clean_names[i])}" sheetId="{i + 1}" r:id="rId{i + 1}"/>'
        for i in range(n_sheets)
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{wb_sheets_xml}</sheets>"
        "</workbook>"
    )
    wb_rels_items = "".join(
        f'<Relationship Id="rId{i}" '
        f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        f'Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, n_sheets + 1)
    ) + (
        f'<Relationship Id="rId{n_sheets + 1}" '
        f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" '
        f'Target="styles.xml"/>'
    )
    wb_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{wb_rels_items}"
        "</Relationships>"
    )

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            with zipfile.ZipFile(stream, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("[Content_Types].xml", content_types_xml.encode("utf-8"))
                zf.writestr("_rels/.rels", root_rels_xml.encode("utf-8"))
                zf.writestr("xl/workbook.xml", workbook_xml.encode("utf-8"))
                zf.writestr("xl/_rels/workbook.xml.rels", wb_rels_xml.encode("utf-8"))
                zf.writestr("xl/styles.xml", styles_xml.encode("utf-8"))
                for idx, sxml in enumerate(sheet_xmls, start=1):
                    zf.writestr(f"xl/worksheets/sheet{idx}.xml", sxml.encode("utf-8"))
        temporary_path.replace(target)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def write_csv_atomic(target: Path, header_rows: list[list[str]], data_rows: list[list[str]]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.writer(stream)
            writer.writerows(header_rows)
            writer.writerows(data_rows)
        temporary_path.replace(target)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_dataset(input_file: Path) -> tuple[Path, ParsedDataset]:
    source = Path(input_file).expanduser().resolve()
    mode, records = read_table(source)
    return source, parse_dataset(mode, records)


def convert_file(
    input_file: Path,
    output_file: Path | None = None,
    config: Config | None = None,
) -> tuple[Path, str, int, dict[str, int]]:
    cfg = config or Config()
    validate_config(cfg)
    source, dataset = load_dataset(input_file)
    default_name = cfg.quant_output_name if dataset.mode == "quant" else cfg.output_name
    target = source.with_name(default_name) if output_file is None else Path(output_file).expanduser().resolve()
    if source == target:
        raise ValueError("输入路径和输出路径必须指向不同文件")

    acc_label, quant_label = _resolved_share_labels(list(dataset.case_meta.values()))
    header_rows = build_headers(
        dataset.mode, cfg.two_header_rows, acc_label=acc_label, quant_label=quant_label, chinese=cfg.use_chinese_labels
    )
    data_rows, err_dec = format_single_rows(dataset, cfg)
    write_csv_atomic(target, header_rows, data_rows)
    return target, dataset.mode, len(data_rows), err_dec


def _find_binned_pair(directory: Path) -> tuple[Path, Path] | None:
    b_std = directory / BINNED_STANDARD_FILENAME
    b_quant = directory / BINNED_QUANT_FILENAME
    if b_std.is_file() and b_quant.is_file():
        return b_std, b_quant
    return None


def _sheet_titles(chinese: bool, *, master: bool = False) -> tuple[str, str]:
    if master:
        return ("各模块全局总表", "各模块绝对值分段") if chinese else ("All Modules Global", "All Modules Bins")
    return ("全局误差对比", "绝对值分段统计") if chinese else ("Global Errors", "Magnitude Bins")


def _export_single_merged_outputs(
    std_src: Path,
    std_ds: ParsedDataset,
    quant_ds: ParsedDataset,
    target_csv: Path,
    cfg: Config,
    *,
    is_custom_output: bool = False,
    binned_datasets: tuple[ParsedBinnedDataset, ParsedBinnedDataset] | None = None,
) -> dict[str, object]:
    acc_label, quant_label = _resolved_share_labels(list(std_ds.case_meta.values()))
    header_rows = build_merged_headers(
        cfg.two_header_rows, acc_label=acc_label, quant_label=quant_label, chinese=cfg.use_chinese_labels
    )
    data_rows, std_dec, quant_dec = format_merged_rows(std_ds, quant_ds, cfg)
    write_csv_atomic(target_csv, header_rows, data_rows)

    binned_csv: Path | None = None
    b_headers: list[list[str]] | None = None
    b_rows: list[list[str]] | None = None
    b_std_dec: dict[str, int] | None = None
    b_quant_dec: dict[str, int] | None = None
    if cfg.write_binned and binned_datasets is not None:
        b_std_ds, b_quant_ds = binned_datasets
        b_headers, b_rows, b_std_dec, b_quant_dec = format_binned_merged_rows(b_std_ds, b_quant_ds, cfg)
        binned_csv = (
            target_csv.with_name(f"{target_csv.stem}_binned.csv")
            if is_custom_output
            else std_src.with_name(cfg.binned_merged_output_name)
        )
        write_csv_atomic(binned_csv, b_headers, b_rows)

    xlsx_target: Path | None = None
    sheet_names: list[str] = []
    if cfg.write_xlsx:
        global_title, binned_title = _sheet_titles(cfg.use_chinese_labels, master=False)
        sheets: list[tuple[str, list[list[str]], list[list[str]], int]] = [
            (global_title, header_rows, data_rows, 5),
        ]
        sheet_names.append(global_title)
        if b_headers is not None and b_rows is not None:
            sheets.append((binned_title, b_headers, b_rows, 6))
            sheet_names.append(binned_title)
        xlsx_target = (
            target_csv.with_suffix(".xlsx")
            if is_custom_output
            else std_src.with_name(cfg.merged_xlsx_name)
        )
        write_xlsx_atomic(xlsx_target, sheets)

    return {
        "target": target_csv,
        "count": len(data_rows),
        "std_dec": std_dec,
        "quant_dec": quant_dec,
        "binned_csv": binned_csv,
        "binned_count": 0 if b_rows is None else len(b_rows),
        "binned_std_dec": b_std_dec,
        "binned_quant_dec": b_quant_dec,
        "xlsx_target": xlsx_target,
        "sheet_names": sheet_names,
    }


def _convert_merged_files_detailed(
    first_file: Path,
    second_file: Path,
    output_file: Path | None = None,
    config: Config | None = None,
) -> dict[str, object]:
    cfg = config or Config()
    validate_config(cfg)
    src_a, ds_a = load_dataset(first_file)
    src_b, ds_b = load_dataset(second_file)
    if {ds_a.mode, ds_b.mode} != {"standard", "quant"}:
        raise ValueError(
            f"合并需要一份标准两项分解表和一份 quant 三项分解表；"
            f"实际为 {src_a.name} ({ds_a.mode}) 与 {src_b.name} ({ds_b.mode})"
        )
    std_src, std_ds = (src_a, ds_a) if ds_a.mode == "standard" else (src_b, ds_b)
    quant_src, quant_ds = (src_b, ds_b) if ds_a.mode == "standard" else (src_a, ds_a)

    target = (
        std_src.with_name(cfg.merged_output_name)
        if output_file is None
        else Path(output_file).expanduser().resolve()
    )
    if target in (std_src, quant_src):
        raise ValueError("合并输出路径不能与任一输入文件相同")

    binned_datasets: tuple[ParsedBinnedDataset, ParsedBinnedDataset] | None = None
    if cfg.write_binned and std_src.parent == quant_src.parent:
        pair = _find_binned_pair(std_src.parent)
        if pair is not None:
            _, b_std_ds = load_binned_dataset(pair[0])
            _, b_quant_ds = load_binned_dataset(pair[1])
            binned_datasets = (b_std_ds, b_quant_ds)

    return _export_single_merged_outputs(
        std_src,
        std_ds,
        quant_ds,
        target,
        cfg,
        is_custom_output=(output_file is not None),
        binned_datasets=binned_datasets,
    )


def convert_merged_files(
    first_file: Path,
    second_file: Path,
    output_file: Path | None = None,
    config: Config | None = None,
) -> tuple[Path, int, dict[str, int], dict[str, int]]:
    info = _convert_merged_files_detailed(first_file, second_file, output_file, config)
    return (
        info["target"],      # type: ignore[return-value]
        info["count"],       # type: ignore[return-value]
        info["std_dec"],     # type: ignore[return-value]
        info["quant_dec"],   # type: ignore[return-value]
    )


def _cross_scheme_parent(run_dir: Path, scheme: str, variant_key: str) -> Path:
    parent = run_dir.parent
    if parent.name.casefold() in (scheme.casefold(), variant_key.casefold()):
        return parent.parent
    return parent


def discover_files(path: Path, recursive: bool) -> list[Path]:
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"找不到输入路径：{path}；请修改脚本顶部 INPUT_PATH 或通过命令行传入")
    found: list[Path] = []
    for filename in SOURCE_FILENAMES:
        iterator = path.rglob(filename) if recursive else path.glob(filename)
        found.extend(p for p in iterator if p.is_file())
    if not found:
        raise FileNotFoundError(f"目录下未找到 {', '.join(SOURCE_FILENAMES)}：{path}")
    return sorted(
        set(found),
        key=lambda p: (
            p.parent,
            SOURCE_FILENAMES.index(p.name) if p.name in SOURCE_FILENAMES else len(SOURCE_FILENAMES),
            p.name,
        ),
    )


def find_sibling_file(source: Path) -> Path | None:
    if source.name == STANDARD_FILENAME:
        candidate = source.with_name(QUANT_FILENAME)
        return candidate if candidate.is_file() else None
    if source.name == QUANT_FILENAME:
        candidate = source.with_name(STANDARD_FILENAME)
        return candidate if candidate.is_file() else None
    return None


def resolve_path(raw: Path | str, *, base_dir: Path | None = None) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute() and base_dir is not None:
        return (base_dir / path).resolve()
    return path.resolve()


def _fmt_dec_note(dec: dict[str, int]) -> str:
    return (
        f"MAE={dec['err_mean']}位, MERE={dec['rel_mean']}位, "
        f"MARE={dec['rel_max']}位, RMSE={dec['err_rmse']}位, "
        f"NRMSE(RMS)={dec['nrmse_rms']}位, NRMSE(std)={dec['nrmse_std']}位, "
        f"NRMSE(极差)={dec['nrmse_range']}位, KL={dec['kl_bits']}位"
    )


def _fmt_binned_dec_note(dec: dict[str, int]) -> str:
    return (
        f"MAE={dec['err_mean']}位, MERE={dec['rel_mean']}位, "
        f"MARE={dec['rel_max']}位, RMSE={dec['err_rmse']}位"
    )


def _print_single_merged_log(label: str, info: dict[str, object]) -> None:
    s_dec: dict[str, int] = info["std_dec"]        # type: ignore[assignment]
    q_dec: dict[str, int] = info["quant_dec"]      # type: ignore[assignment]
    print(
        f"已合并 [纯计算 + 端到端] {label}\n"
        f"  -> {info['target']}（共 {info['count']} 行数据，31 列；纯计算 {_fmt_dec_note(s_dec)}；端到端 {_fmt_dec_note(q_dec)}）"
    )
    if info["binned_csv"] is not None:
        bs_dec: dict[str, int] = info["binned_std_dec"]    # type: ignore[assignment]
        bq_dec: dict[str, int] = info["binned_quant_dec"]  # type: ignore[assignment]
        print(
            f"  -> {info['binned_csv']}（绝对值分段，共 {info['binned_count']} 行数据，31 列；"
            f"纯计算 {_fmt_binned_dec_note(bs_dec)}；端到端 {_fmt_binned_dec_note(bq_dec)}）"
        )
    if info["xlsx_target"] is not None:
        sheets_str = " / ".join(info["sheet_names"])  # type: ignore[arg-type]
        print(f"  -> {info['xlsx_target']}（Excel 工作簿，Sheet：{sheets_str}）")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", nargs="?", type=Path, default=None, help="源 CSV/TSV/Markdown 文件，或仿真结果根目录")
    parser.add_argument("--merge-with", type=Path, default=None, help="手动指定另一份配对源表，将其与 input 横向合并")
    parser.add_argument("-o", "--output", type=Path, default=None, help="指定输出 CSV 路径（仅单文件或 --merge-with 时可用）")
    header_group = parser.add_mutually_exclusive_group()
    header_group.add_argument("--two-header", action="store_true", help="使用两行分组表头")
    header_group.add_argument("--single-header", action="store_true", help="使用单行扁平表头")
    label_group = parser.add_mutually_exclusive_group()
    label_group.add_argument("--chinese-labels", action="store_true", help="表格表头与方案/格式/缩放粒度使用中文（默认）")
    label_group.add_argument("--english-labels", action="store_true", help="表格表头与方案/格式/缩放粒度使用原英文/简写")
    merge_group = parser.add_mutually_exclusive_group()
    merge_group.add_argument("--no-merge", action="store_true", help="不生成 31 列合并表")
    merge_group.add_argument("--merged-only", action="store_true", help="成对存在时仅生成 31 列合并表，跳过单表输出")
    parser.add_argument("--no-cross-scheme", action="store_true", help="目录存在多套方案时不生成跨方案汇总表")
    parser.add_argument("--no-binned", action="store_true", help="不生成绝对值分段统计表与 Excel 分段 Sheet")
    parser.add_argument("--no-xlsx", action="store_true", help="不导出多 Sheet Excel (.xlsx) 工作簿，仅输出 CSV")
    parser.add_argument("--no-master-summary", action="store_true", help="多模块时不导出各模块汇总总表")
    parser.add_argument("--no-baseline", action="store_true", help="不添加基线行")
    parser.add_argument("--no-quant-only-baseline", action="store_true", help="quant 表与合并表不添加“仅量化(FP32累加)”行")
    parser.add_argument("--keep-order", action="store_true", help="保持源表中的位宽顺序，不按位宽升序重排")
    parser.add_argument(
        "--error-decimals", type=str, default=None,
        help="覆盖误差值科学计数法小数位：填 'auto'（默认自适应）或非负整数",
    )
    parser.add_argument(
        "--percent-decimals", type=str, default=None,
        help="覆盖占比百分比小数位：填 'auto' 或非负整数",
    )
    parser.add_argument(
        "--ratio-eps", type=str, default=None,
        help="覆盖 NPU/GPU 对标误差比值防除 0 下界 err（默认 1e-30）",
    )
    parser.add_argument(
        "--ratio-decimals", type=str, default=None,
        help="覆盖 NPU/GPU 对标误差比值小数位：填 'auto'（默认自适应）或非负整数",
    )
    parser.add_argument("--auto-extra-digits", type=int, default=None, help="自适应小数位额外保留的余量位数（默认 1）")
    parser.add_argument("--auto-max-decimals", type=int, default=None, help="自适应小数位上限（默认 9）")
    parser.add_argument("--no-recursive", action="store_true", help="目录输入时不递归子目录")
    args = parser.parse_args(argv)

    two_header = True if args.two_header else False if args.single_header else TWO_HEADER_ROWS
    use_chinese = True if args.chinese_labels else False if args.english_labels else USE_CHINESE_LABELS
    if args.no_merge:
        write_merged, merged_only = False, False
    elif args.merged_only:
        write_merged, merged_only = True, True
    else:
        write_merged, merged_only = WRITE_MERGED, MERGED_ONLY

    err_dec_override = (
        None if args.error_decimals is None else parse_decimals_spec(args.error_decimals, "--error-decimals")
    )
    pct_dec_override = (
        None if args.percent_decimals is None else parse_decimals_spec(args.percent_decimals, "--percent-decimals")
    )
    ratio_eps_override = (
        None if args.ratio_eps is None else parse_ratio_eps(args.ratio_eps, "--ratio-eps")
    )
    ratio_dec_override = (
        None if args.ratio_decimals is None else parse_decimals_spec(args.ratio_decimals, "--ratio-decimals")
    )

    cfg = Config(
        error_decimals=ERROR_DECIMALS if err_dec_override is None else err_dec_override,
        percent_decimals=PERCENT_DECIMALS if pct_dec_override is None else pct_dec_override,
        quant_error_decimals=QUANT_ERROR_DECIMALS if err_dec_override is None else err_dec_override,
        quant_percent_decimals=QUANT_PERCENT_DECIMALS if pct_dec_override is None else pct_dec_override,
        ratio_eps=RATIO_EPS if ratio_eps_override is None else ratio_eps_override,
        ratio_decimals=RATIO_DECIMALS if ratio_dec_override is None else ratio_dec_override,
        auto_error_extra_digits=(
            AUTO_ERROR_EXTRA_DIGITS if args.auto_extra_digits is None else args.auto_extra_digits
        ),
        auto_error_max_decimals=(
            AUTO_ERROR_MAX_DECIMALS if args.auto_max_decimals is None else args.auto_max_decimals
        ),
        two_header_rows=two_header,
        use_chinese_labels=use_chinese,
        add_baseline_row=False if args.no_baseline else ADD_BASELINE_ROW,
        add_quant_only_baseline_row=(
            False if args.no_quant_only_baseline else ADD_QUANT_ONLY_BASELINE_ROW
        ),
        sort_by_width=False if args.keep_order else SORT_BY_WIDTH,
        write_merged=write_merged,
        merged_only=merged_only,
        write_cross_scheme=False if args.no_cross_scheme else WRITE_CROSS_SCHEME,
        write_binned=False if args.no_binned else WRITE_BINNED,
        write_xlsx=False if args.no_xlsx else WRITE_XLSX,
        write_master_summary=False if args.no_master_summary else WRITE_MASTER_SUMMARY,
    )
    validate_config(cfg)

    if args.input is None:
        input_path = resolve_path(INPUT_PATH, base_dir=SCRIPT_DIR)
    else:
        input_path = resolve_path(args.input)

    output_override: Path | None = None
    if args.output is not None:
        output_override = resolve_path(args.output)
    elif args.input is None and OUTPUT_PATH is not None:
        output_override = resolve_path(OUTPUT_PATH, base_dir=SCRIPT_DIR)

    # 显式双文件合并模式
    if args.merge_with is not None:
        if args.no_merge:
            raise ValueError("--merge-with 不能与 --no-merge 同时使用")
        if not input_path.is_file():
            raise ValueError(f"--merge-with 要求主输入为单个文件，实际为：{input_path}")
        partner_path = resolve_path(args.merge_with)
        if not partner_path.is_file():
            raise FileNotFoundError(f"找不到 --merge-with 指定的文件：{partner_path}")
        if not cfg.merged_only and output_override is None:
            for src in (input_path, partner_path):
                target, mode, count, dec = convert_file(src, None, cfg)
                mode_label = "quant 三项分解" if mode == "quant" else "标准两项分解"
                print(
                    f"已整理 [{mode_label}] {src}\n"
                    f"  -> {target}（共 {count} 行数据，小数位：{_fmt_dec_note(dec)}）"
                )
        merged_info = _convert_merged_files_detailed(input_path, partner_path, output_override, cfg)
        _print_single_merged_log(f"{input_path.name} + {partner_path.name}", merged_info)
        return 0

    # 单文件输入模式
    if input_path.is_file():
        sibling = find_sibling_file(input_path) if output_override is None and cfg.write_merged else None
        if not (cfg.merged_only and sibling is not None):
            target, mode, count, dec = convert_file(input_path, output_override, cfg)
            mode_label = "quant 三项分解" if mode == "quant" else "标准两项分解"
            print(
                f"已整理 [{mode_label}] {input_path}\n"
                f"  -> {target}（共 {count} 行数据，小数位：{_fmt_dec_note(dec)}）"
            )
        if sibling is not None:
            merged_info = _convert_merged_files_detailed(input_path, sibling, None, cfg)
            _print_single_merged_log(f"{input_path.name} + {sibling.name}", merged_info)
        return 0

    # 目录递归批量模式
    recursive = False if args.no_recursive else RECURSIVE
    files = discover_files(input_path, recursive=recursive)
    if output_override is not None:
        raise ValueError("输入为目录时不能指定单一输出路径，请省略 -o / 将 OUTPUT_PATH 设为 None")

    by_dir: dict[Path, list[Path]] = {}
    for file in files:
        by_dir.setdefault(file.parent, []).append(file)

    # 收集每个公共父目录下各方案的最新一次运行，用于跨方案对比表与多模块总表
    cross_groups: dict[
        Path,
        dict[
            str,
            tuple[
                Path,
                ParsedDataset,
                ParsedDataset,
                Optional[ParsedBinnedDataset],
                Optional[ParsedBinnedDataset],
            ],
        ],
    ] = {}

    for directory, dir_files in by_dir.items():
        std_file = next((p for p in dir_files if p.name == STANDARD_FILENAME), None)
        quant_file = next((p for p in dir_files if p.name == QUANT_FILENAME), None)
        has_pair = std_file is not None and quant_file is not None

        if not (cfg.merged_only and has_pair):
            for source in dir_files:
                target, mode, count, dec = convert_file(source, None, cfg)
                mode_label = "quant 三项分解" if mode == "quant" else "标准两项分解"
                print(
                    f"已整理 [{mode_label}] {source}\n"
                    f"  -> {target}（共 {count} 行数据，小数位：{_fmt_dec_note(dec)}）"
                )

        if has_pair:
            assert std_file is not None and quant_file is not None
            std_src, std_ds = load_dataset(std_file)
            _, quant_ds = load_dataset(quant_file)
            b_std_ds: Optional[ParsedBinnedDataset] = None
            b_quant_ds: Optional[ParsedBinnedDataset] = None
            if cfg.write_binned:
                binned_pair = _find_binned_pair(directory)
                if binned_pair is not None:
                    _, b_std_ds = load_binned_dataset(binned_pair[0])
                    _, b_quant_ds = load_binned_dataset(binned_pair[1])

            if cfg.write_merged:
                merged_info = _export_single_merged_outputs(
                    std_src,
                    std_ds,
                    quant_ds,
                    std_src.with_name(cfg.merged_output_name),
                    cfg,
                    is_custom_output=False,
                    binned_datasets=(b_std_ds, b_quant_ds) if (b_std_ds is not None and b_quant_ds is not None) else None,
                )
                _print_single_merged_log(str(directory), merged_info)

            if cfg.write_cross_scheme or cfg.write_master_summary:
                first_case = std_ds.case_order[0]
                meta = std_ds.case_meta[first_case]
                group_root = _cross_scheme_parent(directory, meta.scheme, meta.variant_key)
                existing = cross_groups.setdefault(group_root, {}).get(meta.variant_key)
                # 同一父目录下若同方案（含 scale 格式变体）存在多次时间戳运行，取最新目录（字典序最大）
                if existing is None or directory.name > existing[0].name:
                    cross_groups[group_root][meta.variant_key] = (directory, std_ds, quant_ds, b_std_ds, b_quant_ds)

    master_global_groups: dict[Path, list[tuple[str, list[CaseMeta], list[list[str]]]]] = {}
    master_binned_groups: dict[Path, list[tuple[str, list[CaseMeta], list[list[str]]]]] = {}

    if cfg.write_cross_scheme or cfg.write_master_summary:
        for group_root, scheme_map in sorted(cross_groups.items(), key=lambda kv: (kv[0].parent, module_sort_key(kv[0].name))):
            need_cross = cfg.write_cross_scheme and len(scheme_map) >= 2
            master_root = group_root.parent
            need_master = cfg.write_master_summary and (
                master_root == input_path or input_path in master_root.parents
            )
            if not (need_cross or need_master):
                continue

            pairs_list = [
                (scheme, std_ds, quant_ds)
                for scheme, (_, std_ds, quant_ds, _, _) in scheme_map.items()
            ]
            binned_pairs_list = [
                (scheme, b_std, b_quant)
                for scheme, (_, _, _, b_std, b_quant) in scheme_map.items()
                if b_std is not None and b_quant is not None
            ]
            mod_metas = [
                std_ds.case_meta[c]
                for _, std_ds, _ in pairs_list
                for c in std_ds.case_order
            ]

            g_headers, g_rows, s_dec, q_dec = format_cross_scheme_merged_rows(pairs_list, cfg)
            b_headers: list[list[str]] | None = None
            b_rows: list[list[str]] | None = None
            bs_dec: dict[str, int] | None = None
            bq_dec: dict[str, int] | None = None
            if cfg.write_binned and binned_pairs_list:
                b_headers, b_rows, bs_dec, bq_dec = format_cross_scheme_binned_rows(binned_pairs_list, cfg)

            if need_cross:
                target = group_root / cfg.cross_scheme_merged_name
                write_csv_atomic(target, g_headers, g_rows)
                schemes_desc = ", ".join(s for s, _, _ in sorted(pairs_list, key=lambda x: scheme_sort_key(x[0])))
                print(
                    f"已汇总 [跨方案对比: {schemes_desc}] {group_root}\n"
                    f"  -> {target}（共 {len(g_rows)} 行数据，{len(g_headers[0])} 列；"
                    f"纯计算 {_fmt_dec_note(s_dec)}；端到端 {_fmt_dec_note(q_dec)}）"
                )
                if b_headers is not None and b_rows is not None and bs_dec is not None and bq_dec is not None:
                    b_target = group_root / cfg.cross_scheme_binned_name
                    write_csv_atomic(b_target, b_headers, b_rows)
                    print(
                        f"  -> {b_target}（绝对值分段，共 {len(b_rows)} 行数据，{len(b_headers[0])} 列；"
                        f"纯计算 {_fmt_binned_dec_note(bs_dec)}；端到端 {_fmt_binned_dec_note(bq_dec)}）"
                    )
                if cfg.write_xlsx:
                    global_title, binned_title = _sheet_titles(cfg.use_chinese_labels, master=False)
                    sheets: list[tuple[str, list[list[str]], list[list[str]], int]] = [
                        (global_title, g_headers, g_rows, 5),
                    ]
                    sheet_names = [global_title]
                    if b_headers is not None and b_rows is not None:
                        sheets.append((binned_title, b_headers, b_rows, 6))
                        sheet_names.append(binned_title)
                    xlsx_target = group_root / cfg.cross_scheme_xlsx_name
                    write_xlsx_atomic(xlsx_target, sheets)
                    print(f"  -> {xlsx_target}（Excel 工作簿，Sheet：{' / '.join(sheet_names)}）")

            if need_master:
                master_global_groups.setdefault(master_root, []).append((group_root.name, mod_metas, g_rows))
                if b_headers is not None and b_rows is not None:
                    master_binned_groups.setdefault(master_root, []).append((group_root.name, mod_metas, b_rows))

    if cfg.write_master_summary:
        for master_root, mod_global_entries in sorted(master_global_groups.items()):
            if len(mod_global_entries) < 2:
                continue
            ordered_mod_names = [
                name for name, _, _ in sorted(mod_global_entries, key=lambda item: module_sort_key(item[0]))
            ]
            mg_headers, mg_rows = build_master_global_table(mod_global_entries, cfg)
            mg_csv = master_root / cfg.master_summary_csv_name
            write_csv_atomic(mg_csv, mg_headers, mg_rows)

            mod_binned_entries = master_binned_groups.get(master_root, [])
            mb_headers: list[list[str]] | None = None
            mb_rows: list[list[str]] | None = None
            mb_csv: Path | None = None
            if cfg.write_binned and mod_binned_entries:
                mb_headers, mb_rows = build_master_binned_table(mod_binned_entries, cfg)
                mb_csv = master_root / cfg.master_binned_csv_name
                write_csv_atomic(mb_csv, mb_headers, mb_rows)

            print(
                f"已导出 [多模块总表: {len(ordered_mod_names)} 个模块 ({', '.join(ordered_mod_names)})] {master_root}\n"
                f"  -> {mg_csv}（各模块全局总表，共 {len(mg_rows)} 行数据，{len(mg_headers[0])} 列）"
            )
            if mb_csv is not None and mb_headers is not None and mb_rows is not None:
                print(
                    f"  -> {mb_csv}（各模块绝对值分段，共 {len(mb_rows)} 行数据，{len(mb_headers[0])} 列）"
                )
            if cfg.write_xlsx:
                mg_title, mb_title = _sheet_titles(cfg.use_chinese_labels, master=True)
                sheets = [(mg_title, mg_headers, mg_rows, 6)]
                sheet_names = [mg_title]
                if mb_headers is not None and mb_rows is not None:
                    sheets.append((mb_title, mb_headers, mb_rows, 7))
                    sheet_names.append(mb_title)
                mxlsx = master_root / cfg.master_summary_xlsx_name
                write_xlsx_atomic(mxlsx, sheets)
                print(f"  -> {mxlsx}（多模块总表 Excel，Sheet：{' / '.join(sheet_names)}）")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, csv.Error) as exc:
        print(f"转换失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
