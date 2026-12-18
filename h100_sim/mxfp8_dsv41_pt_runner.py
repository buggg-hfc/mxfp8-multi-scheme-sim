#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""DeepSeek-V4.1 多步 .pt 数据直读仿真与无偏性分析入口（兼容 BF16 / MXFP8 dump）。

支持三种模式（命令行 --mode 切换，也可直接改顶部默认配置运行）：
  1. sim       : 读取 bf16/module_dump/step_*/rank_*/layer_*/*.pt，调用 h100_sim 六套方案跑跨步仿真，
                 汇总输出全局与 |R0| 小值分段无偏性总表（CSV + 多 Sheet 中文 XLSX）。
  2. real_traj : 直接对比真机 dump 的 mxfp8/module_dump（按 read_operands 逻辑 E8M0 反量化）
                 与 bf16/module_dump 在 step_0001 -> 0015 -> 0030 上的无偏性漂移（纯归约，分钟级完成）。
  3. rank_accum: 针对同一步的多个 rank（rank_0..rank_7）在内存中流式累加权重梯度 dA*A，
                 输出 1/2/4/8 rank 平均误差衰减曲线，检验是否符合无偏 1/sqrt(R) 规律（0 额外磁盘）。

示例命令（在 .76 上直接跑）：
  # 1) 快速对比 A5、A6 与 B200 在 step 1/15/30 × 4 个代表层的跨步无偏性（约几分钟）
  python3 mxfp8_dsv41_pt_runner.py --mode sim --schemes a5_mxfp8,a6_mxfp8,b200_mxfp8

  # 2) 全 5 套方案 × 全 10 层 × 3 个 step
  python3 mxfp8_dsv41_pt_runner.py --mode sim --layers all --experts all

  # 3) 真机轨迹 mxfp8 vs bf16 跨步无偏性对比（可在 .62 本机或已拉 mxfp8 的 .76 运行）
  python3 mxfp8_dsv41_pt_runner.py --mode real_traj --bf16-root /data/lz/dsv41_work/bf16/module_dump --mxfp8-root /data/lz/dsv41_work/mxfp8/module_dump
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import traceback
from xml.sax.saxutils import escape as xml_escape
import zipfile

import numpy as np

from mxfp8_error_metrics import (
    BINNED_UNBIASEDNESS_METRICS,
    DEFAULT_BIN_MODE,
    DEFAULT_QUANTILE_EDGES,
    DEFAULT_REFERENCE_DTYPE,
    DEFAULT_RMS_RATIO_EDGES,
    UNBIASEDNESS_METRICS,
    MetricContext,
    WRITEBACK_FORMATS,
    apply_writeback,
    canonical_reference_dtype,
    compute_unbiasedness_stats,
)
from mxfp8_inputs import array_hash
from mxfp8_reports import safe_key, write_csv, write_json
from mxfp8_unified_arch_sim import BLOCK_K
from mxfp8_unified_arch_test import (
    DEEPSEEK_V3_TILE_K,
    build_scheme_configs,
    write_scheme_comparison,
)
from mxfp8_unified_experiments import (
    B200_DIAG_COUNTS,
    B200_DIAG_FIELDS,
    architecture_metadata,
    b200_diagnostics,
    _prepare_case_operands,
    _simulate_for_scheme,
    compute_reference_pair,
    run_experiment,
)

# ============================================================
# 默认路径与实验配置（也可通过命令行参数覆盖）
# ============================================================
DEFAULT_BF16_ROOT = Path("/dev/shm/dsv41/bf16/module_dump")
DEFAULT_MXFP8_ROOT = Path("/dev/shm/dsv41/mxfp8/module_dump")
DEFAULT_OUTPUT_ROOT = Path(__file__).resolve().parent / "DSV41_unbiasedness_results"

DEFAULT_STEPS = ("step_0001", "step_0015", "step_0030")
DEFAULT_RANK = "rank_0"
DEFAULT_LAYERS = ("layer_00", "layer_03", "layer_06", "layer_09")
DEFAULT_MODULES = (
    "attn.wq_a",
    "attn.wq_b",
    "ffn.experts.down_proj",
    "ffn.experts.gate_up_proj",
)
DEFAULT_EXPERTS = (0,)  # 默认每 MoE 模块取 expert 0（加速 4x）；传 --experts all 跑全部本地专家
DEFAULT_CASES = ("A*W", "W*dA", "dA*A")

# ============================================================
# 1. 官方兼容 .pt 读取与反量化（与 read_operands.py 完全一致）
# ============================================================


def _torch_load(path: Path):
    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def restore_stored(stored: dict):
    """将 operand_dump 保存的 logical_contiguous raw 字节张量无损还原为目标 dtype/shape。"""
    import torch

    raw = stored["raw"]
    dtype_name = str(stored["dtype"]).split(".")[-1]
    dtype = getattr(torch, dtype_name)
    shape = tuple(int(x) for x in stored["shape"])
    if raw.dtype == dtype:
        return raw.contiguous().reshape(shape)
    return raw.contiguous().reshape(-1).view(dtype).reshape(shape)


def _invert_layout(stored: dict, origin: dict, transform):
    raw = stored["raw"]
    if transform == "reshape_or_identity":
        return raw.reshape(origin["shape"])
    shape = [origin["shape"][i] for i in transform]
    inverse = [transform.index(i) for i in range(len(transform))]
    return raw.reshape(shape).permute(inverse).contiguous()


def _expand_scale(codes, shape, axis: int, block_size: int = 32, group_ends=None):
    """解码 Ascend [..., ceil(axis/64), ..., 2] E8M0 块缩放编码（与 read_operands.py 一致）。"""
    import torch

    axis %= len(shape)
    if group_ends is not None:
        if not (len(shape) == 2 and axis == 0):
            raise ValueError(f"grouped scale 期望 2D 且 axis=0，实际 shape={shape}, axis={axis}")
        result = torch.empty(shape, dtype=torch.float32)
        start = 0
        for group_id, end in enumerate(group_ends):
            length = int(end) - start
            pairs = math.ceil(length / (2 * block_size))
            offset = start // (2 * block_size) + group_id
            if length > 0:
                s = codes[offset : offset + pairs].permute(0, 2, 1).reshape(pairs * 2, shape[1])
                s = s.repeat_interleave(block_size, dim=0)[:length]
                if bool((s == 255).any()):
                    raise ValueError("active expert range 内出现 NaN E8M0 (255)")
                result[start:end] = torch.exp2(s.float() - 127.0)
            start = int(end)
        if start < shape[0]:
            result[start:] = 0.0
        return result

    expected = [math.ceil(s / (2 * block_size)) if i == axis else s for i, s in enumerate(shape)] + [2]
    if list(codes.shape) != expected:
        raise ValueError(f"E8M0 scale shape 不匹配：actual={list(codes.shape)}, expected={expected}")
    axes = list(range(len(shape)))
    axes.insert(axis + 1, len(shape))
    scale = codes.permute(axes).contiguous()
    packed = list(shape)
    packed[axis] = scale.shape[axis] * 2
    scale = scale.reshape(packed).repeat_interleave(block_size, dim=axis)
    scale = scale.narrow(axis, 0, shape[axis])
    if bool((scale == 255).any()):
        raise ValueError("active range 内出现 NaN E8M0 (255)")
    return torch.exp2(scale.float() - 127.0)


def decode_record(record: dict, meta: dict):
    """按 read_operands.py 口径解码单条 record，返回逻辑形状的 PyTorch 张量。"""
    import torch

    if record.get("skipped"):
        return None
    if record.get("scale") is None:
        return restore_stored(record["payload"])
    provenance = record["provenance"]
    event = next(e for e in meta["producer_events"] if e["id"] == provenance["producer_id"])
    q = _invert_layout(record["payload"], event["payload"], provenance["payload_transform"])
    s = _invert_layout(record["scale"], event["scale"], provenance["scale_transform"])
    dtype_name = str(event["payload"]["dtype"]).split(".")[-1]
    dtype = getattr(torch, dtype_name)
    ends = event.get("group_ends")
    axis = int(event["axis"])
    if event["op"] == "npu_grouped_dynamic_mx_quant":
        axis = 0
        if ends is None:
            if record.get("group_list") is None:
                raise ValueError("grouped scale 缺少 group_list / group_ends")
            ends = restore_stored(record["group_list"]).tolist()
    values = q.view(dtype).float() * _expand_scale(s, event["payload"]["shape"], axis, int(event["block_size"]), ends)
    axes = provenance["payload_transform"]
    if axes != "reshape_or_identity":
        values = values.permute(axes)
    return values.reshape(record["payload"]["shape"])


def load_pt_records(path: Path):
    """加载 .pt 并返回 (data_dict, meta_dict, records_list)。"""
    data = _torch_load(path)
    meta = data.get("metadata")
    if meta is None:
        meta_path = path.parent / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            meta = {}
    records = data.get("records") or []
    return data, meta, records


def select_record(records: list, preferred_roles: tuple[str, ...]):
    """按 consumer_role 优先挑选未 skipped 的 record。"""
    for role in preferred_roles:
        for rec in records:
            if not rec.get("skipped") and rec.get("consumer_role") == role:
                return rec
    for rec in records:
        if not rec.get("skipped"):
            return rec
    return None


def extract_group_ends(record: dict | None) -> list[int] | None:
    if record is None or record.get("group_list") is None:
        return None
    gl = restore_stored(record["group_list"]).tolist()
    return [int(x) for x in gl]


# ============================================================
# 2. 构造 h100_sim 可用的输入批次（与 NpyInputBatch 接口一致）
# ============================================================


@dataclass
class PtInputBatch:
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


def _to_fp32_numpy(tensor, label: str) -> np.ndarray:
    arr = np.ascontiguousarray(tensor.detach().float().cpu().numpy(), dtype=np.float32)
    if not np.isfinite(arr).all():
        raise ValueError(f"{label} 包含 NaN/Inf")
    return arr


def _build_case_batch(
    A: np.ndarray,
    W: np.ndarray | None,
    dA: np.ndarray,
    *,
    cases: tuple[str, ...],
    meta_extra: dict,
) -> PtInputBatch:
    """给定二维 (A, W, dA)，按标准 GEMM 维度组装 A*W / W*dA / dA*A（仅跑 dA*A 时允许 W=None）。"""
    need_weights = any(c in ("A*W", "W*dA") for c in cases)
    if A.ndim != 2 or dA.ndim != 2:
        raise ValueError(f"期望 2D 矩阵，实际 A={A.shape}, dA={dA.shape}")
    if A.shape[0] != dA.shape[0]:
        raise ValueError(f"A 与 dA 行数（token 数）不一致：A={A.shape}, dA={dA.shape}")
    if need_weights:
        if W is None or W.ndim != 2:
            raise ValueError(f"计算 {cases} 需要 2D 权重矩阵 W，实际 W={None if W is None else W.shape}")
        if A.shape[1] != W.shape[0] or W.shape[1] != dA.shape[1]:
            if A.shape[1] == W.shape[1] and W.shape[0] == dA.shape[1]:
                W = np.ascontiguousarray(W.T)
            else:
                raise ValueError(f"A/W/dA 维度无法匹配：A={A.shape}, W={W.shape}, dA={dA.shape}")

    case_map = {
        "dA*A": (np.ascontiguousarray(dA.T), A),
    }
    if need_weights and W is not None:
        case_map["A*W"] = (A, W)
        case_map["W*dA"] = (W, np.ascontiguousarray(dA.T))
    operands = {}
    cases_meta = {}
    for case in cases:
        X, Y = case_map[case]
        M, K = X.shape
        N = Y.shape[1]
        operands[case] = (X, Y)
        cases_meta[case] = {
            "M": M,
            "N": N,
            "K": K,
            "K_pad_for_block32": (-K) % BLOCK_K,
            "K_pad_for_tile_k": (-K) % DEEPSEEK_V3_TILE_K,
            "X": {"shape": X.shape, "dtype": str(X.dtype), "actual_amax": float(np.max(np.abs(X))), "hash": array_hash(X)},
            "Y": {"shape": Y.shape, "dtype": str(Y.dtype), "actual_amax": float(np.max(np.abs(Y))), "hash": array_hash(Y)},
        }
    metadata = {
        "scenario": "dsv41_pt",
        "kind": "dsv41_pt",
        "seed": None,
        "tail_policy": "zero_pad",
        **meta_extra,
        "cases": cases_meta,
    }
    return PtInputBatch(operands=operands, metadata=metadata)


def load_module_batches(
    module_dir: Path,
    *,
    step: str,
    rank: str,
    layer: str,
    module: str,
    cases: tuple[str, ...],
    selected_experts: tuple[int, ...] | None,
) -> list[tuple[str, int | None, PtInputBatch]]:
    """加载单个模块目录（weights.pt / activation.pt / activation_grad.pt），返回 [(workload_tag, expert_id, batch), ...]。

    仅计算 dA*A（例如 --mode rank_accum）时不需要 weights.pt，兼容非 rank_0 目录不重复落盘 weights.pt 的数据结构。
    """
    need_weights = any(c in ("A*W", "W*dA") for c in cases)
    a_data, a_meta, a_recs = load_pt_records(module_dir / "activation.pt")
    da_data, da_meta, da_recs = load_pt_records(module_dir / "activation_grad.pt")

    a_rec = select_record(a_recs, ("forward",))
    da_rec = select_record(da_recs, ("dgrad", "wgrad"))
    if a_rec is None or da_rec is None:
        raise ValueError(f"{module_dir} 缺少有效 activation/activation_grad record")

    A_t = decode_record(a_rec, a_meta)
    dA_t = decode_record(da_rec, da_meta)
    A_np = _to_fp32_numpy(A_t, f"{module_dir}/activation")
    dA_np = _to_fp32_numpy(dA_t, f"{module_dir}/activation_grad")

    w_data = None
    w_rec = None
    W_np = None
    if need_weights:
        w_data, w_meta, w_recs = load_pt_records(module_dir / "weights.pt")
        w_rec = select_record(w_recs, ("forward",))
        if w_rec is None:
            raise ValueError(f"{module_dir} 缺少有效 weights forward record")
        W_t = decode_record(w_rec, w_meta)
        W_np = _to_fp32_numpy(W_t, f"{module_dir}/weights")

    identity = (w_data or {}).get("identity") or a_data.get("identity") or da_data.get("identity")

    if W_np is not None:
        if W_np.ndim == 2:
            is_moe = False
            group_ends = None
        elif W_np.ndim == 3:
            is_moe = True
            group_ends = extract_group_ends(a_rec) or extract_group_ends(w_rec) or extract_group_ends(da_rec)
            if group_ends is None or len(group_ends) != W_np.shape[0]:
                raise ValueError(f"{module_dir} MoE 权重 experts={W_np.shape[0]}，但 group_ends={group_ends}")
        else:
            raise ValueError(f"{module_dir} 不支持的权重维度 W.shape={W_np.shape}")
    else:
        group_ends = extract_group_ends(a_rec) or extract_group_ends(da_rec)
        if group_ends is None and "experts" in module and (module_dir / "weights.pt").is_file():
            _, _, w_recs_fallback = load_pt_records(module_dir / "weights.pt")
            group_ends = extract_group_ends(select_record(w_recs_fallback, ("forward",)))
        is_moe = group_ends is not None

    if not is_moe:
        batch = _build_case_batch(
            A_np,
            W_np,
            dA_np,
            cases=cases,
            meta_extra={
                "step": step,
                "rank": rank,
                "layer": layer,
                "module": module,
                "expert": None,
                "module_dir": str(module_dir),
                "identity": identity,
            },
        )
        return [(f"{module}", None, batch)]

    assert group_ends is not None
    n_experts = W_np.shape[0] if W_np is not None else len(group_ends)
    expert_ids = list(range(n_experts)) if selected_experts is None else [e for e in selected_experts if 0 <= e < n_experts]
    out = []
    starts = [0] + group_ends[:-1]
    for e in expert_ids:
        s_idx, e_idx = int(starts[e]), int(group_ends[e])
        if e_idx <= s_idx:
            print(f"  [跳过空专家] {step}/{rank}/{layer}/{module}/e{e}: token_range=[{s_idx}, {e_idx})", flush=True)
            continue
        A_e = np.ascontiguousarray(A_np[s_idx:e_idx])
        dA_e = np.ascontiguousarray(dA_np[s_idx:e_idx])
        W_e = None if W_np is None else np.ascontiguousarray(W_np[e])
        batch = _build_case_batch(
            A_e,
            W_e,
            dA_e,
            cases=cases,
            meta_extra={
                "step": step,
                "rank": rank,
                "layer": layer,
                "module": module,
                "expert": e,
                "expert_token_range": [s_idx, e_idx],
                "module_dir": str(module_dir),
                "identity": identity,
            },
        )
        out.append((f"{module}__e{e}", e, batch))
    return out


# ============================================================
# 3. 轻量纯标准库多 Sheet XLSX 导出（无需 openpyxl / pandas）
# ============================================================


def _col_letter(idx_1based: int) -> str:
    letters = []
    n = idx_1based
    while n > 0:
        n, rem = divmod(n - 1, 26)
        letters.append(chr(ord("A") + rem))
    return "".join(reversed(letters))


def _xlsx_cell(ref: str, val, style_idx: int) -> str:
    if val is None or val == "":
        return f'<c r="{ref}" s="{style_idx}"/>'
    if isinstance(val, bool):
        return f'<c r="{ref}" s="{style_idx}" t="inlineStr"><is><t>{"是" if val else "否"}</t></is></c>'
    if isinstance(val, (int, float, np.integer, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            return f'<c r="{ref}" s="{style_idx}" t="inlineStr"><is><t>/</t></is></c>'
        return f'<c r="{ref}" s="{style_idx}"><v>{fv!r}</v></c>'
    text = xml_escape(str(val))
    return f'<c r="{ref}" s="{style_idx}" t="inlineStr"><is><t>{text}</t></is></c>'


def write_simple_xlsx(path: Path, sheets: list[tuple[str, list[str], list[list]]]) -> None:
    """将多个 (sheet_name, headers, rows) 写入标准 OOXML .xlsx 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="10"/><name val="Calibri"/></font>'
        '<font><b/><sz val="10"/><name val="Calibri"/></font>'
        '</fonts>'
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FFE8EEF5"/></patternFill></fill>'
        '</fills>'
        '<borders count="2">'
        '<border/>'
        '<border><left style="thin"><color rgb="FFD0D7DE"/></left><right style="thin"><color rgb="FFD0D7DE"/></right>'
        '<top style="thin"><color rgb="FFD0D7DE"/></top><bottom style="thin"><color rgb="FFD0D7DE"/></bottom></border>'
        '</borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="1" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="1" xfId="0" applyFont="1" applyFill="1" applyBorder="1"/>'
        '</cellXfs>'
        '</styleSheet>'
    )
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        ct_overrides = [
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
            '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
        ]
        wb_sheets = []
        wb_rels = [
            '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        ]
        for idx, (sheet_name, headers, rows) in enumerate(sheets, start=1):
            safe_name = re.sub(r"[:\\/?*\[\]]", "_", sheet_name)[:31] or f"Sheet{idx}"
            ct_overrides.append(
                f'<Override PartName="/xl/worksheets/sheet{idx}.xml" '
                'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            )
            wb_sheets.append(f'<sheet name="{xml_escape(safe_name)}" sheetId="{idx}" r:id="rId{idx}"/>')
            wb_rels.append(
                f'<Relationship Id="rId{idx}" '
                'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
                f'Target="worksheets/sheet{idx}.xml"/>'
            )
            xml_rows = []
            h_cells = "".join(_xlsx_cell(f"{_col_letter(c)}1", h, 1) for c, h in enumerate(headers, start=1))
            xml_rows.append(f'<row r="1">{h_cells}</row>')
            for r_i, row in enumerate(rows, start=2):
                cells = "".join(_xlsx_cell(f"{_col_letter(c)}{r_i}", v, 0) for c, v in enumerate(row, start=1))
                xml_rows.append(f'<row r="{r_i}">{cells}</row>')
            sheet_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                '<sheetViews><sheetView workbookViewId="0">'
                '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
                '</sheetView></sheetViews>'
                f'<sheetData>{"".join(xml_rows)}</sheetData>'
                '</worksheet>'
            )
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", sheet_xml)

        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f'{"".join(ct_overrides)}</Types>',
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            '</Relationships>',
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets>{"".join(wb_sheets)}</sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(wb_rels)}</Relationships>',
        )
        zf.writestr("xl/styles.xml", styles_xml)


# ============================================================
# 4. 中文表头映射与跨步汇总导出
# ============================================================

SIM_AUDIT_COLS = [
    ("writeback_format", "统计前写回"),
    ("writeback_dtype", "仿真输出格式"),
    ("input_dtype", "输入精度"),
    ("dequant_dtype", "反量化精度"),
    ("fp8_format", "FP8格式"),
    ("zero_participates_in_alignment", "零乘积参与对阶"),
    ("include_zero_in_c_alignment", "零C参与对阶"),
    ("fp22_rounding", "FP22舍入"),
    ("fp32_rounding", "FP32舍入"),
    ("zero_participates_in_intra_alignment", "组内零乘积参与对阶"),
    ("zero_participates_in_group_alignment", "组间零和组参与对阶"),
    ("group_alignment", "组间对阶"),
    ("c_rounding", "C舍入"),
    ("c_base_exp_offset", "C基准指数偏移"),
    ("bypass_c_when_partial_zero", "部分和为零时旁路C"),
    ("bin_mode", "分段模式"),
    ("bin_edges", "分段参数"),
    ("x_sha256", "X SHA256"),
    ("y_sha256", "Y SHA256"),
]

SIM_GLOBAL_COLS = [
    ("step_num", "步数(Step)"),
    ("step", "步目录"),
    ("rank", "Rank"),
    ("layer", "层"),
    ("module", "模块"),
    ("expert", "专家ID"),
    ("case", "计算用例"),
    ("scheme", "方案"),
    ("reference_dtype", "参考精度"),
    ("zero_block_scale_mode", "全零块编码"),
    ("width_label", "对阶位宽"),
    ("role", "角色"),
    ("M", "M"),
    ("N", "N"),
    ("K", "K"),
    ("left_zero_block_pct", "左全零块(%)"),
    ("right_zero_block_pct", "右全零块(%)"),
    ("err_mean", "MAE"),
    ("rel_mean", "MERE"),
    ("err_rmse", "RMSE"),
    ("nrmse_rms", "NRMSE(RMS)"),
    ("bias_mean", "均值偏置 E[Δ]"),
    ("bias_rmse_ratio", "偏置噪声比 E[Δ]/RMSE"),
    ("bias_rms_ratio", "相对RMS偏置 E[Δ]/RMS(R)"),
    ("bias_t_stat", "均值偏置 t值"),
    ("bias_mse_share_pct", "偏置能量占比 Bias²/MSE(%)"),
    ("bias_crit_steps", "偏置主导步数 Var/Bias²"),
    ("signed_bias_mean", "向零收缩偏置 E[sign(R)·Δ]"),
    ("signed_bias_rmse_ratio", "向零偏置/RMSE"),
    ("signed_bias_t_stat", "向零偏置 t值"),
    ("signed_bias_crit_steps", "向零偏置主导步数"),
    ("scale_bias", "投影比例偏差 β_scale(α-1)"),
    ("signed_rel_bias", "对齐相对偏置"),
    ("sign_flip_pct", "严格异号率(%)"),
    ("zeroed_pct", "置零率(%)"),
    ("same_sign_amplified_pct", "同号放大率(%)"),
    ("same_sign_shrunk_pct", "同号缩小率(%)"),
    ("same_sign_equal_pct", "同号相等率(%)"),
    ("n_ref_zero_nonzero_out", "R=0且Y≠0数"),
    ("cosine_angle_deg", "全局夹角误差(°)"),
]

SIM_GLOBAL_COLS.extend(SIM_AUDIT_COLS)
SIM_GLOBAL_COLS.extend((key, key) for key in B200_DIAG_FIELDS)

SIM_BINNED_COLS = [
    ("rank", "Rank"),
    ("zero_block_scale_mode", "全零块编码"),
    *SIM_AUDIT_COLS,
    ("step_num", "步数(Step)"),
    ("layer", "层"),
    ("module", "模块"),
    ("expert", "专家ID"),
    ("case", "计算用例"),
    ("scheme", "方案"),
    ("reference_dtype", "参考精度"),
    ("width_label", "对阶位宽"),
    ("role", "角色"),
    ("bin_index", "分段序号"),
    ("bin_label", "绝对值分段(|R0|)"),
    ("n_bin", "段内元素数"),
    ("element_pct", "元素占比(%)"),
    ("err_mean", "段内MAE"),
    ("rel_mean", "段内MERE"),
    ("err_rmse", "段内RMSE"),
    ("global_mae_share_pct", "占全局MAE比(%)"),
    ("global_mere_share_pct", "占全局MERE比(%)"),
    ("bias_mean", "段内 E[Δ]"),
    ("bias_rmse_ratio", "段内 E[Δ]/RMSE"),
    ("bias_t_stat", "段内 E[Δ] t值"),
    ("signed_bias_mean", "段内向零偏置 E[sign(R)·Δ]"),
    ("signed_bias_rmse_ratio", "段内向零偏置/RMSE"),
    ("signed_rel_bias", "段内对齐相对偏置"),
    ("scale_bias", "段内比例偏差 β_scale"),
    ("sign_flip_pct", "段内严格异号率(%)"),
    ("zeroed_pct", "段内置零率(%)"),
    ("same_sign_amplified_pct", "段内同号放大率(%)"),
    ("same_sign_shrunk_pct", "段内同号缩小率(%)"),
    ("same_sign_equal_pct", "段内同号相等率(%)"),
    ("n_ref_zero_nonzero_out", "段内R=0且Y≠0数"),
]


def _step_to_int(step_name: str) -> int:
    m = re.search(r"(\d+)", step_name)
    return int(m.group(1)) if m else -1


def _parse_optional_bool(val: str | None) -> bool | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    raise ValueError(f"布尔参数无效：{val!r}")


def _parse_a6_widths(raw):
    fields = [x.strip().lower() for x in raw.split(",")]
    if len(fields) != 3 or any(x != "exact" and (not x.isdecimal() or int(x) > 40) for x in fields):
        raise argparse.ArgumentTypeError("A6 须指定三项位宽，每项为 0..40 或 exact")
    return tuple(None if x == "exact" else int(x) for x in fields)


def _apply_cli_arch_overrides(scheme_configs: dict, args) -> dict:
    """将 CLI 消融开关统一应用到 sim 与 rank_accum 的方案配置中。"""
    b200_zalign = _parse_optional_bool(getattr(args, "b200_zero_in_align", None))
    b200_rnd = getattr(args, "b200_fp32_rounding", None)
    a5_zintra = _parse_optional_bool(getattr(args, "a5_zero_in_intra", None))
    a5_zgroup = _parse_optional_bool(getattr(args, "a5_zero_in_group", None))
    a5_offset = getattr(args, "a5_c_base_exp_offset", None)
    out = {}
    for key, cfg in scheme_configs.items():
        arch = cfg.architecture
        if arch.scheme == "b200_mxfp8":
            if b200_zalign is not None:
                arch = replace(arch, zero_participates_in_alignment=b200_zalign)
            if b200_rnd is not None:
                arch = replace(arch, fp32_rounding=b200_rnd)
        elif arch.scheme == "a6_mxfp8":
            opts = {}
            for flag, field in (
                ("a6_zero_in_group", "zero_participates_in_group_alignment"),
                ("a6_bypass_c_when_partial_zero", "bypass_c_when_partial_zero"),
                ("a6_include_zero_in_c_alignment", "include_zero_in_c_alignment"),
            ):
                value = _parse_optional_bool(getattr(args, flag, None))
                if value is not None:
                    opts[field] = value
            if getattr(args, "a6_c_rounding", None) is not None:
                opts["c_rounding"] = args.a6_c_rounding
            if getattr(args, "a6_widths", None) is not None:
                opts.update(zip(("intra_frac_bits", "inter_frac_bits", "c_align_frac_bits"), args.a6_widths))
                cfg = replace(cfg, a6_candidates=(args.a6_widths,))
            arch = replace(arch, **opts)
        elif arch.scheme in ("a5_mxfp8", "deepseek_v3_a5"):
            if a5_offset is not None:
                arch = replace(arch, c_base_exp_offset=a5_offset)
            if a5_zintra is not None:
                arch = replace(arch, zero_participates_in_intra_alignment=a5_zintra)
            if a5_zgroup is not None:
                arch = replace(arch, zero_participates_in_group_alignment=a5_zgroup)
        out[key] = replace(cfg, architecture=arch)
    return out


def _runner_scheme_configs(args, ref_dtype, zmode):
    """sim 与 rank_accum 共用方案选择，防止多方案运行时静默跳过未注册的架构。"""
    configs = build_scheme_configs(
        file_inputs=True, reference_dtype=ref_dtype, zero_block_scale_mode=zmode,
        writeback_format=getattr(args, "writeback_format", "none"),
        b200_zero_diagnostics=getattr(args, "b200_zero_diagnostics", False),
    )
    if args.schemes != "all":
        wanted = {s.strip() for s in args.schemes.split(",") if s.strip()}
        known = set(configs) | {cfg.architecture.scheme for cfg in configs.values()}
        if not wanted or wanted - known:
            raise ValueError(f"未匹配到方案 {sorted(wanted - known)}，可选：{sorted(known)}")
        configs = {key: cfg for key, cfg in configs.items()
                   if key in wanted or cfg.architecture.scheme in wanted}
    return _apply_cli_arch_overrides(configs, args)


def _write_sim_reports(output_root: Path, all_global: list[dict], all_binned: list[dict]) -> None:
    write_csv(output_root / "dsv41_steps_unbiasedness_summary.csv", all_global)
    write_csv(output_root / "dsv41_steps_unbiasedness_binned.csv", all_binned)

    # 默认只将 candidate + quant_only（避免冗余 baseline 过多，保留在 CSV 里）或全量写入中文 XLSX
    pure_g = [r for r in all_global if r.get("scope") == "pure" and r.get("role") == "candidate"]
    e2e_g = [r for r in all_global if r.get("scope") == "e2e" and r.get("role") == "candidate"]
    pure_b = [r for r in all_binned if r.get("scope") == "pure" and r.get("role") == "candidate"]
    e2e_b = [r for r in all_binned if r.get("scope") == "e2e" and r.get("role") == "candidate"]

    def _pack(rows, col_spec):
        headers = [zh for _, zh in col_spec]
        body = [[r.get(k) for k, _ in col_spec] for r in rows]
        return headers, body

    sheets = [
        ("跨步无偏性(纯计算)", *_pack(pure_g, SIM_GLOBAL_COLS)),
        ("跨步无偏性(端到端)", *_pack(e2e_g, SIM_GLOBAL_COLS)),
        ("跨步分段无偏性(纯计算)", *_pack(pure_b, SIM_BINNED_COLS)),
        ("跨步分段无偏性(端到端)", *_pack(e2e_b, SIM_BINNED_COLS)),
    ]
    write_simple_xlsx(output_root / "dsv41_steps_unbiasedness_report.xlsx", sheets)


# ============================================================
# 5. 模式 1：多步 h100_sim 仿真 (--mode sim)
# ============================================================


def _discover_dirs(parent: Path, prefix: str) -> tuple[str, ...]:
    if not parent.is_dir():
        return ()
    return tuple(sorted(p.name for p in parent.iterdir() if p.is_dir() and p.name.startswith(prefix)))


def _step_layers(root, step, ranks, selection):
    if selection == "all":
        return sorted({layer for rank in ranks for layer in _discover_dirs(root / step / rank, "layer_")})
    return tuple(x.strip() for x in selection.split(",") if x.strip())


def run_sim_mode(args) -> None:
    bf16_root = Path(args.bf16_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    ref_dtype = canonical_reference_dtype(getattr(args, "reference_dtype", DEFAULT_REFERENCE_DTYPE))
    zmode = getattr(args, "zero_block_scale_mode", "legacy_0x7f")

    avail_steps = _discover_dirs(bf16_root, "step_")
    steps = avail_steps if args.steps == "all" else tuple(s.strip() for s in args.steps.split(",") if s.strip())
    if not steps:
        raise RuntimeError(f"在 {bf16_root} 下未找到任何 step_* 目录")

    rank = args.rank
    modules = tuple(x.strip() for x in args.modules.split(",") if x.strip())
    selected_experts = None if args.experts == "all" else tuple(int(x.strip()) for x in args.experts.split(",") if x.strip())
    cases = tuple(x.strip() for x in args.cases.split(",") if x.strip())

    scheme_configs = _runner_scheme_configs(args, ref_dtype, zmode)

    print(
        f"[DSV4.1 多步无偏性仿真] bf16_root={bf16_root}\n"
        f"  steps={steps} | rank={rank} | layers={args.layers}\n"
        f"  modules={modules} | experts={'all' if selected_experts is None else selected_experts}\n"
        f"  schemes={list(scheme_configs)} | cases={cases} | ref={ref_dtype} | zero_blk={zmode}",
        flush=True,
    )

    all_global_rows = []
    all_binned_rows = []
    failed = []

    for step in steps:
        step_num = _step_to_int(step)
        for layer in _step_layers(bf16_root, step, (rank,), args.layers):
            for module in modules:
                mod_dir = bf16_root / step / rank / layer / module
                if not mod_dir.is_dir():
                    print(f"[跳过不存在目录] {mod_dir}", flush=True)
                    continue
                try:
                    batches = load_module_batches(
                        mod_dir,
                        step=step,
                        rank=rank,
                        layer=layer,
                        module=module,
                        cases=cases,
                        selected_experts=selected_experts,
                    )
                except Exception:
                    failed.append(f"{step}/{layer}/{module}:load")
                    traceback.print_exc()
                    continue

                for tag, expert_id, input_batch in batches:
                    workload_dir = output_root / step / rank / layer / safe_key(tag)
                    dataset_results = {}
                    print(f"\n=== [{step} | {layer} | {tag}] ===", flush=True)
                    for scheme_key, cfg in scheme_configs.items():
                        scheme_cfg = replace(
                            cfg,
                            cases=cases,
                            output_root=workload_dir / scheme_key,
                            make_plot=False,
                            save_outputs_npz=False,
                            save_input_snapshots=False,
                            save_results=not args.no_save_per_run,
                        )
                        try:
                            res = run_experiment(scheme_cfg, input_batch=input_batch)
                            dataset_results[scheme_key] = res
                            prefix_meta = {
                                "step_num": step_num,
                                "step": step,
                                "rank": rank,
                                "layer": layer,
                                "module": module,
                                "expert": "" if expert_id is None else expert_id,
                                "workload_id": f"{step}/{layer}/{tag}",
                            }
                            for r in res["unbiasedness"]:
                                all_global_rows.append({**prefix_meta, **r})
                            for r in res["unbiasedness_binned"]:
                                all_binned_rows.append({**prefix_meta, **r})
                        except Exception:
                            failed.append(f"{step}/{layer}/{tag}/{scheme_key}")
                            traceback.print_exc()

                    if (not args.no_save_per_run) and len(dataset_results) > 1:
                        write_scheme_comparison(dataset_results, workload_dir / "scheme_comparison.csv")
                    # 每完成一个 workload 即增量刷盘汇总表，防止中途中断丢结果
                    _write_sim_reports(output_root, all_global_rows, all_binned_rows)

    if failed:
        raise RuntimeError(f"以下任务失败：{', '.join(failed)}")
    if not all_global_rows:
        raise RuntimeError("sim 未匹配到可计算的输入，请检查 step、rank、层、模块和专家选择")
    print(
        f"\n完成！跨步无偏性总表已保存至：\n"
        f"  - {output_root / 'dsv41_steps_unbiasedness_summary.csv'}\n"
        f"  - {output_root / 'dsv41_steps_unbiasedness_binned.csv'}\n"
        f"  - {output_root / 'dsv41_steps_unbiasedness_report.xlsx'}",
        flush=True,
    )


# ============================================================
# 6. 模式 2：真机轨迹 mxfp8 vs bf16 跨步无偏性对比 (--mode real_traj)
# ============================================================

TRAJ_GLOBAL_COLS = [
    ("writeback_format", "统计前写回"),
    ("step_num", "步数(Step)"),
    ("step", "步目录"),
    ("layer", "层"),
    ("module", "模块"),
    ("tensor_name", "张量"),
    ("record_role", "角色"),
    ("align_mode", "对齐模式"),
    ("mxfp8_shape", "MXFP8形状"),
    ("bf16_shape", "BF16形状"),
    ("err_mean", "MAE"),
    ("rel_mean", "MERE"),
    ("err_rmse", "RMSE"),
    ("nrmse_rms", "NRMSE(RMS)"),
    ("bias_mean", "均值偏置 E[Δ]"),
    ("bias_rmse_ratio", "偏置噪声比 E[Δ]/RMSE"),
    ("bias_t_stat", "均值偏置 t值"),
    ("signed_bias_mean", "向零收缩偏置 E[sign(R)·Δ]"),
    ("signed_bias_rmse_ratio", "向零偏置/RMSE"),
    ("signed_bias_t_stat", "向零偏置 t值"),
    ("scale_bias", "投影比例偏差 β_scale(α-1)"),
    ("signed_rel_bias", "对齐相对偏置"),
    ("sign_flip_pct", "严格异号率(%)"),
    ("zeroed_pct", "置零率(%)"),
    ("same_sign_amplified_pct", "同号放大率(%)"),
    ("same_sign_shrunk_pct", "同号缩小率(%)"),
    ("same_sign_equal_pct", "同号相等率(%)"),
    ("n_ref_zero_nonzero_out", "R=0且Y≠0数"),
    ("cosine_angle_deg", "全局夹角误差(°)"),
    ("dist_mean_diff", "分布均值差 E[MX]-E[BF]"),
    ("dist_abs_mean_rel_diff", "幅值均值相对差"),
    ("dist_rms_rel_diff", "RMS相对差"),
    ("channel_mean_drift_rms", "通道均值漂移RMS"),
]


def _distribution_shift_stats(mx_np: np.ndarray, bf_np: np.ndarray) -> dict:
    """当 MoE 路由在后期分叉导致 token 数不同步时，计算分布级与输出通道级无偏性统计。"""
    mx = np.asarray(mx_np, dtype=np.float64)
    bf = np.asarray(bf_np, dtype=np.float64)
    mean_diff = float(mx.mean() - bf.mean())
    bf_abs_mean = float(np.abs(bf).mean())
    mx_abs_mean = float(np.abs(mx).mean())
    abs_rel = float((mx_abs_mean - bf_abs_mean) / bf_abs_mean) if bf_abs_mean > 0.0 else None
    bf_rms = float(np.sqrt(np.mean(bf * bf)))
    mx_rms = float(np.sqrt(np.mean(mx * mx)))
    rms_rel = float((mx_rms - bf_rms) / bf_rms) if bf_rms > 0.0 else None
    ch_drift = None
    if mx.ndim == 2 and bf.ndim == 2 and mx.shape[1] == bf.shape[1]:
        ch_diff = mx.mean(axis=0) - bf.mean(axis=0)
        ch_drift = float(np.sqrt(np.mean(ch_diff * ch_diff)))
    return {
        "dist_mean_diff": mean_diff,
        "dist_abs_mean_rel_diff": abs_rel,
        "dist_rms_rel_diff": rms_rel,
        "channel_mean_drift_rms": ch_drift,
    }


def run_real_traj_mode(args) -> None:
    bf16_root = Path(args.bf16_root).expanduser().resolve()
    mxfp8_root = Path(args.mxfp8_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    avail_steps = _discover_dirs(mxfp8_root, "step_")
    steps = avail_steps if args.steps == "all" else tuple(s.strip() for s in args.steps.split(",") if s.strip())
    rank = args.rank
    wb = getattr(args, 'writeback_format', 'none')
    modules = tuple(x.strip() for x in args.modules.split(",") if x.strip())

    tensor_specs = (
        ("weights", "weights.pt", ("forward",)),
        ("activation", "activation.pt", ("forward",)),
        ("activation_grad", "activation_grad.pt", ("dgrad", "wgrad")),
    )

    global_rows = []
    binned_rows = []

    print(
        f"[DSV4.1 真机轨迹对比 mxfp8 vs bf16] steps={steps} | layers={args.layers} | modules={modules}",
        flush=True,
    )

    for step in steps:
        step_num = _step_to_int(step)
        for layer in _step_layers(mxfp8_root, step, (rank,), args.layers):
            for module in modules:
                bf_dir = bf16_root / step / rank / layer / module
                mx_dir = mxfp8_root / step / rank / layer / module
                if not (bf_dir.is_dir() and mx_dir.is_dir()):
                    continue
                for tname, fname, roles in tensor_specs:
                    bf_p, mx_p = bf_dir / fname, mx_dir / fname
                    if not (bf_p.is_file() and mx_p.is_file()):
                        continue
                    _, bf_meta, bf_recs = load_pt_records(bf_p)
                    _, mx_meta, mx_recs = load_pt_records(mx_p)
                    bf_rec = select_record(bf_recs, roles)
                    mx_rec = select_record(mx_recs, roles)
                    if bf_rec is None or mx_rec is None:
                        continue
                    bf_np = _to_fp32_numpy(decode_record(bf_rec, bf_meta), str(bf_p))
                    mx_np = _to_fp32_numpy(decode_record(mx_rec, mx_meta), str(mx_p))

                    # 裁去 MoE capacity padding 尾部
                    bf_ends = extract_group_ends(bf_rec)
                    mx_ends = extract_group_ends(mx_rec)
                    if bf_ends and bf_np.ndim == 2 and int(bf_ends[-1]) > 0:
                        bf_np = bf_np[: int(bf_ends[-1])]
                    if mx_ends and mx_np.ndim == 2 and int(mx_ends[-1]) > 0:
                        mx_np = mx_np[: int(mx_ends[-1])]

                    # 权重如果转置存储则对齐
                    if bf_np.ndim == 2 and mx_np.ndim == 2 and bf_np.shape != mx_np.shape and bf_np.T.shape == mx_np.shape:
                        mx_np = np.ascontiguousarray(mx_np.T)

                    same_routing = (bf_ends == mx_ends) if (bf_ends is not None or mx_ends is not None) else True
                    dist_stats = _distribution_shift_stats(apply_writeback(mx_np, wb), apply_writeback(bf_np, wb))
                    base_info = {
                        "writeback_format": wb,
                        "step_num": step_num,
                        "step": step,
                        "layer": layer,
                        "module": module,
                        "tensor_name": tname,
                        "record_role": mx_rec.get("consumer_role"),
                        "mxfp8_shape": str(list(mx_np.shape)),
                        "bf16_shape": str(list(bf_np.shape)),
                        **dist_stats,
                    }

                    if mx_np.shape == bf_np.shape and (tname == "weights" or same_routing):
                        ctx = MetricContext(
                            bf_np,
                            case=f"{step}/{layer}/{module}/{tname}",
                            reference_kind="bf16_trajectory_tensor",
                            writeback_format=wb,
                            bin_reference=bf_np,
                            bin_reference_kind="bf16_trajectory_tensor",
                            bin_mode=DEFAULT_BIN_MODE,
                            bin_quantile_edges=DEFAULT_QUANTILE_EDGES,
                            bin_rms_ratio_edges=DEFAULT_RMS_RATIO_EDGES,
                        )
                        m = ctx.evaluate_report_metrics(mx_np)
                        b_list = ctx.evaluate_binned(mx_np)
                        global_rows.append({
                            **base_info,
                            "align_mode": "elementwise_exact",
                            "err_mean": m["err_mean"],
                            "rel_mean": m["rel_mean"],
                            "err_rmse": m["err_rmse"],
                            "nrmse_rms": m["nrmse_rms"],
                            **{k: m.get(k) for k in UNBIASEDNESS_METRICS},
                        })
                        for b in b_list:
                            binned_rows.append({
                                "writeback_format": wb,
                                "step_num": step_num,
                                "step": step,
                                "layer": layer,
                                "module": module,
                                "tensor_name": tname,
                                "bin_index": b["bin_index"],
                                "bin_label": b["bin_label"],
                                "n_bin": b["n_bin"],
                                "element_pct": b["element_pct"],
                                "err_mean": b["err_mean"],
                                "rel_mean": b["rel_mean"],
                                "err_rmse": b["err_rmse"],
                                **{k: b.get(k) for k in BINNED_UNBIASEDNESS_METRICS},
                            })
                    else:
                        global_rows.append({
                            **base_info,
                            "align_mode": "distribution_only_routing_diverged",
                            "err_mean": None,
                            "rel_mean": None,
                            "err_rmse": None,
                            "nrmse_rms": None,
                            **{k: None for k in UNBIASEDNESS_METRICS},
                        })
                print(f"  [完成] {step}/{layer}/{module}", flush=True)

    write_csv(output_root / "dsv41_real_traj_unbiasedness.csv", global_rows)
    write_csv(output_root / "dsv41_real_traj_unbiasedness_binned.csv", binned_rows)
    traj_bin_cols = [
        ("step_num", "步数(Step)"), ("layer", "层"), ("module", "模块"), ("tensor_name", "张量"),
        ("bin_index", "分段序号"), ("bin_label", "绝对值分段(|BF16|)"), ("n_bin", "元素数"),
        ("err_mean", "段内MAE"), ("rel_mean", "段内MERE"),
        ("bias_mean", "段内 E[Δ]"), ("bias_rmse_ratio", "段内 E[Δ]/RMSE"),
        ("signed_bias_mean", "段内向零偏置"), ("signed_rel_bias", "段内对齐相对偏置"),
        ("scale_bias", "段内比例偏差 β_scale"), ("sign_flip_pct", "段内严格异号率(%)"),
        ("zeroed_pct", "段内置零率(%)"), ("same_sign_amplified_pct", "段内同号放大率(%)"),
        ("same_sign_shrunk_pct", "段内同号缩小率(%)"), ("same_sign_equal_pct", "段内同号相等率(%)"),
        ("n_ref_zero_nonzero_out", "段内R=0且Y≠0数"),
    ]
    write_simple_xlsx(
        output_root / "dsv41_real_traj_unbiasedness_report.xlsx",
        [
            ("真机轨迹无偏性(mxfp8 vs bf16)", [zh for _, zh in TRAJ_GLOBAL_COLS], [[r.get(k) for k, _ in TRAJ_GLOBAL_COLS] for r in global_rows]),
            ("真机轨迹分段无偏性", [zh for _, zh in traj_bin_cols], [[r.get(k) for k, _ in traj_bin_cols] for r in binned_rows]),
        ],
    )
    print(f"真机轨迹对比已保存至 {output_root / 'dsv41_real_traj_unbiasedness_report.xlsx'}", flush=True)


# ============================================================
# 7. 模式 3：多 Rank dA*A 内存流式累加 1/sqrt(R) 检验 (--mode rank_accum)
# ============================================================


def _update_rank_audit(state, rank, X, Y, case_meta, prepared, diagnostics):
    """更新一个方案的前缀统计。只保留计数、rank 列表和流式摘要。"""
    ranks = state.setdefault("ranks", [])
    ranks.append(rank)
    result = {"ranks_accum": tuple(ranks)}
    for name, matrix in (("X", X), ("Y", Y)):
        key = name.lower() + "_sha256"
        digest = (case_meta.get(name) or {}).get("hash") or array_hash(matrix)
        result["rank_" + key] = digest
        # 单 rank 与 sim 共用原始哈希，多 rank 按顺序纳入 rank、形状与哈希。
        stream = state.setdefault(key, hashlib.sha256())
        record = json.dumps([rank, matrix.shape, digest], separators=(",", ":")) + "\n"
        stream.update(record.encode("utf-8"))
        result[key] = digest if len(ranks) == 1 else stream.hexdigest()

    totals = state.setdefault("totals", {})
    for side in ("left", "right"):
        prefix = side + "_zero_block_"
        if prepared.get(prefix + "total") is None:
            result[prefix + "pct"] = None
            continue
        for key in (prefix + "count", prefix + "total"):
            totals[key] = totals.get(key, 0) + prepared[key]
        result[prefix + "pct"] = 100.0 * totals[prefix + "count"] / totals[prefix + "total"]

    if diagnostics:
        for key in B200_DIAG_COUNTS:
            totals[key] = totals.get(key, 0) + diagnostics[key]
        prefix = "zero_prod_raised_common_e_"
        key = prefix + "max_delta"
        totals[key] = max(totals.get(key, 0), diagnostics[key])
        count = totals[prefix + "count"]
        result[prefix + "mean_delta"] = totals[prefix + "sum_delta"] / count if count else 0.0
    return {**result, **totals}


def run_rank_accum_mode(args) -> None:
    """对同一步多个 rank 的 dA*A（权重梯度，形状跨 rank 严格一致）做流式累加，检验无偏 1/sqrt(R) 衰减。"""
    from mxfp8_c_accel import set_accel_options

    bf16_root = Path(args.bf16_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    ref_dtype = canonical_reference_dtype(getattr(args, "reference_dtype", DEFAULT_REFERENCE_DTYPE))
    zmode = getattr(args, "zero_block_scale_mode", "legacy_0x7f")

    avail_steps = _discover_dirs(bf16_root, "step_")
    steps = avail_steps if args.steps == "all" else tuple(s.strip() for s in args.steps.split(",") if s.strip())
    modules = tuple(x.strip() for x in args.modules.split(",") if x.strip())
    selected_experts = None if args.experts == "all" else tuple(int(x.strip()) for x in args.experts.split(",") if x.strip())

    scheme_configs = _runner_scheme_configs(args, ref_dtype, zmode)

    first_cfg = next(iter(scheme_configs.values()))
    set_accel_options(enabled=first_cfg.use_c_accel, num_threads=first_cfg.cpu_threads)

    rows = []
    for step in steps:
        ranks = _discover_dirs(bf16_root / step, "rank_")
        if not ranks:
            print(f"[提示] {step} 下未发现 rank_* 目录，跳过", flush=True)
            continue
        if len(ranks) == 1:
            print(f"[提示] {step} 下仅有单 rank {ranks}，将仅输出 1-rank 基准行（与 sim 模式同口径）", flush=True)
        for layer in _step_layers(bf16_root, step, ranks, args.layers):
            for module in modules:
                # 每个专家和方案独立累计，两个参考共用同一份输出和审计信息。
                acc_state = {}
                for r_idx, rank in enumerate(ranks, start=1):
                    mod_dir = bf16_root / step / rank / layer / module
                    if not mod_dir.is_dir():
                        continue
                    batches = load_module_batches(
                        mod_dir,
                        step=step,
                        rank=rank,
                        layer=layer,
                        module=module,
                        cases=("dA*A",),
                        selected_experts=selected_experts,
                    )
                    for tag, expert_id, batch in batches:
                        _, X, Y = batch.pairs(("dA*A",))[0]
                        c_meta = (batch.metadata.get("cases") or {}).get("dA*A", {})
                        for scheme_key, cfg in scheme_configs.items():
                            arch = cfg.architecture
                            fp8_fmt = cfg.case_fp8_formats["dA*A"]
                            prepared = _prepare_case_operands(
                                "dA*A", X, Y, arch, fp8_fmt, reference_dtype=ref_dtype
                            )
                            R_pure, R0 = compute_reference_pair(prepared, X, Y, reference_dtype=ref_dtype)
                            prepared.pop("X_dq", None)
                            prepared.pop("Y_dq", None)
                            out_val, _ = _simulate_for_scheme(prepared, arch, fp8_fmt)
                            diagnostics = b200_diagnostics(prepared, arch, fp8_fmt, cfg.b200_zero_diagnostics)
                            st_key = (tag, scheme_key)
                            if st_key not in acc_state:
                                acc_state[st_key] = {
                                    key: np.zeros_like(R0, dtype=np.float64)
                                    for key in ("out", "pure", "e2e")
                                }
                            st = acc_state[st_key]
                            if st["out"].shape != R0.shape or out_val.shape != R0.shape or R_pure.shape != R0.shape:
                                raise ValueError(f"{step}/{layer}/{tag}/{rank} 跨 rank 输出形状不一致")
                            audit = _update_rank_audit(st, rank, X, Y, c_meta, prepared, diagnostics)
                            k_cnt = len(st["ranks"])
                            # 每个 rank 独立写回后再用 FP64 累加，均值不重复舍入。
                            st["out"] += apply_writeback(out_val, cfg.writeback_format)
                            avg_out = st["out"] / k_cnt
                            for scope, ref in (("pure", R_pure), ("e2e", R0)):
                                st[scope] += apply_writeback(ref, cfg.writeback_format)
                                avg_ref = st[scope] / k_cnt
                                delta = avg_out - avg_ref
                                rmse = float(np.sqrt(np.mean(delta * delta)))
                                rmse1 = st.setdefault("rmse1_" + scope, rmse)
                                ub = compute_unbiasedness_stats(avg_out, avg_ref)
                                ideal_decay = 1.0 / math.sqrt(k_cnt)
                                actual_decay = (rmse / rmse1) if rmse1 > 0.0 else None
                                rows.append({
                                    "step": step,
                                    "layer": layer,
                                    "module": module,
                                    "expert": "" if expert_id is None else expert_id,
                                    "scheme": scheme_key,
                                    "scope": scope,
                                    "reference_dtype": ref_dtype,
                                    "writeback_format": cfg.writeback_format,
                                    "writeback_dtype": "fp64_restored_from_fp22" if arch.scheme == "h100_tensor_fp8" else "fp32",
                                    "input_dtype": prepared["input_dtype"],
                                    "dequant_dtype": ref_dtype,
                                    "fp8_format": fp8_fmt,
                                    "width_label": arch.width_label(),
                                    **architecture_metadata(arch),
                                    **audit,
                                    "n_ranks_accum": k_cnt,
                                    "rank_added": rank,
                                    "avg_rmse": rmse,
                                    "decay_vs_rank1": actual_decay,
                                    "ideal_1_over_sqrt_r": ideal_decay,
                                    "excess_over_ideal_ratio": (actual_decay / ideal_decay) if actual_decay is not None else None,
                                    **ub,
                                })
                    print(f"  [rank_accum] {step}/{layer}/{module} 已累计 {r_idx}/{len(ranks)} ({rank})", flush=True)

    if not rows:
        raise RuntimeError("rank_accum 未匹配到可计算的输入，请检查 step、rank、层、模块和专家选择")
    write_csv(output_root / "dsv41_rank_accum_unbiasedness.csv", rows)
    print(f"多 Rank 流式累加结果已保存至 {output_root / 'dsv41_rank_accum_unbiasedness.csv'}", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="DeepSeek-V4.1 多步 .pt 仿真与无偏性分析")
    p.add_argument("--mode", choices=("sim", "real_traj", "rank_accum"), default="sim",
                   help="运行模式：sim(六方案跨步仿真) / real_traj(真机mxfp8 vs bf16对比) / rank_accum(多rank流式累加)")
    p.add_argument("--bf16-root", default=str(DEFAULT_BF16_ROOT), help="bf16/module_dump 路径")
    p.add_argument("--mxfp8-root", default=str(DEFAULT_MXFP8_ROOT), help="mxfp8/module_dump 路径（real_traj 模式用）")
    p.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT), help="结果输出根目录")
    p.add_argument("--steps", default=",".join(DEFAULT_STEPS), help="步列表（逗号分隔或 all）")
    p.add_argument("--rank", default=DEFAULT_RANK, help="使用的 rank（默认 rank_0）")
    p.add_argument("--layers", default=",".join(DEFAULT_LAYERS), help="层列表（逗号分隔或 all，默认代表4层）")
    p.add_argument("--modules", default=",".join(DEFAULT_MODULES), help="模块列表（逗号分隔）")
    p.add_argument("--experts", default=",".join(str(x) for x in DEFAULT_EXPERTS), help="MoE 专家索引（逗号分隔或 all，默认 0）")
    p.add_argument("--cases", default=",".join(DEFAULT_CASES), help="计算用例（默认 A*W,W*dA,dA*A）")
    p.add_argument("--schemes", default="all", help="方案列表（逗号分隔或 all，例如 a5_mxfp8,a6_mxfp8,b200_mxfp8）")
    p.add_argument("--reference-dtype", choices=("fp64", "fp32"), default=DEFAULT_REFERENCE_DTYPE,
                   help="参考矩阵乘与反量化精度：fp64（默认高精度参考）或 fp32（旧复现口径）")
    p.add_argument("--writeback-format", choices=WRITEBACK_FORMATS, default="none",
                   help="统计前对参考和输出使用相同写回方式，bf16 为直接 RNE，fp32_then_bf16 为两次舍入")
    p.add_argument("--b200-zero-diagnostics", action="store_true",
                   help="对 B200 有限位宽候选额外回放零乘积对阶事件，仿真耗时会增加")
    p.add_argument("--a5-c-base-exp-offset", type=int, default=None, metavar="[-32,32]",
                   help="覆盖 A5 的 C 基准指数偏移，默认按 C 舍入模式确定")
    p.add_argument("--zero-block-scale-mode", choices=("legacy_0x7f", "nvidia_0x00"), default="legacy_0x7f",
                   help="MXFP8 全零块 E8M0 scale 编码：legacy_0x7f（默认 0x7F）或 nvidia_0x00（按 amax=0 编为 0x00）")
    p.add_argument("--b200-zero-in-align", choices=("true", "false"), default=None,
                   help="覆盖 B200 零乘积是否参与选阶（不填则沿用默认配置）")
    p.add_argument("--b200-fp32-rounding", choices=("rne", "rz"), default=None,
                   help="覆盖 B200 每块 FP32 舍入模式（不填则沿用默认 rne）")
    p.add_argument("--a6-widths", type=_parse_a6_widths, metavar="I,G,C",
                   help="A6 组内、组间、加 C 小数位，如 16,24,27 或 exact,24,27")
    p.add_argument("--a6-zero-in-group", choices=("true", "false"), help="A6 零值参与组内及四轮选阶")
    p.add_argument("--a6-bypass-c-when-partial-zero", choices=("true", "false"), help="A6 零 partial 旁路")
    p.add_argument("--a6-include-zero-in-c-alignment", choices=("true", "false"), help="A6 加 C 时零值参与选阶")
    p.add_argument("--a6-c-rounding", choices=("align_rtz_then_rne", "align_then_rne", "single_rne"))
    p.add_argument("--a5-zero-in-intra", choices=("true", "false"), default=None,
                   help="覆盖 A5 组内零乘积是否参与选阶（不填则沿用默认配置）")
    p.add_argument("--a5-zero-in-group", choices=("true", "false"), default=None,
                   help="覆盖 A5 组间零和组是否参与选阶（不填则沿用默认配置）")
    p.add_argument("--no-save-per-run", action="store_true", help="不保存单次子目录产物，只写跨步总表（极致省盘）")
    return p.parse_args(argv)


def main():
    args = parse_args()
    if args.mode == "sim":
        run_sim_mode(args)
    elif args.mode == "real_traj":
        run_real_traj_mode(args)
    else:
        run_rank_accum_mode(args)


if __name__ == "__main__":
    main()
