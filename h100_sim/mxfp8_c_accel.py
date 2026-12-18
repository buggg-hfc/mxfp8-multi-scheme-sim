# -*- coding: utf-8 -*-
"""v6: C99 + OpenMP 逐 bit 精确加速封装（自动用系统 gcc 编译并通过 ctypes 加载）。

特性：
  - 严格采用 -std=c99 -O3 -fno-fast-math -ffp-contract=off -fopenmp，兼容 GCC 5.4+ 与 Python 3.8+。
  - 仅在输出坐标 (m, n) 上 OpenMP 并行，每格沿 K 维累加顺序与原 Python/NumPy 完全一致。
  - 极端大指数跨度（>125 bit）自动置位 fallback 标志，仅对该坐标回退原 Python 任意精度整数路径。
  - 首次加载自动执行六套方案微型逐 bit 自检（uint32 / uint64），差 1 bit 立即报错；无 gcc 时自动回退纯 Python。
"""
from __future__ import annotations

import ctypes
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import threading
import numpy as np

from mxfp8_quant import FP8_UNIT_EXPONENTS, decode_e8m0_exponents, tile_scales_to_fp32
from mxfp8_unified_numeric import INPUT_LUTS

_C_LUTS = {
    fmt: (
        np.ascontiguousarray(m3, dtype=np.int8),
        np.ascontiguousarray(exp, dtype=np.int8),
        np.ascontiguousarray(units, dtype=np.int64),
    )
    for fmt, (m3, exp, units) in INPUT_LUTS.items()
}

_LOCK = threading.Lock()
_LIB = None
_LIB_TRIED = False
_LIB_OPENMP = False
_LIB_ERROR = None
_SELF_TEST_DONE = False

_ACCEL_ENABLED = True
_ACCEL_THREADS = None  # None -> os.cpu_count()

_I8_P = ctypes.POINTER(ctypes.c_int8)
_I16_P = ctypes.POINTER(ctypes.c_int16)
_I64_P = ctypes.POINTER(ctypes.c_int64)
_U8_P = ctypes.POINTER(ctypes.c_uint8)
_U32_P = ctypes.POINTER(ctypes.c_uint32)
_F32_P = ctypes.POINTER(ctypes.c_float)


def set_accel_options(*, enabled=None, num_threads=None):
    """配置全局 C/OpenMP 加速开关与线程数（num_threads=None 表示自动使用全部 CPU 核心）。"""
    global _ACCEL_ENABLED, _ACCEL_THREADS
    if enabled is not None:
        _ACCEL_ENABLED = bool(enabled)
    if num_threads is not None:
        if isinstance(num_threads, bool) or not isinstance(num_threads, int) or num_threads <= 0:
            raise ValueError(f"num_threads 须为正整数或 None，实际为 {num_threads!r}")
        _ACCEL_THREADS = num_threads


def get_accel_enabled():
    return _ACCEL_ENABLED


def get_num_threads(override=None):
    if override is not None and override > 0:
        return int(override)
    if _ACCEL_THREADS is not None and _ACCEL_THREADS > 0:
        return int(_ACCEL_THREADS)
    return max(1, int(os.cpu_count() or 1))


def _configure_signatures(lib):
    lib.sim_h100_c.argtypes = [
        _I8_P, _I8_P, _I8_P, _I8_P, _I64_P, _I64_P,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _U32_P, _U8_P,
    ]
    lib.sim_h100_c.restype = ctypes.c_int

    lib.sim_deepseek_v3_c.argtypes = [
        _I8_P, _I8_P, _I8_P, _I8_P, _I64_P, _I64_P, _F32_P, _F32_P,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _F32_P, _U8_P,
    ]
    lib.sim_deepseek_v3_c.restype = ctypes.c_int

    lib.sim_deepseek_v3_a5_c.argtypes = [
        _I8_P, _I8_P, _I8_P, _I8_P, _I64_P, _I64_P, _F32_P, _F32_P,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _F32_P, _U8_P,
    ]
    lib.sim_deepseek_v3_a5_c.restype = ctypes.c_int

    lib.sim_a5_c.argtypes = [
        _I8_P, _I8_P, _I8_P, _I8_P, _I64_P, _I64_P, _I16_P, _I16_P,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _U32_P, _U8_P,
    ]
    lib.sim_a5_c.restype = ctypes.c_int

    lib.sim_a6_c.argtypes = [
        _I8_P, _I8_P, _I8_P, _I8_P, _I16_P, _I16_P,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        *([ctypes.c_int] * 8), _U32_P, _U8_P,
    ]
    lib.sim_a6_c.restype = ctypes.c_int

    lib.sim_b200_c.argtypes = [
        _I8_P, _I8_P, _I8_P, _I8_P, _I64_P, _I64_P, _I16_P, _I16_P,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        _U32_P, _U8_P,
    ]
    lib.sim_b200_c.restype = ctypes.c_int


def _compile_kernel(c_source: Path, cache_dir: Path, tag: str):
    gcc = shutil.which("gcc") or shutil.which("cc")
    if not gcc:
        return None, False, "未找到 gcc/cc 编译器"

    # 优先带 OpenMP 编译，若系统缺少 libgomp 则回退单线程 C 内核。
    attempts = [
        (True, [gcc, "-std=c99", "-O3", "-fno-fast-math", "-ffp-contract=off",
                "-fopenmp", "-shared", "-fPIC"]),
        (False, [gcc, "-std=c99", "-O3", "-fno-fast-math", "-ffp-contract=off",
                 "-shared", "-fPIC"]),
    ]
    last_err = ""
    for use_omp, base_cmd in attempts:
        suffix = "omp" if use_omp else "seq"
        so_path = cache_dir / f"_mxfp8_fast_kernel_{tag}_{suffix}.so"
        if so_path.is_file():
            try:
                lib = ctypes.CDLL(str(so_path))
                _configure_signatures(lib)
                return lib, use_omp, None
            except OSError:
                so_path.unlink(missing_ok=True)

        tmp_path = None
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            fd, tmp_name = tempfile.mkstemp(prefix=".mxfp8_kernel_", suffix=".so", dir=str(cache_dir))
            os.close(fd)
            tmp_path = Path(tmp_name)
            cmd = base_cmd + [str(c_source), "-o", str(tmp_path), "-lm"]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if proc.returncode != 0:
                last_err = proc.stderr.strip() or proc.stdout.strip()
                tmp_path.unlink(missing_ok=True)
                continue
            os.replace(str(tmp_path), str(so_path))
            tmp_path = None
            lib = ctypes.CDLL(str(so_path))
            _configure_signatures(lib)
            return lib, use_omp, None
        except OSError as exc:
            last_err = str(exc)
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
    return None, False, last_err or "编译失败"


def load_c_kernel(*, run_self_test=True):
    """返回已加载的 ctypes 库对象；若禁用或无法编译则返回 None。"""
    global _LIB, _LIB_TRIED, _LIB_OPENMP, _LIB_ERROR, _SELF_TEST_DONE
    if not _ACCEL_ENABLED:
        return None
    if _LIB_TRIED:
        return _LIB

    with _LOCK:
        if _LIB_TRIED:
            return _LIB
        _LIB_TRIED = True
        c_source = Path(__file__).resolve().with_name("mxfp8_fast_kernel.c")
        if not c_source.is_file():
            _LIB_ERROR = f"缺少内核源码：{c_source}"
            return None
        digest = hashlib.sha256(c_source.read_bytes()).hexdigest()[:12]
        arch = platform.machine().replace(" ", "_") or "unknown"
        tag = f"{digest}_{arch}"

        # 优先缓存在同目录；若只读则落到系统临时目录。
        candidate_dirs = [c_source.parent, Path(tempfile.gettempdir()) / "mxfp8_fast_kernel_cache"]
        for cache_dir in candidate_dirs:
            lib, use_omp, err = _compile_kernel(c_source, cache_dir, tag)
            if lib is not None:
                _LIB = lib
                _LIB_OPENMP = use_omp
                _LIB_ERROR = None
                break
            _LIB_ERROR = err

        if _LIB is None:
            print(f"[C/OpenMP 加速] 不可用（{_LIB_ERROR}），自动回退纯 Python/NumPy 模式", flush=True)
            return None

    if run_self_test and not _SELF_TEST_DONE:
        verify_c_kernel_bit_exact()
    return _LIB


def verify_c_kernel_bit_exact():
    """在含全零块、次正规、离群值与极小数的测试矩阵上，逐 bit 校验全部六套方案。"""
    global _SELF_TEST_DONE
    if _SELF_TEST_DONE or _LIB is None:
        return
    from mxfp8_quant import (
        quantize_bf16_to_fp8_tensor,
        quantize_bf16_to_fp8_tile,
        quantize_bf16_to_mxfp8,
    )
    from mxfp8_unified_arch_sim import (
        ArchConfig,
        _simulate_a5_matmul_py, _simulate_a6_matmul_py,
        _simulate_b200_matmul_py,
        _simulate_deepseek_v3_a5_matmul_py,
        _simulate_deepseek_v3_matmul_py,
        _simulate_matmul_py,
    )

    rng = np.random.default_rng(20261207)
    X = (rng.standard_normal((5, 128)) * 0.6).astype(np.float32)
    Y = (rng.standard_normal((128, 6)) * 0.5).astype(np.float32)
    # 注入全零块、空 16 项半组、超大离群值、极小数与负零边界
    X[1, 32:64] = 0.0
    X[3, 16:32] = 0.0
    Y[64:96, 2] = 0.0
    X[0, 3] = 250.0
    Y[3, 0] = -180.0
    X[2, :32] *= np.float32(1e-18)
    Y[:32, 3] *= np.float32(1e-12)

    # 1. H100 (E4M3/E5M2, P=13/None, rne/rz)
    for fmt in ("e4m3", "e5m2"):
        a, sa = quantize_bf16_to_fp8_tensor(X, fmt)
        b, sb = quantize_bf16_to_fp8_tensor(Y, fmt)
        for P, rnd in ((13, "rne"), (13, "rz"), (None, "rne")):
            cfg = ArchConfig(align_frac_bits=P, zero_participates_in_alignment=True,
                             include_zero_in_c_alignment=False, fp22_rounding=rnd, scheme="h100_tensor_fp8")
            py_o = _simulate_matmul_py(a, sa, b, sb, cfg, fp8_format=fmt, restore_scale=False)
            c_o = run_h100_c(a, sa, b, sb, cfg, fmt, restore_scale=False, num_threads=2)
            if not np.array_equal(py_o.view(np.uint32), c_o.view(np.uint32)):
                raise RuntimeError(f"C 内核自检失败：h100_tensor_fp8 fmt={fmt} P={P} rnd={rnd} 与 Python 位模式不一致")

    # 2. DeepSeek-V3 (fp32 / e8m0, P=13 / None) & DeepSeek-V3 A5 (fp32 / e8m0, default / exact / normalize)
    for sfmt in ("fp32", "e8m0"):
        a, sa = quantize_bf16_to_fp8_tile(X, 1, 128, fp8_format="e4m3", scale_format=sfmt)
        b, sb = quantize_bf16_to_fp8_tile(Y, 128, 6, fp8_format="e4m3", scale_format=sfmt)
        for P in (13, None):
            cfg = ArchConfig(align_frac_bits=P, zero_participates_in_alignment=True,
                             include_zero_in_c_alignment=False, fp22_rounding="rne",
                             scheme="deepseek_v3_fp8", scale_format=sfmt, tile_k=128)
            py_o = _simulate_deepseek_v3_matmul_py(a, sa, b, sb, 1, 6, cfg, fp8_format="e4m3")
            c_o = run_deepseek_v3_c(a, sa, b, sb, 1, 6, cfg, "e4m3", num_threads=2)
            if not np.array_equal(py_o.view(np.uint32), c_o.view(np.uint32)):
                raise RuntimeError(f"C 内核自检失败：deepseek_v3_fp8 sfmt={sfmt} P={P} 与 Python 位模式不一致")
        for cfg in (
            ArchConfig(scheme="deepseek_v3_a5", scale_format=sfmt, tile_k=128,
                       intra_frac_bits=18, inter_frac_bits=23, c_align_frac_bits=23,
                       group_alignment="preserve", c_rounding="align_rtz_then_rne",
                       include_zero_in_c_alignment=False),
            ArchConfig(scheme="deepseek_v3_a5", scale_format=sfmt, tile_k=128,
                       intra_frac_bits=18, inter_frac_bits=23, c_align_frac_bits=23,
                       zero_participates_in_intra_alignment=False, zero_participates_in_group_alignment=True,
                       include_zero_in_c_alignment=False),
            ArchConfig(scheme="deepseek_v3_a5", scale_format=sfmt, tile_k=128,
                       intra_frac_bits=None, inter_frac_bits=None, c_align_frac_bits=None,
                       c_rounding="single_rne", include_zero_in_c_alignment=False),
            ArchConfig(scheme="deepseek_v3_a5", scale_format=sfmt, tile_k=128,
                       intra_frac_bits=20, inter_frac_bits=24, c_align_frac_bits=25,
                       group_alignment="normalize", c_rounding="align_then_rne", c_base_exp_offset=0,
                       bypass_c_when_partial_zero=False, include_zero_in_c_alignment=True),
        ):
            py_o = _simulate_deepseek_v3_a5_matmul_py(a, sa, b, sb, 1, 6, cfg, fp8_format="e4m3")
            c_o = run_deepseek_v3_a5_c(a, sa, b, sb, 1, 6, cfg, "e4m3", num_threads=2)
            if not np.array_equal(py_o.view(np.uint32), c_o.view(np.uint32)):
                raise RuntimeError(
                    f"C 内核自检失败：deepseek_v3_a5 sfmt={sfmt} {cfg.width_label()} 与 Python 位模式不一致"
                )

    # 3. A5 MXFP8 (default, (False,True), exact, normalize, align_then_rne with offset 0 & -5)
    a3, sa3 = quantize_bf16_to_mxfp8(X, axis=1)
    b3, sb3 = quantize_bf16_to_mxfp8(Y, axis=0)
    for cfg in (
        ArchConfig(scheme="a5_mxfp8", scale_format="e8m0", intra_frac_bits=18, inter_frac_bits=23,
                   c_align_frac_bits=23, group_alignment="preserve", c_rounding="align_rtz_then_rne",
                   include_zero_in_c_alignment=False),
        ArchConfig(scheme="a5_mxfp8", scale_format="e8m0", intra_frac_bits=18, inter_frac_bits=23,
                   c_align_frac_bits=23, zero_participates_in_intra_alignment=False,
                   zero_participates_in_group_alignment=True, include_zero_in_c_alignment=False),
        ArchConfig(scheme="a5_mxfp8", scale_format="e8m0", intra_frac_bits=None, inter_frac_bits=None,
                   c_align_frac_bits=None, c_rounding="single_rne", include_zero_in_c_alignment=False),
        ArchConfig(scheme="a5_mxfp8", scale_format="e8m0", intra_frac_bits=20, inter_frac_bits=24,
                   c_align_frac_bits=25, group_alignment="normalize", c_rounding="align_then_rne",
                   c_base_exp_offset=0, bypass_c_when_partial_zero=False, include_zero_in_c_alignment=True),
        ArchConfig(scheme="a5_mxfp8", scale_format="e8m0", intra_frac_bits=20, inter_frac_bits=24,
                   c_align_frac_bits=25, group_alignment="normalize", c_rounding="align_then_rne",
                   c_base_exp_offset=-5, bypass_c_when_partial_zero=False, include_zero_in_c_alignment=True),
    ):
        py_o = _simulate_a5_matmul_py(a3, sa3, b3, sb3, cfg, fp8_format="e4m3")
        c_o = run_a5_c(a3, sa3, b3, sb3, cfg, "e4m3", num_threads=2)
        if not np.array_equal(py_o.view(np.uint32), c_o.view(np.uint32)):
            raise RuntimeError(f"C 内核自检失败：a5_mxfp8 {cfg.width_label()} 与 Python 位模式不一致")

    for cfg in (
        ArchConfig(scheme="a6_mxfp8"),
        ArchConfig(scheme="a6_mxfp8", c_rounding="align_then_rne", zero_participates_in_group_alignment=False),
        ArchConfig(scheme="a6_mxfp8", intra_frac_bits=None, inter_frac_bits=None, c_align_frac_bits=None),
    ):
        py_o = _simulate_a6_matmul_py(a3, sa3, b3, sb3, cfg)
        c_o = run_a6_c(a3, sa3, b3, sb3, cfg, "e4m3", num_threads=2)
        if not np.array_equal(py_o.view(np.uint32), c_o.view(np.uint32)):
            raise RuntimeError(f"C 内核自检失败：a6_mxfp8 {cfg.width_label()} 与 Python 位模式不一致")

    # 4. B200 MXFP8 (P=25/None, rne/rz, zero_in_align True/False)
    for P, rnd, zalign in ((25, "rne", True), (25, "rne", False), (25, "rz", False), (None, "rne", True)):
        cfg = ArchConfig(scheme="b200_mxfp8", scale_format="e8m0", align_frac_bits=P,
                         zero_participates_in_alignment=zalign, include_zero_in_c_alignment=False,
                         fp32_rounding=rnd)
        py_o = _simulate_b200_matmul_py(a3, sa3, b3, sb3, cfg, fp8_format="e4m3")
        c_o = run_b200_c(a3, sa3, b3, sb3, cfg, "e4m3", num_threads=2)
        if not np.array_equal(py_o.view(np.uint32), c_o.view(np.uint32)):
            raise RuntimeError(f"C 内核自检失败：b200_mxfp8 P={P} rnd={rnd} zalign={zalign} 与 Python 位模式不一致")

    _SELF_TEST_DONE = True
    mode = f"OpenMP {get_num_threads()} 线程" if _LIB_OPENMP else "单线程 C"
    print(f"[C/OpenMP 加速] 内核就绪（{mode}，六套方案逐 bit 自检通过）", flush=True)


def _ptr(arr, ptr_type):
    return arr.ctypes.data_as(ptr_type) if arr is not None else ctypes.cast(0, ptr_type)


def run_h100_c(A_fp8, sa, B_fp8, sb, config, fmt, *, restore_scale=True, num_threads=None):
    lib = load_c_kernel(run_self_test=False)
    m3_i8, exp_i8, units_i64 = _C_LUTS[fmt]
    M, K = A_fp8.shape
    N = B_fp8.shape[1]
    P = -1 if config.align_frac_bits is None else int(config.align_frac_bits)

    a_m = np.ascontiguousarray(m3_i8[A_fp8])
    a_e = np.ascontiguousarray(exp_i8[A_fp8])
    b_t = np.ascontiguousarray(B_fp8.T)
    b_m_T = np.ascontiguousarray(m3_i8[b_t])
    b_e_T = np.ascontiguousarray(exp_i8[b_t])
    a_u = np.ascontiguousarray(units_i64[A_fp8]) if P < 0 else None
    b_u_T = np.ascontiguousarray(units_i64[b_t]) if P < 0 else None

    out_bits = np.empty((M, N), dtype=np.uint32)
    fallback = np.zeros((M, N), dtype=np.uint8)
    rc = lib.sim_h100_c(
        _ptr(a_m, _I8_P), _ptr(a_e, _I8_P), _ptr(b_m_T, _I8_P), _ptr(b_e_T, _I8_P),
        _ptr(a_u, _I64_P), _ptr(b_u_T, _I64_P),
        M, N, K, P,
        int(config.zero_participates_in_alignment),
        int(config.include_zero_in_c_alignment),
        1 if config.fp22_rounding == "rz" else 0,
        2 * FP8_UNIT_EXPONENTS[fmt],
        get_num_threads(num_threads),
        _ptr(out_bits, _U32_P), _ptr(fallback, _U8_P),
    )
    if rc != 0:
        raise OverflowError("FP22 C RNE overflow to Inf")
    if np.any(fallback):
        from mxfp8_unified_debug import simulate_one_output
        for idx in np.flatnonzero(fallback):
            m, n = divmod(int(idx), N)
            tr = simulate_one_output(A_fp8[m], sa, B_fp8[:, n], sb, config, 0, fp8_format=fmt)
            out_bits[m, n] = tr["output_internal_fp22"].view(np.uint32)
    internal = out_bits.view(np.float32)
    return internal.astype(np.float64) * (float(sa) * float(sb)) if restore_scale else internal


def run_deepseek_v3_c(A_fp8, A_sc, B_fp8, B_sc, a_block_m, b_block_n, config, fmt, *,
                      orig_shape=None, num_threads=None):
    lib = load_c_kernel(run_self_test=False)
    m3_i8, exp_i8, units_i64 = _C_LUTS[fmt]
    M_pad, K_pad = A_fp8.shape
    N_pad = B_fp8.shape[1]
    M_out, N_out = (M_pad, N_pad) if orig_shape is None else orig_shape
    P = -1 if config.align_frac_bits is None else int(config.align_frac_bits)

    a_view = np.ascontiguousarray(A_fp8[:M_out, :])
    b_view_T = np.ascontiguousarray(B_fp8[:, :N_out].T)
    a_m = np.ascontiguousarray(m3_i8[a_view])
    a_e = np.ascontiguousarray(exp_i8[a_view])
    b_m_T = np.ascontiguousarray(m3_i8[b_view_T])
    b_e_T = np.ascontiguousarray(exp_i8[b_view_T])
    a_u = np.ascontiguousarray(units_i64[a_view]) if P < 0 else None
    b_u_T = np.ascontiguousarray(units_i64[b_view_T]) if P < 0 else None

    sa_f32 = np.ascontiguousarray(tile_scales_to_fp32(A_sc, scale_format=config.scale_format), dtype=np.float32)
    sb_f32_T = np.ascontiguousarray(tile_scales_to_fp32(B_sc, scale_format=config.scale_format).T, dtype=np.float32)

    out_fp32 = np.empty((M_out, N_out), dtype=np.float32)
    fallback = np.zeros((M_out, N_out), dtype=np.uint8)
    rc = lib.sim_deepseek_v3_c(
        _ptr(a_m, _I8_P), _ptr(a_e, _I8_P), _ptr(b_m_T, _I8_P), _ptr(b_e_T, _I8_P),
        _ptr(a_u, _I64_P), _ptr(b_u_T, _I64_P),
        _ptr(sa_f32, _F32_P), _ptr(sb_f32_T, _F32_P),
        M_out, N_out, K_pad, a_block_m, b_block_n, config.tile_k, P,
        int(config.zero_participates_in_alignment),
        int(config.include_zero_in_c_alignment),
        1 if config.fp22_rounding == "rz" else 0,
        2 * FP8_UNIT_EXPONENTS[fmt],
        get_num_threads(num_threads),
        _ptr(out_fp32, _F32_P), _ptr(fallback, _U8_P),
    )
    if rc != 0:
        raise OverflowError("FP22 C RNE overflow to Inf")
    if np.any(fallback):
        from mxfp8_unified_debug import simulate_one_deepseek_v3_output
        fb_cfg = replace(config, scale_format="fp32")
        for idx in np.flatnonzero(fallback):
            m, n = divmod(int(idx), N_out)
            tr = simulate_one_deepseek_v3_output(
                a_view[m], sa_f32[m // a_block_m, :], b_view_T[n], sb_f32_T[n // b_block_n, :],
                fb_cfg, 0, fp8_format=fmt,
            )
            out_fp32[m, n] = tr["output_fp32"]
    return out_fp32


def run_deepseek_v3_a5_c(A_fp8, A_sc, B_fp8, B_sc, a_block_m, b_block_n, config, fmt, *,
                         orig_shape=None, num_threads=None):
    lib = load_c_kernel(run_self_test=False)
    m3_i8, exp_i8, units_i64 = _C_LUTS[fmt]
    M_pad, K_pad = A_fp8.shape
    N_pad = B_fp8.shape[1]
    M_out, N_out = (M_pad, N_pad) if orig_shape is None else orig_shape
    intra_f = -1 if config.intra_frac_bits is None else int(config.intra_frac_bits)
    inter_f = -1 if config.inter_frac_bits is None else int(config.inter_frac_bits)
    c_align_f = -1 if config.c_align_frac_bits is None else int(config.c_align_frac_bits)
    c_rnd_map = {"align_rtz_then_rne": 0, "align_then_rne": 1, "single_rne": 2}
    need_units = intra_f < 0

    a_view = np.ascontiguousarray(A_fp8[:M_out, :])
    b_view_T = np.ascontiguousarray(B_fp8[:, :N_out].T)
    a_m = np.ascontiguousarray(m3_i8[a_view])
    a_e = np.ascontiguousarray(exp_i8[a_view])
    b_m_T = np.ascontiguousarray(m3_i8[b_view_T])
    b_e_T = np.ascontiguousarray(exp_i8[b_view_T])
    a_u = np.ascontiguousarray(units_i64[a_view]) if need_units else None
    b_u_T = np.ascontiguousarray(units_i64[b_view_T]) if need_units else None

    sa_f32 = np.ascontiguousarray(tile_scales_to_fp32(A_sc, scale_format=config.scale_format), dtype=np.float32)
    sb_f32_T = np.ascontiguousarray(tile_scales_to_fp32(B_sc, scale_format=config.scale_format).T, dtype=np.float32)

    out_fp32 = np.empty((M_out, N_out), dtype=np.float32)
    fallback = np.zeros((M_out, N_out), dtype=np.uint8)
    rc = lib.sim_deepseek_v3_a5_c(
        _ptr(a_m, _I8_P), _ptr(a_e, _I8_P), _ptr(b_m_T, _I8_P), _ptr(b_e_T, _I8_P),
        _ptr(a_u, _I64_P), _ptr(b_u_T, _I64_P),
        _ptr(sa_f32, _F32_P), _ptr(sb_f32_T, _F32_P),
        M_out, N_out, K_pad, a_block_m, b_block_n, config.tile_k,
        intra_f, inter_f, c_align_f,
        1 if config.group_alignment == "normalize" else 0,
        c_rnd_map[config.c_rounding],
        int(config.effective_c_base_exp_offset()),
        int(config.zero_participates_in_intra_alignment),
        int(config.zero_participates_in_group_alignment),
        int(config.bypass_c_when_partial_zero),
        int(config.include_zero_in_c_alignment),
        2 * FP8_UNIT_EXPONENTS[fmt],
        get_num_threads(num_threads),
        _ptr(out_fp32, _F32_P), _ptr(fallback, _U8_P),
    )
    if rc != 0:
        raise OverflowError("FP32 C RNE overflow to Inf")
    if np.any(fallback):
        from mxfp8_unified_debug import simulate_one_deepseek_v3_a5_output
        fb_cfg = replace(config, scale_format="fp32")
        for idx in np.flatnonzero(fallback):
            m, n = divmod(int(idx), N_out)
            tr = simulate_one_deepseek_v3_a5_output(
                a_view[m], sa_f32[m // a_block_m, :], b_view_T[n], sb_f32_T[n // b_block_n, :],
                fb_cfg, 0, fp8_format=fmt,
            )
            out_fp32[m, n] = tr["output_fp32"]
    return out_fp32


def run_a5_c(A_fp8, A_sc, B_fp8, B_sc, config, fmt, *, num_threads=None):
    lib = load_c_kernel(run_self_test=False)
    m3_i8, exp_i8, units_i64 = _C_LUTS[fmt]
    M, K = A_fp8.shape
    N = B_fp8.shape[1]
    intra_f = -1 if config.intra_frac_bits is None else int(config.intra_frac_bits)
    inter_f = -1 if config.inter_frac_bits is None else int(config.inter_frac_bits)
    c_align_f = -1 if config.c_align_frac_bits is None else int(config.c_align_frac_bits)
    c_rnd_map = {"align_rtz_then_rne": 0, "align_then_rne": 1, "single_rne": 2}
    need_units = intra_f < 0

    a_m = np.ascontiguousarray(m3_i8[A_fp8])
    a_e = np.ascontiguousarray(exp_i8[A_fp8])
    b_t = np.ascontiguousarray(B_fp8.T)
    b_m_T = np.ascontiguousarray(m3_i8[b_t])
    b_e_T = np.ascontiguousarray(exp_i8[b_t])
    a_u = np.ascontiguousarray(units_i64[A_fp8]) if need_units else None
    b_u_T = np.ascontiguousarray(units_i64[b_t]) if need_units else None

    a_sc_e = np.ascontiguousarray(decode_e8m0_exponents(A_sc), dtype=np.int16)
    b_sc_e_T = np.ascontiguousarray(decode_e8m0_exponents(B_sc).T, dtype=np.int16)

    out_bits = np.empty((M, N), dtype=np.uint32)
    fallback = np.zeros((M, N), dtype=np.uint8)
    rc = lib.sim_a5_c(
        _ptr(a_m, _I8_P), _ptr(a_e, _I8_P), _ptr(b_m_T, _I8_P), _ptr(b_e_T, _I8_P),
        _ptr(a_u, _I64_P), _ptr(b_u_T, _I64_P),
        _ptr(a_sc_e, _I16_P), _ptr(b_sc_e_T, _I16_P),
        M, N, K,
        intra_f, inter_f, c_align_f,
        1 if config.group_alignment == "normalize" else 0,
        c_rnd_map[config.c_rounding],
        int(config.effective_c_base_exp_offset()),
        int(config.zero_participates_in_intra_alignment),
        int(config.zero_participates_in_group_alignment),
        int(config.bypass_c_when_partial_zero),
        int(config.include_zero_in_c_alignment),
        2 * FP8_UNIT_EXPONENTS[fmt],
        get_num_threads(num_threads),
        _ptr(out_bits, _U32_P), _ptr(fallback, _U8_P),
    )
    if rc != 0:
        raise OverflowError("FP32 C RNE overflow to Inf")
    if np.any(fallback):
        from mxfp8_unified_debug import simulate_one_a5_output
        for idx in np.flatnonzero(fallback):
            m, n = divmod(int(idx), N)
            tr = simulate_one_a5_output(A_fp8[m], A_sc[m], B_fp8[:, n], B_sc[:, n], config, 0, fp8_format=fmt)
            bits = tr["output_fp32"].view(np.uint32)
            out_bits[m, n] = np.uint32(0) if (bits & np.uint32(0x7FFFFFFF)) == 0 else bits
    return out_bits.view(np.float32)


def run_a6_c(A_fp8, A_sc, B_fp8, B_sc, config, fmt, *, num_threads=None):
    from mxfp8_unified_arch_sim import _check_a6
    _check_a6(config, fmt)
    lib = load_c_kernel(run_self_test=False)
    m3, exp, _ = _C_LUTS["e4m3"]
    M, K = A_fp8.shape
    N = B_fp8.shape[1]
    widths = (config.intra_frac_bits, config.inter_frac_bits, config.c_align_frac_bits)
    rounding = {"align_rtz_then_rne": 0, "align_then_rne": 1, "single_rne": 2}
    bt = np.ascontiguousarray(B_fp8.T)
    arrays = [np.ascontiguousarray(x) for x in (m3[A_fp8], exp[A_fp8], m3[bt], exp[bt])]
    sa = np.ascontiguousarray(decode_e8m0_exponents(A_sc), dtype=np.int16)
    sb = np.ascontiguousarray(decode_e8m0_exponents(B_sc).T, dtype=np.int16)
    out = np.empty((M, N), dtype=np.uint32)
    fallback = np.zeros((M, N), dtype=np.uint8)
    rc = lib.sim_a6_c(
        *(_ptr(x, _I8_P) for x in arrays), _ptr(sa, _I16_P), _ptr(sb, _I16_P),
        M, N, K, *(-1 if f is None else f for f in widths), rounding[config.c_rounding],
        int(config.zero_participates_in_group_alignment), int(config.bypass_c_when_partial_zero),
        int(config.include_zero_in_c_alignment), get_num_threads(num_threads),
        _ptr(out, _U32_P), _ptr(fallback, _U8_P),
    )
    if rc != 0:
        raise OverflowError("FP32 C RNE overflow to Inf")
    if np.any(fallback):
        from mxfp8_unified_debug import simulate_one_a6_output
        for idx in np.flatnonzero(fallback):
            m, n = divmod(int(idx), N)
            trace = simulate_one_a6_output(A_fp8[m], A_sc[m], bt[n], B_sc[:, n], config)
            out[m, n] = trace["output_fp32"].view(np.uint32)
    return out.view(np.float32)


def run_b200_c(A_fp8, A_sc, B_fp8, B_sc, config, fmt, *, num_threads=None):
    lib = load_c_kernel(run_self_test=False)
    m3_i8, exp_i8, units_i64 = _C_LUTS[fmt]
    M, K = A_fp8.shape
    N = B_fp8.shape[1]
    P = -1 if config.align_frac_bits is None else int(config.align_frac_bits)

    a_m = np.ascontiguousarray(m3_i8[A_fp8])
    a_e = np.ascontiguousarray(exp_i8[A_fp8])
    b_t = np.ascontiguousarray(B_fp8.T)
    b_m_T = np.ascontiguousarray(m3_i8[b_t])
    b_e_T = np.ascontiguousarray(exp_i8[b_t])
    a_u = np.ascontiguousarray(units_i64[A_fp8]) if P < 0 else None
    b_u_T = np.ascontiguousarray(units_i64[b_t]) if P < 0 else None

    a_sc_e = np.ascontiguousarray(decode_e8m0_exponents(A_sc), dtype=np.int16)
    b_sc_e_T = np.ascontiguousarray(decode_e8m0_exponents(B_sc).T, dtype=np.int16)

    out_bits = np.empty((M, N), dtype=np.uint32)
    fallback = np.zeros((M, N), dtype=np.uint8)
    rc = lib.sim_b200_c(
        _ptr(a_m, _I8_P), _ptr(a_e, _I8_P), _ptr(b_m_T, _I8_P), _ptr(b_e_T, _I8_P),
        _ptr(a_u, _I64_P), _ptr(b_u_T, _I64_P),
        _ptr(a_sc_e, _I16_P), _ptr(b_sc_e_T, _I16_P),
        M, N, K, P,
        int(config.zero_participates_in_alignment),
        int(config.include_zero_in_c_alignment),
        1 if config.fp32_rounding == "rz" else 0,
        2 * FP8_UNIT_EXPONENTS[fmt],
        get_num_threads(num_threads),
        _ptr(out_bits, _U32_P), _ptr(fallback, _U8_P),
    )
    if rc != 0:
        raise OverflowError("FP32 C RNE overflow to Inf")
    if np.any(fallback):
        from mxfp8_unified_debug import simulate_one_b200_output
        for idx in np.flatnonzero(fallback):
            m, n = divmod(int(idx), N)
            tr = simulate_one_b200_output(A_fp8[m], A_sc[m], B_fp8[:, n], B_sc[:, n], config, 0, fp8_format=fmt)
            out_bits[m, n] = tr["output_fp32"].view(np.uint32)
    return out_bits.view(np.float32)
