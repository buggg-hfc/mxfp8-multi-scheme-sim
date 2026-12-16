# -*- coding: utf-8 -*-
"""高精度数据生成，保留用户提供的分布和随机数调用顺序。

W: sigma=0.025, outlier_frac=1e-6, power3 上限 1.4。
A: sigma=0.5, outlier_frac=1e-4, power3 上限 10000。
dA: sigma=1.5e-4, outlier_frac=3e-4, power3 上限 0.05。
randomize_outlier_max 默认关闭；开启时独立抽取张量级上限倍率，
不消费原数据 Generator 的随机序列。return_fp32 先转目标 dtype 再装回 FP32。
"""
from __future__ import annotations

import math

import torch

_PRESETS: dict[str, dict] = {
    'W': dict(sigma=0.025, outlier_frac=1e-6, outlier_max=1.4,
              outlier_dist='power3', sign_bias=0.55),
    'A': dict(sigma=0.5, outlier_frac=1e-4, outlier_max=10000.0,
              outlier_dist='power3', sign_bias=0.55),
    'dA': dict(sigma=1.5e-4, outlier_frac=3e-4, outlier_max=0.05,
               outlier_dist='power3', sign_bias=0.55),
    'token': dict(sigma=1.0, clip=5.0, outlier_frac=(0.01, 0.05),
                  outlier_min=1e3, outlier_max=1e5,
                  outlier_dist='log_uniform', sign_bias=0.5,
                  return_fp32=True),
}

_DEFAULTS: dict = dict(sigma=1.0, clip=None, outlier_frac=0.0,
                       outlier_min=1e-3, outlier_max=None,
                       outlier_dist='power3', sign_bias=0.5,
                       return_fp32=False)

__all__ = ['gen_tensor', 'gen_wad', 'GEN_PRESETS']
GEN_PRESETS = tuple(_PRESETS)


def _draw_outlier_max(base_max, factor_range, *, data_seed=None, upper_seed=None,
                     outlier_min=None):
    """独立抽取一个张量级上限；不消费数据 Generator 或全局 RNG。"""
    try:
        lo, hi = (float(value) for value in factor_range)
    except (TypeError, ValueError):
        raise ValueError("outlier_max_factor_range 必须包含两个有限正倍率") from None
    base_max = float(base_max)
    if (not math.isfinite(lo) or not math.isfinite(hi)
            or lo <= 0 or hi < lo):
        raise ValueError("outlier_max_factor_range 要求 0 < lo <= hi，且均为有限值")
    if not math.isfinite(base_max) or base_max <= 0:
        raise ValueError("随机尖峰上限要求基准 outlier_max 为有限正数")
    lower_max, upper_max = base_max * lo, base_max * hi
    if (not math.isfinite(lower_max) or not math.isfinite(upper_max)
            or lower_max <= 0):
        raise ValueError("基准outlier_max乘倍率后的上下限必须为有限正数")
    if outlier_min is not None:
        minimum = float(outlier_min)
        if not math.isfinite(minimum) or minimum <= 0 or lower_max <= minimum:
            raise ValueError("log_uniform 要求整个随机上限范围均大于 outlier_min > 0")
    if lo == hi:
        factor = lo
    else:
        upper_rng = torch.Generator(device='cpu')
        if upper_seed is not None:
            upper_rng.manual_seed(upper_seed)
        elif data_seed is not None:
            derived_seed = (int(data_seed) ^ 0x6A09E667F3BCC909) & 0xFFFFFFFFFFFFFFFF
            upper_rng.manual_seed(derived_seed)
        else:
            upper_rng.seed()
        log_factor = torch.empty((), device='cpu', dtype=torch.float64).uniform_(
            math.log(lo), math.log(hi), generator=upper_rng).item()
        factor = min(hi, max(lo, math.exp(log_factor)))
    return base_max * factor, factor


def gen_tensor(shape, dtype=torch.float32, *,
               preset: str | None = None,
               sigma: float | None = None,
               clip: float | None = None,
               outlier_frac: float | tuple[float, float] | None = None,
               outlier_min: float | None = None,
               outlier_max: float | None = None,
               randomize_outlier_max: bool = False,
               outlier_max_factor_range: tuple[float, float] = (0.5, 1.0),
               outlier_max_seed: int | None = None,
               outlier_dist: str | None = None,
               sign_bias: float | None = None,
               return_fp32: bool | None = None,
               device=None,
               seed: int | None = None,
               verbose: bool = False,
               return_metadata: bool = False):
    """显式参数优先于 preset；新增上限参数与用户提供版本一致。"""
    kw = dict(_DEFAULTS)
    if preset is not None:
        if preset not in _PRESETS:
            raise ValueError(f"unknown preset {preset!r}, expected one of {GEN_PRESETS}")
        kw.update(_PRESETS[preset])
    for k, v in dict(sigma=sigma, clip=clip, outlier_frac=outlier_frac,
                     outlier_min=outlier_min, outlier_max=outlier_max,
                     outlier_dist=outlier_dist, sign_bias=sign_bias,
                     return_fp32=return_fp32).items():
        if v is not None:
            kw[k] = v
    dev = torch.device(device) if device is not None else torch.device('cpu')
    rng = torch.Generator(device=dev)
    if seed is not None:
        rng.manual_seed(seed)
    x = torch.randn(*shape, device=dev, generator=rng) * kw['sigma']
    if kw['clip'] is not None:
        x = x.clamp(-kw['clip'], kw['clip'])
    frac = kw['outlier_frac']
    if isinstance(frac, (tuple, list)):
        lo, hi = frac
        frac = torch.empty(1, device=dev).uniform_(lo, hi, generator=rng).item()
        if verbose:
            print(f"[gen_tensor] outlier_frac drawn from ({lo}, {hi}) = {frac:.4%}")
    n_total = int(x.numel())
    n_out = int(n_total * frac)
    requested_max = kw['outlier_max']
    factor = None
    if n_out > 0:
        if kw['outlier_max'] is None:
            raise ValueError("outlier_frac > 0 需要 outlier_max（power3）或 outlier_min/max（log_uniform）")
        if randomize_outlier_max:
            base_max = float(kw['outlier_max'])
            effective_max, factor = _draw_outlier_max(
                base_max, outlier_max_factor_range, data_seed=seed,
                upper_seed=outlier_max_seed,
                outlier_min=kw['outlier_min'] if kw['outlier_dist'] == 'log_uniform' else None,
            )
            kw['outlier_max'] = effective_max
            if verbose:
                print(f"[gen_tensor] outlier_max: base={base_max:.12g}, "
                      f"factor={factor:.12g}, effective={effective_max:.12g}, "
                      f"factor_range={outlier_max_factor_range} (log_uniform)")
        flat = torch.randperm(n_total, device=dev, generator=rng)[:n_out]
        if kw['outlier_dist'] == 'log_uniform':
            log_min = torch.log(torch.tensor(float(kw['outlier_min']), device=dev))
            log_max = torch.log(torch.tensor(float(kw['outlier_max']), device=dev))
            mag = torch.exp(torch.empty(n_out, device=dev).uniform_(log_min, log_max, generator=rng))
        elif kw['outlier_dist'] == 'power3':
            mag = float(kw['outlier_max']) * torch.rand(n_out, device=dev, generator=rng) ** 3
        else:
            raise ValueError(f"unknown outlier_dist {kw['outlier_dist']!r}")
        sgn = torch.where(
            torch.rand(n_out, device=dev, generator=rng) < kw['sign_bias'], -1.0, 1.0)
        x.view(-1)[flat] = sgn * mag
    out = x.to(dtype)
    if kw['return_fp32']:
        out = out.to(torch.float32)
    if return_metadata:
        metadata = {"preset": preset, "shape": list(shape), "dtype": str(out.dtype), "target_dtype": str(dtype),
                    "seed": seed, "parameters": kw, "drawn_outlier_frac": float(frac),
                    "actual_injected_count": n_out, "requested_outlier_max": requested_max,
                    "effective_outlier_max": kw['outlier_max'], "outlier_max_factor": factor,
                    "randomize_outlier_max": randomize_outlier_max,
                    "outlier_max_factor_range": list(outlier_max_factor_range),
                    "outlier_max_seed": outlier_max_seed, "actual_amax": float(out.float().abs().max()),
                    "input_rounding": "torch.to(target_dtype), BF16 uses RNE"}
        return out, metadata
    return out


def gen_wad(shape, dtype=torch.bfloat16, device=None, seed: int | None = None,
            return_fp32: bool = False, **overrides) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """同 shape 生成 W/A/dA，数据 seed 依次为 seed/seed+1/seed+2。"""
    out = []
    for i, p in enumerate(('W', 'A', 'dA')):
        s = None if seed is None else seed + i
        out.append(gen_tensor(shape, dtype, preset=p, device=device,
                              seed=s, return_fp32=return_fp32, **overrides))
    return tuple(out)
