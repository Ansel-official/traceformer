"""测量工具：参数量 / 显存 / 时间 / 理论注意力计算量"""
from __future__ import annotations

import statistics
import time

import torch


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def sync(device) -> None:
    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.synchronize()


def reset_peak(device) -> None:
    """清空显存统计并回收缓存，保证每一次测量互不干扰。"""
    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mb(device) -> float:
    if getattr(device, "type", str(device)) != "cuda":
        return float("nan")
    return torch.cuda.max_memory_allocated() / 1024**2


def timed(fn, device, warmup: int = 1, iters: int = 3) -> tuple[float, object]:
    """跑 warmup 次再计时 iters 次，返回 (中位数秒, 最后一次的返回值)。"""
    out = None
    for _ in range(warmup):
        out = fn()
    sync(device)
    costs = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        sync(device)
        costs.append(time.perf_counter() - t0)
    return statistics.median(costs), out


def attn_units(kind: str, n: int, cfg) -> int:
    """注意力部分的理论计算量（每头，忽略常数因子），用来描述曲线形状。

    std   : n(n+1)/2                      -> O(N^2)
    trace : segs * [ t(t+1)/2 + t*M ]     -> O(N*T + N*M)，与 N 近似线性
    """
    if kind == "std":
        return n * (n + 1) // 2
    t = cfg.segment_len
    segs = (n + t - 1) // t
    m = cfg.mem_topk * cfg.n_slot_tokens
    return segs * (t * (t + 1) // 2 + t * m)
