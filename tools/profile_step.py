"""把 Traceformer 那 1.8× 的墙钟开销拆开看

docs/12：seq=512 时 Traceformer 109s vs 基线 59s（1.8×），bpc 反而更好。
这一章要搞清楚的只有一件事：**这 1.8× 到底花在哪。**

拆三层：
  1. 宏观：embed / 第一个 block / 段首 read / 其余 block / 段末 write 各占多少
  2. 微观：kernel 次数与各类算子耗时（torch.profiler）
  3. 定位：是不是"每个段都要重新 cat 一遍记忆池 + 做一次 topk"这种固定开销

用法：
    python tools/profile_step.py --seq 512 --batch 8
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import TinyStandardLM, TinyTraceformerLM  # noqa: E402


def sync(d):
    if d.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, d, iters=10, warmup=3):
    for _ in range(warmup):
        fn()
    sync(d)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    sync(d)
    return (time.perf_counter() - t0) / iters * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seg", type=int, default=64)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    base = dict(vocab_size=512, d_model=128, n_heads=4, n_layers=4, d_ff=512,
                max_seq_len=args.seq, segment_len=args.seg,
                n_l2=32, n_l3=64, n_slot_tokens=4, mem_topk=2,
                decay_lambda=0.0, hit_bonus=0.0, lex_weight=2.0)
    x = torch.randint(0, 512, (args.batch, args.seq), device=device)

    std = TinyStandardLM(TraceFormerConfig(**base)).to(device).eval()
    tr = TinyTraceformerLM(TraceFormerConfig(**base)).to(device).eval()

    with torch.no_grad():
        t_std = timed(lambda: std(x), device)
        t_tr = timed(lambda: tr(x), device)

    n_seg = args.seq // args.seg
    print("=" * 66)
    print(f"seq={args.seq}  batch={args.batch}  segment={args.seg}  段数={n_seg}")
    print("=" * 66)
    print(f"  标准 Transformer   {t_std:7.2f} ms")
    print(f"  Traceformer        {t_tr:7.2f} ms      ({t_tr / t_std:.2f}×)")
    print(f"  每段摊销           {t_tr / n_seg:7.2f} ms/段")
    print("=" * 66)

    # ---- 逐段拆解 ----
    mem = tr.memory
    cfg = tr.cfg
    with torch.no_grad():
        state = mem.init_state(args.batch, device)
        t_embed = timed(lambda: tr._embed(x[:, : cfg.segment_len], 0), device)
        seg = x[:, : cfg.segment_len]
        xe = tr._embed(seg, 0)
        first, rest = tr.blocks[0], list(tr.blocks)[1:]
        t_first = timed(lambda: first(xe, None, None), device)
        h = first(xe, None, None)
        t_write = timed(lambda: mem.write(state, h, seg_ids=seg,
                                          slot_source=tr.tok_emb(seg)), device)
        m, mm, _ = mem.read(state, h, levels=None, seg_ids=seg)
        t_read_hit = timed(lambda: mem.read(state, h, levels=None, seg_ids=seg), device)
        t_read_miss = timed(lambda: mem.read(state, h, levels=("L1",), seg_ids=seg), device)
        t_rest = timed(lambda: [b(h, m, mm) for b in rest], device)

    print("单段内的各项开销（已命中记忆时）")
    print("-" * 66)
    rows = [("embed", t_embed), ("block[0]（纯 L1）", t_first),
            ("段首 read（含 cat+topk+gather）", t_read_hit),
            ("段首 read（跳过记忆）", t_read_miss),
            ("其余 3 个 block（带记忆）", t_rest),
            ("段末 write（IDF+哈希）", t_write)]
    for name, v in rows:
        print(f"  {name:<34}{v:8.3f} ms   占单段 {v / t_tr * n_seg:5.0%}")
    print(f"  {'合计（估算）':<34}{sum(v for _, v in rows):8.3f} ms")
    print("=" * 66)

    # ---- kernel 次数 ----
    try:
        from torch.profiler import ProfilerActivity, profile

        acts = [ProfilerActivity.CPU]
        if device.type == "cuda":
            acts.append(ProfilerActivity.CUDA)
        with torch.no_grad():
            with profile(activities=acts) as prof:
                tr(x)
        ev = prof.key_averages()
        n_k = sum(e.count for e in ev)
        print(f"单次前向的算子调用总数：{n_k}")
        top = sorted(ev, key=lambda e: -e.cpu_time_total)[:8]
        print("CPU 时间占用 top:")
        for e in top:
            print(f"  {e.key[:52]:<54}{e.cpu_time_total / 1000:8.2f} ms")
    except Exception as exc:  # profiler 在 CPU-only 环境下可能不可用
        print(f"  （profiler 跳过：{exc}）")


if __name__ == "__main__":
    main()
