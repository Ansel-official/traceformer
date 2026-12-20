"""速度对比：GridOnlyLM（无注意力）vs TinyStandardLM（标准 Transformer）。

同配置下比：
  1. 参数量
  2. 前向耗时（seq = 128 / 256 / 512 / 1024 / 2048）
  3. 显存峰值
  4. 逐 token 生成速度（两者都没有 KV cache，公平比"朴素实现"）

用法：
    python tools\\speed_bench.py --d-model 384 --n-layers 8
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import GridOnlyLM  # noqa: E402
from traceformer.models.lm import TinyStandardLM  # noqa: E402


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def bench_forward(model, seq, device, iters=10, warmup=3):
    x = torch.randint(0, 16384, (1, seq), device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize() if device.type == "cuda" else None
        t0 = time.time()
        for _ in range(iters):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.time() - t0) / iters
    return dt * 1000


def bench_generate(model, n_new, device, iters=5):
    """朴素逐 token 生成（Transformer 每次全序列重算；GridOnly 无 KV cache 也重算当前段）。"""
    x = torch.randint(0, 16384, (1, 32), device=device)
    with torch.no_grad():
        model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(iters):
            if hasattr(model, "generate"):
                model.generate(x, max_new_tokens=n_new, temperature=0.0)
            else:
                cur = x
                for _ in range(n_new):
                    lg = model(cur)
                    nxt = lg[:, -1].argmax(-1, keepdim=True)
                    cur = torch.cat([cur, nxt], dim=1)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.time() - t0) / iters
    return dt, n_new / dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d-model", type=int, default=384, dest="d_model")
    ap.add_argument("--n-layers", type=int, default=8, dest="n_layers")
    ap.add_argument("--n-heads", type=int, default=4, dest="n_heads")
    ap.add_argument("--vocab", type=int, default=16384)
    ap.add_argument("--seqs", type=int, nargs="+", default=[128, 256, 512, 1024, 2048])
    ap.add_argument("--gen-new", type=int, default=64, dest="gen_new")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))

    base = dict(vocab_size=args.vocab, d_model=args.d_model, n_heads=args.n_heads,
                n_layers=args.n_layers, d_ff=args.d_model * 4,
                segment_len=64, max_seq_len=4096, n_l2=64, n_l3=256,
                n_slot_tokens=4, mem_topk=2, decay_lambda=0.0, hit_bonus=0.0,
                lex_weight=2.0, conv_kernel=5, recency_slots=0)

    grid = GridOnlyLM(TraceFormerConfig(**base)).to(device).eval()
    trans = TinyStandardLM(TraceFormerConfig(**base)).to(device).eval()

    print("=" * 78)
    print(f"d={args.d_model} L={args.n_layers} H={args.n_heads} vocab={args.vocab}  device={device}")
    print("=" * 78)
    print(f"{'':24s}{'GridOnlyLM':>16s}{'Transformer':>16s}{'比值':>12s}")
    pg, pt = n_params(grid), n_params(trans)
    print(f"{'参数量':24s}{pg:16,d}{pt:16,d}{pg / max(pt,1):12.2f}x")

    print(f"\n{'前向 ms (batch=1)':>22s}")
    print(f"{'seq':>8s}{'GridOnly':>14s}{'Transformer':>14s}{'比值':>10s}")
    for s in args.seqs:
        tg = bench_forward(grid, s, device)
        tt = bench_forward(trans, s, device)
        print(f"{s:>8d}{tg:>14.2f}{tt:>14.2f}{tg / max(tt,1e-9):>10.2f}x")

    print(f"\n{'生成 {args.gen_new} token':>22s}")
    tg, tg_tps = bench_generate(grid, args.gen_new, device)
    tt, tt_tps = bench_generate(trans, args.gen_new, device)
    print(f"  GridOnly    {tg:.2f}s  ({tg_tps:.1f} tok/s)")
    print(f"  Transformer {tt:.2f}s  ({tt_tps:.1f} tok/s)")
    print(f"  速度比（Transformer / GridOnly）: {tt_tps / max(tg_tps,1e-9):.2f}x")


if __name__ == "__main__":
    main()
