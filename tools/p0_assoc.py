"""P0 关联回忆实验：检索对了，语言建模到底会不会跟着变好？

任务 assoc（比 kv_recall 小得多，小模型能学会）：
    段 0..P-1：[k_i, v_i] + 填充词填满一段
    段 P     ：[k_q, ASK]  + 填充词
    目标     ：预测 ASK 位置的下一个 token = v_q

查询用的是"key 在前、ASK 在后"的标准 induction 布局（key 在 ASK 的前一位，
这样 induction head 才有东西可匹配）。P=2 时基线 5000 步能到 ~1.3，够做对照。

三组：
    std           标准 Transformer（全量注意力，上界）
    trace lex=0   纯语义检索（docs/04 里证明会冷启动失败的那条）
    trace lex=2   §1.1 词法通道混进检索打分

用法： python tools/p0_assoc.py --steps 8000 --pairs 2
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import TinyStandardLM, TinyTraceformerLM  # noqa: E402
from traceformer.training import recall_at_1  # noqa: E402

IGNORE = -100
ASK = 3
FILL = 80


def make(b: int, g: torch.Generator, pairs: int, seg: int, device) -> tuple:
    n = (pairs + 1) * seg
    ids = torch.full((b, n), FILL, dtype=torch.long, device=device)
    key = torch.stack([
        torch.randperm(16, device=device, generator=g)[:pairs] + 8 for _ in range(b)
    ])
    val = torch.randint(24, 40, (b, pairs), device=device, generator=g)
    bi = torch.arange(b, device=device)
    for s in range(pairs):
        ids[bi, s * seg] = key[:, s]
        ids[bi, s * seg + 1] = val[:, s]
    pick = torch.randint(0, pairs, (b,), device=device, generator=g)
    base = pairs * seg
    ids[bi, base] = key[bi, pick]
    ids[bi, base + 1] = ASK
    labels = torch.full((b, n), IGNORE, dtype=torch.long, device=device)
    labels[bi, base + 1] = val[bi, pick]
    meta = {"answer_seg": pick}
    return ids, labels, meta


def build(kind: str, cfg: TraceFormerConfig):
    return TinyStandardLM(cfg) if kind == "std" else TinyTraceformerLM(cfg)


def evaluate(model, kind, batch):
    model.eval()
    with torch.no_grad():
        ids, labels, meta = batch
        if kind == "std":
            logits = model(ids)
            rec, n = float("nan"), 0
        else:
            logits, routing = model(ids, return_routing=True)
            r = recall_at_1(routing, meta["answer_seg"])
            rec, n = r["acc"], r["n"]
        loss = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                     labels.reshape(-1), ignore_index=IGNORE))
    model.train()
    return loss, rec, n


def train(kind, cfg, args, device, lex_w, ev):
    torch.manual_seed(args.seed)
    model = build(kind, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(args.seed + 1)

    t0 = time.time()
    curve = []
    for step in range(1, args.steps + 1):
        ids, labels, _ = make(args.batch, g, args.pairs, args.segment_len, device)
        opt.zero_grad(set_to_none=True)
        if kind == "std":
            logits = model(ids)
        else:
            logits = model(ids)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               labels.reshape(-1), ignore_index=IGNORE)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.eval_every == 0 or step == 1:
            el, rec, n = evaluate(model, kind, ev)
            curve.append((step, el, rec))
            if step % (args.eval_every * 4) == 0 or step == 1:
                rs = "  -  " if n == 0 else f"{rec:5.1%}"
                print(f"    {kind:<5} lex={lex_w:<4} {step:>5}  eval_lm={el:.3f}  recall={rs}",
                      flush=True)
    final = evaluate(model, kind, ev)
    tag = {"std": "A 标准Transformer", "trace": f"trace lex={lex_w}"}[kind]
    return {"tag": tag, "final": final, "curve": curve, "sec": time.time() - t0,
            "params": sum(p.numel() for p in model.parameters())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pairs", type=int, default=2)
    ap.add_argument("--segment-len", type=int, default=16, dest="segment_len")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=500, dest="eval_every")
    ap.add_argument("--mem-topk", type=int, default=1, dest="mem_topk")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    n_seg = args.pairs + 1
    seq = n_seg * args.segment_len
    ev = make(64, torch.Generator(device=device).manual_seed(9999),
              args.pairs, args.segment_len, device)

    base = dict(vocab_size=256, d_model=128, n_heads=4, n_layers=4, d_ff=512,
                segment_len=args.segment_len, max_seq_len=256,
                n_l2=32, n_l3=32, n_slot_tokens=4, mem_topk=args.mem_topk,
                decay_lambda=0.0, hit_bonus=0.0)

    print("=" * 70)
    print(f"assoc: {args.pairs} 个内容段 + 1 个查询段, seg={args.segment_len}, seq={seq}, "
          f"topk={args.mem_topk}, steps={args.steps}")
    print(f"device={device}  batch={args.batch}  lr={args.lr}")
    print("=" * 70)

    runs = []
    print("\n[A] 标准 Transformer")
    runs.append(train("std", TraceFormerConfig(**base, lex_weight=0.0), args, device, "-", ev))
    print("\n[B] Traceformer · 纯语义检索（lex=0）")
    runs.append(train("trace", TraceFormerConfig(**base, lex_weight=0.0), args, device, 0.0, ev))
    print("\n[C] Traceformer · 词法+语义混合（lex=2）")
    runs.append(train("trace", TraceFormerConfig(**base, lex_weight=2.0), args, device, 2.0, ev))

    print("\n" + "=" * 70)
    print(f"{'组':<26}{'参数量':>10}{'eval LM':>10}{'recall@1':>10}{'耗时':>8}")
    print("-" * 70)
    for r in runs:
        el, rec, n = r["final"]
        rs = "  -  " if n == 0 else f"{rec:6.1%}"
        print(f"{r['tag']:<26}{r['params']:>10,}{el:>10.3f}{rs:>10}{r['sec']:>7.0f}s")
    print("=" * 70)


if __name__ == "__main__":
    main()
