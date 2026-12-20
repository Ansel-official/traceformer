"""每段检索 top-k 个槽：k 越大越稳，还是越吵？

现在所有实验都用 mem_topk=1（只捞一个段）。真实系统得捞 k 个，于是有两个问题：
  1. k 变大，"答案在捞回来的 k 个里"的概率肯定上升（recall@k 单调）
  2. 但噪声也一起进来 —— 语言建模的 loss 未必跟着变好

这份实验把 k=1/2/4 的 recall@1、recall@k、LM loss 一起打出来。
任务沿用 p0_assoc 的关联回忆（P=4，5 个段）。

用法：
    python tools/p0_topk.py --steps 3000 --pairs 4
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
from traceformer.models import TinyTraceformerLM  # noqa: E402

IGNORE, ASK, FILL = -100, 3, 80


def make(b, g, pairs, seg, device):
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
    return ids, labels, {"answer_seg": pick}


@torch.no_grad()
def evaluate(model, batch, k):
    ids, labels, meta = batch
    logits, routing = model(ids, return_routing=True)
    loss = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                 labels.reshape(-1), ignore_index=IGNORE))
    scores, owners = routing["scores"][-1], routing["owners"][-1]
    kk = min(k, scores.shape[-1])
    idx = scores.topk(kk, dim=-1).indices                       # [B,kk]
    pred = owners.gather(1, idx)                                # [B,kk]
    ans = meta["answer_seg"].unsqueeze(1)
    rec1 = float((pred[:, 0] == ans.squeeze(1)).float().mean())
    reck = float((pred == ans).any(dim=1).float().mean())
    return loss, rec1, reck


def run(topk, args, device, ev):
    cfg = TraceFormerConfig(
        vocab_size=256, d_model=128, n_heads=4, n_layers=4, d_ff=512,
        segment_len=args.seg, max_seq_len=512,
        n_l2=64, n_l3=64, n_slot_tokens=4, mem_topk=topk,
        decay_lambda=0.0, hit_bonus=0.0, lex_weight=2.0, idf_slots=True,
    )
    torch.manual_seed(0)
    model = TinyTraceformerLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(1)
    t0 = time.time()
    for _ in range(args.steps):
        ids, labels, _ = make(args.batch, g, args.pairs, args.seg, device)
        opt.zero_grad(set_to_none=True)
        out = model(ids)
        loss = F.cross_entropy(out.reshape(-1, out.size(-1)), labels.reshape(-1),
                               ignore_index=IGNORE)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    loss, r1, rk = evaluate(model, ev, topk)
    return {"k": topk, "loss": loss, "rec1": r1, "reck": rk, "sec": time.time() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--seg", type=int, default=16)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4])
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    ev = make(64, torch.Generator(device=device).manual_seed(9999),
              args.pairs, args.seg, device)

    print("=" * 70)
    print(f"top-k 扫描：{args.pairs} 个内容段 + 1 个查询段，seg={args.seg}，"
          f"seq={(args.pairs + 1) * args.seg}")
    print("=" * 70)

    outs = []
    for k in args.ks:
        r = run(k, args, device, ev)
        outs.append(r)
        print(f"  k={k:<2} LM loss={r['loss']:.3f}  recall@1={r['rec1']:.1%}  "
              f"recall@{k}={r['reck']:.1%}  ({r['sec']:.0f}s)", flush=True)

    print("\n" + "=" * 70)
    print(f"{'top-k':<8}{'LM loss':>10}{'recall@1':>11}{'recall@k':>11}")
    print("-" * 70)
    for r in outs:
        print(f"{r['k']:<8}{r['loss']:>10.3f}{r['rec1']:>10.1%}{r['reck']:>10.1%}")
    print("=" * 70)


if __name__ == "__main__":
    main()
