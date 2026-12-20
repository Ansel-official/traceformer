"""把 limitations 表里最后一个空格填上：tag_dim / n_slot_tokens 的敏感性

前三个旋钮（衰减 λ、top-k、段长）都测出了最优点。这两个是不是也一样？
   · tag_dim       —— 检索空间的维度（太小撞墙、太大稀释）
   · n_slot_tokens —— 每段被压成几个记忆 token（太少装不下、太多变噪声）

任务沿用关联回忆（P=4，5 个段，seq=80），只训 Traceformer（lex=2、IDF 槽）。

用法：
    python tools/p0_sensitivity.py --steps 1500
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
from traceformer.training import recall_at_1  # noqa: E402

IGNORE, ASK, FILL = -100, 3, 80
SEG = 16
PAIRS = 4


def make(b, g, device):
    n = (PAIRS + 1) * SEG
    ids = torch.full((b, n), FILL, dtype=torch.long, device=device)
    key = torch.stack([
        torch.randperm(16, device=device, generator=g)[:PAIRS] + 8 for _ in range(b)
    ])
    val = torch.randint(24, 40, (b, PAIRS), device=device, generator=g)
    bi = torch.arange(b, device=device)
    for s in range(PAIRS):
        ids[bi, s * SEG] = key[:, s]
        ids[bi, s * SEG + 1] = val[:, s]
    pick = torch.randint(0, PAIRS, (b,), device=device, generator=g)
    base = PAIRS * SEG
    ids[bi, base] = key[bi, pick]
    ids[bi, base + 1] = ASK
    labels = torch.full((b, n), IGNORE, dtype=torch.long, device=device)
    labels[bi, base + 1] = val[bi, pick]
    return ids, labels, {"answer_seg": pick}


@torch.no_grad()
def evaluate(model, ev):
    ids, labels, meta = ev
    logits, routing = model(ids, return_routing=True)
    loss = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                 labels.reshape(-1), ignore_index=IGNORE))
    rec = recall_at_1(routing, meta["answer_seg"])["acc"]
    return loss, rec


def run(tag_dim, slots, args, device, ev):
    cfg = TraceFormerConfig(
        vocab_size=256, d_model=128, n_heads=4, n_layers=4, d_ff=512,
        segment_len=SEG, max_seq_len=256,
        n_l2=64, n_l3=64, n_slot_tokens=slots, mem_topk=1, tag_dim=tag_dim,
        decay_lambda=0.0, hit_bonus=0.0, lex_weight=2.0, idf_slots=True,
    )
    torch.manual_seed(0)
    model = TinyTraceformerLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(1)
    t0 = time.time()
    for _ in range(args.steps):
        ids, labels, _ = make(args.batch, g, device)
        opt.zero_grad(set_to_none=True)
        out = model(ids)
        loss = F.cross_entropy(out.reshape(-1, out.size(-1)), labels.reshape(-1),
                               ignore_index=IGNORE)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    loss, rec = evaluate(model, ev)
    return loss, rec, time.time() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    ev = make(64, torch.Generator(device=device).manual_seed(9999), device)

    print("=" * 66)
    print(f"敏感性扫描：P={PAIRS} 个内容段 + 1 个查询段，seq={(PAIRS + 1) * SEG}，"
          f"steps={args.steps}")
    print("=" * 66)

    print("\n[A] tag_dim（检索空间维度），n_slot_tokens=4 固定")
    print(f"{'tag_dim':<10}{'recall@1':>10}{'LM loss':>10}{'耗时':>8}")
    print("-" * 66)
    for td in (8, 16, 32, 64, 128):
        loss, rec, sec = run(td, 4, args, device, ev)
        print(f"{td:<10}{rec:>9.1%}{loss:>10.3f}{sec:>7.0f}s", flush=True)

    print("\n[B] n_slot_tokens（每段压几个记忆 token），tag_dim=32 固定")
    print(f"{'slots':<10}{'recall@1':>10}{'LM loss':>10}{'耗时':>8}")
    print("-" * 66)
    for sl in (1, 2, 4, 8, 16):
        loss, rec, sec = run(32, sl, args, device, ev)
        print(f"{sl:<10}{rec:>9.1%}{loss:>10.3f}{sec:>7.0f}s", flush=True)

    print("=" * 66)


if __name__ == "__main__":
    main()
