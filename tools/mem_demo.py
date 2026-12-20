"""记忆的可证明性演示：让 GridOnlyLM 解一个**只有记忆能解**的任务。

任务（关联回忆）：
    [段0] key_a val_a
    [段1] key_b val_b
    ...
    [段N] key_x ASK          <- 这里要输出 val_x
    key_x 的 value 只出现在**更早的段**里，段内卷积感受野（~33 token）看不到。

如果模型能答对，只可能是通过 Grid Memory 拿到的。
然后关掉记忆再测一遍 —— 应该直接掉到随机。

用法：
    python tools/mem_demo.py --steps 1500
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import GridOnlyLM  # noqa: E402

IGNORE, ASK, FILL = -100, 1, 0
KEY0, VAL0 = 8, 24
SEG = 16


def make_batch(b, pairs, g, device):
    n = (pairs + 1) * SEG
    ids = torch.full((b, n), FILL, dtype=torch.long, device=device)
    key = torch.stack([torch.randperm(16, device=device, generator=g)[:pairs] + KEY0
                       for _ in range(b)])
    val = torch.randint(VAL0, VAL0 + 16, (b, pairs), device=device, generator=g)
    bi = torch.arange(b, device=device)
    for s in range(pairs):
        ids[bi, s * SEG] = key[:, s]
        ids[bi, s * SEG + 1] = val[:, s]
    pick = torch.randint(0, pairs, (b,), device=device, generator=g)
    base = pairs * SEG
    ids[bi, base] = key[bi, pick]
    ids[bi, base + 1] = ASK
    labels = torch.full((b, n), IGNORE, dtype=torch.long, device=device)
    labels[bi, base + 1] = val[bi, pick]
    return ids, labels


@torch.no_grad()
def evaluate(model, pairs, device, n=64):
    g = torch.Generator(device=device).manual_seed(1234)
    ids, labels = make_batch(n, pairs, g, device)
    logits = model(ids)
    pos = pairs * SEG + 1
    pred = logits[:, pos, :].argmax(-1)
    acc = float((pred == labels[:, pos]).float().mean())
    loss = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                 labels.reshape(-1), ignore_index=IGNORE))
    return loss, acc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--layers", type=int, default=6, help="层数（感受野 = 1 + L*(k-1)，要盖住整段）")
    ap.add_argument("--kernel", type=int, default=7)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    seq = (args.pairs + 1) * SEG
    cfg = TraceFormerConfig(
        vocab_size=VAL0 + 16, d_model=128, n_heads=4, n_layers=args.layers, d_ff=256,
        segment_len=SEG, max_seq_len=seq, n_l2=32, n_l3=16, n_slot_tokens=2,
        mem_topk=2, recency_slots=1, decay_lambda=0.0, hit_bonus=0.0,
        lex_weight=2.0, conv_kernel=args.kernel,
    )
    torch.manual_seed(0)
    model = GridOnlyLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(0)

    print(f"任务：{args.pairs} 个内容段 + 1 个查询段，seq={seq}，段长={SEG}")
    print(f"随机基线准确率 = {1 / 16:.1%}（value 有 16 种）")
    print("-" * 62)
    for step in range(1, args.steps + 1):
        ids, labels = make_batch(args.batch, args.pairs, g, device)
        logits = model(ids)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               labels.reshape(-1), ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 150 == 0:
            print(f"  step {step:>4}  train_loss={float(loss.detach()):.4f}")

    model.eval()
    loss_on, acc_on = evaluate(model, args.pairs, device)
    model.memory_off = True                       # 关掉记忆
    loss_off, acc_off = evaluate(model, args.pairs, device)
    model.memory_off = False

    print("-" * 62)
    print(f"{'':<18}{'loss':>10}{'准确率':>10}")
    print(f"{'记忆 ON':<18}{loss_on:>10.4f}{acc_on:>10.1%}")
    print(f"{'记忆 OFF':<18}{loss_off:>10.4f}{acc_off:>10.1%}")
    print("-" * 62)
    if acc_on > acc_off + 0.1:
        print("✅ 记忆是承重的：关掉它模型就不会做了。")
    else:
        print("⚠️ 记忆没起作用 —— 模型可能找到了别的捷径。")


if __name__ == "__main__":
    main()
