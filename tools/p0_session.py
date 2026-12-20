"""L4 跨会话注入：按原图修正后的实验

## 为什么要重做

上一版（docs/10）把 L4 做成"每 2 个 segment 归并一次"，一个 112 token 的序列写 3 个框架槽。
**这跟原图不符。** 原图右侧写得很清楚：

    "Timeline 机制 … 结束/转给L4"
    "Archiver Agent … 在每次对话结束后子任务 Agent 任务"
    右侧注入链路：L1 注入 → L2 注入 → L3 注入（L4 在最末端，次数极少）

也就是说 **L4 是"会话结束时的归档"，注入次数应当极少**，不是会话内高频写入。
本实验按这个口径重做：

## 任务

    会话 1：若干段，里面埋**一个** (key, value) 事实，没有查询
    会话结束：写**一个** L4 框架（整段会话归并）
    会话 2：只有一段查询 [key, ASK]，要答出会话 1 里的 value

判据：
    带 L4 状态  → 能答对
    不带状态    → 必然答不出（会话 2 里根本没有这个信息）

用法：
    python tools/p0_session.py --steps 2000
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
SEG = 16


def make_session1(b, g, n_seg, device):
    """会话 1：n_seg 段，其中一段埋一个 (key, value)，其余全是填充。"""
    n = n_seg * SEG
    ids = torch.full((b, n), FILL, dtype=torch.long, device=device)
    key = torch.randint(8, 24, (b,), device=device, generator=g)
    val = torch.randint(24, 40, (b,), device=device, generator=g)
    where = torch.randint(0, n_seg, (b,), device=device, generator=g)
    bi = torch.arange(b, device=device)
    pos = where * SEG + 3
    ids[bi, pos] = key
    ids[bi, pos + 1] = val
    return ids, key, val


def make_session2(b, g, key, val, device):
    """会话 2：只有一段查询 [key, ASK, value, EOS]，答案在 ASK 的下一位。"""
    n = SEG
    ids = torch.full((b, n), FILL, dtype=torch.long, device=device)
    bi = torch.arange(b, device=device)
    ids[bi, 0] = key
    ids[bi, 1] = ASK
    ids[bi, 2] = val
    ids[bi, 3] = 4
    labels = torch.full((b, n), IGNORE, dtype=torch.long, device=device)
    labels[bi, 1] = val
    return ids, labels


@torch.no_grad()
def evaluate(model, ev1, ev2, device):
    ids1, key, val = ev1
    ids2, labels = ev2
    _, state = model(ids1, return_state=True)
    logits, _ = model(ids2, state=state, return_state=True)
    loss = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                 labels.reshape(-1), ignore_index=IGNORE))
    pred = logits.argmax(-1)
    acc = float((pred[labels != IGNORE] == labels[labels != IGNORE]).float().mean())

    # 对照组：不给状态（会话 2 从零开始）
    logits_fresh = model(ids2)
    loss_f = float(F.cross_entropy(logits_fresh.reshape(-1, logits_fresh.size(-1)),
                                   labels.reshape(-1), ignore_index=IGNORE))
    pf = logits_fresh.argmax(-1)
    acc_f = float((pf[labels != IGNORE] == labels[labels != IGNORE]).float().mean())
    return loss, acc, loss_f, acc_f


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--n-seg", type=int, default=6, dest="n_seg", help="会话 1 的段数")
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))

    cfg = TraceFormerConfig(
        vocab_size=256, d_model=128, n_heads=4, n_layers=4, d_ff=512,
        segment_len=SEG, max_seq_len=512,
        n_l2=64, n_l3=64, n_l4=8, n_slot_tokens=4, mem_topk=1,
        decay_lambda=0.0, hit_bonus=0.0, lex_weight=2.0, idf_slots=True,
        l4_closeout=True,          # ← 只在会话结束时写一个框架
    )
    torch.manual_seed(0)
    model = TinyTraceformerLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(1)

    evg = torch.Generator(device=device).manual_seed(9999)
    ev1 = make_session1(64, evg, args.n_seg, device)
    ev2 = make_session2(64, evg, ev1[1], ev1[2], device)

    print("=" * 72)
    print(f"会话1：{args.n_seg} 段 × {SEG} token（埋 1 个事实），会话结束写 1 个 L4 框架")
    print(f"会话2：{SEG} token 的查询，必须靠 L4 才能答对")
    print("=" * 72)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        ids1, key, val = make_session1(args.batch, g, args.n_seg, device)
        ids2, labels = make_session2(args.batch, g, key, val, device)

        opt.zero_grad(set_to_none=True)
        _, state = model(ids1, return_state=True)          # 会话 1：结束时写 L4
        logits = model(ids2, state=state)                  # 会话 2：从 L4 注入
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               labels.reshape(-1), ignore_index=IGNORE)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 400 == 0 or step == 1:
            print(f"  step {step:>4}  train_lm={float(loss):.3f}  ({time.time() - t0:.0f}s)",
                  flush=True)

    model.eval()
    loss, acc, loss_f, acc_f = evaluate(model, ev1, ev2, device)
    print("\n" + "=" * 72)
    print(f"{'条件':<28}{'会话2 LM loss':>16}{'命中率':>10}")
    print("-" * 72)
    print(f"{'带 L4 状态（跨会话注入）':<28}{loss:>16.3f}{acc:>9.1%}")
    print(f"{'不给状态（从零开始）':<28}{loss_f:>16.3f}{acc_f:>9.1%}")
    print("=" * 72)
    print("第二行是必然失败的对照组 —— 会话 2 里根本没有那个事实，只能靠 L4。")


if __name__ == "__main__":
    main()
