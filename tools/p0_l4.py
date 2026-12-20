"""L4 框架池：能不能跨 episode 承接状态？

这是「分层沉淀」（手稿 5.2）第一次在**带学习信号**的设定下被验证。
前面的实验全部是单个序列内的段级检索；L4 的独特之处是**粒度**：

    L2 槽 = 一个 segment（"这 16 个 token 说了什么"）
    L4 槽 = 一个 episode（"这个任务块说到哪了"，由多个 segment 归并）

任务设计（多 episode）：

    3 个 episode，每个 2 个 segment（32 token），开头埋一个 (key, value) 对
    最后一个查询段：[key_q, ASK]，问的是**某个 episode 的 value**
    seq = 3*32 + 16 = 112

消歧实验（同一个训练好的模型，只换 allowed levels）：

    (L1,L2,L3,L4)  全开
    (L1,L2)        关掉 L4 → 答案还在 L2 的段里
    (L1,L4)        关掉 L2 → **只能靠 L4 框架** ← 这一行是关键

如果 (L1,L4) 也能答对，说明框架真的把跨 episode 的状态带过去了。

用法：
    python tools/p0_l4.py --steps 2500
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
EP_SEGS = 2          # 每个 episode 占 2 个 segment
EPISODES = 3


def make(b, g, device):
    ep_len = SEG * EP_SEGS
    q_len = SEG
    n = EPISODES * ep_len + q_len
    ids = torch.full((b, n), FILL, dtype=torch.long, device=device)
    key = torch.stack([
        torch.randperm(16, device=device, generator=g)[:EPISODES] + 8 for _ in range(b)
    ])
    val = torch.randint(24, 40, (b, EPISODES), device=device, generator=g)
    bi = torch.arange(b, device=device)
    for e in range(EPISODES):
        base = e * ep_len
        ids[bi, base] = key[:, e]
        ids[bi, base + 1] = val[:, e]

    pick = torch.randint(0, EPISODES, (b,), device=device, generator=g)
    qbase = EPISODES * ep_len
    ids[bi, qbase] = key[bi, pick]
    ids[bi, qbase + 1] = ASK
    labels = torch.full((b, n), IGNORE, dtype=torch.long, device=device)
    labels[bi, qbase + 1] = val[bi, pick]
    return ids, labels, {"answer_ep": pick}


@torch.no_grad()
def evaluate(model, batch, levels):
    ids, labels, meta = batch
    logits, routing = model(ids, return_routing=True, levels=levels)
    loss = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                 labels.reshape(-1), ignore_index=IGNORE))
    scores, owners = routing["scores"][-1], routing["owners"][-1]
    if scores is None or owners is None:
        return loss, 0.0
    idx = scores.argmax(dim=-1)
    pred_owner = owners.gather(1, idx.unsqueeze(1)).squeeze(1)
    # owner 约定：L2 槽 = 段号；L4 槽 = 100 + episode 号（模型写入时打的偏移）
    pred_ep = torch.where(pred_owner >= 100, pred_owner - 100, pred_owner // EP_SEGS)
    return loss, float((pred_ep == meta["answer_ep"]).float().mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ldrop", type=float, default=0.0,
                    help="训练期随机把 L2 关掉的概率（强制模型学会用 L4）")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    ev = make(64, torch.Generator(device=device).manual_seed(9999), device)

    cfg = TraceFormerConfig(
        vocab_size=256, d_model=128, n_heads=4, n_layers=4, d_ff=512,
        segment_len=SEG, max_seq_len=512,
        n_l2=64, n_l3=64, n_l4=16, n_slot_tokens=4, mem_topk=1,
        decay_lambda=0.0, hit_bonus=0.0, lex_weight=2.0, idf_slots=True,
        episode_segments=EP_SEGS,
    )
    torch.manual_seed(0)
    model = TinyTraceformerLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(1)

    print("=" * 74)
    print(f"{EPISODES} 个 episode × {EP_SEGS} 段 × {SEG} token + 1 个查询段，"
          f"seq={EPISODES * EP_SEGS * SEG + SEG}")
    print(f"L4 框架：每 {EP_SEGS} 段归并一个，共 {EPISODES} 个")
    print("=" * 74)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        ids, labels, _ = make(args.batch, g, device)
        opt.zero_grad(set_to_none=True)
        # 层级 dropout：训练期随机把 L2 关掉，逼模型去用 L4。
        # 不做这个的话，L4 在训练时是"冗余分支"，会被模型直接无视
        # （和 docs/05 里"记忆分支被学掉"是同一个病）。
        lv = None
        if args.ldrop > 0 and float(torch.rand((), device=device, generator=g)) < args.ldrop:
            lv = ("L1", "L4")
        out = model(ids, levels=lv)
        loss = F.cross_entropy(out.reshape(-1, out.size(-1)), labels.reshape(-1),
                               ignore_index=IGNORE)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 500 == 0 or step == 1:
            print(f"  step {step:>4}  train_lm={float(loss):.3f}  ({time.time() - t0:.0f}s)",
                  flush=True)

    model.eval()
    cases = [
        ("全开 L1/L2/L3/L4", None),
        ("关掉 L4（L1/L2）", ("L1", "L2")),
        ("关掉 L2（L1/L4）", ("L1", "L4")),
    ]
    print("\n" + "=" * 74)
    print(f"{'allowed levels':<26}{'LM loss':>10}{'命中 episode':>14}")
    print("-" * 74)
    for name, lv in cases:
        loss, rec = evaluate(model, ev, lv)
        print(f"{name:<26}{loss:>10.3f}{rec:>13.1%}")
    print("=" * 74)
    print("「关掉 L2」那一行是判据：还能答对，就说明状态是 L4 框架带过去的。")


if __name__ == "__main__":
    main()
