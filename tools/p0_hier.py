"""L2→L3 晋升与记忆衰减的实测

手稿 2.2：短文本锁 L1，长文本逐级唤醒 L2（短期）、L3（长期）、L4（高层框架）。
这份实验专门回答两个问题：

  Q1  L2 写满之后，旧段会不会真的被晋升到 L3，并且还能被检索回来？
  Q2  衰减（score -= λ·log(1+age)）会不会把 L3 里的老记忆弄丢？

做法：把 L2 故意做小（n_l2=3），序列给 8 个内容段 —— 这样 8 次写入里有 5 次会
把旧槽顶进 L3。然后按"答案当前落在 L2 还是 L3"分组统计 recall@1。

用法：
    python tools/p0_hier.py --steps 1200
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
def evaluate(model, batch, n_l2):
    ids, labels, meta = batch
    logits, routing = model(ids, return_routing=True)
    loss = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                 labels.reshape(-1), ignore_index=IGNORE))
    scores = routing["scores"][-1]                 # 查询段的路由打分
    owners = routing["owners"][-1]                 # 每个槽是由第几段写进来的
    ans = meta["answer_seg"]
    if scores is None or owners is None:
        return loss, 0.0, 0.0, 0.0, 0

    idx = scores.argmax(dim=-1)                    # 选了哪个槽
    pred = owners.gather(1, idx.unsqueeze(1)).squeeze(1)
    hit = (pred == ans)

    # 答案段现在住在 L2 还是 L3？看它是否出现在 owners 的前 n_l2 列
    in_l2 = (owners[:, :n_l2] == ans.unsqueeze(1)).any(dim=1)
    r_all = float(hit.float().mean())
    r_l2 = float(hit[in_l2].float().mean()) if bool(in_l2.any()) else float("nan")
    r_l3 = float(hit[~in_l2].float().mean()) if bool((~in_l2).any()) else float("nan")
    l3_slots = int((~owners[:, :n_l2].eq(-1)).sum()) if owners is not None else 0
    return loss, r_all, r_l2, r_l3, int(l3_slots)


def run(decay, args, device, ev):
    cfg = TraceFormerConfig(
        vocab_size=256, d_model=128, n_heads=4, n_layers=4, d_ff=512,
        segment_len=args.seg, max_seq_len=512,
        n_l2=args.n_l2, n_l3=64, n_slot_tokens=4, mem_topk=1,
        decay_lambda=decay, hit_bonus=0.0, lex_weight=2.0, idf_slots=True,
    )
    torch.manual_seed(0)
    model = TinyTraceformerLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(1)

    t0 = time.time()
    for step in range(1, args.steps + 1):
        ids, labels, _ = make(args.batch, g, args.pairs, args.seg, device)
        opt.zero_grad(set_to_none=True)
        out = model(ids)
        loss = F.cross_entropy(out.reshape(-1, out.size(-1)), labels.reshape(-1),
                               ignore_index=IGNORE)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    model.eval()
    loss, r_all, r_l2, r_l3, l3_slots = evaluate(model, ev, args.n_l2)
    return {"decay": decay, "loss": loss, "all": r_all, "l2": r_l2, "l3": r_l3,
            "l3_slots": l3_slots, "sec": time.time() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=8)
    ap.add_argument("--seg", type=int, default=16)
    ap.add_argument("--n-l2", type=int, default=3, dest="n_l2",
                    help="L2 容量；故意做小，逼出 L2→L3 晋升")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    ev = make(64, torch.Generator(device=device).manual_seed(9999),
              args.pairs, args.seg, device)

    print("=" * 72)
    print(f"L2 容量={args.n_l2}，内容段={args.pairs}，段长={args.seg}，"
          f"seq={(args.pairs + 1) * args.seg}")
    print(f"→ 会有 {max(0, args.pairs - args.n_l2)} 个段被晋升进 L3")
    print("=" * 72)

    outs = []
    for decay in (0.0, 0.05):
        r = run(decay, args, device, ev)
        outs.append(r)
        print(f"  decay={decay:<5} LM loss={r['loss']:.3f}  "
              f"recall@1 全={r['all']:.1%}  L2内={r['l2']:.1%}  L3内={r['l3']:.1%}  "
              f"({r['sec']:.0f}s)", flush=True)

    print("\n" + "=" * 72)
    print(f"{'衰减 λ':<10}{'LM loss':>10}{'总 recall':>12}{'L2 内':>10}{'L3 内':>10}")
    print("-" * 72)
    for r in outs:
        print(f"{r['decay']:<10}{r['loss']:>10.3f}{r['all']:>11.1%}"
              f"{r['l2']:>10.1%}{r['l3']:>10.1%}")
    print("=" * 72)
    print("说明：L2 内 / L3 内 是按'答案段当前住在哪个池'分组的 recall@1。")
    print("     两边都高 = 晋升之后旧记忆仍然可检索（手稿 2.2 的分层下探成立）。")


if __name__ == "__main__":
    main()
