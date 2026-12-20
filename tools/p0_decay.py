"""记忆衰减到底有没有用？—— 用「同一 key 被更新多次」的诱饵集验证

上一章（docs/06）里衰减纯亏，因为那个任务里**每段记忆都有用**，没有"该忘的"。
衰减的价值只在"大量记忆会过期"时才显现。这个实验专门造这种场景：

    同一个 key 在多个段里出现过（值被反复更新），查询问的是 **最新值**。
    于是：检索到"任意一个"不够，必须检索到**最新的那一个**。
    不衰减 → 三个候选并列，命中率 ≈ 1/3；衰减 → 老的被压下去。

用法：
    python tools/p0_decay.py --steps 1200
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
N_KEYS = 4          # 4 个 key，每个出现 3 次 → 每个 key 有 3 个版本
REPEAT = 3


def make(b, g, seg, device):
    n_seg = N_KEYS * REPEAT
    n = (n_seg + 1) * seg
    ids = torch.full((b, n), FILL, dtype=torch.long, device=device)

    # 每个 key 恰好出现 REPEAT 次，位置随机打乱
    base_multiset = torch.arange(N_KEYS, device=device).repeat(REPEAT)
    order = torch.stack([base_multiset[torch.randperm(n_seg, device=device, generator=g)]
                         for _ in range(b)])                      # [B,n_seg]
    key = order + 8
    val = torch.randint(24, 40, (b, n_seg), device=device, generator=g)

    bi = torch.arange(b, device=device)
    for s in range(n_seg):
        ids[bi, s * seg] = key[:, s]
        ids[bi, s * seg + 1] = val[:, s]

    # 查询：随机挑一个 key；正解 = 该 key **最后一次**出现时的 value
    qk = torch.randint(0, N_KEYS, (b,), device=device, generator=g)   # 0..N_KEYS-1
    last_seg = torch.zeros(b, dtype=torch.long, device=device)
    ans_val = torch.zeros(b, dtype=torch.long, device=device)
    for s in range(n_seg):
        m = (key[:, s] - 8) == qk
        last_seg = torch.where(m, torch.full_like(last_seg, s), last_seg)
        ans_val = torch.where(m, val[:, s], ans_val)

    qbase = n_seg * seg
    ids[bi, qbase] = key[bi, last_seg]      # 再次出现该 key
    ids[bi, qbase + 1] = ASK
    labels = torch.full((b, n), IGNORE, dtype=torch.long, device=device)
    labels[bi, qbase + 1] = ans_val
    return ids, labels, {"answer_seg": last_seg}


@torch.no_grad()
def evaluate(model, batch):
    ids, labels, meta = batch
    logits, routing = model(ids, return_routing=True)
    loss = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                 labels.reshape(-1), ignore_index=IGNORE))
    scores, owners = routing["scores"][-1], routing["owners"][-1]
    idx = scores.argmax(dim=-1)
    pred = owners.gather(1, idx.unsqueeze(1)).squeeze(1)
    return loss, float((pred == meta["answer_seg"]).float().mean())


def run(decay, args, device, ev):
    cfg = TraceFormerConfig(
        vocab_size=256, d_model=128, n_heads=4, n_layers=4, d_ff=512,
        segment_len=args.seg, max_seq_len=1024,
        n_l2=64, n_l3=64, n_slot_tokens=4, mem_topk=1,
        decay_lambda=decay, hit_bonus=0.0, lex_weight=2.0, idf_slots=True,
    )
    torch.manual_seed(0)
    model = TinyTraceformerLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(1)
    t0 = time.time()
    for _ in range(args.steps):
        ids, labels, _ = make(args.batch, g, args.seg, device)
        opt.zero_grad(set_to_none=True)
        out = model(ids)
        loss = F.cross_entropy(out.reshape(-1, out.size(-1)), labels.reshape(-1),
                               ignore_index=IGNORE)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    loss, rec = evaluate(model, ev)
    return {"decay": decay, "loss": loss, "recall": rec, "sec": time.time() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seg", type=int, default=16)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    ev = make(64, torch.Generator(device=device).manual_seed(9999), args.seg, device)
    n_seg = N_KEYS * REPEAT

    print("=" * 70)
    print(f"诱饵集：{N_KEYS} 个 key × 每个 {REPEAT} 个版本 = {n_seg} 个内容段 + 1 个查询段")
    print(f"        seq={(n_seg + 1) * args.seg}，正解 = 该 key **最后一次**出现的值")
    print(f"        不衰减时的理论上限 ≈ 1/{REPEAT} = {1 / REPEAT:.0%}（三个版本并列）")
    print("=" * 70)

    outs = []
    for decay in (0.0, 0.05, 0.2):
        r = run(decay, args, device, ev)
        outs.append(r)
        print(f"  λ={decay:<5} LM loss={r['loss']:.3f}  命中最新版 recall={r['recall']:.1%}  "
              f"({r['sec']:.0f}s)", flush=True)

    print("\n" + "=" * 70)
    print(f"{'衰减 λ':<10}{'LM loss':>10}{'命中最新版':>14}")
    print("-" * 70)
    for r in outs:
        print(f"{r['decay']:<10}{r['loss']:>10.3f}{r['recall']:>13.1%}")
    print("=" * 70)


if __name__ == "__main__":
    main()
