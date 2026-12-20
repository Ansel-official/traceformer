"""§3.2 推理方案对比：顺序 vs 3.2.1（位置锚点）vs 3.2.3（keyword 锚点）。

指标：
  · 命中率（"做出来的概率"）
  · bpc（生成段质量）
  · 重复率（逻辑崩溃代理：4-gram 重复占比）
  · 守卫（GuardPipeline）verdict 分布

    python tools\\gen_eval.py --ckpt checkpoints\\grid_c4_xl.pt --prompts 6
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.guard import GuardPipeline  # noqa: E402
import gen_321 as G  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROMPTS = ["据报道，", "人工智能的发展", "在过去的几年里，", "中国经济的", "这项研究",
           "随着全球经济的", "高校招生的", "他走进房间，", "根据最新数据，", "这部电影"]


def repetition(text: str, n: int = 4) -> float:
    ids = [text[i:i + n] for i in range(max(0, len(text) - n + 1))]
    if not ids:
        return 0.0
    return 1.0 - len(set(ids)) / len(ids)


@torch.no_grad()
def run_one(model, tk, device, prompt, n_new, n_anchors, n_cand, T, top_k):
    pid = torch.tensor([tk.encode(prompt)], dtype=torch.long, device=device)
    guard = GuardPipeline()
    res = {}

    # 顺序
    seq = G.sequential(model, pid, n_new, T, top_k, device)
    seq_txt = tk.decode(seq[0, pid.shape[1]:].tolist())
    res["seq"] = dict(hit=None, text=seq_txt, bpc=G.bpc_of(model, seq, device),
                      rep=repetition(seq_txt),
                      verdict=guard.run(seq_txt).value if hasattr(guard.run(seq_txt), "value") else str(guard.run(seq_txt)))

    # 3.2.1 位置锚点
    out, hit, _ = G.gen_321(model, pid, n_new, n_anchors, n_cand, T, top_k, device,
                            anchor_mode="position", tk=tk)
    txt = tk.decode(out[0, pid.shape[1]:].tolist())
    res["3.2.1"] = dict(hit=hit, text=txt, bpc=G.bpc_of(model, out, device),
                        rep=repetition(txt), verdict=str(guard.run(txt)))

    # 3.2.3 keyword 锚点
    out2, hit2, _ = G.gen_321(model, pid, n_new, n_anchors, n_cand, T, top_k, device,
                              anchor_mode="keyword", tk=tk)
    txt2 = tk.decode(out2[0, pid.shape[1]:].tolist())
    res["3.2.3"] = dict(hit=hit2, text=txt2, bpc=G.bpc_of(model, out2, device),
                        rep=repetition(txt2), verdict=str(guard.run(txt2)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "grid_c4_xl.pt"))
    ap.add_argument("--prompts", type=int, default=6)
    ap.add_argument("--new", type=int, default=96)
    ap.add_argument("--anchors", type=int, default=2)
    ap.add_argument("--cand", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-k", type=int, default=40, dest="top_k")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    model, cfg, tk = G.load(args.ckpt, device)

    agg = {k: dict(n=0, hits=0, hit_n=0, bpc=0.0, rep=0.0, guard_pass=0) for k in ("seq", "3.2.1", "3.2.3")}
    for p in PROMPTS[: args.prompts]:
        r = run_one(model, tk, device, p, args.new, args.anchors, args.cand,
                    args.temperature, args.top_k)
        for k, v in r.items():
            a = agg[k]
            a["n"] += 1
            a["bpc"] += v["bpc"]
            a["rep"] += v["rep"]
            if v["hit"] is not None:
                a["hit_n"] += 1
                a["hits"] += v["hit"]
            a["guard_pass"] += 1 if "PASS" in v["verdict"].upper() else 0
    print("=" * 70)
    print(f"§3.2 对比  prompts={min(args.prompts, len(PROMPTS))}  new={args.new} "
          f"anchors={args.anchors} cand={args.cand} T={args.temperature}")
    print("=" * 70)
    for k in ("seq", "3.2.1", "3.2.3"):
        a = agg[k]
        hit = f"{a['hits']}/{a['hit_n']}" if a["hit_n"] else "—"
        print(f"  {k:6s}  bpc={a['bpc'] / a['n']:.3f}  重复率={a['rep'] / a['n']:.3f}  "
              f"guard_pass={a['guard_pass']}/{a['n']}  命中率={hit}")


if __name__ == "__main__":
    main()
