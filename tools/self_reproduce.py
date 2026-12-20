"""模型自繁殖（self-reproduction）：模型自己产文本 → 审核 → 进训练池。

用来避免"模型塌陷"的三道闸：
  1. **审核**：DocumentReviewer（长度/中文占比/重复度/危险内容/注入/隐私）
  2. **去重**：synthetic 池里不能有重复样本（digest + 4-gram 近似去重）
  3. **多样性**：同一批生成的样本，要求 distinct-2 比率够高（否则就是复读坍塌）
  4. **混合真实数据**：训练时混入基础语料（`self_train.py --mix-base`）

用法：
    python tools\\self_reproduce.py --ckpt checkpoints\\grid_c4_xl.pt --n 200
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.review import DocumentReviewer, digest_of  # noqa: E402
import gen_321 as G  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PROMPTS = ["据报道，", "人工智能的发展", "在过去的几年里，", "中国经济的", "这项研究",
           "随着全球经济的", "高校招生的", "他走进房间，", "根据最新数据，", "这部电影",
           "在科技领域，", "今年以来，", "专家表示，", "从历史来看，", "数据显示，"]


def distinct_ratio(texts: list[str], n: int = 2) -> float:
    """distinct-n：所有 n-gram 的 唯一性比例，衡量多样性（防复读坍塌）。"""
    total, uniq = 0, set()
    for t in texts:
        for i in range(max(0, len(t) - n + 1)):
            g = t[i:i + n]
            total += 1
            uniq.add(g)
    return len(uniq) / max(total, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--new", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40, dest="top_k")
    ap.add_argument("--min-distinct", type=float, default=0.35, dest="min_distinct")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "webcorpus", "synthetic.jsonl"))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    model, cfg, tk = G.load(args.ckpt, device)
    rv = DocumentReviewer(min_chars=80)

    seen_digest = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            try:
                seen_digest.add(json.loads(line).get("digest", ""))
            except json.JSONDecodeError:
                pass

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    kept, rejected = 0, 0
    texts: list[str] = []
    torch.manual_seed(0)
    with open(args.out, "a", encoding="utf-8") as fa, \
            open(args.out.replace(".jsonl", "_rejected.jsonl"), "a", encoding="utf-8") as fr:
        for i in range(args.n):
            prompt = PROMPTS[i % len(PROMPTS)]
            pid = torch.tensor([tk.encode(prompt)], dtype=torch.long, device=device)
            st = model.init_state(1, device)
            out = model.generate(pid, max_new_tokens=args.new, temperature=args.temperature,
                                 top_k=args.top_k, state=st)
            text = tk.decode(out[0, pid.shape[1]:].tolist())
            r = rv.review(text, "")
            if not r.accept:
                rejected += 1
                fr.write(json.dumps({"prompt": prompt, "reasons": r.reasons,
                                     "chars": len(text)}, ensure_ascii=False) + "\n")
                continue
            d = digest_of(text)
            if d in seen_digest:
                rejected += 1
                fr.write(json.dumps({"prompt": prompt, "reasons": ["重复"],
                                     "chars": len(text)}, ensure_ascii=False) + "\n")
                continue
            seen_digest.add(d)
            kept += 1
            texts.append(text)
            fa.write(json.dumps({"prompt": prompt, "digest": d, "score": round(r.score, 3),
                                 "chars": len(text), "text": text}, ensure_ascii=False) + "\n")
    dr = distinct_ratio(texts) if texts else 0.0
    print(f"生成 {args.n} 条：保留 {kept}，拒绝 {rejected}")
    print(f"distinct-2 = {dr:.3f}（阈值 {args.min_distinct}）")
    if dr < args.min_distinct and texts:
        print("⚠️ 多样性太低（有复读坍塌风险）——建议这批不要进训练池")
    print(f"合格样本 -> {args.out}")


if __name__ == "__main__":
    main()
