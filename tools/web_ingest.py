"""联网资料审核 → 合格才进训练池（self-training 的数据入口）。

输入：JSONL，每行 `{"url": ..., "title": ..., "text": ...}`（联网搜索/抓取的结果）
流程：过 `DocumentReviewer` → 去重 → 合格写进 `data/webcorpus/accepted.jsonl`
      不合格写进 `rejected.jsonl`（带原因），并打印统计。

用法：
    python tools\\web_ingest.py --input search.jsonl
    python tools\\web_ingest.py --input search.jsonl --out data\\webcorpus
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.review import DocumentReviewer, digest_of  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="搜索结果 JSONL")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "webcorpus"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    accepted_path = os.path.join(args.out, "accepted.jsonl")
    rejected_path = os.path.join(args.out, "rejected.jsonl")

    seen = set()
    if os.path.exists(accepted_path):
        for line in open(accepted_path, encoding="utf-8"):
            try:
                seen.add(json.loads(line).get("digest", ""))
            except json.JSONDecodeError:
                pass

    rv = DocumentReviewer()
    n_in = n_acc = n_rej = n_dup = 0
    with open(args.input, encoding="utf-8") as fh, \
            open(accepted_path, "a", encoding="utf-8") as fa, \
            open(rejected_path, "a", encoding="utf-8") as fr:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            n_in += 1
            text = rec.get("text", "")
            r = rv.review(text, rec.get("url", ""))
            d = r.digest or hashlib.sha256(text.encode()).hexdigest()[:16]
            if r.accept and d in seen:
                n_dup += 1
                continue
            if r.accept:
                n_acc += 1
                seen.add(d)
                fa.write(json.dumps({
                    "url": rec.get("url", ""), "title": rec.get("title", ""),
                    "digest": d, "score": round(r.score, 3),
                    "chars": len(text), "text": text,
                }, ensure_ascii=False) + "\n")
            else:
                n_rej += 1
                fr.write(json.dumps({
                    "url": rec.get("url", ""), "title": rec.get("title", ""),
                    "digest": d, "reasons": r.reasons, "chars": len(text),
                }, ensure_ascii=False) + "\n")
    print(f"输入 {n_in} 条：通过 {n_acc}，拒绝 {n_rej}，重复 {n_dup}")
    print(f"合格 -> {accepted_path}")
    print(f"拒绝 -> {rejected_path}")


if __name__ == "__main__":
    main()
