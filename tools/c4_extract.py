"""把 chinese-c4 的 .jsonl.zst 分片抽成纯文本语料。

每行是一个 JSON，字段 `text` 就是网页正文。
按字节上限截断（默认 300MB），够训一个几十 M 参数的模型了。

用法：
    python tools/c4_extract.py E:\\wiki\\c4_0000.jsonl.zst --out E:\\wiki\\c4.txt --max-mb 300
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import time

import zstandard as zstd

RE_NL = re.compile(r"\n{2,}")
RE_WS = re.compile(r"[ \t\u3000]+")


def clean(text: str) -> str:
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = RE_WS.sub(" ", t)
    t = RE_NL.sub("\n", t)
    return t.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-mb", type=float, default=300.0, dest="max_mb")
    ap.add_argument("--min-len", type=int, default=200, dest="min_len")
    args = ap.parse_args()

    limit = int(args.max_mb * 1024 * 1024)
    written = docs = 0
    t0 = time.time()
    dctx = zstd.ZstdDecompressor()

    with open(args.src, "rb") as fh:
        reader = dctx.stream_reader(fh)
        stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
        with open(args.out, "w", encoding="utf-8") as out:
            for line in stream:
                if written >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = clean(obj.get("text") or "")
                if len(text) < args.min_len:
                    continue
                out.write(text + "\n\n")
                written += len(text.encode("utf-8")) + 2
                docs += 1
                if docs % 5000 == 0:
                    print(f"  {docs:,} 篇 / {written / 1e6:.0f} MB / "
                          f"{time.time() - t0:.0f}s", flush=True)

    print(f"✅ {args.out}  {os.path.getsize(args.out) / 1e6:.0f} MB  "
          f"{docs:,} 篇  {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
