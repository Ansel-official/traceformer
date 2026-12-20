"""把中文维基的 dump 抽成纯文本语料。

输入：`zhwiki-latest-pages-articles*.xml-*.bz2`（245MB 压缩，解开约 700MB XML）
输出：一行一段的纯文本 .txt（保留中文段落，丢掉模板/表格/参考文献）

用法：
    python tools/wiki_extract.py E:\wiki\zh1.bz2 --out E:\wiki\zh1.txt
"""
from __future__ import annotations

import argparse
import bz2
import html
import os
import re
import sys
import time

# ---- 清洗规则（按顺序生效）----
RE_COMMENT = re.compile(r"<!--.*?-->", re.S)
RE_REF = re.compile(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>", re.S)
RE_TEMPLATE = re.compile(r"\{\{[^{}]*\}\}", re.S)
RE_TABLE = re.compile(r"\{\|.*?\|\}", re.S)
RE_FILE = re.compile(r"\[\[(?:File|文件|Image|图像|Category|分类):[^\]]*\]\]", re.I)
RE_LINK = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
RE_EXT_LINK = re.compile(r"\[https?://[^\]]*\]")
RE_HTML = re.compile(r"<[^>]+>")
RE_QUOTE = re.compile(r"'{2,}")
RE_HEADING = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.M)
RE_MULTI_NL = re.compile(r"\n{2,}")
RE_CJK = re.compile(r"[\u4e00-\u9fff]")

RE_PAGE_TEXT = re.compile(r"<text[^>]*>(.*?)</text>", re.S)


def clean(wiki: str) -> str:
    t = html.unescape(wiki)
    t = RE_COMMENT.sub("", t)
    t = RE_REF.sub("", t)
    for _ in range(6):                       # 模板嵌套，多剥几轮
        new = RE_TEMPLATE.sub("", t)
        if new == t:
            break
        t = new
    t = RE_TABLE.sub("", t)
    t = RE_FILE.sub("", t)
    t = RE_LINK.sub(r"\1", t)
    t = RE_EXT_LINK.sub("", t)
    t = RE_HTML.sub("", t)
    t = RE_QUOTE.sub("", t)
    t = RE_HEADING.sub(r"\1", t)
    t = t.replace("&nbsp;", " ").replace("\u3000", " ")
    t = RE_MULTI_NL.sub("\n", t)
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-mb", type=float, default=600.0, dest="max_mb")
    ap.add_argument("--min-cjk", type=int, default=40, dest="min_cjk",
                    help="一段至少多少汉字才留")
    args = ap.parse_args()

    out_path = args.out or os.path.splitext(args.src)[0] + ".txt"
    limit = int(args.max_mb * 1024 * 1024)
    written = pages = kept = 0
    buf: list[str] = []
    t0 = time.time()

    with bz2.open(args.src, "rt", encoding="utf-8", errors="ignore") as fh, \
            open(out_path, "w", encoding="utf-8") as out:
        data = fh.read()                      # 700MB 一次性读入，本机内存够
        for m in RE_PAGE_TEXT.finditer(data):
            pages += 1
            text = clean(m.group(1))
            for para in text.split("\n"):
                para = para.strip()
                if len(para) < 30:
                    continue
                if len(RE_CJK.findall(para)) < args.min_cjk:
                    continue
                buf.append(para)
                kept += 1
            if pages % 20000 == 0:
                chunk = "\n".join(buf)
                out.write(chunk + "\n")
                written += len(chunk.encode("utf-8"))
                buf.clear()
                print(f"  {pages:,} 页 / {kept:,} 段 / "
                      f"{written / 1e6:.0f} MB / {time.time() - t0:.0f}s", flush=True)
                if written >= limit:
                    break
        if buf:
            out.write("\n".join(buf) + "\n")

    size = os.path.getsize(out_path) / 1e6
    print(f"✅ {out_path}  {size:.0f} MB   {pages:,} 页 / {kept:,} 段 / "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
