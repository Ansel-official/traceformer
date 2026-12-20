"""训练一个 BPE 分词器（本机语料），给 GridOnlyLM 用。

为什么之前是字符级：省事、零依赖、调试直观。
但字符级一个 token 只有一个字，512 的上下文只能装 512 个字；
换成 BPE(vocab=8192) 之后同样的上下文能装 ~2000 字，模型的"有效视野"直接翻四倍。

语料：本机 .md（中文技术笔记）+ Python 源码（提供体量和结构）。

用法：
    python tools/build_bpe.py --vocab 8192
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "checkpoints")

MD_ROOTS = [r"D:\Backup\Documents\deepseek-harness\default-workspace", r"E:\zephyr1"]
PY_ROOTS = [r"C:\Program Files\Python311\Lib",
            r"E:\zephyr1\venv\Lib\site-packages"]


def gather(roots, exts, max_mb, skip=()):
    out, total, limit = [], 0, int(max_mb * 1024 * 1024)
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, files in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in
                           ("node_modules", ".git", "__pycache__", "dist", "build", ".venv")]
            for fn in files:
                if not fn.endswith(exts):
                    continue
                if any(s in dirpath for s in skip):
                    continue
                p = os.path.join(dirpath, fn)
                try:
                    if os.path.getsize(p) > 3_000_000:
                        continue
                    with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                        t = fh.read()
                except OSError:
                    continue
                if len(t) < 300:
                    continue
                out.append(t)
                total += len(t)
                if total >= limit:
                    return out, total
    return out, total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--md-mb", type=float, default=10.0, dest="md_mb")
    ap.add_argument("--py-mb", type=float, default=24.0, dest="py_mb")
    ap.add_argument("--corpus-file", default=None, dest="corpus_file",
                    help="直接用这个纯文本文件当语料（比如中文 C4 抽出来的）")
    ap.add_argument("--sample-mb", type=float, default=120.0, dest="sample_mb",
                    help="从大语料里均匀抽样多少 MB 来训 BPE（全量训太慢）")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.corpus_file:
        size = os.path.getsize(args.corpus_file)
        want = int(args.sample_mb * 1024 * 1024)
        # C4 分片本身是打散的，直接取前 want 字节就是有代表性的样本
        with open(args.corpus_file, "r", encoding="utf-8", errors="ignore") as fh:
            text = fh.read(want)
        corpus = [text]
        print(f"语料：{args.corpus_file}（{size / 1e6:.0f} MB）取前 "
              f"{len(text) / 1e6:.0f} MB 训 BPE")
    else:
        md, n_md = gather(MD_ROOTS, (".md", ".txt"), args.md_mb)
        py, n_py = gather(PY_ROOTS, (".py",), args.py_mb,
                          skip=("test", "tests", "_vendor"))
        corpus = md + py
        print(f"语料：md {n_md / 1e6:.1f}M 字符 + py {n_py / 1e6:.1f}M 字符 = 共 {len(corpus)} 篇")

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab,
        special_tokens=["<unk>", "<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(corpus, trainer=trainer)

    path = os.path.join(OUT, "bpe.json")
    tok.save(path)
    n_vocab = tok.get_vocab_size()
    print(f"✅ 词表 {n_vocab} -> {path}")

    # 快速体检：压缩率
    import random

    rng = random.Random(0)
    sample = "".join(rng.sample(corpus, min(50, len(corpus))))
    n_char = len(sample)
    n_tok = len(tok.encode(sample).ids)
    print(f"压缩率：{n_char} 字符 -> {n_tok} token（平均 {n_char / max(n_tok, 1):.2f} 字/token）")

    with open(os.path.join(OUT, "bpe_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"vocab_size": n_vocab, "chars_per_token": n_char / max(n_tok, 1)},
                  fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
