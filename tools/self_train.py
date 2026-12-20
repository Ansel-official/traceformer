"""自训练闭环：审核通过的外部资料 → 写进训练池 → 从当前模型续训 → 新 checkpoint。

对应需求：「联网搜索后的资料会通过审核，不包含违规或其他风险的资料将被上传，
参与底层自我维护与训练里，让它自己也可以训练自己。」

闭环：
    联网搜索 → web_ingest.py（审核/去重/入库）
      → 本脚本： accepted.jsonl → 语料 → train_bpe.py --resume → 新 checkpoint
      → 记录 manifest（谁进了训练、训了多少步、val_bpc 前后）

用法：
    python tools\\self_train.py --ckpt checkpoints\\grid_c4_xl.pt --steps 300 --lr 5e-5
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def load_accepted(path: str) -> list[dict]:
    out = []
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accepted", default=os.path.join(ROOT, "data", "webcorpus", "accepted.jsonl"))
    ap.add_argument("--ckpt", required=True, help="从哪个 checkpoint 续训")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-chars", type=int, default=20_000_000, dest="max_chars")
    ap.add_argument("--mix-base", default=None, dest="mix_base",
                    help="混入一部分基础语料（防灾难性遗忘）")
    ap.add_argument("--base-chars", type=int, default=2_000_000, dest="base_chars")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    docs = load_accepted(args.accepted)
    if not docs:
        print("没有审核通过的资料，跳过自训练")
        return

    corpus_dir = os.path.join(ROOT, "data", "webcorpus")
    os.makedirs(corpus_dir, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    corpus_path = os.path.join(corpus_dir, f"self_{ts}.txt")
    total = 0
    with open(corpus_path, "w", encoding="utf-8") as fh:
        for d in docs:
            text = d.get("text", "")
            if not text:
                continue
            fh.write(text.strip() + "\n\n")
            total += len(text)
            if total >= args.max_chars:
                break
    print(f"审核通过资料 {len(docs)} 篇 → 自训练语料 {corpus_path}（{total / 1e6:.2f}M 字符）")

    # 混入基础语料：只训"网上的新资料"会让模型忘掉原来的分布
    if args.mix_base and os.path.exists(args.mix_base):
        with open(args.mix_base, "r", encoding="utf-8", errors="ignore") as fh, \
                open(corpus_path, "a", encoding="utf-8") as out:
            out.write("\n\n" + fh.read(args.base_chars) + "\n")
        print(f"混入基础语料 {args.mix_base} 前 {args.base_chars / 1e6:.1f}M 字符")

    tag = args.tag or f"self_{ts}"
    # 从 checkpoint 里读架构参数（不然默认 d=320 会和 grid_c4_xl 的 384 不匹配）
    arch_args = []
    try:
        import torch
        blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = blob.get("cfg", {})
        if cfg:
            arch_args = ["--d-model", str(cfg.get("d_model", 320)),
                         "--n-layers", str(cfg.get("n_layers", 8)),
                         "--n-heads", str(cfg.get("n_heads", 4)),
                         "--seg", str(cfg.get("segment_len", 64)),
                         "--seq", str(cfg.get("max_seq_len", 512))]
    except Exception as e:  # noqa: BLE001
        print("读 ckpt 架构参数失败（用默认）:", e)
    cmd = [
        PY, os.path.join(ROOT, "tools", "train_bpe.py"),
        "--steps", str(args.steps),
        "--eval-every", str(max(50, args.steps // 4)),
        "--lr", str(args.lr),
        "--sched", "constant",
        "--corpus-file", corpus_path,
        "--resume", args.ckpt,
        "--device", args.device,
        "--tag", tag,
    ] + arch_args
    print("执行：", " ".join(cmd))
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        print("自训练失败（退出码", r.returncode, "）")
        return

    manifest = os.path.join(corpus_dir, "manifest.jsonl")
    with open(manifest, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "ts": ts, "tag": tag, "n_docs": len(docs),
            "chars": total, "steps": args.steps, "lr": args.lr,
            "ckpt": args.ckpt, "corpus": corpus_path,
        }, ensure_ascii=False) + "\n")
    print(f"自训练完成 → checkpoints/{tag}.pt（manifest: {manifest}）")


if __name__ == "__main__":
    main()
