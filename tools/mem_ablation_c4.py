"""在真实中文 C4 语料上测记忆贡献：同一个模型，关掉记忆再评一次。

    python tools/mem_ablation_c4.py --ckpt checkpoints/grid_c4.pt

评测集用 c4.txt 的最后 4%（和训练时的验证集同一段，但这里重新按字符切）。
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import GridOnlyLM  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def eval_bpc(model, ids, seq, n_windows=16, state_on=True):
    """对 ids 里随机窗口算平均 token 级 bpc。"""
    device = ids.device
    g = torch.Generator(device=device).manual_seed(0)
    tot, n = 0.0, 0
    model.memory_off = not state_on
    with torch.no_grad():
        for _ in range(n_windows):
            start = int(torch.randint(0, max(1, ids.numel() - seq - 1), (1,),
                                       generator=g, device=device).item())
            chunk = ids[start: start + seq + 1]
            x, y = chunk[:-1].unsqueeze(0), chunk[1:].unsqueeze(0)
            st = model.init_state(1, device)
            logits = model(x, state=st)
            loss = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                                         y.reshape(-1)))
            tot += loss
            n += 1
    model.memory_off = False
    return tot / max(n, 1) / math.log(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "grid_c4.pt"))
    ap.add_argument("--corpus", default=r"E:\wiki\c4.txt")
    ap.add_argument("--tail-mb", type=float, default=6.0, dest="tail_mb")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    blob = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = TraceFormerConfig(**blob["cfg"])
    model = GridOnlyLM(cfg).to(device).eval()
    model.load_state_dict(blob["state_dict"])

    tok = Tokenizer.from_file(os.path.join(ROOT, "checkpoints", "bpe.json"))
    size = os.path.getsize(args.corpus)
    skip = int(size * 0.96)
    with open(args.corpus, "r", encoding="utf-8", errors="ignore") as fh:
        fh.seek(skip)
        text = fh.read(int(args.tail_mb * 1024 * 1024))
    ids = torch.tensor(tok.encode(text).ids, dtype=torch.long, device=device)
    print(f"评测集 {len(text) / 1e6:.1f} MB 字符 -> {ids.numel() / 1e6:.2f}M tokens  "
          f"seq={args.seq}  windows={args.windows}")

    on = eval_bpc(model, ids, args.seq, args.windows, state_on=True)
    off = eval_bpc(model, ids, args.seq, args.windows, state_on=False)
    print(f"\n  记忆 ON  bpc = {on:.4f}")
    print(f"  记忆 OFF bpc = {off:.4f}")
    print(f"  记忆贡献     = {off - on:+.4f}  （正数 = 记忆有用）")


if __name__ == "__main__":
    main()
