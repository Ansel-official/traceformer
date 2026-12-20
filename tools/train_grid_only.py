"""训练一个「没有注意力」的 GridOnlyLM，并在同一语料上和标准 Transformer 对比。

语料默认用本机所有 .md 文档（主要中文技术笔记），做字符级建模。

用法：
    python tools/train_grid_only.py --steps 8000 --d-model 256 --n-layers 8
    python tools/train_grid_only.py --steps 8000 --baseline      # 顺带训一个同规模 Transformer
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import GridOnlyLM, TinyStandardLM  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "checkpoints")


def gather_markdown(max_mb: float = 12.0) -> str:
    """把本机所有 .md 拼成语料（中文技术笔记为主，天然带 Markdown 结构）。"""
    roots = [r"D:\Backup\Documents\deepseek-harness\default-workspace",
             r"E:\zephyr1"]
    buf, total, limit = [], 0, int(max_mb * 1024 * 1024)
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, files in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in
                           ("node_modules", ".git", "__pycache__", "dist", "build")]
            for fn in files:
                if not fn.endswith((".md", ".txt")):
                    continue
                p = os.path.join(dirpath, fn)
                try:
                    if os.path.getsize(p) > 2_000_000:
                        continue
                    with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                        t = fh.read()
                except OSError:
                    continue
                if len(t) < 200:
                    continue
                buf.append(t)
                total += len(t)
                if total >= limit:
                    return "".join(buf)
    return "".join(buf)


def build_vocab(text: str, vocab_size: int):
    freq: dict[str, int] = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    top = sorted(freq.items(), key=lambda kv: -kv[1])[: vocab_size - 1]
    itos = [c for c, _ in top] + ["<unk>"]
    stoi = {c: i for i, c in enumerate(itos)}
    return stoi, itos


def encode(text: str, stoi: dict[str, int]) -> torch.Tensor:
    unk = stoi["<unk>"]
    return torch.tensor([stoi.get(c, unk) for c in text], dtype=torch.long)


def sample_batch(data, batch, seq, device, g):
    idx = torch.randint(0, data.numel() - seq - 1, (batch,), device=device, generator=g)
    offs = idx.unsqueeze(1) + torch.arange(seq + 1, device=device).unsqueeze(0)
    chunk = data[offs]
    return chunk[:, :-1], chunk[:, 1:]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--seg", type=int, default=64)
    ap.add_argument("--d-model", type=int, default=256, dest="d_model")
    ap.add_argument("--n-layers", type=int, default=8, dest="n_layers")
    ap.add_argument("--n-heads", type=int, default=4, dest="n_heads")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eval-every", type=int, default=500, dest="eval_every")
    ap.add_argument("--baseline", action="store_true", help="顺带训一个同规模标准 Transformer")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="grid_only")
    ap.add_argument("--recency", type=int, default=2,
                    help="无条件带上最近 K 段的记忆（0=只用 TAG 检索）")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    os.makedirs(CKPT, exist_ok=True)

    text = gather_markdown()
    stoi, itos = build_vocab(text, args.vocab)
    data = encode(text, stoi).to(device)
    cut = int(data.numel() * 0.95)
    train, val = data[:cut], data[cut:]
    print("=" * 74)
    print(f"语料 {data.numel():,} 字符（{data.numel() / 1024 / 1024:.2f} M），"
          f"词表 {len(itos)}（实际 unique {len(set(text))}）")
    print(f"训练 {train.numel():,} / 验证 {val.numel():,}   均匀猜测 bpc={math.log2(len(itos)):.2f}")
    print("=" * 74)

    base = dict(vocab_size=len(itos), d_model=args.d_model, n_heads=args.n_heads,
                n_layers=args.n_layers, d_ff=args.d_model * 4,
                segment_len=args.seg, max_seq_len=args.seq,
                n_l2=64, n_l3=256, n_slot_tokens=4, mem_topk=2,
                decay_lambda=0.0, hit_bonus=0.0, lex_weight=2.0, conv_kernel=5,
                recency_slots=args.recency)

    def train_one(kind: str):
        cfg = TraceFormerConfig(**base)
        torch.manual_seed(0)
        model = (GridOnlyLM(cfg) if kind == "grid" else TinyStandardLM(cfg)).to(device)
        n_par = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.1)
        g = torch.Generator(device=device).manual_seed(7)
        evg = torch.Generator(device=device).manual_seed(999)
        vx, vy = sample_batch(val, 32, args.seq, device, evg)
        best = float("inf")
        t0 = time.time()
        for step in range(1, args.steps + 1):
            x, y = sample_batch(train, args.batch, args.seq, device, g)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, len(itos)), y.reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % args.eval_every == 0 or step == 1:
                model.eval()
                with torch.no_grad():
                    vl = float(F.cross_entropy(model(vx).reshape(-1, len(itos)), vy.reshape(-1)))
                model.train()
                bpc = vl / math.log(2)
                best = min(best, bpc)
                print(f"  {kind:<5} step {step:>5}  train={float(loss.detach()):.3f}  "
                      f"val_bpc={bpc:.3f}  best={best:.3f}  "
                      f"({(time.time() - t0) / step * 1000:.0f} ms/step)", flush=True)
        model.eval()
        return model, cfg, n_par, best, time.time() - t0

    model, cfg, n_par, best, sec = train_one("grid")
    out = os.path.join(CKPT, f"{args.tag}.pt")
    torch.save({"state_dict": model.state_dict(), "cfg": vars(cfg),
                "stoi": stoi, "itos": itos, "best_bpc": best,
                "arch": "grid_only", "steps": args.steps}, out)
    print(f"\n✅ 已保存 {out}（{n_par:,} 参数，best bpc {best:.3f}，{sec:.0f}s）")

    if args.baseline:
        smodel, scfg, sn, sbest, ssec = train_one("std")
        sout = os.path.join(CKPT, f"{args.tag}_std.pt")
        torch.save({"state_dict": smodel.state_dict(), "cfg": vars(scfg),
                    "stoi": stoi, "itos": itos, "best_bpc": sbest,
                    "arch": "standard", "steps": args.steps}, sout)
        print(f"\n📊 对比（同步数/同宽度）：")
        print(f"   GridOnly   {n_par:>10,} 参数   best bpc {best:.3f}   {sec:.0f}s")
        print(f"   Standard   {sn:>10,} 参数   best bpc {sbest:.3f}   {ssec:.0f}s")
        print(f"   差值 {best - sbest:+.3f} bpc（负数=GridOnly 更好）")


if __name__ == "__main__":
    main()
