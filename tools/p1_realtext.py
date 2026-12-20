"""P1：换真实文本 —— 这套架构在自然语言上还成不成立？

前十个实验全是合成任务。这一章用**本机现成的真实语料**（工作区里的 .md/.txt，约 1.3 MB）
做 char-level 语言建模，看 Traceformer 和全量注意力在真实分布上差多少。

指标用 **bits-per-char（bpc）** —— 语言建模的标准单位，和合成任务的 loss 不可直接比。
    bpc = val_loss / ln(2)

两个模型同宽同层、同位置编码、同训练预算，唯一差别是注意力能看到什么：
    标准       ：全序列 256 token 全量因果注意力
    Traceformer：段 64 token 局部 + 从记忆里检索 top-k 段

用法：
    python tools/p1_realtext.py --steps 1500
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

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import TinyStandardLM, TinyTraceformerLM  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE = os.path.dirname(ROOT)


def load_corpus(max_files: int = 400, max_chars: int = 1_200_000) -> str:
    """把工作区里的 .md/.txt 拼起来。跳过 traceformer 自己的文档，避免自评。"""
    chunks: list[str] = []
    total = 0
    for dirpath, dirnames, filenames in os.walk(WORKSPACE):
        if "traceformer" in dirpath.replace("\\", "/").split("/"):
            continue
        dirnames[:] = [d for d in dirnames if d not in
                       ("node_modules", ".git", "__pycache__", ".venv", "dist", "build")]
        for fn in filenames:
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
            chunks.append(t)
            total += len(t)
            if total >= max_chars or len(chunks) >= max_files:
                return "".join(chunks)
    return "".join(chunks)


def build_vocab(text: str, vocab_size: int) -> tuple[dict[str, int], list[str]]:
    freq: dict[str, int] = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    top = sorted(freq.items(), key=lambda kv: -kv[1])[: vocab_size - 1]
    itos = [c for c, _ in top]
    stoi = {c: i for i, c in enumerate(itos)}
    stoi["<unk>"] = len(itos)
    return stoi, itos + ["<unk>"]


def encode(text: str, stoi: dict[str, int]) -> torch.Tensor:
    unk = stoi["<unk>"]
    return torch.tensor([stoi.get(c, unk) for c in text], dtype=torch.long)


def sample_batch(data: torch.Tensor, batch: int, seq_len: int, device, g):
    idx = torch.randint(0, data.numel() - seq_len - 1, (batch,), device=device, generator=g)
    offs = idx.unsqueeze(1) + torch.arange(seq_len + 1, device=device).unsqueeze(0)
    chunk = data[offs]                       # [B, seq+1]
    return chunk[:, :-1], chunk[:, 1:]


def build(kind, cfg):
    return TinyStandardLM(cfg) if kind == "std" else TinyTraceformerLM(cfg)


def run(kind, cfg, args, device, train, val, vsize):
    torch.manual_seed(args.seed)
    model = build(kind, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(args.seed + 1)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y = sample_batch(train, args.batch, args.seq, device, g)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, vsize), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % max(1, args.steps // 3) == 0 or step == 1:
            with torch.no_grad():
                vx, vy = sample_batch(val, 64, args.seq, device, g)
                vl = float(F.cross_entropy(model(vx).reshape(-1, vsize), vy.reshape(-1)))
            print(f"    {kind:<5} step {step:>4}  train={float(loss.detach()):.3f}  "
                  f"val_bpc={vl / math.log(2):.3f}  ({time.time() - t0:.0f}s)", flush=True)

    # 最终验证用 256 个窗口，压低采样噪声
    model.eval()
    with torch.no_grad():
        vx, vy = sample_batch(val, 256, args.seq, device,
                              torch.Generator(device=device).manual_seed(12345))
        vl = float(F.cross_entropy(model(vx).reshape(-1, vsize), vy.reshape(-1)))
    return {"kind": kind, "bpc": vl / math.log(2), "sec": time.time() - t0,
            "params": sum(p.numel() for p in model.parameters())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--seg", type=int, default=64)
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))

    text = load_corpus()
    stoi, itos = build_vocab(text, args.vocab)
    data = encode(text, stoi)
    n = data.numel()
    cut = int(n * 0.9)
    train, val = data[:cut].to(device), data[cut:].to(device)
    print("=" * 74)
    print(f"语料：{n:,} 字符（{n / 1024:.0f} KB），词表 {len(itos)}，"
          f"训练 {cut:,} / 验证 {n - cut:,}")
    print(f"seq={args.seq}  segment={args.seg}  steps={args.steps}  batch={args.batch}")
    print(f"均匀猜测的 bpc = log2({len(itos)}) = {math.log2(len(itos)):.2f}")
    print("=" * 74)

    base = dict(vocab_size=len(itos), d_model=128, n_heads=4, n_layers=4, d_ff=512,
                max_seq_len=args.seq, segment_len=args.seg,
                n_l2=32, n_l3=64, n_slot_tokens=4, mem_topk=2,
                decay_lambda=0.0, hit_bonus=0.0, lex_weight=2.0)

    outs = []
    for kind in ("std", "trace"):
        outs.append(run(kind, TraceFormerConfig(**base), args, device, train, val, len(itos)))

    print("\n" + "=" * 74)
    print(f"{'模型':<26}{'参数量':>10}{'val bpc':>10}{'耗时':>8}")
    print("-" * 74)
    names = {"std": "标准Transformer", "trace": "Traceformer"}
    for r in outs:
        print(f"{names[r['kind']]:<26}{r['params']:>10,}{r['bpc']:>10.3f}{r['sec']:>7.0f}s")
    print("=" * 74)
    gap = outs[1]["bpc"] - outs[0]["bpc"]
    print(f"Traceformer 相对标准 Transformer：{gap:+.3f} bpc（正数=更差）")


if __name__ == "__main__":
    main()
