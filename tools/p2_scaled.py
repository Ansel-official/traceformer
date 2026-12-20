"""P2：本地能撑到的最大规模 —— 33M 参数 / seq 2048

`docs/17` 的教训：小语料上比的是"过拟合速度"，不是架构。这次换两件事：
  1. **语料放大 60 倍**：用本机现成的 Python 源码（标准库 + torch 的 .py），约 70 MB
  2. **模型放大 25 倍**：d_model=512 / 8 层 / 8 头 ≈ 33M 参数

协议也改对了（`docs/17` 的要求）：
  · 主指标 = **best-val bpc**（早停口径），同时给出 loss 曲线
  · 两个模型同宽同层同预算，只换注意力能看到什么

本机的临界值（到了就停、准备上卡）：
  · 显存 OOM
  · 或单步 > 2 秒（意味着 3000 步要 2 小时以上，本地不划算）

用法：
    python tools/p2_scaled.py --steps 3000 --batch 2 --seq 2048
"""
from __future__ import annotations

import argparse
import math
import os
import site
import sys
import sysconfig
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import TinyStandardLM, TinyTraceformerLM  # noqa: E402


def _sources() -> list[str]:
    """跨平台的语料来源：解释器自带的 stdlib + site-packages 里的 .py。"""
    cands: list[str] = []
    try:
        cands.append(sysconfig.get_paths().get("stdlib", ""))
    except Exception:  # noqa: BLE001
        pass
    try:
        cands.extend(site.getsitepackages())
    except Exception:  # noqa: BLE001
        pass
    cands += [
        "/root/miniconda3/lib/python3.12",
        "/root/miniconda3/lib/python3.12/site-packages",
        r"C:\Program Files\Python311\Lib",
        r"E:\zephyr1\venv\Lib\site-packages\torch",
    ]
    out, seen = [], set()
    for p in cands:
        if p and os.path.isdir(p) and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def load_corpus(max_mb: float = 60.0) -> str:
    """把本机 Python 源码拼成语料。真实文本、免费、不联网。"""
    buf: list[str] = []
    total = 0
    limit = int(max_mb * 1024 * 1024)
    for root in _sources():
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in ("__pycache__", ".git", "test")]
            for fn in filenames:
                if not fn.endswith(".py"):
                    continue
                p = os.path.join(dirpath, fn)
                try:
                    if os.path.getsize(p) > 1_500_000:
                        continue
                    with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                        t = fh.read()
                except OSError:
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


def sample_batch(data, batch, seq_len, device, g):
    idx = torch.randint(0, data.numel() - seq_len - 1, (batch,), device=device, generator=g)
    offs = idx.unsqueeze(1) + torch.arange(seq_len + 1, device=device).unsqueeze(0)
    chunk = data[offs]
    return chunk[:, :-1], chunk[:, 1:]


def build(kind, cfg):
    return TinyStandardLM(cfg) if kind == "std" else TinyTraceformerLM(cfg)


def run(kind, cfg, args, device, train, val, vsize):
    torch.manual_seed(args.seed)
    model = build(kind, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    g = torch.Generator(device=device).manual_seed(args.seed + 1)
    evg = torch.Generator(device=device).manual_seed(12345)
    vx, vy = sample_batch(val, 32, args.seq, device, evg)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_bpc, curve = float("inf"), []
    use_amp = device.type == "cuda" and not args.no_amp
    # 纯滑动窗口对照：训练全程不读记忆（levels=()），用来分离"记忆的贡献"和"分段的贡献"
    LIVE_LEVELS = () if (kind == "trace" and args.no_memory) else None

    def fwd(tokens):
        # TinyStandardLM.forward 没有 levels 参数，只有 Traceformer 有
        return model(tokens, levels=LIVE_LEVELS) if kind == "trace" else model(tokens)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        x, y = sample_batch(train, args.batch, args.seq, device, g)
        opt.zero_grad(set_to_none=True)
        # 混合精度：6000D 上 fp32 只有 ~10 TFLOPS 有效吞吐，bf16 能快 3~5 倍
        if use_amp:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = fwd(x)
                loss = F.cross_entropy(logits.reshape(-1, vsize), y.reshape(-1))
        else:
            logits = fwd(x)
            loss = F.cross_entropy(logits.reshape(-1, vsize), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.eval_every == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                vl = float(F.cross_entropy(fwd(vx).reshape(-1, vsize), vy.reshape(-1)))
            model.train()
            bpc = vl / math.log(2)
            best_bpc = min(best_bpc, bpc)
            curve.append((step, float(loss.detach()), bpc))
            sps = (time.time() - t0) / step
            print(f"    {kind:<5} step {step:>5}  train={float(loss.detach()):.3f}  "
                  f"val_bpc={bpc:.3f}  best={best_bpc:.3f}  {sps * 1000:.0f} ms/step",
                  flush=True)
            if step == 1 and sps > 2.0:
                print(f"    ⚠️ 单步 {sps:.2f}s 超过 2s 临界值 —— 本地不划算", flush=True)

    peak = (torch.cuda.max_memory_allocated() / 1024**2) if device.type == "cuda" else float("nan")

    # 关键对照：同一个训练好的模型，把记忆关掉再评一次。
    # 这一步是为了分辨"到底是记忆在起作用，还是别的东西"（好得离谱时必须查）。
    mem_off = None
    if kind == "trace" and args.mem_off_check:
        model.eval()
        with torch.no_grad():
            vl = float(F.cross_entropy(model(vx, levels=("L1",)).reshape(-1, vsize),
                                       vy.reshape(-1)))
        mem_off = vl / math.log(2)
        print(f"    {kind} 关记忆 eval_bpc={mem_off:.3f}  (记忆贡献 {mem_off - (curve[-1][2] if curve else 0):+.3f})",
              flush=True)

    return {"kind": kind, "best": best_bpc, "last": curve[-1][2] if curve else float("nan"),
            "sec": time.time() - t0, "peak_mb": peak, "curve": curve, "mem_off": mem_off,
            "params": sum(p.numel() for p in model.parameters())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--seg", type=int, default=128)
    ap.add_argument("--d-model", type=int, default=512, dest="d_model")
    ap.add_argument("--n-layers", type=int, default=8, dest="n_layers")
    ap.add_argument("--n-heads", type=int, default=8, dest="n_heads")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--eval-every", type=int, default=250, dest="eval_every")
    ap.add_argument("--max-mb", type=float, default=60.0, dest="max_mb")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--kinds", nargs="+", default=["std", "trace"])
    ap.add_argument("--no-amp", action="store_true", dest="no_amp")
    ap.add_argument("--mem-off-check", action="store_true", dest="mem_off_check",
                    help="训练完再把记忆关掉评一次，分辨记忆的真实贡献")
    ap.add_argument("--no-memory", action="store_true", dest="no_memory",
                    help="训练全程禁用记忆读取（纯滑动窗口对照）")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))

    text = load_corpus(args.max_mb)
    stoi, itos = build_vocab(text, 512)
    data = encode(text, stoi)
    n = data.numel()
    cut = int(n * 0.95)
    train, val = data[:cut].to(device), data[cut:].to(device)

    print("=" * 78)
    print(f"语料：{n:,} 字符（{n / 1024 / 1024:.1f} M），词表 {len(itos)}，"
          f"训练 {cut:,} / 验证 {n - cut:,}")
    print(f"模型：d={args.d_model} L={args.n_layers} H={args.n_heads}，"
          f"seq={args.seq} seg={args.seg} batch={args.batch}")
    print(f"均匀猜测 bpc = {math.log2(len(itos)):.2f}")
    print("=" * 78)

    base = dict(vocab_size=len(itos), d_model=args.d_model, n_heads=args.n_heads,
                n_layers=args.n_layers, d_ff=args.d_model * 4, max_seq_len=args.seq,
                segment_len=args.seg, n_l2=32, n_l3=64, n_slot_tokens=4, mem_topk=2,
                decay_lambda=0.0, hit_bonus=0.0, lex_weight=2.0)

    outs = []
    for kind in args.kinds:
        try:
            outs.append(run(kind, TraceFormerConfig(**base), args, device, train, val, len(itos)))
        except torch.cuda.OutOfMemoryError:
            print(f"    {kind} OOM —— 本地到临界值了", flush=True)
            torch.cuda.empty_cache()
            outs.append({"kind": kind, "oom": True})

    print("\n" + "=" * 78)
    print(f"{'模型':<16}{'参数量':>12}{'best bpc':>11}{'final bpc':>11}{'峰值显存':>11}{'耗时':>8}")
    print("-" * 78)
    names = {"std": "标准Transformer", "trace": "Traceformer"}
    for r in outs:
        if r.get("oom"):
            print(f"{names[r['kind']]:<16}{'OOM':>12}")
            continue
        print(f"{names[r['kind']]:<16}{r['params']:>12,}{r['best']:>11.3f}"
              f"{r['last']:>11.3f}{r['peak_mb']:>10.0f}MB{r['sec']:>7.0f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
