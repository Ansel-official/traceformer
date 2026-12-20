"""训一个 V-JEPA 式听觉前端（合成音频），验证 latent 预测能学。

    python tools/train_audio.py --steps 800 --device cpu --out checkpoints/audio_jepa.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from traceformer.audio import AudioJEPA  # noqa: E402

SR = 16000


def synth_audio(n: int = 4096, dur: float = 1.0) -> torch.Tensor:
    """合成音频：随机 2~4 个正弦波 + 噪声。"""
    t = torch.arange(int(dur * SR), dtype=torch.float32) / SR
    out = torch.zeros(n, len(t))
    for i in range(n):
        k = int(torch.randint(2, 5, (1,)))
        for _ in range(k):
            f = 100 + torch.rand(1).item() * 3900
            a = torch.rand(1).item() * 0.5 + 0.1
            ph = torch.rand(1).item() * 6.28
            out[i] += a * torch.sin(2 * 3.14159 * f * t + ph)
        out[i] += 0.02 * torch.randn(len(t))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="checkpoints/audio_jepa.pt")
    args = ap.parse_args()

    x = synth_audio().to(args.device)
    model = AudioJEPA(dim=args.dim).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    n = x.shape[0]
    t0 = time.time()
    best = 1e9
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n, (args.batch,), device=args.device)
        loss, _ = model(x[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == 1:
            print(f"step {step:>4}  loss={float(loss):.4f}  ({time.time()-t0:.1f}s)", flush=True)
            if float(loss) < best:
                best = float(loss)
                os.makedirs(os.path.dirname(args.out), exist_ok=True)
                torch.save({"state_dict": model.state_dict(), "dim": args.dim,
                            "loss": best}, args.out)
    print(f"✅ {args.out}  best latent-loss {best:.4f}")


if __name__ == "__main__":
    main()
