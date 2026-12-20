"""训一个 V-JEPA 式的视觉前端（MNIST 或合成数据），验证 latent 预测能学。

    python tools/train_vision.py --steps 2000 --out checkpoints/vision_jepa.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from traceformer.vision import VisionJEPA  # noqa: E402

MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def load_mnist(cache: str = r"E:\wiki\mnist.npz"):
    if not os.path.exists(cache):
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        print("下载 MNIST ...", flush=True)
        urllib.request.urlretrieve(MNIST_URL, cache)
    z = np.load(cache)
    x = z["x_train"][:20000].astype(np.float32) / 255.0       # [N,28,28]
    x = torch.from_numpy(x).unsqueeze(1)                      # [N,1,28,28]
    return x


def synthetic(n: int = 20000) -> torch.Tensor:
    """没有网络时的兜底：随机方块 / 条纹图。"""
    x = torch.zeros(n, 1, 28, 28)
    for i in range(n):
        r = torch.rand(4) * 24
        x[i, 0, int(r[0]):int(r[0]) + 4, int(r[1]):int(r[1]) + 4] = 1.0
        if torch.rand(1).item() < 0.5:
            x[i, 0, :, int(r[2]):int(r[2]) + 2] = 0.5
    return x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="checkpoints/vision_jepa.pt")
    args = ap.parse_args()

    try:
        x = load_mnist()
        print("数据：MNIST", tuple(x.shape), flush=True)
    except Exception as e:
        print("MNIST 下载失败 → 合成数据：", e, flush=True)
        x = synthetic()

    dev = torch.device(args.device)
    x = x.to(dev)
    model = VisionJEPA(dim=args.dim).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    n = x.shape[0]
    t0 = time.time()
    best = 1e9
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n, (args.batch,), device=dev)
        loss, _ = model(x[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0 or step == 1:
            print(f"step {step:>5}  loss={float(loss):.4f}  ({time.time()-t0:.1f}s)", flush=True)
            if float(loss) < best:
                best = float(loss)
                os.makedirs(os.path.dirname(args.out), exist_ok=True)
                torch.save({"state_dict": model.state_dict(), "dim": args.dim,
                            "loss": best}, args.out)
    print(f"✅ {args.out}  best latent-loss {best:.4f}")


if __name__ == "__main__":
    main()
