"""分点堆权重 demo：锁旧权重 → 加新块 → 全部解锁 → 整体跑一遍（Ansel 18:21 方案）。

用法：python tools/progressive_demo.py
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from traceformer.progressive import ProgressiveStacker, trainable_count  # noqa: E402


def main() -> int:
    torch.manual_seed(0)
    base = nn.Sequential(nn.Linear(8, 8), nn.ReLU(), nn.Linear(8, 8))
    st = ProgressiveStacker(base)
    print("初始锁住：trainable =", trainable_count(base))

    x = torch.randn(16, 8)

    # 阶段 1：加一个新块（旧权重锁住，只训新块）
    new1 = st.grow(nn.Sequential(nn.Linear(8, 8), nn.ReLU()), name="stack_0")
    opt = torch.optim.SGD([p for p in new1.parameters()], lr=0.05)
    for _ in range(20):
        loss = new1(base(x)).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    print("阶段1 只训新块：trainable =", trainable_count(base), " loss = %.4f" % float(loss))

    # 阶段 2：再加一块
    new2 = st.grow(nn.Linear(8, 8), name="stack_1")
    print("阶段2 再加一块：trainable =", trainable_count(base))

    # 阶段 3：全部解锁 → 整体跑一遍
    st.unlock_all()
    opt2 = torch.optim.SGD([p for p in base.parameters() if p.requires_grad], lr=0.01)
    for _ in range(20):
        loss = base(x).pow(2).mean()
        opt2.zero_grad()
        loss.backward()
        opt2.step()
    print("阶段3 解锁整体跑：trainable =", trainable_count(base), " loss = %.4f" % float(loss))
    print("summary:", st.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
