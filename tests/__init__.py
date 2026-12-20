"""tests 包的公共夹具（不依赖 pytest，用 stdlib unittest）。"""
from __future__ import annotations

import os
import sys

import torch

# 让 `python -m unittest discover -s tests` 能找到包
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from traceformer.config import TraceFormerConfig  # noqa: E402


def tiny_cfg(**kw) -> TraceFormerConfig:
    """测试专用的小配置：CPU 上也秒过。"""
    base = dict(
        vocab_size=64,
        d_model=32,
        n_heads=2,
        n_layers=1,
        d_ff=64,
        max_seq_len=512,
        segment_len=16,
        n_slot_tokens=2,
        tag_dim=16,
        n_l2=4,
        n_l3=8,
        n_l4=4,
        mem_topk=2,
    )
    base.update(kw)
    return TraceFormerConfig(**base)


def rand_hidden(b=2, t=16, d=32) -> torch.Tensor:
    return torch.randn(b, t, d)
