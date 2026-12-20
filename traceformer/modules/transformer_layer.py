"""标准 TransformerLayer —— 对照基线。

Pre-Norm + 全量因果注意力 + SwiGLU FFN。
这是要被打败的那个"臃肿的全量 Attention"。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import MultiHeadAttention


class FeedForward(nn.Module):
    """SwiGLU 前馈网络。

    输入:  x [B, T, D]
    输出:  y [B, T, D]
    参数:  3 * D * d_ff
    """

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)   # 门控分支
        self.w3 = nn.Linear(d_model, d_ff, bias=False)   # 值分支
        self.w2 = nn.Linear(d_ff, d_model, bias=False)   # 合并回 D

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))  # [B,T,d_ff] -> [B,T,D]


class TransformerLayer(nn.Module):
    """标准 Pre-Norm Transformer 块。

    输入:  x [B, T, D]
    输出:  y [B, T, D]（形状不变，层可任意堆叠）
    """

    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = MultiHeadAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 全量因果注意力：第 t 个 token 要看前面所有 token -> O(T^2)
        x = x + self.drop(self.attn(self.norm1(x)))      # [B,T,D]
        x = x + self.drop(self.ffn(self.norm2(x)))       # [B,T,D]
        return x
