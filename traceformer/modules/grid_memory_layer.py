"""GridMemoryLayer —— Traceformer 的基本块。

结构上刻意和 TransformerLayer 逐行对应，只把"注意力"这一块换掉：

    TransformerLayer:  x -> LN -> 全量因果注意力(x)   -> +残差 -> LN -> FFN -> +残差
    GridMemoryLayer:   x -> LN -> 稀疏聚焦注意力(x, mem) -> +残差 -> LN -> FFN -> +残差

参数量与 TransformerLayer 严格一致（记忆的 K/V 复用 k_proj / v_proj），
这样对比表里"参数量"那一列可以直接对应，不用打折扣。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .sparse_focus import SparseFocusAttention
from .transformer_layer import FeedForward


class GridMemoryLayer(nn.Module):
    """输入:  x [B, T, D]，mem [B, M, D]（可为 None）
    输出:  y [B, T, D]
    """

    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d_model)
        self.attn = SparseFocusAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d_model)
        self.ffn = FeedForward(cfg.d_model, cfg.d_ff)
        self.drop = nn.Dropout(cfg.dropout)
        # 与 GridOnly 对齐：可选因果卷积（dilation cycle 同 GridOnly）
        _cyc = tuple(getattr(cfg, "conv_dilation_cycle", ()) or ())
        self.conv = None
        if _cyc:
            from .noattn import CausalConvMixer
            self.conv = CausalConvMixer(
                cfg.d_model, k=int(getattr(cfg, "conv_kernel", 5)),
                dilation=int(getattr(cfg, "conv_dilation", 1)))

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor | None = None,
        mem_mask: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # 同样的残差骨架，只是注意力只看 L1 + top-k 记忆槽
        if self.conv is not None:
            x = x + self.drop(self.conv(x))                          # 段内因果卷积（对齐 GridOnly）
        x = x + self.drop(self.attn(self.norm1(x), mem, mem_mask, anchor_mask))   # [B,T,D]
        x = x + self.drop(self.ffn(self.norm2(x)))                   # [B,T,D]
        return x
