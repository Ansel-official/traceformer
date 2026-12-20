"""注意力内核（可替换积木）

这个文件只做一件事：给定 q/k/v 和可见性 mask，算出注意力输出。
基线 TransformerLayer 和 Traceformer 的 SparseFocus 共用它，
保证两条链路的参数、数值实现完全一致，对比才有意义。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# 因果 mask 缓存：key = (长度, device)，避免每步重新生成 [T,T] 的 bool 矩阵
_MASK_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def causal_mask(n: int, device: torch.device) -> torch.Tensor:
    """返回 [n, n] 的 bool 矩阵，True = 该位置可见（允许 query 看 key）。"""
    key = (n, str(device))
    m = _MASK_CACHE.get(key)
    if m is None:
        m = torch.ones(n, n, dtype=torch.bool, device=device).tril()
        _MASK_CACHE[key] = m
    return m


def attention_kernel(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    mask: torch.Tensor | None = None,
    causal: bool = False,
    impl: str = "sdpa",
    p: float = 0.0,
    scale: float | None = None,
    softcap: float = 0.0,
) -> torch.Tensor:
    """注意力内核。

    q: [B, H, Tq, Dh]   k: [B, H, Tk, Dh]   v: [B, H, Tk, Dh]
    mask: 可广播到 [B, H, Tq, Tk] 的 bool 张量，True = 可见
    causal: mask 为 None 时是否启用纯因果（要求 Tq == Tk）
    softcap: >0 时对 logits 做 s <- cap·tanh(s/cap)，即手稿里的"动态范围 limiter"。
             它必须物化 logits，所以只能在 eager 路径上实现（sdpa 不支持）。
    返回: [B, H, Tq, Dh]
    """
    if softcap > 0:
        impl = "eager"  # sdpa 内核无法插入 softcap

    if impl == "eager":
        # 显式物化分数矩阵：这一步就是 O(Tq*Tk) 显存的来源
        s = q @ k.transpose(-2, -1)                      # [B,H,Tq,Tk]
        if scale is not None:
            s = s * scale
        if softcap > 0:
            # 动态范围 limiter：把 logits 压到 (-softcap, +softcap)
            # 好处：注意力权重的最强/最弱之比被限死，不会出现一个 token 吃掉全部权重
            s = softcap * torch.tanh(s / softcap)
        if mask is not None:
            s = s.masked_fill(~mask, float("-inf"))
        elif causal:
            assert q.shape[-2] == k.shape[-2], "隐式因果要求 Tq == Tk"
            s = s.masked_fill(~causal_mask(q.shape[-2], q.device), float("-inf"))
        s = s.softmax(dim=-1)
        if p > 0:
            s = F.dropout(s, p)
        return s @ v

    # sdpa：融合内核，不落下 [Tq,Tk]（但计算量依然是 O(Tq*Tk)，省的是显存不是算力）
    if mask is not None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=p)
    return F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=causal)


def split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """[B, T, D] -> [B, H, T, Dh]"""
    b, t, d = x.shape
    return x.view(b, t, n_heads, d // n_heads).transpose(1, 2)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """[B, H, T, Dh] -> [B, T, D]"""
    b, h, t, dh = x.shape
    return x.transpose(1, 2).reshape(b, t, h * dh)


class MultiHeadAttention(nn.Module):
    """标准多头自注意力。

    输入:  x [B, T, D]
    输出:  y [B, T, D]
    参数:  4 * D * D（q/k/v/o，无 bias）
    """

    def __init__(self, cfg):
        super().__init__()
        self.h = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.impl = cfg.attn_impl
        self.dropout = cfg.dropout
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        q = split_heads(self.q_proj(x), self.h)          # [B,H,T,Dh]
        k = split_heads(self.k_proj(x), self.h)
        v = split_heads(self.v_proj(x), self.h)
        p = self.dropout if self.training else 0.0
        out = attention_kernel(
            q, k, v, mask=attn_mask, causal=True, impl=self.impl, p=p, scale=self.scale
        )                                                # [B,H,T,Dh]
        return self.o_proj(merge_heads(out))             # [B,T,D]
