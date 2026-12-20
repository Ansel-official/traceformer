"""Sparse Focus —— 稀疏聚焦注意力（手稿里的核心那一句）

    "只 L1 池信息 + 从上位中 keyword 拼接进行稀疏 attention 计算"

实现方式：把 L1（当前 segment）的 K/V 和检索到的记忆槽 K/V 直接拼起来算一次注意力，
但用 mask 把"不该看见的"全部关掉：
    - L1 内部：因果可见（token 只能看自己和左边的）
    - 记忆槽：段首检索到的，全部全局可见（它们本来就来自更早的段）

计算量: O(T * (T + M))，T = segment_len，M = mem_topk * n_slot_tokens
对比全量: O(N^2)，N = 整条序列长度
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .attention import attention_kernel, causal_mask, merge_heads, split_heads


class SparseFocusAttention(nn.Module):
    """稀疏聚焦注意力。

    输入:
        x        [B, T, D]  当前处理池 L1 的输入
        mem      [B, M, D]  检索到的记忆槽隐向量（None = 纯局部注意力）
        mem_mask [B, M]     bool，True = 该记忆位有效
    输出:
        y        [B, T, D]

    参数: 4 * D * D，和 MultiHeadAttention 完全相同
          —— 记忆的 K/V 复用同一组投影，所以"加记忆"不增加任何参数。
    """

    def __init__(self, cfg):
        super().__init__()
        self.h = cfg.n_heads
        self.impl = cfg.attn_impl
        self.dropout = cfg.dropout
        self.scale = cfg.head_dim**-0.5
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.o_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        # 记忆分支的独立门控（初值 1.0 = 一开始就让它参与）
        # 为什么不用"把记忆拼进同一个 softmax"：实测那样模型会直接学会忽略记忆
        # （loss 带记忆/不带记忆差 0.0000），因为初始化时记忆是噪声，竞争不过 L1。
        self.mem_gate = nn.Parameter(torch.ones(1))
        self.cfg = cfg

    def forward(
        self,
        x: torch.Tensor,
        mem: torch.Tensor | None = None,
        mem_mask: torch.Tensor | None = None,
        anchor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, t, _ = x.shape
        q = split_heads(self.q_proj(x), self.h)                  # [B,H,T,Dh]
        k = split_heads(self.k_proj(x), self.h)                  # [B,H,T,Dh]
        v = split_heads(self.v_proj(x), self.h)
        p = self.dropout if self.training else 0.0

        # L1：段内稠密因果注意力
        if anchor_mask is None:
            a1 = attention_kernel(q, k, v, causal=True, impl=self.impl, p=p, scale=self.scale)
        else:
            # §3.3 局部密度聚焦：只允许看 keyword 锚点 + 自身邻域窗口（仍因果）
            w = int(getattr(self.cfg, "anchor_window", 8))
            idx = torch.arange(t, device=x.device)
            causal = idx[None, :] <= idx[:, None]                     # [Tq,Tk]
            local = (idx[None, :] - idx[:, None]).abs() <= w          # [Tq,Tk]
            allow = causal & (anchor_mask[:, None, :] | local[None, :, :])
            allow = allow[:, None, :, :].expand(b, self.h, t, t)
            a1 = attention_kernel(q, k, v, mask=allow, impl=self.impl, p=p,
                                  scale=self.scale)

        if mem is None or mem.shape[1] == 0:
            return self.o_proj(merge_heads(a1))                   # [B,T,D]

        # 记忆：独立的一次交叉注意力，再按门控加回 L1 分支
        m = mem.shape[1]
        mk = split_heads(self.k_proj(mem), self.h)                # [B,H,M,Dh] 复用 k_proj
        mv = split_heads(self.v_proj(mem), self.h)                # [B,H,M,Dh] 复用 v_proj
        if mem_mask is None:
            mm = torch.ones(b, 1, t, m, dtype=torch.bool, device=x.device)
        else:
            mm = mem_mask[:, None, None, :].expand(b, -1, t, -1)  # [B,1,T,M]
        a2 = attention_kernel(q, mk, mv, mask=mm, impl=self.impl, p=p, scale=self.scale)

        return self.o_proj(merge_heads(a1 + self.mem_gate * a2))  # [B,T,D]
