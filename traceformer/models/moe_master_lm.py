"""MoeMasterLM —— 自研「零 attention」主模型 + MoE 专家 FFN（Trace MOE Master 模型版）。

架构（与手稿「不许有一点 trans」对齐）：
    token_emb + pos_emb
      → N × MoEMasterBlock：
            CausalConvMixer（段内局部混合，不是注意力）
          + MemoryFuse（跨段记忆查表，O(T·M)）
          + MoEFFN（N_experts 个 SwiGLU 专家 + top-k 路由）
      → norm_f → lm_head（权重绑定）

**没有任何 QK^T 全序列注意力**。MoE 路由是线性打分 + top-k，不含 attention。

用法::

    from traceformer.models.moe_master_lm import MoeMasterLM
    m = MoeMasterLM(cfg, n_experts=4, top_k=2)
    logits = m(idx)             # [B,N,V]
    load = m.expert_load()      # 每个专家的 token 份额（防塌陷监控用）
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.noattn import GridOnlyBlock, SwiGLU
from .grid_only import GridOnlyLM

__all__ = ["MoeFFN", "MoEMasterBlock", "MoeMasterLM"]


class MoeFFN(nn.Module):
    """MoE 前馈：top-k 路由（线性 logits），专家为 SwiGLU（共享同一 d/d_ff 尺寸）。"""

    def __init__(self, d: int, d_ff: int, n_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.n_experts = int(n_experts)
        self.top_k = int(min(top_k, n_experts))
        self.router = nn.Linear(d, self.n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLU(d, d_ff) for _ in range(self.n_experts)])
        self.last_load = None   # [n_experts] tensor：最近一次 forward 的 token 份额

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, dd = x.shape
        flat = x.reshape(-1, dd)
        logits = self.router(flat)                       # [N, E]
        probs = F.softmax(logits, dim=-1)
        topv, topi = probs.topk(self.top_k, dim=-1)      # [N, k]
        out = torch.zeros_like(flat)
        for k in range(self.top_k):
            idx, w = topi[:, k], topv[:, k]
            for e in range(self.n_experts):
                m = idx == e
                if bool(m.any()):
                    out[m] += w[m, None] * self.experts[e](flat[m])
        # 统计负载（防塌陷）
        with torch.no_grad():
            self.last_load = torch.bincount(topi.reshape(-1),
                                            minlength=self.n_experts).float().cpu()
        return out.reshape(b, t, dd)


class MoEMasterBlock(GridOnlyBlock):
    """GridOnlyBlock 的 MoE 版：把 SwiGLU 换成 MoeFFN。"""

    def __init__(self, cfg, n_experts: int = 4, top_k: int = 2):
        super().__init__(cfg)
        self.ff = MoeFFN(cfg.d_model, cfg.d_ff, n_experts=n_experts, top_k=top_k)


class MoeMasterLM(GridOnlyLM):
    """零 attention + MoE 的主模型（Trace MOE Master 的"模型版"）。"""

    def __init__(self, cfg, n_experts: int = 4, top_k: int = 2):
        super().__init__(cfg)
        self.n_experts = int(n_experts)
        self.top_k = int(min(top_k, n_experts))
        new_blocks = []
        for blk in self.blocks:
            nb = MoEMasterBlock(cfg, n_experts=self.n_experts, top_k=self.top_k)
            # 继承原 block 的权重（conv / fuse），FFN 用新初始化的 MoE
            nb.conv.load_state_dict(blk.conv.state_dict())
            nb.fuse.load_state_dict(blk.fuse.state_dict())
            new_blocks.append(nb)
        self.blocks = nn.ModuleList(new_blocks)

    @torch.no_grad()
    def expert_load(self):
        loads = [b.ff.last_load for b in self.blocks if getattr(b, "ff", None) is not None
                 and getattr(b.ff, "last_load", None) is not None]
        if not loads:
            return None
        return torch.stack(loads).mean(0)
