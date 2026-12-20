"""无注意力的两个积木：因果卷积混合 + 记忆查表融合。

这个文件的存在理由（docs/19 之后）：
    在 158M 规模上实测，注意力框架里的 Grid Memory **贡献是 0** ——
    模型学会了绕过它。既然"记忆 + 注意力"里记忆会被无视，
    那就干脆把注意力拿掉，让记忆成为**唯一**的跨段通路。

    GridOnlyBlock = 因果深度卷积（段内局部） + 记忆查表融合（跨段） + SwiGLU
    全程没有任何 QK^T 全序列注意力。

张量形状一律标在注释里（B=batch, T=段长, D=模型宽度, M=检索到的槽数）。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """比 LayerNorm 少一个偏置，数值更稳，是现在小模型的默认选择。"""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,D]
        var = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.w


class CausalConvMixer(nn.Module):
    """因果深度卷积：只看左边 k 个 token，**不是注意力**。

    普通卷积会看到右边（未来），所以左侧要 pad (k-1) 个 0 再裁掉尾部，
    这样 t 位置的输出只依赖 [t-k+1, t]。
    """

    def __init__(self, d: int, k: int = 5, dilation: int = 1):
        super().__init__()
        self.k = k
        self.dilation = int(max(1, dilation))
        self.norm = RMSNorm(d)
        self.dw = nn.Conv1d(d, d, kernel_size=k, groups=d, bias=True,
                            dilation=self.dilation)                      # 逐通道
        self.pw = nn.Linear(d, d)                                        # 通道混合
        self.gate = nn.Linear(d, d)                                      # 门控
        nn.init.zeros_(self.dw.bias)

    def set_dilation(self, d: int) -> None:
        self.dilation = int(max(1, d))
        self.dw.dilation = (self.dilation,)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B,T,D]
        h = self.norm(x).transpose(1, 2)              # [B,D,T]
        pad = (self.k - 1) * self.dilation
        h = F.pad(h, (pad, 0))                        # 左侧补 pad，因果
        h = self.dw(h)[..., : x.shape[1]]             # [B,D,T] 裁回原长
        h = h.transpose(1, 2)                         # [B,T,D]
        h = self.pw(h) * torch.sigmoid(self.gate(x))  # [B,T,D]
        return h


class MemoryFuse(nn.Module):
    """记忆查表融合：在**检索回来的 M 个槽**上做加权求和。

    注意这**不是** transformer 注意力：
      · 键/值是记忆板里的 M 条记录（M ≈ 2~8），不是整段序列；
      · 权重只在 M 个槽上归一化，复杂度 O(T·M)，与序列长度无关。

    没有记忆可查时返回 None，调用方直接跳过（残差为 0）。
    """

    def __init__(self, d: int):
        super().__init__()
        self.norm = RMSNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.gate = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.scale = d ** -0.5

    def forward(self, x: torch.Tensor, mem: torch.Tensor | None,
                mem_mask: torch.Tensor | None = None) -> torch.Tensor | None:
        # x: [B,T,D]   mem: [B,M,D]   mem_mask: [B,M]（True = 有效槽）
        if mem is None or mem.shape[1] == 0:
            return None
        q = self.q(self.norm(x))                      # [B,T,D]
        k = self.k(mem)                               # [B,M,D]
        v = self.v(mem)                               # [B,M,D]
        s = (q @ k.transpose(1, 2)) * self.scale      # [B,T,M]
        if mem_mask is not None:
            s = s.masked_fill(~mem_mask[:, None, :], float("-inf"))
        # 全被 mask 掉时 softmax 会出 NaN，先兜一下
        s = torch.nan_to_num(s, neginf=-1e4)
        w = torch.softmax(s, dim=-1)                  # [B,T,M] 只在 M 个槽上归一化
        fused = w @ v                                 # [B,T,D]
        g = torch.sigmoid(self.gate(x))               # [B,T,D]
        return self.out(fused * g)


class SwiGLU(nn.Module):
    """标准前馈（两个门），拿掉它模型会明显变笨。"""

    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w3 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class GridOnlyBlock(nn.Module):
    """一层：因果卷积（段内） -> 记忆查表（跨段） -> SwiGLU。

    和 Transformer 的对应关系：
        Attention  ->  CausalConvMixer + MemoryFuse
        FFN        ->  SwiGLU
    """

    def __init__(self, cfg):
        super().__init__()
        d, d_ff = cfg.d_model, cfg.d_ff
        self.conv_norm = RMSNorm(d)
        self.conv = CausalConvMixer(d, k=cfg.conv_kernel,
                                    dilation=int(getattr(cfg, "conv_dilation", 1)))
        self.fuse_norm = RMSNorm(d)
        self.fuse = MemoryFuse(d)
        self.ff_norm = RMSNorm(d)
        self.ff = SwiGLU(d, d_ff)

    def forward(self, x: torch.Tensor, mem: torch.Tensor | None = None,
                mem_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B,T,D]
        x = x + self.conv(self.conv_norm(x))                 # 局部混合，无注意力
        fused = self.fuse(self.fuse_norm(x), mem, mem_mask)  # 跨段记忆
        if fused is not None:
            x = x + fused
        x = x + self.ff(self.ff_norm(x))                     # 前馈
        return x
