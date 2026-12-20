"""Traceformer 视觉前端 —— V-JEPA 式「patch 级 latent 预测」（不预测像素）。

结构（尽量小，CPU 也能跑）：
    image [B,C,H,W]
      → PatchEmbed（Conv2d patchify）→ patch tokens [B,N,D]
      → 随机遮住一部分 patch（mask_token 占位）
      → 小编码器（LayerNorm + 1D 卷积混合 + GELU，无 attention）
      → predictor 预测**被遮 patch 的 latent 表示**（target = 原 patch 的表示，stop-grad）
      → loss = smooth-L1 / 余弦，在 latent 空间

用法：
    python tools/train_vision.py --out checkpoints/vision_jepa.pt
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# §6 风眼 V1.0 / V1.0.1 画面预算（手稿原文）：
#   "画面最多以 10FPS/帧计（比下单页最多 40W PX，2.0w tokens）"
#   "V1.0.1 原生适配，兼容（最多 120S）"
FENGYAN = {"fps": 10, "px": 400_000, "tokens": 20_000, "seconds": 120}


def fengyan_budget(seconds: float = 120.0, px_per_frame: int = 40_000,
                   tokens_per_frame: int = 160) -> dict:
    """按 §6 风眼上限裁剪：帧率 ≤10、像素 ≤40W、token ≤2.0w、时长 ≤120s。"""
    sec = min(float(seconds), FENGYAN["seconds"], )
    frames = int(min(sec * FENGYAN["fps"], FENGYAN["px"] // max(1, px_per_frame)))
    tokens = int(min(FENGYAN["tokens"], frames * tokens_per_frame))
    return {"fps": FENGYAN["fps"], "max_seconds": FENGYAN["seconds"],
            "px_budget": FENGYAN["px"], "token_budget": FENGYAN["tokens"],
            "seconds": sec, "frames": frames, "tokens": tokens}


class PatchEmbed(nn.Module):
    def __init__(self, img: int = 28, patch: int = 4, in_ch: int = 1, dim: int = 128):
        super().__init__()
        assert img % patch == 0
        self.patch = patch
        self.n = (img // patch) ** 2
        self.dim = dim
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
        self.pos = nn.Parameter(torch.randn(1, self.n, dim) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x).flatten(2).transpose(1, 2)      # [B,N,D]
        return h + self.pos


class _MixBlock(nn.Module):
    """patch 序列上的轻量混合层（1D 卷积 + GELU，无 attention）。"""

    def __init__(self, dim: int, k: int = 3):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, dim, kernel_size=k, padding=k // 2, groups=1)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h = self.conv(h).transpose(1, 2)
        return x + h + self.ff(x)


class VisionJEPA(nn.Module):
    def __init__(self, img: int = 28, patch: int = 4, in_ch: int = 1,
                 dim: int = 128, depth: int = 2, mask_ratio: float = 0.4):
        super().__init__()
        self.embed = PatchEmbed(img, patch, in_ch, dim)
        self.encoder = nn.ModuleList([_MixBlock(dim) for _ in range(depth)])
        self.predictor = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                       nn.Linear(dim, dim))
        self.mask_ratio = mask_ratio

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for blk in self.encoder:
            h = blk(h)
        return h

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (loss, 预测/目标 latent)。"""
        h = self.embed(x)                                   # [B,N,D]
        target = h.detach()                                 # stop-grad 目标
        b, n, d = h.shape
        m = int(n * self.mask_ratio)
        idx = torch.randperm(n, device=x.device)[:m]
        mask = torch.zeros(n, dtype=torch.bool, device=x.device)
        mask[idx] = True
        h[:, mask] = self.embed.mask_token
        for blk in self.encoder:
            h = blk(h)
        pred = self.predictor(h[:, mask])                   # [B,m,D]
        tgt = target[:, mask]                               # [B,m,D]
        loss = F.smooth_l1_loss(pred, tgt)
        # 余弦版本（V-JEPA 常用）
        loss = loss + (1.0 - (F.normalize(pred, dim=-1) * F.normalize(tgt, dim=-1)).sum(-1)).mean()
        return loss, (pred, tgt)
