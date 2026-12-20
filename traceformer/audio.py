"""Traceformer 听觉前端 —— V-JEPA 式「声谱 patch 级 latent 预测」。

流程：
    waveform [B, T]
      → log-mel 频谱 [B, 1, n_mels, frames]   （torch.stft + 三角 mel 滤波器）
      → PatchEmbed（Conv2d patch×patch）→ patch tokens [B, N, D]
      → 随机遮住一部分 patch → 小编码器（1D 卷积混合，无 attention）
      → predictor 预测被遮 patch 的 latent（target = 原 patch 表示，stop-grad）

与视觉版 `vision.py` 同一套思路（V-JEPA 式 latent 预测）。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mel_filterbank(n_mels: int, n_fft: int, sr: int = 16000) -> torch.Tensor:
    """[n_mels, n_fft//2+1] 三角 mel 滤波器（纯 torch）。"""
    def hz_to_mel(f):
        return 2595.0 * torch.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    n_bins = n_fft // 2 + 1
    mels = torch.linspace(hz_to_mel(torch.tensor(0.0)),
                          hz_to_mel(torch.tensor(sr / 2.0)), n_mels + 2)
    hz = mel_to_hz(mels)
    freqs = torch.linspace(0.0, sr / 2.0, n_bins)
    fb = torch.zeros(n_mels, n_bins)
    for i in range(n_mels):
        lo, ce, hi = hz[i], hz[i + 1], hz[i + 2]
        left = (freqs - lo) / max((ce - lo).item(), 1e-6)
        right = (hi - freqs) / max((hi - ce).item(), 1e-6)
        fb[i] = torch.clamp(torch.minimum(left, right), min=0.0)
    return fb


class LogMelSpec(nn.Module):
    def __init__(self, n_mels: int = 64, n_fft: int = 512, hop: int = 256, sr: int = 16000):
        super().__init__()
        self.n_fft = n_fft
        self.hop = hop
        self.register_buffer("fb", _mel_filterbank(n_mels, n_fft, sr))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: [B, T]
        spec = torch.stft(wav, n_fft=self.n_fft, hop_length=self.hop,
                          win_length=self.n_fft, return_complex=True)
        mag = spec.abs()                                   # [B, F, frames]
        mel = torch.einsum("mf,bft->bmt", self.fb, mag)    # [B, n_mels, frames]
        return torch.log1p(mel)                            # [B, n_mels, frames]


class AudioPatchEmbed(nn.Module):
    def __init__(self, n_mels: int = 64, frames: int = 64, patch: int = 8, dim: int = 128):
        super().__init__()
        self.proj = nn.Conv2d(1, dim, kernel_size=patch, stride=patch)
        n = (n_mels // patch) * (frames // patch)
        self.n = n
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # [B,1,F,T] -> [B,N,D]
        h = self.proj(x).flatten(2).transpose(1, 2)
        return h + self.pos


class _MixBlock(nn.Module):
    def __init__(self, dim: int, k: int = 3):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, dim, kernel_size=k, padding=k // 2)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h = self.conv(h).transpose(1, 2)
        return x + h + self.ff(x)


class AudioJEPA(nn.Module):
    def __init__(self, n_mels: int = 64, n_fft: int = 512, hop: int = 256,
                 frames: int = 64, patch: int = 8, dim: int = 128, depth: int = 2,
                 mask_ratio: float = 0.4):
        super().__init__()
        self.mel = LogMelSpec(n_mels, n_fft, hop)
        self.patch = patch
        self.embed = AudioPatchEmbed(n_mels, frames, patch, dim)
        self.encoder = nn.ModuleList([_MixBlock(dim) for _ in range(depth)])
        self.predictor = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                       nn.Linear(dim, dim))
        self.mask_ratio = mask_ratio

    def forward(self, wav: torch.Tensor):
        mel = self.mel(wav)[:, None]                       # [B,1,F,T]
        # 时间维补到 patch 的整数倍
        t = mel.shape[-1]
        pad = (-t) % self.patch
        if pad:
            mel = F.pad(mel, (0, pad))
        h = self.embed(mel)                                # [B,N,D]
        target = h.detach()
        b, n, d = h.shape
        m = max(1, int(n * self.mask_ratio))
        idx = torch.randperm(n, device=wav.device)[:m]
        mask = torch.zeros(n, dtype=torch.bool, device=wav.device)
        mask[idx] = True
        h = h.clone()
        h[:, mask] = self.embed.mask_token
        for blk in self.encoder:
            h = blk(h)
        pred = self.predictor(h[:, mask])
        tgt = target[:, mask]
        loss = F.smooth_l1_loss(pred, tgt)
        loss = loss + (1.0 - (F.normalize(pred, dim=-1) * F.normalize(tgt, dim=-1)).sum(-1)).mean()
        return loss, (pred, tgt)
