"""多模态 —— V-JEPA 视觉 + 听觉 + 文本融合（统一嵌入空间）。

- 视觉：`vision.VisionJEPA`（patch 级 latent 预测，无 attention）
- 听觉：`audio.AudioJEPA`（log-mel → patch 级 latent 预测）
- 文本：字符 n-gram 哈希 → 固定维度向量（轻量、可复现）
- 融合：各模态向量 L2 归一化后加权平均（缺失模态自动跳过）

用法::

    from traceformer.multimodal import MultiModalHub
    hub = MultiModalHub(dim=64)
    out = hub.fuse(text="一棵树", image=img, audio=wav)
    out["embedding"].shape   # [1, 64]
    out["modalities"]        # ["text", "vision", "audio"] 的子集
"""
from __future__ import annotations

import hashlib

import torch
import torch.nn.functional as F

from .audio import AudioJEPA
from .vision import VisionJEPA

__all__ = ["MultiModalHub", "text_embed"]


def text_embed(text: str, dim: int = 128) -> torch.Tensor:
    """字符 n-gram 哈希 → [1, dim] 单位向量（确定性）。"""
    v = torch.zeros(dim, dtype=torch.float32)
    t = str(text or "")
    for i in range(len(t)):
        for n in (1, 2, 3, 4):
            if i + n > len(t):
                break
            h = int(hashlib.md5(t[i:i + n].encode("utf-8")).hexdigest()[:8], 16)
            v[h % dim] += 1.0
    v = F.normalize(v, dim=0)
    return v.unsqueeze(0)


class MultiModalHub:
    """多模态 Hub：视觉 / 听觉 / 文本 → 统一 embedding。"""

    def __init__(self, dim: int = 128, img: int = 28, wav_len: int = 16384,
                 weights: dict | None = None):
        self.dim = int(dim)
        self.wav_len = int(wav_len)
        self.vision = VisionJEPA(img=img, patch=4, in_ch=1, dim=self.dim, depth=2)
        self.audio = AudioJEPA(n_mels=64, n_fft=512, hop=256, frames=64,
                               patch=8, dim=self.dim, depth=2)
        self.weights = weights or {"text": 1.0, "vision": 1.0, "audio": 1.0}

    # ---- 各模态编码（[B, D]）----
    def encode_text(self, text: str) -> torch.Tensor:
        return text_embed(text, self.dim)

    @torch.no_grad()
    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """image [B,1,H,W] 或 [1,H,W] → [B, D]。"""
        if image.dim() == 3:
            image = image.unsqueeze(0)
        h = self.vision.encode(image.float())        # [B,N,D]
        return h.mean(dim=1)

    @torch.no_grad()
    def encode_audio(self, wav: torch.Tensor) -> torch.Tensor:
        """wav [B,T] 或 [T] → [B, D]。"""
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        wav = wav.float()
        if wav.shape[-1] < self.wav_len:
            wav = F.pad(wav, (0, self.wav_len - wav.shape[-1]))
        else:
            wav = wav[..., :self.wav_len]
        a = self.audio
        mel = a.mel(wav)[:, None]                    # [B,1,F,T]
        want = 64                                    # AudioJEPA 的 frames 默认 64
        if mel.shape[-1] > want:
            mel = mel[..., :want]
        elif mel.shape[-1] < want:
            mel = F.pad(mel, (0, want - mel.shape[-1]))
        h = a.embed(mel)                             # [B,N,D]
        for blk in a.encoder:
            h = blk(h)
        return h.mean(dim=1)

    # ---- 融合 ----
    def fuse(self, text: str | None = None, image: torch.Tensor | None = None,
             audio: torch.Tensor | None = None) -> dict:
        vs, mods = [], []
        if text is not None:
            vs.append(F.normalize(self.encode_text(text), dim=-1) * self.weights.get("text", 1.0))
            mods.append("text")
        if image is not None:
            vs.append(F.normalize(self.encode_image(image), dim=-1) * self.weights.get("vision", 1.0))
            mods.append("vision")
        if audio is not None:
            vs.append(F.normalize(self.encode_audio(audio), dim=-1) * self.weights.get("audio", 1.0))
            mods.append("audio")
        if not vs:
            return {"embedding": torch.zeros(1, self.dim), "modalities": [], "weights": self.weights}
        emb = F.normalize(torch.stack(vs).sum(dim=0), dim=-1)
        return {"embedding": emb, "modalities": mods, "weights": self.weights}
