"""§1.2 轻量级意图分类：小型神经网络（TinyMLP）。

手稿 §1.2：由**小型神经网络**作为分流/路由层，判断当前请求属于什么。
本模块：6 维统计特征 → 隐藏 24 → 3 类（short_chat / long_analysis / complex_reasoning）。

训练时用现有规则分流器打标签（行为克隆），保证与旧行为一致；
`IntentRouter(nn_model=model)` 即可切成神经网络分流（参数 < 250，CPU 微秒级）。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

INTENT_NAMES = ("short_chat", "long_analysis", "complex_reasoning")


def feature_vector(features, n_turns: int = 1) -> list[float]:
    """FeatureSet → 11 维特征（长度/字数/关键词/占比/废话/疑问/轮数/4 组提示词计数）。"""
    n = float(features.n_tokens)
    nc = float(features.stats.get("n_chars", 0) or 0)
    kw = float(len(features.keywords))
    kr = float(features.stats.get("keyword_ratio", 0.0) or 0.0)
    fr = float(getattr(features, "fluff_ratio", 0.0) or 0.0)
    text = "".join(getattr(features, "words", [])[:512]).lower()
    hq = 1.0 if ("?" in text or "？" in text) else 0.0
    from .policy import _COMPLEX_HINTS, _LONG_HINTS, _MATH_HINTS, _STRONG_COMPLEX
    hints = [
        math.log1p(sum(1 for h in _COMPLEX_HINTS if h in text)),
        math.log1p(sum(1 for h in _LONG_HINTS if h in text)),
        math.log1p(sum(1 for h in _MATH_HINTS if h in text)),
        math.log1p(sum(1 for h in _STRONG_COMPLEX if h in text)),
    ]
    return [math.log1p(n), math.log1p(nc), kw / 8.0, kr, fr, hq,
            math.log1p(n_turns), *hints]


class IntentMLP(nn.Module):
    """§1.2 的小型神经网络分流器。"""

    def __init__(self, in_dim: int = 11, hidden: int = 24, n_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_classes)
        )
        self.in_dim = in_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict(self, features, n_turns: int = 1) -> tuple[str, list[float]]:
        with torch.no_grad():
            x = torch.tensor([feature_vector(features, n_turns)], dtype=torch.float32)
            p = torch.softmax(self.net(x), dim=-1)[0]
        idx = int(p.argmax())
        return INTENT_NAMES[idx], [float(v) for v in p]


def load_intent_mlp(path: str) -> IntentMLP:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    m = IntentMLP(in_dim=blob.get("in_dim", 11), hidden=blob.get("hidden", 24))
    m.load_state_dict(blob["state_dict"])
    m.eval()
    return m
