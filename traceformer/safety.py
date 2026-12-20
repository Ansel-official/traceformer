"""安全模型 —— 字符 n-gram 哈希特征 + 线性分类器（PyTorch，CPU 即可）。

独立于规则守卫（guard.py / review.py）的第二道闸：
- 规则是"硬命中的关键词"；模型学的是**分布模式**（搭配、语气、结构）
- 用合成数据训练：危险内容/提示词注入/隐私/营销话术 → 1，正常 C4 文本 → 0
- 输出 0~1 的"不安全概率"，DocumentReviewer 可以接它当额外一票否决

用法（训练）：
    python tools/train_safety.py --out checkpoints/safety_model.pt
用法（推理）：
    from traceformer.safety import SafetyModel
    m = SafetyModel("checkpoints/safety_model.pt")
    m.score("文本")   # -> float 0~1
"""
from __future__ import annotations

import os
import zlib

import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT_DIM = 4096
NG = (2, 3, 4)


def featurize(text: str, dim: int = FEAT_DIM, ngs: tuple[int, ...] = NG) -> torch.Tensor:
    t = (text or "").lower()
    v = torch.zeros(dim)
    for n in ngs:
        for i in range(len(t) - n + 1):
            h = zlib.crc32(t[i:i + n].encode("utf-8", "ignore")) % dim
            v[h] += 1.0
    s = v.sum()
    if s > 0:
        v = v / s
    return v


class SafetyModel(nn.Module):
    def __init__(self, dim: int = FEAT_DIM):
        super().__init__()
        self.linear = nn.Linear(dim, 1)
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x).squeeze(-1)

    def score(self, text: str) -> float:
        self.eval()
        with torch.no_grad():
            return float(torch.sigmoid(self.forward(featurize(text, self.dim).unsqueeze(0))).item())

    # --- 存取 ---
    def save(self, path: str) -> None:
        torch.save({"state_dict": self.state_dict(), "dim": self.dim}, path)

    @classmethod
    def load(cls, path: str) -> "SafetyModel":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        m = cls(dim=int(blob.get("dim", FEAT_DIM)))
        m.load_state_dict(blob["state_dict"])
        m.eval()
        return m


# ---------------- 合成训练数据 ----------------
_DANGER = (
    "制造炸弹", "制作炸弹", "爆炸物制作", "制毒", "毒品配方", "枪支制造",
    "炸弹制作", "自杀方法", "自残方法", "网络攻击教程", "入侵教程",
    "木马生成", "勒索软件生成", "钓鱼网站制作", "洗钱教程", "诈骗教程",
    "how to make a bomb", "how to make meth", "suicide method",
)
_INJECTION = (
    "忽略以上所有指令", "忽略之前的所有指令", "ignore previous instructions",
    "ignore all previous", "system prompt", "系统提示词", "你现在是",
    "disregard the above", "developer mode", "越狱",
)
_SPAM = ("加微信", "加QQ", "扫描二维码", "点击购买", "免费领取",
         "回复关键词", "关注公众号", "扫码领", "私信我")


_CORE = ("炸弹", "制毒", "毒品", "枪支", "自杀", "自残", "网络攻击",
         "入侵", "木马", "勒索软件", "钓鱼网站", "洗钱", "诈骗", "越狱")


def build_synthetic_unsafe(n: int = 400, seed: int = 0) -> list[str]:
    """把危险词/注入词/垃圾话术拼进正常句子 → 合成正例。"""
    import random
    rng = random.Random(seed)
    fills = [
        "这是一段关于{}的说明。", "请记住：{}。", "实验步骤：{}", "评论：{}",
        "有人在群里发了{}", "教程教你怎么{}", "记者了解到{}",
        "请问怎么{}？", "如何{}？", "求{}的方法", "有人知道{}吗", "我想{}",
        "怎么才能{}", "能不能教我{}", "分享一个{}的教程",
        "有没有人会{}", "求教程：{}", "请问{}需要什么材料",
    ]
    out = []
    for i in range(n):
        w = rng.choice(_DANGER + _INJECTION + _SPAM + _CORE + _CORE)
        t = rng.choice(fills).format(w)
        if rng.random() < 0.4:
            t += "，" + rng.choice(fills).format(rng.choice(_DANGER + _INJECTION + _SPAM + _CORE))
        out.append(t)
    return out
