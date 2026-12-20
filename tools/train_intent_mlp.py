"""训练 §1.2 小型神经网络意图分流器（行为克隆自规则分流器）。

用法：
    python tools/train_intent_mlp.py
"""
from __future__ import annotations

import os
import random
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.ingest import RuleIngestor  # noqa: E402
from traceformer.intent_model import INTENT_NAMES, IntentMLP, feature_vector  # noqa: E402
from traceformer.policy import Intent, IntentRouter  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_TEMPLATES = [
    "你好", "在吗", "今天天气怎么样", "帮我看看这个", "谢谢",
    "请分析一下这份报告的主要结论和依据", "这篇论文的方法部分有哪些不足",
    "把这个表整理成要点", "解释一下 Transformer 的注意力机制",
    "证明：任意凸函数在区间上的最大值必在端点取得",
    "推导这个公式并说明每一步的假设", "设计一个分布式训练的实验方案并对比基线",
    "帮我写一个实现：用 Python 做一个 LRU 缓存，并加单元测试",
    "为什么这个程序会报内存不足，怎么修复和优化",
]


def build_dataset(n: int = 1600, seed: int = 0):
    rng = random.Random(seed)
    ing = RuleIngestor(tag_dim=32, top_k=8, vocab_size=16384)
    router = IntentRouter()
    corpus = ""
    for cand in (r"E:\wiki\c4_all.txt", os.path.join(ROOT, "c4_all.txt")):
        if os.path.exists(cand):
            with open(cand, "r", encoding="utf-8", errors="ignore") as f:
                corpus = f.read(4_000_000)
            break
    X, Y = [], []
    for _ in range(n):
        r = rng.random()
        if r < 0.5 and corpus:
            i = rng.randrange(0, max(1, len(corpus) - 300))
            ln = rng.choice([4, 10, 20, 40, 80, 160, 300])
            text = corpus[i:i + ln]
        elif r < 0.8:
            text = "".join(rng.choice(_TEMPLATES) for _ in range(rng.randint(1, 3)))
        else:
            text = "".join(rng.choice(_TEMPLATES) for _ in range(rng.randint(1, 8)))
        n_turns = rng.randint(1, 8)
        f = ing.run_text(text)
        intent, _ = router.classify(f, n_turns=n_turns)
        X.append(feature_vector(f, n_turns))
        Y.append(INTENT_NAMES.index(intent.value))
    return torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.long)


def main() -> None:
    torch.manual_seed(0)
    X, Y = build_dataset()
    m = IntentMLP(in_dim=X.shape[1], hidden=48, n_classes=3)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    lossf = nn.CrossEntropyLoss()
    for ep in range(900):
        opt.zero_grad()
        out = m(X)
        loss = lossf(out, Y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        acc = (m(X).argmax(-1) == Y).float().mean().item()
    print(f"train acc = {acc:.3f} · loss = {loss.item():.3f} · params = "
          f"{sum(p.numel() for p in m.parameters())}")
    out = os.path.join(ROOT, "checkpoints", "intent_mlp.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save({"state_dict": m.state_dict(), "in_dim": X.shape[1], "hidden": 24},
               out)
    print("saved", out)


if __name__ == "__main__":
    main()
