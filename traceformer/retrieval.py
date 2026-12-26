"""M3-1 记忆检索器对比学习损失（v3 规划）。"""
from __future__ import annotations

import torch.nn.functional as F


def routing_contrastive(routing, temp: float = 0.1):
    """第 i 段 query 应把分给「上一段」槽 (i-1)。

    routing["scores"]: list of [B, C]（每段读时的路由打分；无效槽 -1e4）。
    返回均值 loss，不可用返回 None。
    """
    scores = routing.get("scores") or []
    losses = []
    for i, sc in enumerate(scores):
        if sc is None or i < 2:
            continue                      # i=1 只有一个有效槽 → softmax=1 无梯度
        pos = i - 1
        if pos >= sc.shape[-1]:
            continue
        valid = sc > -1e3
        if not bool(valid[:, pos].any()):
            continue
        logits = sc.float() / max(float(temp), 1e-3)
        logits = logits.masked_fill(~valid, -1e4)
        lp = F.log_softmax(logits, dim=-1)
        losses.append(-lp[:, pos].mean())
    if not losses:
        return None
    return sum(losses) / len(losses)
