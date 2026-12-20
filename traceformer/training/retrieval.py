"""TAG 编码器的弱监督训练信号（闭环 D7 / A2 的补丁）

## 为什么需要这个文件

`docs/02` 里那条最要命的结论：

    注意力依赖记忆，但记忆不依赖注意力。
    写和读都在不可导路径上 → TAG 编码器拿不到主损失的任何梯度。

后果是硬的：`tag_proj` 从初始化那天起就是**冻住的随机投影**，
top-k 等于随机捞，长程召回永远学不会（实测 300 步：基线 5.43→1.92，
Traceformer 5.43→3.73 卡死）。

## 怎么补

不去改主损失的图（那会把整条历史拖进 BPTT，省显存的意义就没了），
而是**给检索器单独开一条监督通道**：

    query   = 当前段的入口隐状态（经可学习池化 → tag_proj）
    positive = 真正含有答案的那个槽
    negatives = 其它所有槽
    loss    = InfoNCE(query, positive, negatives)

这个标签不需要人工标注 —— 合成长任务在构造时就天然知道"答案埋在第几段"，
所以叫**弱监督**。它把一个不可导的离散检索，变成可训练的分类问题。

## 训练完之后

`tag_proj` / `q_pool` 学会了"什么样的段该被这个 query 捞出来"，
主损失才第一次真正吃到有用的记忆。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def retrieval_loss(
    routing: dict,
    answer_seg: torch.Tensor,
    tau: float = 0.1,
    only_last: bool = True,
) -> tuple[torch.Tensor, dict]:
    """InfoNCE over 记忆槽。

    routing:   TinyTraceformerLM 返回的 {"scores": [None, [B,C], ...], "n_segments": S}
    answer_seg:[B]   答案落在第几段（-1 = 该样本无监督信号）
    tau:       温度（余弦相似度 / 0.1 → 拉陡分布）
    only_last: 只在最后一段算损失。因为只有那一段里才有真正的查询（key_q），
               前面几段全是填充词，让路由器在那时候去猜答案是纯噪声。
    返回: (loss, stats)
    """
    scores_list = routing.get("scores") or []
    device = answer_seg.device
    total = torch.zeros((), device=device)
    n_terms = 0
    n_correct = 0
    n_total = 0

    for s, scores in enumerate(scores_list):
        if scores is None:
            continue                                   # 第 0 段还没有记忆可查
        if only_last and s != len(scores_list) - 1:
            continue                                   # 只在查询段监督（见 docstring）
        b, c = scores.shape

        # 只有在"本段之前"写进去的槽才可见（因果）
        visible = torch.arange(c, device=device) < s   # [C]
        if not bool(visible.any()):
            continue

        target = answer_seg.clone().to(device)
        # 答案如果还没写进去（answer_seg >= s），这一步就没有正样本
        valid = (target >= 0) & (target < s) & (target < c)
        if not bool(valid.any()):
            continue

        logits = scores.masked_fill(~visible.unsqueeze(0), -1e4) / tau   # [B,C]
        loss_s = F.cross_entropy(logits[valid], target[valid])
        total = total + loss_s
        n_terms += 1

        with torch.no_grad():
            pred = logits[valid].argmax(dim=-1)
            n_correct += int((pred == target[valid]).sum())
            n_total += int(valid.sum())

    loss = total / max(n_terms, 1)
    stats = {
        "ret_loss": float(loss.detach()),
        "ret_terms": n_terms,
        "ret_acc": (n_correct / n_total) if n_total else 0.0,
        "ret_n": n_total,
    }
    return loss, stats


def recall_at_1(routing: dict, answer_seg: torch.Tensor) -> dict:
    """只看最后一段（真正的查询段）的 top-1 命中率 —— 这是最直观的指标。"""
    scores_list = routing.get("scores") or []
    if not scores_list:
        return {"acc": 0.0, "n": 0}
    s = len(scores_list) - 1
    scores = scores_list[s]
    if scores is None:
        return {"acc": 0.0, "n": 0}
    c = scores.shape[1]
    visible = torch.arange(c, device=scores.device) < s
    target = answer_seg.to(scores.device)
    valid = (target >= 0) & (target < s) & (target < c)
    if not bool(valid.any()):
        return {"acc": 0.0, "n": 0}
    logits = scores.masked_fill(~visible.unsqueeze(0), -1e4)
    pred = logits[valid].argmax(dim=-1)
    return {"acc": float((pred == target[valid]).float().mean()), "n": int(valid.sum())}
