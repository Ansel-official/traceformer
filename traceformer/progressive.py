"""分点堆权重（Progressive Weight Stacking）。

Ansel 2026-12-29 18:21：「训练模型的时候还是要堆权重对吧，因为机器原因嘛，咱不能一次性就堆很多权重，
所以说给他改成这样子的：在纳入新的权重的时候，把以前的权重先锁掉，然后最后把所有锁解掉，再整体跑一遍就可以了，
这样预训练还是后训练都会更好一点点。」

做法（三段式）：
1. 先冻结已有全部权重；
2. 每次「纳入新权重」（新层/新专家/新模块）时：**旧权重保持锁住**（requires_grad=False），只训练新加的那块；
3. 最后 **全部解锁**，再整体跑一遍（joint pass，lr 调低）—— 收口。

对应「分点预训练 → 组合测试 → 分点加强 → 后训练 → 自训练 → 能力考核」里的「分点加强」。
"""
from __future__ import annotations

from typing import Dict, List, Optional

__all__ = ["freeze_params", "unfreeze_params", "trainable_count", "ProgressiveStacker"]


def freeze_params(model) -> int:
    n = 0
    for p in model.parameters():
        p.requires_grad = False
        n += p.numel()
    return n


def unfreeze_params(model) -> int:
    n = 0
    for p in model.parameters():
        p.requires_grad = True
        n += p.numel()
    return n


def trainable_count(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class ProgressiveStacker:
    """分点堆权重：每次 grow 新模块 → 旧权重锁住、只训新块；unlock_all 后整体跑一遍。"""

    def __init__(self, model):
        self.model = model
        self.steps: List[str] = []
        freeze_params(model)

    def grow(self, module, name: Optional[str] = None):
        """纳入新权重：先锁旧权重，再挂上新模块（只有它可训练）。"""
        freeze_params(self.model)
        if name is None:
            name = "stack_%d" % len(self.steps)
        self.model.add_module(name, module)
        module.train()
        for p in module.parameters():
            p.requires_grad = True
        self.steps.append(name)
        return module

    def unlock_all(self) -> int:
        """最后把所有锁解掉（整体跑一遍前的收口）。"""
        return unfreeze_params(self.model)

    def summary(self) -> Dict:
        total = sum(p.numel() for p in self.model.parameters())
        return {"total_params": total, "trainable": trainable_count(self.model),
                "stacks": list(self.steps)}
