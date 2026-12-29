"""分点堆权重（ProgressiveStacker）测试 —— Ansel 18:21 的方案。"""
from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from traceformer.progressive import (ProgressiveStacker, freeze_params, trainable_count,
                                     unfreeze_params)


class TestProgressive(unittest.TestCase):
    def test_freeze_unfreeze(self):
        m = nn.Linear(3, 2)
        freeze_params(m)
        self.assertEqual(trainable_count(m), 0)
        unfreeze_params(m)
        self.assertEqual(trainable_count(m), 3 * 2 + 2)

    def test_stack_locks_old_and_trains_new(self):
        base = nn.Linear(4, 4)
        old_params = list(base.parameters())
        st = ProgressiveStacker(base)
        self.assertEqual(trainable_count(base), 0)   # 一开始全锁
        new = st.grow(nn.Linear(4, 4), name="layer2")
        self.assertEqual(trainable_count(base), 4 * 4 + 4)   # 只有新块可训
        self.assertFalse(any(p.requires_grad for p in old_params))
        self.assertTrue(all(p.requires_grad for p in new.parameters()))
        # unlock all → 整体可训
        st.unlock_all()
        self.assertEqual(trainable_count(base), 2 * (4 * 4 + 4))
        self.assertEqual(st.summary()["stacks"], ["layer2"])

    def test_frozen_weights_stay_frozen(self):
        base = nn.Linear(4, 4)
        st = ProgressiveStacker(base)
        new = st.grow(nn.Linear(4, 4), name="l2")
        old_w = base.weight.detach().clone()
        opt = torch.optim.SGD([p for p in base.parameters() if p.requires_grad], lr=0.1)
        x = torch.randn(2, 4)
        y = new(x).sum()
        y.backward()
        opt.step()
        self.assertTrue(torch.allclose(base.weight, old_w))       # 旧权重没动
        new_w = new.weight.detach().clone()
        st.unlock_all()
        st.unlock_all()
        # 解锁后整体跑：旧权重会动
        (base(torch.randn(2, 4)).sum()).backward()
        self.assertIsNotNone(base.weight.grad)


if __name__ == "__main__":
    unittest.main()
