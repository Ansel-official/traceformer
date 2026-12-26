"""M3-1 检索器对比学习损失测试。"""
from __future__ import annotations

import unittest

import torch

from traceformer.retrieval import routing_contrastive


class TestRoutingContrastive(unittest.TestCase):
    def test_none_when_only_two_segments(self):
        # i=0: none; i=1: 只有 1 个有效槽 → softmax=1 无梯度 → 返回 None
        s1 = torch.tensor([[-1e4, 0.3, -1e4]])
        self.assertIsNone(routing_contrastive({"scores": [None, s1]}, temp=0.1))

    def test_loss_uses_previous_segment_slot(self):
        # i=2: 有效槽 0,1,2；正样本 = 槽 1
        s2 = torch.tensor([[0.0, 0.9, 0.1]])
        loss = routing_contrastive({"scores": [None, None, s2]}, temp=0.1)
        import torch.nn.functional as F
        expect = -F.log_softmax(s2 / 0.1, dim=-1)[0, 1]
        self.assertAlmostEqual(float(loss), float(expect), places=5)

    def test_gradient_flows(self):
        s2 = torch.tensor([[0.0, 0.9, 0.1]], requires_grad=True)
        loss = routing_contrastive({"scores": [None, None, s2]}, temp=0.1)
        loss.backward()
        self.assertIsNotNone(s2.grad)
        # loss = -log softmax(pos)：正样本 logit 梯度为负，负样本为正
        self.assertLess(float(s2.grad[0, 1]), 0.0)
        self.assertGreater(float(s2.grad[0, 0]), 0.0)


if __name__ == "__main__":
    unittest.main()
