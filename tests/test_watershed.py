"""§2 分水岭路由：双阈值（文本长度 × 对话轮数）同时决定读层与写层。"""
from __future__ import annotations

import unittest

from tests import tiny_cfg
from traceformer.ingest import RuleIngestor
from traceformer.policy import CapacityLock, Intent, TokenBudget


class TestWatershed(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_cfg(lock_len_threshold=20, lock_turn_threshold=3)
        self.ing = RuleIngestor(tag_dim=self.cfg.tag_dim)
        self.lock = CapacityLock(self.cfg, TokenBudget(2000))

    def test_short_locked_writes_L2_only(self):
        f = self.ing.run_text("你好")
        plan = self.lock.decide(f, Intent.SHORT_CHAT, n_turns=1)
        self.assertEqual(plan.write_levels, ("L2",))
        self.assertFalse(plan.reasons["unlocked"])

    def test_long_unlocked_writes_L3(self):
        f = self.ing.run_text("分析 报告 " * 30)
        plan = self.lock.decide(f, Intent.LONG_ANALYSIS, n_turns=2)
        self.assertTrue(plan.reasons["unlocked"])
        self.assertIn("L3", plan.write_levels)

    def test_complex_unlocked_writes_L4(self):
        f = self.ing.run_text("证明 推导 " * 40)
        plan = self.lock.decide(f, Intent.COMPLEX_REASONING, n_turns=8)
        self.assertIn("L4", plan.write_levels)

    def test_profile_caps_write_levels(self):
        f = self.ing.run_text("证明 推导 " * 40)
        plan = self.lock.decide(f, Intent.COMPLEX_REASONING, n_turns=8,
                                allow_levels=("L1", "L2"))
        self.assertNotIn("L3", plan.write_levels)
        self.assertNotIn("L4", plan.write_levels)


if __name__ == "__main__":
    unittest.main()
