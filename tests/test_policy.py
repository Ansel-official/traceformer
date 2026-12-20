"""§1.2 意图分流 + §2 锁容 + §6 预算 的单元测试。

断言的都是 docs/02 里写下的契约：
    D6  §6 给总量、§2 在总量内分配
    D9  预算耗尽时降级顺序 L4 → L3 → L2，L1 永不降级
"""
from __future__ import annotations

import unittest

from tests import tiny_cfg
from traceformer.ingest import RuleIngestor
from traceformer.policy import CapacityLock, Intent, IntentRouter, TokenBudget


def feats_of(text: str, ing: RuleIngestor):
    return ing.run_text(text)


class TestIntentRouter(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_cfg()
        self.ing = RuleIngestor(tag_dim=self.cfg.tag_dim)
        self.router = IntentRouter(long_len=20, complex_len=60, complex_turns=4)

    def test_short_chat(self):
        f = feats_of("今天天气不错", self.ing)
        intent, _ = self.router.classify(f, n_turns=1)
        self.assertEqual(intent, Intent.SHORT_CHAT)

    def test_long_analysis(self):
        f = feats_of("分析 这份 报告 " * 20, self.ing)
        intent, _ = self.router.classify(f, n_turns=1)
        self.assertIn(intent, (Intent.LONG_ANALYSIS, Intent.COMPLEX_REASONING))

    def test_complex_reasoning(self):
        f = feats_of("请证明这个定理 为什么 成立 推导 步骤 分析 对比", self.ing)
        intent, reasons = self.router.classify(f, n_turns=8)
        self.assertEqual(intent, Intent.COMPLEX_REASONING)
        self.assertGreaterEqual(reasons["score"], 4)

    def test_reasons_are_auditable(self):
        f = feats_of("你好", self.ing)
        _, reasons = self.router.classify(f, 1)
        for k in ("n_tokens", "n_turns", "score"):
            self.assertIn(k, reasons)


class TestTokenBudget(unittest.TestCase):
    def test_allocation_within_total(self):
        b = TokenBudget(total=1000)
        q = b.allocate(("L1", "L2", "L3", "L4"))
        self.assertLessEqual(sum(q.values()), 1000)
        self.assertTrue(all(v >= 0 for v in q.values()))

    def test_subset_levels(self):
        b = TokenBudget(total=1000)
        q = b.allocate(("L1",))
        self.assertEqual(set(q), {"L1"})

    def test_degrade_order(self):
        b = TokenBudget(total=100)
        levels, tag = b.degrade(("L1", "L2", "L3", "L4"), used=1000)
        # 一路降到 L1 为止
        self.assertEqual(levels, ("L1",))
        self.assertIn(tag, ("budget_ok", "budget_forced_L1"))

    def test_l1_never_removed(self):
        b = TokenBudget(total=1)
        levels, _ = b.degrade(("L1", "L2"), used=10**6)
        self.assertIn("L1", levels)

    def test_drops_l4_before_l3(self):
        b = TokenBudget(total=115)  # 只够降一级
        levels, _ = b.degrade(("L1", "L2", "L3", "L4"), used=160)
        self.assertNotIn("L4", levels)
        self.assertIn("L3", levels)


class TestCapacityLock(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_cfg(lock_len_threshold=20, lock_turn_threshold=3)
        self.ing = RuleIngestor(tag_dim=self.cfg.tag_dim)
        self.lock = CapacityLock(self.cfg, TokenBudget(2000))

    def test_short_locks_to_l1(self):
        f = feats_of("你好", self.ing)
        plan = self.lock.decide(f, Intent.SHORT_CHAT, n_turns=1)
        self.assertEqual(plan.levels, ("L1",))
        self.assertIn("L2", plan.locked)

    def test_long_wakes_l2(self):
        f = feats_of("分析 报告 " * 30, self.ing)
        plan = self.lock.decide(f, Intent.LONG_ANALYSIS, n_turns=2)
        self.assertIn("L2", plan.levels)

    def test_complex_can_reach_l4(self):
        f = feats_of("证明 推导 " * 40, self.ing)
        plan = self.lock.decide(f, Intent.COMPLEX_REASONING, n_turns=8)
        self.assertIn("L4", plan.levels)

    def test_profile_caps_levels(self):
        f = feats_of("证明 推导 " * 40, self.ing)
        plan = self.lock.decide(
            f, Intent.COMPLEX_REASONING, n_turns=8, allow_levels=("L1", "L2")
        )
        self.assertEqual(plan.levels, ("L1", "L2"))

    def test_levels_and_locked_disjoint(self):
        f = feats_of("分析 报告 " * 30, self.ing)
        plan = self.lock.decide(f, Intent.LONG_ANALYSIS, n_turns=2)
        self.assertFalse(set(plan.levels) & set(plan.locked))

    def test_quotas_cover_levels(self):
        f = feats_of("分析 报告 " * 30, self.ing)
        plan = self.lock.decide(f, Intent.LONG_ANALYSIS, n_turns=2)
        self.assertEqual(set(plan.quotas), set(plan.levels))


if __name__ == "__main__":
    unittest.main()
