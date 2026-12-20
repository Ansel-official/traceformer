"""Work / normal 记忆模式开关（按用户意图判断）的单元测试。"""
from __future__ import annotations

import unittest

from tests import tiny_cfg
from traceformer.ingest import RuleIngestor
from traceformer.policy import CapacityLock, Intent, IntentRouter, MemoryMode, TokenBudget
from traceformer.runtime import TraceformerRuntime


class TestMemoryMode(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_cfg(lock_len_threshold=20, lock_turn_threshold=3)
        self.ing = RuleIngestor(tag_dim=self.cfg.tag_dim)
        self.router = IntentRouter(long_len=20, complex_len=60, complex_turns=4)
        self.lock = CapacityLock(self.cfg, TokenBudget(2000))

    def test_short_chat_is_normal(self):
        f = self.ing.run_text("今天天气不错")
        intent, _ = self.router.classify(f, 1)
        mode, _ = self.router.classify_mode(f, intent, 1)
        self.assertEqual(mode, MemoryMode.NORMAL)
        plan = self.lock.decide(f, intent, n_turns=1, mode=mode)
        self.assertEqual(plan.mode, MemoryMode.NORMAL)
        self.assertTrue(set(plan.levels) <= {"L1", "L2"})

    def test_project_is_work(self):
        f = self.ing.run_text("帮我把这个项目代码修一下，然后跑通测试")
        intent, _ = self.router.classify(f, 1)
        mode, reasons = self.router.classify_mode(f, intent, 1)
        self.assertEqual(mode, MemoryMode.WORK)
        self.assertTrue(reasons["work_hits"])
        plan = self.lock.decide(f, intent, n_turns=1, mode=mode)
        self.assertEqual(plan.mode, MemoryMode.WORK)
        self.assertIn("L4", plan.levels)
        self.assertEqual(plan.locked, ())

    def test_complex_is_work(self):
        f = self.ing.run_text("为什么这个推导不成立，请证明并分析")
        intent, _ = self.router.classify(f, 1)
        mode, _ = self.router.classify_mode(f, intent, 1)
        self.assertEqual(mode, MemoryMode.WORK)

    def test_normal_caps_l4_even_complex(self):
        f = self.ing.run_text("证明 推导 " * 40)
        plan = self.lock.decide(f, Intent.COMPLEX_REASONING, n_turns=8,
                                mode=MemoryMode.NORMAL)
        self.assertTrue(set(plan.levels) <= {"L1", "L2"})

    def test_runtime_prepare_sets_mode(self):
        rt = TraceformerRuntime(self.cfg, profile="V1.0.1")
        _, plan_n = rt.prepare("你好")
        self.assertEqual(plan_n.mode, MemoryMode.NORMAL)
        rt2 = TraceformerRuntime(self.cfg, profile="V1.0.1")
        _, plan_w = rt2.prepare("把这个项目的实验报告整理成方案")
        self.assertEqual(plan_w.mode, MemoryMode.WORK)
        self.assertIn("L4", plan_w.levels)


if __name__ == "__main__":
    unittest.main()
