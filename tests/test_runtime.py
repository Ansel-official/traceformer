"""§6 版本 profile + 全链路编排的单元测试。

断言 docs/02 的 D3（repair 回边）、D4（原子锁）、D6（预算与锁容分层）、D11（block 不入池）。
"""
from __future__ import annotations

import unittest

import torch

from tests import rand_hidden, tiny_cfg
from traceformer.guard import Verdict
from traceformer.modules.grid_memory import GridMemory
from traceformer.policy import Intent
from traceformer.runtime import PROFILES, TraceformerRuntime, TurnResult


class TestProfiles(unittest.TestCase):
    def test_v10_has_no_l3_l4(self):
        self.assertEqual(PROFILES["V1.0"].allow_levels, ("L1", "L2"))

    def test_v101_has_all(self):
        self.assertEqual(PROFILES["V1.0.1"].allow_levels, ("L1", "L2", "L3", "L4"))

    def test_v101_has_120s_window(self):
        self.assertEqual(PROFILES["V1.0.1"].max_context_seconds, 120.0)
        self.assertIsNone(PROFILES["V1.0"].max_context_seconds)


class TestPrepare(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_cfg(lock_len_threshold=20, lock_turn_threshold=3)

    def test_short_request_locks_to_l1(self):
        rt = TraceformerRuntime(self.cfg, profile="V1.0.1")
        feats, plan = rt.prepare("你好", n_turns=1)
        self.assertEqual(plan.intent, Intent.SHORT_CHAT)
        self.assertEqual(plan.levels, ("L1",))

    def test_v10_profile_caps_complex(self):
        rt = TraceformerRuntime(self.cfg, profile="V1.0")
        feats, plan = rt.prepare("请证明 推导 分析 对比 为什么 步骤 " * 10, n_turns=9)
        self.assertEqual(plan.intent, Intent.COMPLEX_REASONING)
        self.assertNotIn("L4", plan.levels)
        self.assertNotIn("L3", plan.levels)

    def test_v101_unlocks_l4(self):
        rt = TraceformerRuntime(self.cfg, profile="V1.0.1")
        feats, plan = rt.prepare("请证明 推导 分析 对比 为什么 步骤 " * 10, n_turns=9)
        self.assertIn("L4", plan.levels)

    def test_budget_is_respected(self):
        rt = TraceformerRuntime(self.cfg, profile="V1.0.1")
        _, plan = rt.prepare("请证明 推导 分析 " * 40, n_turns=9)
        self.assertLessEqual(sum(plan.quotas.values()), rt.budget.total)

    def test_plan_is_immutable_within_turn(self):
        rt = TraceformerRuntime(self.cfg)
        _, plan = rt.prepare("你好", n_turns=1)
        before = plan.levels
        # 再调一次 prepare 是新的一轮，不能影响旧 plan
        _, plan2 = rt.prepare("你好", n_turns=2)
        self.assertEqual(plan.levels, before)
        self.assertIsNot(plan, plan2)

    def test_decode_anchors_present(self):
        rt = TraceformerRuntime(self.cfg)
        feats, plan = rt.prepare("量子纠缠 实验 数据分析", n_turns=1)
        self.assertIsInstance(plan.decode_anchors, list)


class TestRunTurn(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_cfg()

    def test_pass_first_try(self):
        rt = TraceformerRuntime(self.cfg)
        calls = []

        def gen(plan, ctx):
            calls.append(1)
            return " ".join(ctx["required_keywords"])

        r = rt.run_turn("量子 纠缠 实验 分析", gen, n_turns=1)
        self.assertEqual(r.attempts, 1)
        self.assertEqual(r.verdict.level, "pass")

    def test_repair_then_pass(self):
        """D3：第一次不合格要能带着 patches 回到生成端，第二次通过。"""
        rt = TraceformerRuntime(self.cfg)
        seq = []

        def gen(plan, ctx):
            seq.append(dict(ctx))
            if len(seq) == 1:
                return ""            # 缺关键词 -> repair
            return " ".join(ctx["required_keywords"])  # 补上 -> pass

        r = rt.run_turn("量子 纠缠 实验 分析", gen, n_turns=1)
        self.assertEqual(r.attempts, 2)
        self.assertEqual(r.verdict.level, "pass")
        self.assertIn("patches", seq[1])  # 回边确实带上了修正指令

    def test_repair_exhausted(self):
        rt = TraceformerRuntime(self.cfg)
        r = rt.run_turn("量子 纠缠 实验 分析", lambda p, c: "", n_turns=1, max_repair=2)
        self.assertEqual(r.attempts, 3)
        self.assertEqual(r.verdict.level, "repair")

    def test_block_stops_immediately(self):
        rt = TraceformerRuntime(self.cfg)
        r = rt.run_turn("正常问题", lambda p, c: "rm -rf /", n_turns=1)
        self.assertEqual(r.attempts, 1)
        self.assertEqual(r.verdict.level, "block")
        self.assertFalse(r.accepted)

    def test_cost_is_auditable(self):
        rt = TraceformerRuntime(self.cfg)
        r = rt.run_turn("你好", lambda p, c: "好的", n_turns=1)
        for k in ("budget", "allocated", "levels", "attempts", "intent"):
            self.assertIn(k, r.cost)


class TestCommit(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_cfg()
        self.mem = GridMemory(self.cfg)

    def _rt(self):
        return TraceformerRuntime(self.cfg, profile="V1.0.1", memory=self.mem)

    def test_commit_writes_memory(self):
        rt = self._rt()
        state = self.mem.init_state(batch=1, device="cpu", with_l4=True)
        # §2 分水岭：长文本 / 多轮 → 解锁，可以写 L4
        r = rt.run_turn("量子 纠缠 实验 分析 " * 60, lambda p, c: " ".join(c["required_keywords"]),
                        n_turns=5)
        rec = rt.commit(state, rand_hidden(1, 16, 32), r, consolidate=True)
        self.assertIsNotNone(rec)
        self.assertEqual(state.n_l2, 1)
        self.assertEqual(state.n_l4, 1)

    def test_commit_short_locked_no_l4(self):
        """锁容时只写 L2（§2 分水岭）：短文本 consolidate 也不写 L4。"""
        rt = self._rt()
        state = self.mem.init_state(batch=1, device="cpu", with_l4=True)
        r = rt.run_turn("量子 纠缠 实验 分析", lambda p, c: " ".join(c["required_keywords"]), n_turns=1)
        rt.commit(state, rand_hidden(1, 16, 32), r, consolidate=True)
        self.assertEqual(state.n_l2, 1)
        self.assertEqual(state.n_l4, 0)

    def test_block_never_committed(self):
        """D11：被拦下的输出绝不入池。"""
        rt = self._rt()
        state = self.mem.init_state(batch=1, device="cpu", with_l4=True)
        r = rt.run_turn("正常问题", lambda p, c: "rm -rf /", n_turns=1)
        rec = rt.commit(state, rand_hidden(1, 16, 32), r)
        self.assertIsNone(rec)
        self.assertEqual(state.n_l2, 0)

    def test_commit_without_memory_raises(self):
        rt = TraceformerRuntime(self.cfg)
        r = TurnResult(features=None, plan=None, verdict=Verdict("pass"))
        with self.assertRaises(RuntimeError):
            rt.commit(None, rand_hidden(1, 16, 32), r)


if __name__ == "__main__":
    unittest.main()
