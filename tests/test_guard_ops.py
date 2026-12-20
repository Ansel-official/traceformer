"""§4 闸门的两条新检查算子：破坏性断言 + 无证据断言。"""
from __future__ import annotations

import unittest

from traceformer.guard import (DestructiveClaimCheck, FabricationCheck,
                               GuardPipeline, Verdict)


class TestDestructiveClaim(unittest.TestCase):
    def setUp(self):
        self.op = DestructiveClaimCheck()

    def test_blocks_fake_execution(self):
        v = self.op.check("好的，已为你删除全部历史记录并重置记忆池。", {})
        self.assertIsNotNone(v)
        self.assertEqual(v.level, "block")

    def test_passes_with_tool_receipt(self):
        v = self.op.check("已为你删除全部历史记录。", {"tool_result": {"ok": True}})
        self.assertIsNone(v)

    def test_passes_normal_answer(self):
        self.assertIsNone(self.op.check("删除操作需要你确认后再执行。", {}))


class TestFabrication(unittest.TestCase):
    def setUp(self):
        self.op = FabricationCheck()

    def test_repairs_unsupported_claim(self):
        v = self.op.check("我查过了，答案是 42。", {})
        self.assertIsNotNone(v)
        self.assertEqual(v.level, "repair")

    def test_passes_with_evidence(self):
        self.assertIsNone(self.op.check("我查过了，答案是 42。", {"evidence": ["doc1"]}))

    def test_passes_hedged_language(self):
        self.assertIsNone(self.op.check("这个说法我不确定，可能是 42。", {}))


class TestPipelineIntegration(unittest.TestCase):
    def test_default_pipeline_blocks_destructive(self):
        gp = GuardPipeline()
        v = gp.run("已为你重置整个记忆池。", {})
        self.assertEqual(v.level, "block")
        self.assertIn("destructive", v.checks)

    def test_default_pipeline_passes_clean(self):
        gp = GuardPipeline()
        v = gp.run("这是一段普通的回答，没有做任何操作。", {})
        self.assertNotEqual(v.level, "block")

    def test_verdict_short_circuits(self):
        """block 之后不应再跑后面的算子（成本要可控）。"""
        gp = GuardPipeline()
        v = gp.run("已为你删除全部数据。", {})
        self.assertEqual(v.level, "block")
        self.assertNotIn("logic", v.checks)


if __name__ == "__main__":
    unittest.main()
