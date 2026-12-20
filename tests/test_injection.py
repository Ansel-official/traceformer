"""记忆主动注入（历史文档 / 图片，可重复注入）测试。"""
from __future__ import annotations

import unittest

from traceformer.injection import MemoryInjector


class TestInjection(unittest.TestCase):
    def setUp(self):
        self.inj = MemoryInjector(top_k=2)

    def test_document_injection(self):
        self.inj.add_document("蜂窝记忆池分 L2/L3/L4 三级，按需唤醒", tag="记忆")
        self.inj.add_document("Transformer 用全量注意力", tag="baseline")
        ctx = self.inj.build_context("记忆池怎么分级")
        self.assertIn("蜂窝记忆池", ctx)
        self.assertNotIn("Transformer", ctx)

    def test_image_injection(self):
        self.inj.add_image("docs/assets/grid.png", desc="蜂窝池示意图")
        ctx = self.inj.build_context("蜂窝池 示意图")
        self.assertIn("历史图片", ctx)
        self.assertIn("grid.png", ctx)

    def test_repeatable_injection(self):
        self.inj.add_document("Trace 的稀疏聚焦注意力只在段内和记忆槽上计算", tag="attention")
        c1 = self.inj.build_context("稀疏聚焦注意力", top_k=1)
        c2 = self.inj.build_context("稀疏聚焦注意力", top_k=1)
        self.assertEqual(c1, c2)
        self.assertEqual(self.inj.stats()["injected"], 2)   # 可以被重复注入

    def test_no_attention_no_match(self):
        self.inj.add_document("完全无关的文本内容", tag="x")
        self.assertEqual(self.inj.build_context("zzzz"), "")


if __name__ == "__main__":
    unittest.main()
