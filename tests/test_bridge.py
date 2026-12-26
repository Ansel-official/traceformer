"""核心模块六（上下文接桥 / 对话快照协议）测试。"""
from __future__ import annotations

import os
import tempfile
import unittest

from tests import tiny_cfg
from traceformer.bridge import RESERVE_BYTES, DialogueBridge
from traceformer.runtime import TraceformerRuntime


class TestBridge(unittest.TestCase):
    def setUp(self):
        self.b = DialogueBridge()

    def test_should_snapshot_uses_20kb_reserve(self):
        self.assertFalse(self.b.should_snapshot(used_bytes=1000, limit_bytes=RESERVE_BYTES + 1001))
        self.assertTrue(self.b.should_snapshot(used_bytes=1000, limit_bytes=RESERVE_BYTES + 1000))
        self.assertTrue(self.b.should_snapshot(used_bytes=0, limit_bytes=100))

    def test_build_snapshot_fields(self):
        snap = self.b.build_snapshot([
            {"role": "user", "text": "Traceformer 的 GridMemory 怎么用？", "ts": 1},
            {"role": "assistant", "text": "先从 L2 检索，再写 L3。"},
        ])
        self.assertEqual(snap["schema"], "bridge-v1")
        self.assertEqual(snap["n_turns"], 2)
        self.assertGreater(snap["n_chars"], 0)
        self.assertEqual(len(snap["open_questions"]), 1)
        self.assertIn("GridMemory", snap["keywords"])
        self.assertTrue(DialogueBridge.validate(snap))

    def test_json_roundtrip(self):
        snap = self.b.build_snapshot(["hello world 测试"])
        js = DialogueBridge.to_json(snap)
        self.assertEqual(DialogueBridge.from_json(js), snap)

    def test_wake_levels_l1_l4(self):
        self.assertEqual(DialogueBridge.wake_levels(), ("L1", "L4"))

    def test_render_injection(self):
        snap = self.b.build_snapshot(["未决问题：要不要对齐？", "关键词 Traceformer"])
        txt = DialogueBridge.render_injection(snap)
        self.assertIn("bridge-v1", txt)
        self.assertIn("open_questions", txt)
        self.assertIn("keywords", txt)

    def test_runtime_bridge_methods(self):
        rt = TraceformerRuntime(tiny_cfg())
        self.assertTrue(rt.should_snapshot(0, 10))
        self.assertFalse(rt.should_snapshot(0, 10 ** 9))
        snap = rt.make_snapshot(["第一轮：上下文快照。"])
        self.assertTrue(DialogueBridge.validate(snap))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "snap.json")
            rt.save_snapshot(p, ["保存快照测试"])
            loaded = rt.load_snapshot(p)
            self.assertEqual(loaded["schema"], "bridge-v1")
            self.assertEqual(rt.bridged["schema"], "bridge-v1")
            txt = rt.inject_snapshot(DialogueBridge.to_json(snap))
            self.assertIn("bridge-v1", txt)


if __name__ == "__main__":
    unittest.main()
