"""§1.2 小型神经网络意图分流 + §6 风眼预算测试。"""
from __future__ import annotations

import unittest

from tests import tiny_cfg
from traceformer.ingest import RuleIngestor
from traceformer.intent_model import INTENT_NAMES, IntentMLP, feature_vector
from traceformer.policy import Intent, IntentRouter
from traceformer.runtime import PROFILES, TraceformerRuntime


class TestIntentNN(unittest.TestCase):
    def setUp(self):
        self.ing = RuleIngestor(tag_dim=8)
        self.m = IntentMLP()

    def test_feature_vector_len(self):
        f = self.ing.run_text("帮我写一个 LRU 缓存并加单元测试")
        v = feature_vector(f, n_turns=2)
        self.assertEqual(len(v), 11)

    def test_mlp_predict(self):
        f = self.ing.run_text("帮我把这个项目代码修一下，然后跑通测试")
        name, probs = self.m.predict(f, n_turns=2)
        self.assertIn(name, INTENT_NAMES)
        self.assertEqual(len(probs), 3)
        self.assertAlmostEqual(sum(probs), 1.0, places=4)

    def test_router_uses_nn(self):
        r = IntentRouter(nn_model=self.m)
        f = self.ing.run_text("你好")
        intent, reasons = r.classify(f, 1)
        self.assertIsInstance(intent, Intent)
        self.assertEqual(reasons["model"], "nn_mlp")

    def test_router_default_rule(self):
        r = IntentRouter()
        f = self.ing.run_text("你好")
        intent, reasons = r.classify(f, 1)
        self.assertNotIn("model", reasons)


class TestFengyan(unittest.TestCase):
    def test_v101_caps_120s(self):
        b = PROFILES["V1.0.1"].vision_budget(seconds=500, px_per_frame=40_000)
        self.assertLessEqual(b["seconds"], 120)
        self.assertLessEqual(b["tokens"], 20_000)
        self.assertEqual(b["fps"], 10)
        self.assertLessEqual(b["frames"], 10)   # 40W PX / 40k PX = 10 帧

    def test_v10_no_120s_cap(self):
        b = PROFILES["V1.0"].vision_budget(seconds=500, px_per_frame=40_000)
        self.assertEqual(b["seconds"], 500)
        self.assertLessEqual(b["tokens"], 20_000)

    def test_runtime_vision_budget(self):
        cfg = tiny_cfg()
        rt = TraceformerRuntime(cfg, profile="V1.0.1")
        b = rt.vision_budget(seconds=60, px_per_frame=40_000)
        self.assertEqual(b["fps"], 10)
        self.assertEqual(b["seconds"], 60)


if __name__ == "__main__":
    unittest.main()
