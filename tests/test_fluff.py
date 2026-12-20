"""提示词净化（删废话）+ 筛选分水岭路由 测试。"""
from __future__ import annotations

import unittest

from tests import tiny_cfg
from traceformer.ingest import RuleIngestor, fluff_ratio, strip_fluff
from traceformer.policy import Intent, IntentRouter


class TestFluff(unittest.TestCase):
    def test_strip_fillers(self):
        s = "嗯嗯，那个，我觉得这个方案不错啊，然后呢，就这样吧"
        c = strip_fluff(s)
        self.assertNotIn("嗯", c)
        self.assertNotIn("那个", c)
        self.assertNotIn("然后", c)
        self.assertIn("方案", c)

    def test_fluff_ratio(self):
        clean = "请分析这份报告的三个要点"
        self.assertEqual(fluff_ratio(clean), 0.0)
        self.assertGreater(fluff_ratio("嗯嗯嗯，那个那个，然后然后，就是就是，啊啊啊"), 0.5)

    def test_router_fluff_gate(self):
        cfg = tiny_cfg()
        ing = RuleIngestor(tag_dim=cfg.tag_dim)
        router = IntentRouter(long_len=20, complex_len=60, complex_turns=4)
        f = ing.run_text("嗯嗯嗯，那个，就是，然后呢，啊啊啊，好吧，对对，哦哦，那个，这个，嗯，哈")
        intent, reasons = router.classify(f, n_turns=1)
        self.assertEqual(intent, Intent.SHORT_CHAT)
        self.assertIn("fluff_ratio", reasons)

    def test_clean_text_in_features(self):
        cfg = tiny_cfg()
        ing = RuleIngestor(tag_dim=cfg.tag_dim)
        f = ing.run_text("嗯，那个，项目代码怎么修？")
        self.assertIn("项目", f.clean_text)
        self.assertGreater(f.fluff_ratio, 0.0)


if __name__ == "__main__":
    unittest.main()
