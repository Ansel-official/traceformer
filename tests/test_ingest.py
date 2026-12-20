"""§1.1 输入向量化与特征抽取的单元测试。

对应 docs/02 的 A2 公理：TAG 编码器必须**确定性**，否则写/读对不上。
"""
from __future__ import annotations

import unittest

import torch

from tests import tiny_cfg
from traceformer.ingest import RuleIngestor, hash_vector, tokenize


class TestTokenize(unittest.TestCase):
    def test_deterministic(self):
        s = "量子纠缠实验，数据 分析 data"
        self.assertEqual(tokenize(s), tokenize(s))

    def test_cjk_single_and_bigram(self):
        ws = tokenize("你好")
        self.assertIn("你", ws)
        self.assertIn("你好", ws)

    def test_latin_lowercased(self):
        self.assertIn("hello", tokenize("Hello World"))

    def test_empty(self):
        self.assertEqual(tokenize("   "), [])


class TestHashVector(unittest.TestCase):
    def test_deterministic_across_calls(self):
        a = hash_vector("量子", 32)
        b = hash_vector("量子", 32)
        self.assertTrue(torch.allclose(a, b))

    def test_unit_norm(self):
        v = hash_vector("abc", 32)
        self.assertAlmostEqual(float(v.norm()), 1.0, places=4)

    def test_different_keys_differ(self):
        self.assertFalse(torch.allclose(hash_vector("a", 32), hash_vector("b", 32)))

    def test_salt_changes_result(self):
        self.assertFalse(torch.allclose(hash_vector("a", 32, "kw"), hash_vector("a", 32, "time")))


class TestRuleIngestor(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_cfg()
        self.ing = RuleIngestor(tag_dim=self.cfg.tag_dim, top_k=5)

    def test_feature_shapes(self):
        f = self.ing.run_text("量子纠缠 实验 数据分析 为什么 结果不一致")
        self.assertEqual(f.ids.dim(), 1)
        self.assertEqual(f.keyword_pos.shape, f.ids.shape)
        self.assertEqual(len(f.words), f.ids.numel())
        if f.tags.numel():
            self.assertEqual(f.tags.shape, (len(f.keywords), self.cfg.tag_dim))

    def test_keywords_subset_of_words(self):
        f = self.ing.run_text("量子纠缠 实验 数据分析")
        self.assertTrue(set(f.keywords).issubset(set(f.words)))

    def test_keyword_pos_matches_keywords(self):
        f = self.ing.run_text("甲乙丙 甲乙丙 丁戊己")
        for i, w in enumerate(f.words):
            self.assertEqual(bool(f.keyword_pos[i]), w in set(f.keywords))

    def test_core_span_within_text(self):
        text = "第一句话。第二句包含很多关键词 量子 纠缠 实验 数据。第三句话。"
        f = self.ing.run_text(text)
        s, e = f.core_span
        self.assertGreaterEqual(s, 0)
        self.assertLessEqual(e, len(text))
        self.assertLess(s, e)

    def test_summary_tag_deterministic(self):
        f = self.ing.run_text("量子纠缠 实验", timestamp=7)
        a = f.summary_tag(self.cfg.tag_dim, timestamp=7)
        b = f.summary_tag(self.cfg.tag_dim, timestamp=7)
        self.assertTrue(torch.allclose(a, b))
        self.assertEqual(a.shape, (self.cfg.tag_dim,))

    def test_summary_tag_uses_timestamp(self):
        f = self.ing.run_text("量子纠缠 实验")
        self.assertFalse(
            torch.allclose(
                f.summary_tag(self.cfg.tag_dim, 1), f.summary_tag(self.cfg.tag_dim, 99)
            )
        )

    def test_anchor_mask_padding(self):
        f = self.ing.run_text("量子纠缠")
        m = f.anchor_mask(pad=3)
        self.assertEqual(m.shape, (f.ids.numel() + 3,))
        self.assertFalse(bool(m[-1]))

    def test_run_ids_path(self):
        ids = torch.arange(5)
        f = self.ing.run_ids(ids)
        self.assertEqual(int(f.ids.numel()), 5)
        self.assertEqual(f.stats["n_tokens"], 5)


if __name__ == "__main__":
    unittest.main()
