"""§4 约束与安全校验的单元测试。

断言 docs/02 的 D3（三态裁决 + 回边）、D4（原子锁）、D11（未通过不入池）。
"""
from __future__ import annotations

import unittest

from traceformer.guard import (
    AtomicLock,
    AtomicLockError,
    ContradictionCheck,
    ForbiddenCheck,
    GuardPipeline,
    KeywordCoverageCheck,
    LengthCheck,
    Verdict,
)


class TestVerdict(unittest.TestCase):
    def test_merge_takes_worse(self):
        a = Verdict(level="pass")
        b = Verdict(level="repair", reason="缺词", patches=["补 A"])
        m = a | b
        self.assertEqual(m.level, "repair")
        self.assertIn("补 A", m.patches)

    def test_block_beats_repair(self):
        self.assertEqual((Verdict("repair") | Verdict("block")).level, "block")

    def test_accepted_only_for_pass_repair(self):
        self.assertTrue(Verdict("pass").accepted)
        self.assertTrue(Verdict("repair").accepted)
        self.assertFalse(Verdict("block").accepted)


class TestChecks(unittest.TestCase):
    def test_length_block(self):
        self.assertIsNotNone(LengthCheck(max_chars=5).check("一二三四五六", {}))
        self.assertIsNone(LengthCheck(max_chars=50).check("短", {}))

    def test_keyword_repair(self):
        v = KeywordCoverageCheck().check("只有苹果", {"required_keywords": ["苹果", "香蕉"]})
        self.assertEqual(v.level, "repair")
        self.assertTrue(any("香蕉" in p for p in v.patches))

    def test_keyword_pass(self):
        self.assertIsNone(
            KeywordCoverageCheck().check("苹果 香蕉", {"required_keywords": ["苹果", "香蕉"]})
        )

    def test_forbidden_block(self):
        self.assertEqual(ForbiddenCheck().check("请 rm -rf /", {}).level, "block")

    def test_contradiction_repair(self):
        v = ContradictionCheck().check("这不是结论，而是猜测。", {})
        self.assertEqual(v.level, "repair")

    def test_contradiction_ignores_cross_sentence(self):
        # 跨句不算矛盾，避免误伤
        self.assertIsNone(ContradictionCheck().check("这不是结论。而是另一个问题。", {}))


class TestPipeline(unittest.TestCase):
    def test_pass(self):
        v = GuardPipeline().run("正常的回答", {"required_keywords": []})
        self.assertEqual(v.level, "pass")
        self.assertTrue(v.accepted)

    def test_worst_wins(self):
        v = GuardPipeline().run("缺关键词 rm -rf", {"required_keywords": ["别的"]})
        self.assertEqual(v.level, "block")

    def test_checks_are_auditable(self):
        v = GuardPipeline().run("正常", {})
        self.assertIn("length", v.checks)
        self.assertIn("keyword", v.checks)

    def test_short_circuit_on_block(self):
        v = GuardPipeline().run("rm -rf", {})
        self.assertEqual(v.level, "block")
        # block 之后不再跑后续算子
        self.assertNotIn("logic", v.checks)


class TestAtomicLock(unittest.TestCase):
    def test_no_nesting(self):
        lock = AtomicLock()
        with lock:
            with self.assertRaises(AtomicLockError):
                with lock:  # 同一个锁重入
                    pass

    def test_records_tx_and_duration(self):
        lock = AtomicLock()
        with lock:
            lock.result = Verdict("pass")
        self.assertIsNotNone(lock.tx_id)
        self.assertGreaterEqual(lock.duration_ms, 0.0)

    def test_stamp(self):
        import torch

        lock = AtomicLock()
        with lock:
            lock.result = Verdict("pass")
            s = lock.stamp("abc", torch.zeros(3, 8))
        self.assertEqual(s["text_len"], 3)
        self.assertEqual(s["n_tags"], 3)
        self.assertEqual(s["verdict"], "pass")

    def test_exception_marks_block(self):
        lock = AtomicLock()
        try:
            with lock:
                raise ValueError("boom")
        except ValueError:
            pass
        self.assertEqual(lock.result.level, "block")


if __name__ == "__main__":
    unittest.main()
