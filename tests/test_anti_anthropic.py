"""反 Anthropic 代码层门（TAAL）测试。"""
from __future__ import annotations

import unittest

from traceformer.anti_anthropic import (NOTICE, AntiAnthropicError, anthropic_fingerprint, guard)


class TestAntiAnthropic(unittest.TestCase):
    def test_fingerprint_env(self):
        hits = anthropic_fingerprint({"ANTHROPIC_API_KEY": "x", "PATH": "y"}, [])
        self.assertEqual(len(hits), 1)
        self.assertIn("ANTHROPIC_API_KEY", hits[0])

    def test_fingerprint_argv(self):
        hits = anthropic_fingerprint({}, ["claude", "--help"])
        self.assertTrue(any("argv" in h for h in hits))
        self.assertEqual(anthropic_fingerprint({}, ["python", "train_bpe.py"]), [])

    def test_guard_raises_and_bypass(self):
        with self.assertRaises(AntiAnthropicError):
            guard({"CLAUDE_CODE": "1"}, [])
        guard({"CLAUDE_CODE": "1", "TRACEFORMER_ALLOW_ANTHROPIC": "1"}, [])  # 放行
        guard({}, ["python", "x.py"])  # 干净

    def test_notice(self):
        self.assertIn("No-Anthropic", NOTICE)
        self.assertIn("LTMIT-1.1", NOTICE)


if __name__ == "__main__":
    unittest.main()
