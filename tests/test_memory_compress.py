"""Grid Core 记忆压缩 compress_state 测试。"""
from __future__ import annotations

import unittest

import torch

from tests import tiny_cfg
from traceformer.modules.grid_memory import GridMemory


class TestMemoryCompress(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_cfg()
        self.mem = GridMemory(self.cfg)
        self.state = self.mem.init_state(1, "cpu", with_l4=True)

    def _write(self, target: str, n: int):
        T = self.cfg.segment_len
        for _ in range(n):
            hid = torch.randn(1, T, self.cfg.d_model)
            ids = torch.randint(0, self.cfg.vocab_size, (1, T))
            self.mem.write(self.state, hid, target=target, seg_ids=ids)

    def test_compress_halves_slots(self):
        self._write("L3", 4)
        before = int(self.state.l3.valid.sum())
        self.assertEqual(before, 4)
        removed = self.mem.compress_state(self.state, "L3", factor=2)
        after = int(self.state.l3.valid.sum())
        self.assertEqual(after, 2)
        self.assertEqual(removed, 2)

    def test_compress_odd_count(self):
        self._write("L3", 3)
        self.mem.compress_state(self.state, "L3", factor=2)
        self.assertEqual(int(self.state.l3.valid.sum()), 2)

    def test_compress_preserves_hits_sum(self):
        self._write("L3", 4)
        hits_before = float(self.state.l3.hits.sum())
        self.mem.compress_state(self.state, "L3", factor=2)
        self.assertAlmostEqual(float(self.state.l3.hits.sum()), hits_before, places=5)

    def test_compress_noop_when_empty(self):
        self.assertEqual(self.mem.compress_state(self.state, "L3", 2), 0)

    def test_compress_l4(self):
        self._write("L4", 2)
        self.mem.compress_state(self.state, "L4", 2)
        self.assertEqual(int(self.state.l4.valid.sum()), 1)


if __name__ == "__main__":
    unittest.main()
