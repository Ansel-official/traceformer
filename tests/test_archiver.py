"""§5 归档与 §4.2 原子锁的单元测试。

断言 docs/02 的 D5（L4 存框架不存关键词）、D8（段末 vs 任务末）、D11（未过校验不入池）。
"""
from __future__ import annotations

import unittest

import torch

from tests import rand_hidden, tiny_cfg
from traceformer.archiver import Archiver
from traceformer.guard import Verdict
from traceformer.modules.grid_memory import GridMemory


class TestArchiveGating(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_cfg()
        self.mem = GridMemory(self.cfg)

    def _arch(self, with_l4=False):
        state = self.mem.init_state(batch=1, device="cpu", with_l4=with_l4)
        return Archiver(self.mem, self.cfg), state

    def test_block_verdict_rejected(self):
        arch, state = self._arch()
        with self.assertRaises(PermissionError):
            arch.archive_segment(
                state, rand_hidden(1, 16, 32), ["a"], None, Verdict(level="block")
            )

    def test_pass_verdict_writes(self):
        arch, state = self._arch()
        rec = arch.archive_segment(
            state, rand_hidden(1, 16, 32), ["a", "b"], None, Verdict(level="pass")
        )
        self.assertEqual(rec.kind, "segment")
        self.assertEqual(rec.target, "L2")
        self.assertEqual(state.n_l2, 1)

    def test_repair_verdict_allowed(self):
        arch, state = self._arch()
        arch.archive_segment(state, rand_hidden(1, 16, 32), [], None, Verdict(level="repair"))
        self.assertEqual(state.n_l2, 1)

    def test_consolidate_without_l4_is_noop(self):
        arch, state = self._arch(with_l4=False)
        rec = arch.consolidate(
            state, rand_hidden(1, 16, 32), ["a"], "complex_reasoning", Verdict("pass")
        )
        self.assertIsNone(rec)

    def test_consolidate_writes_l4(self):
        arch, state = self._arch(with_l4=True)
        rec = arch.consolidate(
            state, rand_hidden(1, 16, 32), ["a", "b"], "complex_reasoning", Verdict("pass")
        )
        self.assertIsNotNone(rec)
        self.assertEqual(rec.target, "L4")
        self.assertEqual(state.n_l4, 1)

    def test_consolidate_with_seg_ids_fills_lex_tag(self):
        """docs/11：L4 的槽内容必须走 IDF 挑 token，否则退回冻住的压缩器。

        传了 seg_ids → 词法 TAG 会被写进去；不传 → 一直是全零。
        """
        cfg = tiny_cfg(lex_weight=2.0)
        mem = GridMemory(cfg)
        arch = Archiver(mem, cfg)

        s1 = mem.init_state(batch=1, device="cpu", with_l4=True)
        arch.consolidate(s1, rand_hidden(1, 16, 32), ["a"], "x", Verdict("pass"))
        self.assertEqual(float(s1.l4.lex_tags.abs().sum()), 0.0)      # 没传 ids → 空

        s2 = mem.init_state(batch=1, device="cpu", with_l4=True)
        ids = torch.randint(0, 32, (1, 16))
        arch.consolidate(s2, rand_hidden(1, 16, 32), ["a"], "x", Verdict("pass"), seg_ids=ids)
        self.assertGreater(float(s2.l4.lex_tags.abs().sum()), 0.0)    # 传了 → 有值

    def test_consolidate_blocked(self):
        arch, state = self._arch(with_l4=True)
        with self.assertRaises(PermissionError):
            arch.consolidate(
                state, rand_hidden(1, 16, 32), ["a"], "x", Verdict("block")
            )


class TestFrame(unittest.TestCase):
    """D5：L4 存的是框架，不是关键词列表。"""

    def test_frame_shape(self):
        cfg = tiny_cfg()
        arch = Archiver(GridMemory(cfg), cfg)
        f = arch.build_frame(["a", "b", "a"], n_turns=3, intent="long_analysis")
        self.assertEqual(f["intent"], "long_analysis")
        self.assertEqual(f["n_turns"], 3)
        self.assertEqual(f["covered"], ["a", "b"])  # 去重且保序
        self.assertEqual(f["open"], 6)

    def test_report(self):
        cfg = tiny_cfg()
        mem = GridMemory(cfg)
        arch = Archiver(mem, cfg)
        state = mem.init_state(batch=1, device="cpu", with_l4=True)
        arch.archive_segment(state, rand_hidden(1, 16, 32), ["a"], None, Verdict("pass"))
        arch.consolidate(state, rand_hidden(1, 16, 32), ["a"], "x", Verdict("pass"))
        r = arch.report()
        self.assertEqual(r["segments"], 1)
        self.assertEqual(r["frames"], 1)


class TestTimestamp(unittest.TestCase):
    def test_record_keeps_step_timestamp(self):
        cfg = tiny_cfg()
        mem = GridMemory(cfg)
        arch = Archiver(mem, cfg)
        state = mem.init_state(batch=1, device="cpu")
        mem.write(state, rand_hidden(1, 16, 32))  # step -> 1
        rec = arch.archive_segment(state, rand_hidden(1, 16, 32), [], None, Verdict("pass"))
        # 段末归档时间戳 == 当时 state.step（手稿 5.1 的"打上时间戳"）
        self.assertEqual(rec.timestamp, state.step)


if __name__ == "__main__":
    unittest.main()
