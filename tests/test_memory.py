"""§5 Grid Memory 的单元测试。

断言 docs/02 的 D6（levels 门控）、D7（衰减）、A2（tag_hint 同空间）、
以及 L2→L3 晋升、L4 框架池、命中刷新。
"""
from __future__ import annotations

import unittest

import torch

from tests import rand_hidden, tiny_cfg
from traceformer.modules.grid_memory import GridMemory


def _manual_state(mem, cfg, b=1):
    """手工造一个状态：两个槽位，tag 相同、内容可区分。"""
    state = mem.init_state(batch=b, device="cpu")
    p = state.l2
    tag = torch.zeros(b, cfg.tag_dim)
    tag[:, 0] = 1.0
    p.tags[:, 0] = tag
    p.tags[:, 1] = tag
    p.tokens[:, 0] = 1.0      # 老槽
    p.tokens[:, 1] = 2.0      # 新槽
    p.valid[:, 0] = True
    p.valid[:, 1] = True
    p.age[:, 0] = 1
    p.age[:, 1] = 5
    state.step = 6
    state.n_l2 = 2
    return state, tag


class TestWriteRead(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_cfg()
        self.mem = GridMemory(self.cfg)

    def test_empty_state_reads_none(self):
        state = self.mem.init_state(batch=1, device="cpu")
        memv, mask, info = self.mem.read(state, rand_hidden(1, 16, 32))
        self.assertIsNone(memv)
        self.assertIsNone(mask)

    def test_l2_write_increments_counter(self):
        state = self.mem.init_state(batch=2, device="cpu")
        self.mem.write(state, rand_hidden())
        self.assertEqual(state.n_l2, 1)
        self.assertEqual(state.step, 1)

    def test_read_returns_expected_shape(self):
        state = self.mem.init_state(batch=2, device="cpu")
        self.mem.write(state, rand_hidden())
        memv, mask, _ = self.mem.read(state, rand_hidden())
        k = min(self.cfg.mem_topk, state.l2.cap)
        self.assertEqual(memv.shape, (2, k * self.cfg.n_slot_tokens, self.cfg.d_model))
        self.assertEqual(mask.shape, memv.shape[:2])

    def test_l2_overflow_promotes_to_l3(self):
        cfg = tiny_cfg(n_l2=2, n_l3=8)
        mem = GridMemory(cfg)
        state = mem.init_state(batch=1, device="cpu")
        for _ in range(4):
            mem.write(state, rand_hidden(1, cfg.segment_len, cfg.d_model))
        self.assertEqual(state.n_l2, 4)          # 计数器一路涨（判断"满没满"用）
        self.assertGreaterEqual(state.n_l3, 2)   # 前两个槽被顶到 L3
        self.assertGreater(int(state.l3.valid.sum()), 0)


class TestLevelsGating(unittest.TestCase):
    """D6：没被唤醒的层根本不能被检索。"""

    def setUp(self):
        self.cfg = tiny_cfg()
        self.mem = GridMemory(self.cfg)

    def test_only_l1_returns_nothing(self):
        state = self.mem.init_state(batch=1, device="cpu")
        self.mem.write(state, rand_hidden(1, 16, 32))
        memv, _, _ = self.mem.read(state, rand_hidden(1, 16, 32), levels=("L1",))
        self.assertIsNone(memv)

    def test_l2_allowed(self):
        state = self.mem.init_state(batch=1, device="cpu")
        self.mem.write(state, rand_hidden(1, 16, 32))
        memv, _, info = self.mem.read(state, rand_hidden(1, 16, 32), levels=("L1", "L2"))
        self.assertIsNotNone(memv)
        self.assertIn("L2", info["pools"])

    def test_l3_not_searched_when_not_allowed(self):
        cfg = tiny_cfg(n_l2=1, n_l3=8)
        mem = GridMemory(cfg)
        state = mem.init_state(batch=1, device="cpu")
        for _ in range(3):
            mem.write(state, rand_hidden(1, cfg.segment_len, cfg.d_model))
        _, _, info = mem.read(state, rand_hidden(1, 16, 32), levels=("L1", "L2"))
        self.assertNotIn("L3", info["pools"])


class TestL4(unittest.TestCase):
    def setUp(self):
        self.cfg = tiny_cfg()
        self.mem = GridMemory(self.cfg)

    def test_write_l4(self):
        state = self.mem.init_state(batch=1, device="cpu", with_l4=True)
        self.mem.write(state, rand_hidden(1, 16, 32), target="L4")
        self.assertEqual(state.n_l4, 1)
        self.assertTrue(bool(state.l4.valid.any()))

    def test_read_l4_only(self):
        state = self.mem.init_state(batch=1, device="cpu", with_l4=True)
        self.mem.write(state, rand_hidden(1, 16, 32), target="L4")
        memv, _, info = self.mem.read(state, rand_hidden(1, 16, 32), levels=("L4",))
        self.assertIsNotNone(memv)
        self.assertEqual(info["pools"], ["L4"])

    def test_no_l4_pool_raises(self):
        state = self.mem.init_state(batch=1, device="cpu")
        with self.assertRaises(ValueError):
            self.mem.write(state, rand_hidden(1, 16, 32), target="L4")


class TestDecayAndHits(unittest.TestCase):
    """D7：越老越吃亏；命中刷新 age。"""

    def setUp(self):
        self.cfg = tiny_cfg(decay_lambda=0.05, mem_topk=1)
        self.mem = GridMemory(self.cfg)

    def test_newer_slot_wins(self):
        state, tag = _manual_state(self.mem, self.cfg)
        memv, _, _ = self.mem.read(state, rand_hidden(1, 16, 32), levels=("L2",), tag_hint=tag)
        # topk=1，应取到"新槽"（tokens 全为 2.0）
        self.assertAlmostEqual(float(memv[0, 0, 0]), 2.0, places=4)

    def test_decay_disabled_flips_or_ties(self):
        cfg = tiny_cfg(decay_lambda=0.0, mem_topk=1)
        mem = GridMemory(cfg)
        state, tag = _manual_state(mem, cfg)
        memv, _, _ = mem.read(state, rand_hidden(1, 16, 32), levels=("L2",), tag_hint=tag)
        # 关掉衰减后两者分数相同，取到哪个都可以，但必须能跑通
        self.assertIn(float(memv[0, 0, 0]), (1.0, 2.0))

    def test_hits_increment_after_read(self):
        state, tag = _manual_state(self.mem, self.cfg)
        self.assertEqual(float(state.l2.hits.sum()), 0.0)
        self.mem.read(state, rand_hidden(1, 16, 32), levels=("L2",), tag_hint=tag)
        self.assertGreater(float(state.l2.hits.sum()), 0.0)

    def test_age_refreshed_on_hit(self):
        state, tag = _manual_state(self.mem, self.cfg)
        self.mem.read(state, rand_hidden(1, 16, 32), levels=("L2",), tag_hint=tag)
        # 命中的槽 age 被刷到当前 step
        self.assertTrue(bool((state.l2.age == state.step).any()))


class TestTagHint(unittest.TestCase):
    """A2：inject 的 TAG 必须真的影响检索空间。"""

    def test_hint_changes_tag(self):
        cfg = tiny_cfg()
        mem = GridMemory(cfg)
        s1 = mem.init_state(batch=1, device="cpu")
        s2 = mem.init_state(batch=1, device="cpu")
        h = rand_hidden(1, 16, 32)
        hint = torch.zeros(1, cfg.tag_dim)
        hint[:, 3] = 1.0

        mem.write(s1, h)
        mem.write(s2, h, tag_hint=hint)
        self.assertFalse(torch.allclose(s1.l2.tags[:, 0], s2.l2.tags[:, 0]))

    def test_hint_disabled(self):
        cfg = tiny_cfg(tag_hint_scale=0.0)
        mem = GridMemory(cfg)
        s1 = mem.init_state(batch=1, device="cpu")
        s2 = mem.init_state(batch=1, device="cpu")
        h = rand_hidden(1, 16, 32)
        hint = torch.zeros(1, cfg.tag_dim)
        hint[:, 3] = 1.0
        mem.write(s1, h)
        mem.write(s2, h, tag_hint=hint)
        self.assertTrue(torch.allclose(s1.l2.tags[:, 0], s2.l2.tags[:, 0]))


class TestHitRefresh(unittest.TestCase):
    """LFU/LRU 混合：老记忆只要被反复命中，就不该被衰减误杀。

    对应 docs/07 留下的悬案："命中刷新 age" 到底顶不顶用。
    """

    def _two_slots(self, decay=0.2):
        """两个 tag 完全相同的槽，只有年龄不同 —— 这样打分只由衰减/命中决定。"""
        cfg = tiny_cfg(n_l2=4, tag_dim=16, lex_weight=0.0, decay_lambda=decay,
                       mem_topk=1, refresh_on_hit=True)
        mem = GridMemory(cfg)
        state = mem.init_state(batch=1, device="cpu")
        p = state.l2
        v = torch.zeros(1, cfg.tag_dim)
        v[0, 0] = 1.0
        p.tags[0, 0] = v
        p.tags[0, 1] = v
        p.tokens[0, 0] = 1.0        # 老槽
        p.tokens[0, 1] = 2.0        # 新槽
        p.valid[0, :2] = True
        p.age[0, 0] = 1             # 老
        p.age[0, 1] = 6             # 新
        state.step = 6
        state.n_l2 = 2
        return mem, state, v

    def test_hit_increments_and_refreshes_age(self):
        """真实写入 + 真实读取：命中计数会增加，age 会被刷到当前 step。"""
        cfg = tiny_cfg(n_l2=16, tag_dim=16, lex_weight=2.0, decay_lambda=0.2,
                       mem_topk=1, refresh_on_hit=True)
        mem = GridMemory(cfg)
        state = mem.init_state(batch=1, device="cpu")
        ids = [torch.full((1, 16), 20 + i) for i in range(6)]
        for i in range(6):
            mem.write(state, rand_hidden(1, 16, 32), seg_ids=ids[i])
        for _ in range(5):
            mem.read(state, rand_hidden(1, 16, 32), levels=("L2",), seg_ids=ids[0])
        self.assertGreaterEqual(float(state.l2.hits[0, 0]), 5.0)
        self.assertEqual(int(state.l2.age[0, 0]), state.step)

    def test_old_slot_loses_before_refresh(self):
        mem, state, v = self._two_slots()
        _, _, info = mem.read(state, rand_hidden(1, 16, 32), levels=("L2",),
                              tag_hint=v, return_scores=True)
        sc = info["scores"][0]
        self.assertGreater(float(sc[1]), float(sc[0]))     # 新的赢，老的被衰减压住

    def test_refresh_flips_ranking(self):
        """模拟老槽被命中 5 次（age 刷新到当前）：它应该反超新槽。"""
        mem, state, v = self._two_slots()
        state.l2.age[0, 0] = state.step     # 刷新
        state.l2.hits[0, 0] = 5.0           # 高频加成
        _, _, info = mem.read(state, rand_hidden(1, 16, 32), levels=("L2",),
                              tag_hint=v, return_scores=True)
        sc = info["scores"][0]
        self.assertGreater(float(sc[0]), float(sc[1]))


class TestL4RoundTrip(unittest.TestCase):
    """L4 框架池：写进去的框架，下一轮能不能按关键词捞回来。"""

    def test_frame_retrievable_by_keyword(self):
        cfg = tiny_cfg(tag_dim=16, lex_weight=2.0, mem_topk=1)
        mem = GridMemory(cfg)
        state = mem.init_state(batch=1, device="cpu", with_l4=True)

        frame_ids = torch.full((1, 16), 50)          # 框架段：一堆 50 号 token
        frame_ids[0, 0] = 11                         # 里面有一个关键词 11
        mem.write(state, rand_hidden(1, 16, 32), target="L4", seg_ids=frame_ids)

        query = torch.full((1, 16), 50)
        query[0, 3] = 11                             # 查询里也出现 11
        _, _, info = mem.read(state, rand_hidden(1, 16, 32), levels=("L4",), seg_ids=query,
                              return_scores=True)
        self.assertEqual(info["pools"], ["L4"])
        self.assertEqual(int(info["scores"].argmax(-1)[0]), 0)   # 命中那个框架槽


if __name__ == "__main__":
    unittest.main()
