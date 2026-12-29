"""Aero Apsis V1 / 蓄水池 / 手把手教 / 自主规划 —— 测试。"""
from __future__ import annotations

import os
import tempfile
import unittest

from traceformer.reservoir import AeroApsisV1, ParamReservoir, SkillPack, TeachableCore


class TestReservoir(unittest.TestCase):
    def test_put_get_search_stats(self):
        r = ParamReservoir()
        p1 = r.put(SkillPack("p1", "分数加法", "math", ["分数", "加法"], {"x": 1}, utility=0.7))
        r.put(SkillPack("p2", "排序算法", "code", ["排序"], {"x": 2}, utility=0.3))
        self.assertEqual(len(r), 2)
        self.assertIs(r.get("p1"), p1)
        self.assertIn("p1", r)
        res = r.search("分数 加法")
        self.assertEqual(res[0].pack_id, "p1")
        st = r.stats()
        self.assertEqual(st["n_packs"], 2)
        self.assertEqual(st["total_params"], 2)

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "pool.json")
            r = ParamReservoir()
            r.put(SkillPack("p1", "分数加法", "math", ["分数"], {"x": 1}))
            r.save(path)
            r2 = ParamReservoir(path=path)
            self.assertEqual(len(r2), 1)
            self.assertEqual(r2.get("p1").name, "分数加法")
            r2.reinforce("p1", 1.0)
            self.assertGreater(r2.get("p1").utility, 0.5)

    def test_compose_and_reinforce(self):
        r = ParamReservoir()
        r.put(SkillPack("a", "a", params={"k": 1, "x": 1}))
        r.put(SkillPack("b", "b", params={"k": 2, "y": 2}))
        self.assertEqual(r.compose(["a", "b"]), {"k": 2, "x": 1, "y": 2})
        u0 = r.get("a").utility
        u1 = r.reinforce("a", 0.0)
        self.assertLess(u1, u0)
        self.assertIsNone(r.reinforce("nope", 1.0))


class TestTeachableCore(unittest.TestCase):
    def test_teach_solve_plan_think(self):
        core = TeachableCore()
        core.teach("鸡兔同笼 头 10 脚 28", "鸡 6 只，兔 4 只", steps=["设鸡 x", "列方程"])
        r = core.solve("鸡兔同笼 头 10 脚 28")
        self.assertEqual(r["source"], "taught")
        self.assertIn("鸡 6", r["answer"])
        self.assertTrue(core.think("鸡兔同笼 头 10 脚 28"))
        plan = core.plan("学分数加法")
        self.assertTrue(any("目标" in s for s in plan))
        self.assertEqual(len(core.reservoir), 1)

    def test_solve_unknown(self):
        core = TeachableCore()
        r = core.solve("从没见过的问题 xyz")
        self.assertIsNone(r["answer"])
        self.assertEqual(r["source"], "none")


class TestAeroApsis(unittest.TestCase):
    def test_expert_fallback_and_writeback(self):
        a = AeroApsisV1()
        r = a.solve("计算 (3+4)*5")
        self.assertEqual(r["source"], "expert")
        self.assertIn("35", r["answer"])
        # 写回蓄水池（自训练闭环）
        self.assertGreaterEqual(len(a.reservoir), 1)
        # 第二次直接命中蓄水池/教过的
        r2 = a.solve("计算 (3+4)*5")
        self.assertEqual(r2["source"], "taught")

    def test_teach_then_solve(self):
        a = AeroApsisV1()
        a.teach("今天适合干嘛", "出去散步")
        r = a.solve("今天适合干嘛")
        self.assertEqual(r["answer"], "出去散步")
        self.assertEqual(r["source"], "taught")


if __name__ == "__main__":
    unittest.main()
