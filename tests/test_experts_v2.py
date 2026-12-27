"""MoE Master 专家增强测试（数学 / 代码 / 情感）。"""
from __future__ import annotations

import unittest

from traceformer.moe_master import TraceMoEMaster


class TestMathV2(unittest.TestCase):
    def setUp(self):
        self.m = TraceMoEMaster()

    def test_equation(self):
        r = self.m.run("解方程 2x+3=7")
        self.assertIn("math", r.experts)
        self.assertIn("x = 2", r.text)

    def test_factorial(self):
        r = self.m.run("5的阶乘")
        self.assertIn("math", r.experts)
        self.assertIn("120", r.text)

    def test_sqrt_percent_gcd_avg(self):
        self.assertIn("4", self.m.run("根号 16").text)
        self.assertIn("= 3", self.m.run("12 的 25%").text)
        self.assertIn("= 6", self.m.run("求12和18的最大公约数").text)
        self.assertIn("2.5", self.m.run("1,2,3,4 的平均数是多少").text)

    def test_arithmetic_still_works(self):
        self.assertIn("35", self.m.run("算一下 (3+4)*5").text)


class TestCodeV2(unittest.TestCase):
    def setUp(self):
        self.m = TraceMoEMaster()

    def test_bubble_sort(self):
        r = self.m.run("写一个冒泡排序的python代码")
        self.assertIn("code", r.experts)
        self.assertIn("bubble_sort", r.text)

    def test_fib_and_prime(self):
        self.assertIn("fib", self.m.run("python 写个斐波那契函数").text)
        self.assertIn("is_prime", self.m.run("写个判断质数的函数").text)

    def test_fallback(self):
        r = self.m.run("帮我看看这个程序哪里有问题")
        self.assertIn("code", r.experts)


class TestEmotionExpert(unittest.TestCase):
    def setUp(self):
        self.m = TraceMoEMaster()

    def test_emotion_registered(self):
        self.assertIn("emotion", self.m.list_experts())

    def test_negative(self):
        r = self.m.run("我最近很焦虑，压力很大")
        self.assertIn("emotion", r.experts)
        self.assertIn("低落", r.text)

    def test_positive(self):
        r = self.m.run("今天心情不错，很开心")
        self.assertIn("emotion", r.experts)
        self.assertIn("积极", r.text)

    def test_neutral(self):
        r = self.m.run("聊聊情感这个话题")
        self.assertIn("emotion", r.experts)
        self.assertIn("没检测到明显情绪", r.text)


if __name__ == "__main__":
    unittest.main()
