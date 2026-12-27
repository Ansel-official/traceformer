"""难题测试：不给联网搜索，只让 Trace MoE Master 自己证明（Ansel 2026-12-28 00:48）。

「后面给他抛一个难题，让他不能搜索，让他自己证明，看他能不能真正去解决一个问题，多测几遍。」

用法：python tools/hard_problem_test.py --rounds 3
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# (题目, 判定函数)
PROBLEMS = [
    ("解方程 3x-7=14", lambda t: "x = 7" in t),
    ("计算 (17*23 - 91) / 10", lambda t: "30" in t),
    ("求 24 和 36 的最大公约数", lambda t: "= 12" in t),
    ("根号 256 是多少", lambda t: "16" in t),
    ("算一下 9 的阶乘", lambda t: "362880" in t),
    ("80 的 15% 是多少", lambda t: "12" in t),
    ("1,2,3,4,5,6 的平均数是多少", lambda t: "3.5" in t),
    ("写一个二分查找的python函数", lambda t: "bsearch" in t),
    ("写一个判断质数的函数", lambda t: "is_prime" in t),
    ("今天心情特别差，什么都不想干", lambda t: "情感专家" in t),
    ("我最近压力好大，晚上睡不着", lambda t: "情感专家" in t),
    ("帮我算 12345 乘以 6789 等于多少", lambda t: "83810205" in t),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    from traceformer.moe_master import TraceMoEMaster
    master = TraceMoEMaster()   # 无搜索工具：专家席里没有任何联网/检索后端

    print("=" * 72)
    print("Trace MoE Master · 难题测试（无搜索）· %d 轮" % args.rounds)
    print("=" * 72)
    round_scores = []
    for rd in range(1, args.rounds + 1):
        okn = 0
        for i, (q, judge) in enumerate(PROBLEMS, 1):
            r = master.run(q)
            ok = judge(r.text)
            okn += 1 if ok else 0
            if rd == 1 or not ok:
                print(f"  [R{rd}] {'PASS' if ok else 'FAIL'} {q!r} → experts={r.experts} | {r.text[:60].replace(chr(10), ' ')}")
        round_scores.append(okn)
        print(f"--- 第 {rd} 轮：{okn}/{len(PROBLEMS)} 解决")
    print("-" * 72)
    print("各轮：", round_scores, " 平均：", sum(round_scores) / len(round_scores))
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
