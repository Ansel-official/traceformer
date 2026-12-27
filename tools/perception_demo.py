"""感知组织 demo（真实屏幕）：抓屏 → 锁中心区域 → 连续跟踪 → 报告。

用法：
    python tools/perception_demo.py            # 默认：抓屏锁屏幕中心 240x160，跟踪 5 帧
    python tools/perception_demo.py --x 100 --y 100 --w 200 --h 120

安全：只读屏幕、不点击、不输入文字（手部动作在 perception.AdaFinger 中，需显式调用）。
"""
from __future__ import annotations

import argparse
import time

from traceformer.perception import PerceptionHub


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--x", type=int, default=None)
    ap.add_argument("--y", type=int, default=None)
    ap.add_argument("--w", type=int, default=240)
    ap.add_argument("--h", type=int, default=160)
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--interval", type=float, default=0.3)
    args = ap.parse_args()

    hub = PerceptionHub()
    if not hub.screen.available:
        print("屏幕抓取不可用（缺 Pillow）。pip install pillow")
        return
    box = None if args.x is None else (args.x, args.y, args.w, args.h)
    print("抓屏并锁定…", hub.perceive_screen().summary)
    lock = hub.screen.lock_region(hub.eye, box=box)
    print("锁:", lock["target"], "box=", lock["box"])
    for i in range(args.frames):
        time.sleep(args.interval)
        r = hub.screen.track(hub.eye)
        print(f"帧 {i+1}: tracked={r['tracked']} score={r['score']:.3f} box={r['box']}")
    print("主脑查询「我现在盯的是谁」→", hub.query_eye())
    obs = hub.eye.observe("屏幕跟踪")
    print("Observation:", obs.summary, "conf=", round(obs.confidence, 3), "tsc_required=", obs.tsc_required)
    print("过程锚点:", hub.to_memory_anchor(obs))


if __name__ == "__main__":
    main()
