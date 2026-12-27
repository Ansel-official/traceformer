"""感知组织（PeakEye PRO / PeakEar PRO / AdaFinger / FoxNose）测试。"""
from __future__ import annotations

import unittest

from traceformer.perception import (
    AdaFinger,
    FoxNose,
    Observation,
    PeakEarPRO,
    PeakEyePRO,
    PerceptionHub,
    TouchSense,
)


class TestEye(unittest.TestCase):
    def test_acquire_and_query(self):
        hub = PerceptionHub()
        hub.eye.acquire("目标A", mode="formal", conf=0.9)
        self.assertEqual(hub.query_eye(), "目标A")
        self.assertEqual(hub.query("vision")["mode"], "formal")
        hub.eye.release()
        self.assertIsNone(hub.query_eye())

    def test_track_ignores_low_conf(self):
        e = PeakEyePRO(min_conf=0.5)
        e.acquire("A", conf=0.9)
        self.assertEqual(e.track([("B", 0.2), ("A", 0.85)]), "A")
        # 低分候选＝干扰：不换锁定
        self.assertEqual(e.track([("C", 0.3)]), "A")

    def test_track_switches_on_strong_signal(self):
        e = PeakEyePRO(min_conf=0.5)
        e.acquire("A", conf=0.9)
        self.assertEqual(e.track([("B", 0.95)]), "B")

    def test_learning_mode_layer_report(self):
        e = PeakEyePRO()
        e.acquire("方块", mode="learning", depth={"params": "p", "principle": "物理",
                                                   "hidden": "隐藏状态", "trigger": "条件"})
        rep = e.layer_report()
        self.assertEqual(rep["surface"], "方块")
        self.assertTrue(rep["underlying"])
        self.assertTrue(rep["hidden_state"])
        with self.assertRaises(ValueError):
            e.acquire("x", mode="bogus")


class TestEar(unittest.TestCase):
    def test_keyword_lock_and_noise_filter(self):
        ear = PeakEarPRO()
        ear.acquire("keyword", "模型", conf=0.8)
        obs = ear.observe([
            {"text": "这是模型输出", "db": -20},
            {"text": "这是模型输出", "db": -80},     # 环境噪音 → 过滤
            {"text": "无关话语", "db": -20},
        ])
        self.assertEqual(len(obs), 1)
        self.assertEqual(obs[0].modality, "audio")
        self.assertIn("模型", obs[0].summary)

    def test_speaker_lock(self):
        ear = PeakEarPRO()
        ear.acquire("speaker", "Alice")
        obs = ear.observe([{"text": "hi", "speaker": "Alice"},
                           {"text": "hi", "speaker": "Bob"}])
        self.assertEqual(len(obs), 1)


class TestFinger(unittest.TestCase):
    def test_action_verified(self):
        f = AdaFinger(max_retry=2)
        called = []

        def perform():
            called.append(1)

        res = f.act(perform, verify=lambda: True)
        self.assertTrue(res["ok"])
        self.assertEqual(res["tries"], 1)
        self.assertEqual(len(called), 1)

    def test_retry_until_verify(self):
        f = AdaFinger(max_retry=2)
        state = {"n": 0}

        def perform():
            state["n"] += 1

        res = f.act(perform, verify=lambda: state["n"] >= 2)
        self.assertTrue(res["ok"])
        self.assertEqual(res["tries"], 2)

    def test_fail_after_retries(self):
        f = AdaFinger(max_retry=1)
        res = f.act(lambda: None, verify=lambda: False)
        self.assertFalse(res["ok"])
        self.assertEqual(res["tries"], 2)   # 1 次 + 重试 1 次


class TestPlaceholders(unittest.TestCase):
    def test_nose_and_touch_placeholder(self):
        for cls in (FoxNose, TouchSense):
            p = cls()
            self.assertFalse(p.available)
            obs = p.observe({"x": 1})
            self.assertIsInstance(obs, Observation)
            self.assertIn("占位", obs.summary)
            self.assertEqual(p.train_plan()["status"], "interface-placeholder")


class TestHubMemoryAnchor(unittest.TestCase):
    def test_anchor_requires_tsc(self):
        hub = PerceptionHub()
        obs = hub.eye.observe("未锁定")
        anchor = hub.to_memory_anchor(obs)
        self.assertTrue(anchor["tsc_required"])
        self.assertEqual(anchor["kind"], "perception_anchor")


if __name__ == "__main__":
    unittest.main()


class TestEyeScreenTracking(unittest.TestCase):
    """真实后端（numpy 合成帧，不依赖显示器）。"""

    @staticmethod
    def _frame_with_block(pos, size=16):
        import numpy as np
        rng = np.random.default_rng(0)
        img = rng.integers(0, 60, (120, 160, 3)).astype("uint8")
        x, y = pos
        yy, xx = np.mgrid[0:size, 0:size]
        pat = (40 + 160 * (xx / size) + 60 * (yy / size)).astype("uint8")
        img[y:y + size, x:x + size, 0] = pat
        img[y:y + size, x:x + size, 1] = 255 - pat
        img[y:y + size, x:x + size, 2] = pat // 2
        return img

    def test_lock_at_and_track_shifted(self):
        from traceformer.perception import PeakEyePRO
        eye = PeakEyePRO(min_conf=0.5)
        f0 = self._frame_with_block((60, 40))
        eye.lock_at(f0, (60, 40, 16, 16), name="blk")
        f1 = self._frame_with_block((66, 44))
        r = eye.track_frame(f1, radius=14)
        self.assertTrue(r["tracked"])
        self.assertGreater(r["score"], 0.5)
        self.assertLessEqual(abs(r["box"][0] - 66), 3)
        self.assertLessEqual(abs(r["box"][1] - 44), 3)

    def test_track_returns_false_on_unrelated_frame(self):
        import numpy as np
        from traceformer.perception import PeakEyePRO
        eye = PeakEyePRO(min_conf=0.6)
        eye.lock_at(self._frame_with_block((60, 40)), (60, 40, 16, 16))
        rng = np.random.default_rng(7)
        noise = rng.integers(0, 255, (120, 160, 3)).astype("uint8")
        r = eye.track_frame(noise, radius=10)
        self.assertFalse(r["tracked"])
        self.assertEqual(r["box"], [60, 40, 16, 16])

    def test_screen_world_has_grab(self):
        from traceformer.perception import ScreenWorld
        sw = ScreenWorld()
        self.assertTrue(hasattr(sw, "grab"))
        self.assertTrue(hasattr(sw, "lock_region"))


class TestFingerRealBackends(unittest.TestCase):
    def test_methods_exist(self):
        from traceformer.perception import AdaFinger
        f = AdaFinger()
        for m in ("move_to", "click_at", "send_text"):
            self.assertTrue(callable(getattr(f, m, None)))
