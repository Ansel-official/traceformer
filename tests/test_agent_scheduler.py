"""AgentHub 快速调度：并发 / 优先级 / 缓存 / 统计 / 超时 / GuardAgent。"""
from __future__ import annotations

import threading
import time
import unittest

from traceformer.agents import AgentHub, AgentResult, AgentTask, GuardAgent, default_hub


class _Noisy:
    name = "noisy"

    def __init__(self):
        self.calls = 0
        self.order = []
        self._lock = threading.Lock()

    def run(self, task: AgentTask) -> AgentResult:
        with self._lock:
            self.calls += 1
            self.order.append(task.payload.get("tag", ""))
        time.sleep(float(task.payload.get("sleep", 0.0)))
        if task.payload.get("boom"):
            raise RuntimeError("boom")
        return AgentResult(self.name, True, output=task.payload.get("tag"))


class TestAgentScheduler(unittest.TestCase):
    def test_call_many_parallel(self):
        hub = AgentHub(workers=4)
        hub.register(_Noisy())
        t0 = time.perf_counter()
        res = hub.call_many([("noisy", {"tag": i, "sleep": 0.1}) for i in range(4)])
        dt = time.perf_counter() - t0
        self.assertEqual([r.output for r in res], [0, 1, 2, 3])
        self.assertLess(dt, 0.35)          # 串行要 0.4s；并行应该在 0.1~0.2s
        hub.shutdown()

    def test_schedule_priority(self):
        hub = AgentHub(workers=1)          # 单 worker → 执行顺序 = 优先级顺序
        hub.register(_Noisy())
        res = hub.schedule([("noisy", {"tag": "low"}, 1),
                            ("noisy", {"tag": "high"}, 9),
                            ("noisy", {"tag": "mid"}, 5)])
        self.assertEqual(len(res), 3)
        agent = hub._agents["noisy"]
        self.assertEqual(agent.order[0], "high")
        hub.shutdown()

    def test_cache(self):
        hub = AgentHub()
        hub.register(_Noisy())
        hub.cache_on = True
        r1 = hub.call("noisy", {"tag": "a"})
        r2 = hub.call("noisy", {"tag": "a"})
        self.assertEqual(hub._agents["noisy"].calls, 1)
        self.assertIs(r1, r2)
        hub.shutdown()

    def test_stats_and_failure(self):
        hub = AgentHub()
        hub.register(_Noisy())
        hub.call("noisy", {"tag": "ok"})
        r = hub.call("noisy", {"tag": "bad", "boom": True})
        self.assertFalse(r.ok)
        st = hub.stats()["noisy"]
        self.assertEqual(st["calls"], 2)
        self.assertEqual(st["fails"], 1)
        hub.shutdown()

    def test_timeout(self):
        hub = AgentHub()
        hub.register(_Noisy())
        r = hub.call("noisy", {"tag": "slow", "sleep": 1.0}, timeout=0.05)
        self.assertFalse(r.ok)
        self.assertIn("超时", r.note)
        hub.shutdown()

    def test_guard_agent_diagnose(self):
        hub = default_hub(None)
        self.assertIn("guard", hub.names())
        r = hub.call("guard", {"text": "你好，今天天气不错"})
        self.assertTrue(r.ok)
        self.assertEqual(r.output["verdict"], "safe")
        hub.shutdown()

    def test_call_async(self):
        hub = AgentHub()
        hub.register(_Noisy())
        fut = hub.call_async("noisy", {"tag": "x"})
        self.assertEqual(fut.result().output, "x")
        hub.shutdown()


if __name__ == "__main__":
    unittest.main()
