"""子智能体接口测试（§5.1 智能体归档 / 专家介入占位）。"""
import unittest

from traceformer.agents import (AgentHub, AgentResult, AgentTask, ArchiverAgent,
                                ConsolidatorAgent, ExpertAgent, default_hub)


class _FakeArchiver:
    def __init__(self):
        self.calls = []
        self.consolidated = 0

    def archive_segment(self, state, hidden, keywords, tag_hint, verdict, timestamp=0):
        self.calls.append(("archive", keywords, timestamp))
        return {"ok": True}

    def consolidate(self, state, hidden, keywords, **kw):
        self.consolidated += 1
        self.calls.append(("consolidate", keywords))


class TestAgents(unittest.TestCase):
    def test_default_hub_registers(self):
        hub = default_hub(None)
        self.assertIn("archiver", hub.names())
        self.assertIn("consolidator", hub.names())
        self.assertIn("expert", hub.names())

    def test_archiver_agent_calls_archiver(self):
        fa = _FakeArchiver()
        hub = default_hub(fa)
        res = hub.call("archiver", {"state": None, "hidden": None,
                                    "keywords": ["记忆"], "tag_hint": None,
                                    "verdict": None, "timestamp": 3})
        self.assertTrue(res.ok)
        self.assertEqual(fa.calls[0][0], "archive")
        self.assertEqual(fa.calls[0][2], 3)

    def test_consolidator_agent(self):
        fa = _FakeArchiver()
        hub = default_hub(fa)
        res = hub.call("consolidator", {"state": None, "hidden": None,
                                        "keywords": ["a"], "n_turns": 2})
        self.assertTrue(res.ok)
        self.assertEqual(fa.consolidated, 1)

    def test_expert_placeholder(self):
        hub = default_hub(None)
        res = hub.call("expert", {"question": "怎么办"})
        self.assertTrue(res.ok)
        self.assertTrue(res.output["needs_expert"])

    def test_unknown_agent(self):
        hub = AgentHub()
        res = hub.call("nope")
        self.assertFalse(res.ok)
        self.assertIn("未注册", res.note)

    def test_trace_is_recorded(self):
        hub = default_hub(_FakeArchiver())
        hub.call("expert", {})
        hub.call("archiver", {"state": None, "hidden": None})
        self.assertEqual(len(hub.trace), 2)
        self.assertTrue(all(isinstance(r, AgentResult) for r in hub.trace))

    def test_exception_is_caught(self):
        class Bad:
            name = "bad"

            def run(self, task):
                raise RuntimeError("boom")

        hub = AgentHub()
        hub.register(Bad())
        res = hub.call("bad")
        self.assertFalse(res.ok)
        self.assertIn("boom", res.note)

    def test_registered_agent_returns_result(self):
        class Echo:
            name = "echo"

            def run(self, task):
                return AgentResult(self.name, True, output=task.payload)

        hub = AgentHub()
        hub.register(Echo())
        res = hub.call("echo", {"x": 1})
        self.assertEqual(res.output, {"x": 1})


if __name__ == "__main__":
    unittest.main()
