"""Aero API 补全（/teach /plan /think /solve /reservoir /modules）+ MCP 桥 —— 测试。"""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestApiAero(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from traceformer.api import create_app
        cls.app = create_app()

    def test_modules(self):
        from traceformer.api import handle
        code, body = handle(self.app, "GET", "/modules")
        self.assertEqual(code, 200)
        names = [m["name"] for m in body["modules"]]
        for n in ("tsc", "moe_master", "aero_reservoir", "teach", "planner"):
            self.assertIn(n, names)

    def test_teach_plan_think_solve(self):
        from traceformer.api import handle
        c, b = handle(self.app, "POST", "/teach", {"task": "周末去哪玩", "answer": "去公园"})
        self.assertEqual(c, 200)
        self.assertTrue(b["ok"])
        c, b = handle(self.app, "POST", "/plan", {"goal": "复习数学"})
        self.assertEqual(c, 200)
        self.assertTrue(any("目标" in s for s in b["steps"]))
        c, b = handle(self.app, "POST", "/think", {"task": "周末去哪玩"})
        self.assertEqual(c, 200)
        self.assertTrue(len(b["chain"]) >= 2)
        c, b = handle(self.app, "POST", "/solve", {"task": "周末去哪玩"})
        self.assertEqual(c, 200)
        self.assertEqual(b["source"], "taught")

    def test_reservoir_endpoint(self):
        from traceformer.api import handle
        from traceformer.api import create_app
        app = create_app()
        handle(app, "POST", "/solve", {"task": "计算 (3+4)*5"})
        c, b = handle(app, "GET", "/reservoir")
        self.assertEqual(c, 200)
        self.assertGreaterEqual(b["stats"]["n_packs"], 1)
        c, b = handle(app, "POST", "/reservoir/search", {"query": "计算"})
        self.assertEqual(c, 200)


class TestMCP(unittest.TestCase):
    def test_tools_and_rpc(self):
        from traceformer.mcp_bridge import TraceMCP
        srv = TraceMCP()
        names = [t["name"] for t in srv.tools()]
        for n in ("trace_solve", "trace_moe", "trace_teach", "trace_plan", "trace_think", "trace_tsc"):
            self.assertIn(n, names)
        r = srv.handle_rpc({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIn("serverInfo", r["result"])
        r = srv.handle_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        self.assertGreaterEqual(len(r["result"]["tools"]), 8)
        r = srv.handle_rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                            "params": {"name": "trace_teach", "arguments": {"task": "早睡", "answer": "好"}}})
        self.assertFalse(r["result"]["isError"])
        r = srv.handle_rpc({"jsonrpc": "2.0", "id": 4, "method": "tools/call",
                            "params": {"name": "trace_solve", "arguments": {"task": "早睡"}}})
        txt = r["result"]["content"][0]["text"]
        self.assertIn("taught", txt)
        self.assertIsNone(srv.handle_rpc({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        self.assertEqual(srv.handle_rpc({"jsonrpc": "2.0", "id": 5, "method": "nope"})["error"]["code"], -32601)


if __name__ == "__main__":
    unittest.main()
