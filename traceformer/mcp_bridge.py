"""MCP 桥（Model Context Protocol）：让各种应用可以通过 MCP 调 Traceformer。

Ansel 2026-12-29 12:52：「把那个 API 接口给我留满啊……看看他能不能接各种应用的 MCP 到时候看一下」

- 服务端：`python -m traceformer.mcp_bridge`（stdio JSON-RPC 2.0，换行分隔）
    initialize / tools/list / tools/call / ping
    工具：trace_solve / trace_moe / trace_teach / trace_plan / trace_think / trace_tsc /
          trace_reservoir / trace_sandbox / trace_experts / trace_modules
- 客户端：`MCPClient(cmd)` 可以接任意应用的 MCP 服务（初始化 → tools/list → tools/call）
"""
from __future__ import annotations

import json
import subprocess
import sys
from typing import Any, Dict, List, Optional

from .api import create_app, handle

__all__ = ["TraceMCP", "MCPClient", "serve_stdio"]

_TOOLS: List[Dict[str, Any]] = [
    {"name": "trace_solve", "description": "Aero Apsis V1 求解：先查教过的→蓄水池→专家席（数学/代码/情感/逻辑…）",
     "inputSchema": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}},
    {"name": "trace_moe", "description": "Trace MoE Master 专家席直接求解（tier: low|mid|high）",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}, "tier": {"type": "string"}}, "required": ["text"]}},
    {"name": "trace_teach", "description": "手把手教一条：task → answer（可选 steps / domain）",
     "inputSchema": {"type": "object", "properties": {"task": {"type": "string"}, "answer": {"type": "string"},
                                                     "steps": {"type": "array", "items": {"type": "string"}},
                                                     "domain": {"type": "string"}}, "required": ["task", "answer"]}},
    {"name": "trace_plan", "description": "自主规划：给目标，返回步骤清单",
     "inputSchema": {"type": "object", "properties": {"goal": {"type": "string"}}, "required": ["goal"]}},
    {"name": "trace_think", "description": "thinking 链",
     "inputSchema": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}},
    {"name": "trace_tsc", "description": "TSC 安全闸（输入检查）",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "trace_reservoir", "description": "蓄水池统计 + 技能包列表",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "trace_sandbox", "description": "沙盒虚拟世界训练（具身）",
     "inputSchema": {"type": "object", "properties": {"episodes": {"type": "integer"}, "seed": {"type": "integer"}}}},
    {"name": "trace_experts", "description": "专家席列表",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "trace_modules", "description": "可插拔模块清单",
     "inputSchema": {"type": "object", "properties": {}}},
]


class TraceMCP:
    """把 Traceformer 的 API 包成 MCP 工具集（纯函数，可单测）。"""

    def __init__(self, app: Optional[Dict[str, Any]] = None):
        self.app = app if app is not None else create_app()

    def tools(self) -> List[Dict[str, Any]]:
        return [dict(t) for t in _TOOLS]

    def call(self, name: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        args = args or {}
        if name == "trace_solve":
            return handle(self.app, "POST", "/solve", {"task": str(args.get("task", ""))})[1]
        if name == "trace_moe":
            return handle(self.app, "POST", "/moe", {"text": str(args.get("text", "")), "tier": args.get("tier")})[1]
        if name == "trace_teach":
            return handle(self.app, "POST", "/teach", {"task": str(args.get("task", "")), "answer": str(args.get("answer", "")),
                                                       "steps": args.get("steps") or [], "domain": str(args.get("domain", "general"))})[1]
        if name == "trace_plan":
            return handle(self.app, "POST", "/plan", {"goal": str(args.get("goal", ""))})[1]
        if name == "trace_think":
            return handle(self.app, "POST", "/think", {"task": str(args.get("task", ""))})[1]
        if name == "trace_tsc":
            return handle(self.app, "POST", "/tsc", {"text": str(args.get("text", ""))})[1]
        if name == "trace_reservoir":
            return handle(self.app, "GET", "/reservoir")[1]
        if name == "trace_sandbox":
            return handle(self.app, "POST", "/sandbox", {"episodes": int(args.get("episodes", 30)), "seed": int(args.get("seed", 0))})[1]
        if name == "trace_experts":
            return handle(self.app, "GET", "/experts")[1]
        if name == "trace_modules":
            return handle(self.app, "GET", "/modules")[1]
        raise KeyError(f"unknown tool: {name}")

    def handle_rpc(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """处理一条 JSON-RPC 2.0 消息；通知（无 id）返回 None。"""
        mid = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}
        if mid is None and method.startswith("notifications/"):
            return None
        if method == "initialize":
            result = {"protocolVersion": "2024-11-05",
                      "capabilities": {"tools": {}},
                      "serverInfo": {"name": "traceformer", "version": "1.0.0", "license": "LTMIT-1.1 (No-Anthropic)"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": self.tools()}
        elif method == "tools/call":
            try:
                out = self.call(str(params.get("name", "")), params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "isError": False}
            except Exception as e:  # noqa: BLE001
                result = {"content": [{"type": "text", "text": json.dumps({"error": str(e)}, ensure_ascii=False)}], "isError": True}
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}
        if mid is None:
            return None
        return {"jsonrpc": "2.0", "id": mid, "result": result}


def serve_stdio() -> None:  # pragma: no cover - 真机 stdio 循环
    srv = TraceMCP()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:  # noqa: BLE001
            continue
        resp = srv.handle_rpc(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


class MCPClient:
    """最小 MCP 客户端：启动任意 MCP 服务（stdio），initialize → tools/list → tools/call。"""

    def __init__(self, cmd: List[str]):
        self.cmd = list(cmd)
        self.proc: Optional[subprocess.Popen] = None
        self._id = 0

    def start(self) -> "MCPClient":
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
        self._rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "traceformer", "version": "1.0"}})
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        self.proc.stdin.flush()
        return self

    def _rpc(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("MCPClient 还没 start()")
        self._id += 1
        req = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            req["params"] = params
        self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("MCP 服务无响应")
        return json.loads(line)

    def list_tools(self) -> List[Dict[str, Any]]:
        r = self._rpc("tools/list", {})
        return (r.get("result") or {}).get("tools", [])

    def call(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        r = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        return r.get("result") or r

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except Exception:  # noqa: BLE001
                pass
            try:
                self.proc.terminate()
            except Exception:  # noqa: BLE001
                pass
            self.proc = None


if __name__ == "__main__":  # pragma: no cover
    serve_stdio()
