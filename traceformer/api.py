"""Traceformer 开放 API —— 零依赖 HTTP JSON 接口（标准库）。

用法::

    python -m traceformer.api --port 8788
    curl -s http://127.0.0.1:8788/health
    curl -s -X POST http://127.0.0.1:8788/moe -d '{"text":"算一下 (3+4)*5"}'

接口一览
    GET  /health            服务状态 + 模块清单
    GET  /experts           专家席列表（Trace MOE Master）
    POST /moe               主脑路由 + 专家执行  {"text": "...", "tier": "low|mid|high"}
    POST /tsc               输入安全检查         {"text": "..."}
    POST /tsc/output        输出安全检查         {"text": "..."}
    POST /perception        抓屏观测（只读）      {}
    POST /sandbox           沙盒虚拟世界训练      {"episodes": 60, "seed": 0}
    POST /remember          主记忆写入（过 TSC）  {"fact": "..."}
"""
from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .moe_master import TraceMoEMaster
from .tsc import TSC, check_output

__all__ = ["create_app", "serve"]


def create_app():
    """构建应用对象（可测试）。"""
    tsc = TSC()
    master = TraceMoEMaster(tsc=tsc)
    try:
        from .perception import PerceptionHub
        hub = PerceptionHub()
    except Exception:  # noqa: BLE001
        hub = None
    try:
        from .reservoir import AeroApsisV1
        aero = AeroApsisV1(master=master)
    except Exception:  # noqa: BLE001
        aero = None
    return {"tsc": tsc, "master": master, "hub": hub, "aero": aero, "started": time.time()}


def handle(app: dict, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    """纯函数式路由处理（便于单测）。"""
    body = body or {}
    master = app["master"]
    tsc = app["tsc"]

    if path == "/health" and method == "GET":
        mods = ["moe_master", "tsc"]
        if app.get("hub") is not None:
            mods.append("perception")
        return 200, {"status": "ok", "license": "LTMIT-1.1 (No-Anthropic)", "modules": mods,
                     "ts": time.strftime("%Y-%m-%d %H:%M:%S")}

    if path == "/experts" and method == "GET":
        return 200, {"experts": [
            {"name": e.name, "label": e.spec.label, "duties": e.spec.duties,
             "tools": list(e.spec.tools), "memory_levels": list(e.spec.memory_levels)}
            for e in master.experts.values()]}

    if path == "/moe" and method == "POST":
        text = str(body.get("text", ""))
        tier = body.get("tier")
        r = master.run(text, tier=tier)
        return 200, {"text": r.text, "experts": r.experts, "blocked": r.blocked,
                     "trace": r.trace, "stats": master.stats()}

    if path == "/tsc" and method == "POST":
        r = tsc.input_gate(str(body.get("text", "")))
        return 200, {"action": r.action, "reasons": r.reasons, "redacted": r.redacted}

    if path == "/tsc/output" and method == "POST":
        r = check_output(str(body.get("text", "")))
        return 200, {"action": r.action, "reasons": r.reasons, "redacted": r.redacted}

    if path == "/perception" and method == "POST":
        hub = app.get("hub")
        if hub is None:
            return 503, {"error": "perception not available"}
        obs = hub.perceive_screen()
        return 200, {"summary": obs.summary, "locked": obs.locked,
                     "detail": obs.detail, "tsc_required": obs.tsc_required}

    if path == "/sandbox" and method == "POST":
        from .sandbox import run_training
        n = int(body.get("episodes", 60))
        seed = int(body.get("seed", 0))
        st = run_training(episodes=max(1, min(2000, n)), seed=seed)
        st.pop("history", None)
        return 200, st

    if path == "/remember" and method == "POST":
        ok = master.remember(str(body.get("fact", "")))
        return 200, {"ok": ok, "memory_size": len(master.memory)}

    if path == "/speech/say" and method == "POST":
        from .speech import speak
        r = speak(str(body.get("text", "")), wav_path=body.get("wav"))
        return (200 if r.ok else 500), dict(r)

    if path == "/speech/hear" and method == "POST":
        from .speech import listen
        r = listen(str(body.get("wav", "")), lang=str(body.get("lang", "zh-CN")))
        return (200 if r.ok else 500), dict(r)


    # ---------- Aero Apsis V1：蓄水池 / 手把手教 / 自主规划 / thinking 链 ----------
    if path == "/modules" and method == "GET":
        return 200, {"modules": [
            {"name": "tsc", "kind": "safety", "desc": "Trace Safety Check 输入/输出安全闸"},
            {"name": "moe_master", "kind": "experts", "desc": "Trace MoE Master 主脑+专家席（可换）"},
            {"name": "aero_reservoir", "kind": "memory", "desc": "蓄水池 ParamReservoir（技能包集中存储）"},
            {"name": "teach", "kind": "learning", "desc": "手把手教 TeachableCore.teach"},
            {"name": "planner", "kind": "reasoning", "desc": "自主规划 plan / thinking 链 think"},
            {"name": "perception", "kind": "senses", "desc": "PeakEye PRO 视觉 / PeakEar PRO 听觉 / 拍摄"},
            {"name": "speech", "kind": "senses", "desc": "语音 TTS/ASR（Windows SAPI）"},
            {"name": "multimodal", "kind": "fusion", "desc": "文本+视觉+听觉融合"},
            {"name": "sandbox", "kind": "world", "desc": "沙盒虚拟世界（具身训练）"},
            {"name": "selftrain", "kind": "learning", "desc": "自训练/自迭代 SelfTrainLoop"},
            {"name": "amphibolite", "kind": "safety", "desc": "Amphibolite 护栏/红队"},
        ]}

    if path == "/teach" and method == "POST":
        aero = app.get("aero")
        if aero is None:
            return 503, {"error": "aero not available"}
        pack = aero.teach(str(body.get("task", "")), str(body.get("answer", "")),
                          steps=list(body.get("steps") or []), domain=str(body.get("domain", "general")))
        return 200, {"ok": True, "pack_id": pack.pack_id, "n_packs": len(aero.reservoir)}

    if path == "/plan" and method == "POST":
        aero = app.get("aero")
        if aero is None:
            return 503, {"error": "aero not available"}
        return 200, {"steps": aero.plan(str(body.get("goal", "")))}

    if path == "/think" and method == "POST":
        aero = app.get("aero")
        if aero is None:
            return 503, {"error": "aero not available"}
        return 200, {"chain": aero.think(str(body.get("task", "")))}

    if path == "/solve" and method == "POST":
        aero = app.get("aero")
        if aero is None:
            return 503, {"error": "aero not available"}
        return 200, aero.solve(str(body.get("task", "")))

    if path == "/reservoir" and method == "GET":
        aero = app.get("aero")
        if aero is None:
            return 503, {"error": "aero not available"}
        packs = [{"pack_id": p.pack_id, "name": p.name, "domain": p.domain,
                  "utility": p.utility, "uses": p.uses} for p in aero.reservoir._packs.values()]
        return 200, {"stats": aero.reservoir.stats(), "packs": packs}

    if path == "/reservoir/search" and method == "POST":
        aero = app.get("aero")
        if aero is None:
            return 503, {"error": "aero not available"}
        hits = aero.reservoir.search(str(body.get("query", "")), k=int(body.get("k", 3)))
        return 200, {"hits": [{"pack_id": p.pack_id, "name": p.name, "utility": p.utility} for p in hits]}

    return 404, {"error": "not found", "path": path}


class _Handler(BaseHTTPRequestHandler):
    app = None  # 由 serve() 注入

    def _send(self, code: int, payload: dict):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        code, payload = handle(self.app, "GET", self.path.split("?")[0])
        self._send(code, payload)

    def do_POST(self):  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except Exception:  # noqa: BLE001
            body = {}
        code, payload = handle(self.app, "POST", self.path.split("?")[0], body)
        self._send(code, payload)

    def log_message(self, *args):  # 安静模式
        return


def serve(port: int = 8788, host: str = "127.0.0.1") -> None:
    app = create_app()
    handler = type("_H", (_Handler,), {"app": app})
    srv = ThreadingHTTPServer((host, port), handler)
    print(f"Traceformer API on http://{host}:{port}  (/health /experts /moe /tsc /modules /teach /plan /think /solve /reservoir)")
    srv.serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    serve(a.port, a.host)
