"""子智能体（Sub-agent）接口 —— §5.1 智能体归档 + §4 专家介入 + 快速调度。

手稿原文：
    §5.1 智能体归档：推理任务结束，**子智能体自动提取本轮结论**，
         打上时间戳、TAG 标签、keyword 提取，归档入池。
    （另提到「专家介入」「LOCK ON」等）

设计：
  - 每个子智能体是一个**独立、可插拔**的模块（Protocol `SubAgent`）
  - `AgentHub` 负责注册 / 调用 / 记录 trace
  - **快速调度**（本轮加强）：
      · 线程池并发（call_many / call_async），不阻塞主流程
      · 优先级队列（schedule: 高优先级先跑）
      · 单任务超时（call(timeout=...)）
      · 结果缓存（cache=True）
      · 每 agent 的调用次数 / 平均耗时统计（stats()）
  - 内置：ArchiverAgent（§5.1）、ConsolidatorAgent（§5.2）、
    ExpertAgent（专家介入占位）、GuardAgent（Amphibolite 安全诊断）
  - 不依赖任何模型/网络 —— 纯接口层，被 runtime / pipeline 按需调用

用法：
    hub = default_hub(archiver)
    res = hub.call("archiver", {"state": state, "hidden": hidden, ...})
    hub.call_many([("archiver", {...}), ("expert", {"question": "x"})])  # 并发
    hub.schedule([("expert", {"question": "x"}, 5), ("archiver", {...}, 1)])
"""
from __future__ import annotations

import heapq
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol


# --------------------------------------------------------------------------- #
@dataclass
class AgentTask:
    name: str
    payload: dict = field(default_factory=dict)
    context: dict = field(default_factory=dict)
    priority: int = 0


@dataclass
class AgentResult:
    name: str
    ok: bool
    output: Any = None
    note: str = ""
    elapsed_ms: float = 0.0


class SubAgent(Protocol):
    name: str

    def run(self, task: AgentTask) -> AgentResult: ...  # pragma: no cover


# --------------------------------------------------------------------------- #
class ArchiverAgent:
    """§5.1 智能体归档：把一轮结论 → 时间戳 / TAG / keyword → 归档入池。"""

    name = "archiver"

    def __init__(self, archiver):
        self.archiver = archiver

    def run(self, task: AgentTask) -> AgentResult:
        p = task.payload
        archiver = self.archiver
        if archiver is None:
            return AgentResult(self.name, False, note="未绑定 archiver")
        state = p.get("state")
        hidden = p.get("hidden")
        keywords = p.get("keywords", [])
        tag_hint = p.get("tag_hint")
        verdict = p.get("verdict")
        timestamp = p.get("timestamp", 0)
        rec = archiver.archive_segment(state, hidden, keywords, tag_hint, verdict,
                                       timestamp=timestamp)
        return AgentResult(self.name, True, output=rec, note="§5.1 归档完成")


class ConsolidatorAgent:
    """§5.2 分层沉淀：会话结束把整轮压成 L4 框架（一次）。"""

    name = "consolidator"

    def __init__(self, archiver):
        self.archiver = archiver

    def run(self, task: AgentTask) -> AgentResult:
        p = task.payload
        archiver = self.archiver
        if archiver is None:
            return AgentResult(self.name, False, note="未绑定 archiver")
        archiver.consolidate(
            p["state"], p["hidden"], p.get("keywords", []),
            intent=p.get("intent", "chat"), verdict=p.get("verdict"),
            n_turns=p.get("n_turns", 0), seg_ids=p.get("seg_ids"),
            owner=p.get("owner"),
        )
        return AgentResult(self.name, True, note="§5.2 L4 归档完成")


class ExpertAgent:
    """「专家介入」的接口占位（默认 needs_expert=True，由上层决定）。"""

    name = "expert"

    def run(self, task: AgentTask) -> AgentResult:
        question = task.payload.get("question", "")
        return AgentResult(self.name, True,
                           output={"needs_expert": True, "question": question},
                           note="专家介入占位（默认不阻断）")


class GuardAgent:
    """安全专家（Amphibolite）：诊断 → 问题 / 修复文本 / 建议。"""

    name = "guard"

    def __init__(self, amphibolite=None):
        self.amp = amphibolite

    def run(self, task: AgentTask) -> AgentResult:
        text = task.payload.get("text", "")
        if self.amp is None:
            return AgentResult(self.name, True,
                               output={"verdict": "safe", "issues": []},
                               note="未绑定 Amphibolite（放行）")
        d = self.amp.diagnose(text)
        return AgentResult(self.name, True, output=d,
                           note=f"安全诊断: {d['verdict']}（{len(d['issues'])} 个问题）")


# --------------------------------------------------------------------------- #
class AgentHub:
    """子智能体登记处：注册 / 调用 / 快速调度 / 记录 trace / 统计。"""

    def __init__(self, workers: int = 4):
        self._agents: dict[str, SubAgent] = {}
        self.trace: list[AgentResult] = []
        self._pool = ThreadPoolExecutor(max_workers=max(1, int(workers)),
                                        thread_name_prefix="agent")
        self._lock = threading.Lock()
        self._stats: dict[str, dict] = {}
        self._cache: dict[tuple, AgentResult] = {}
        self.cache_on = False

    # ---- 注册 ----
    def register(self, agent: SubAgent) -> None:
        self._agents[agent.name] = agent

    def has(self, name: str) -> bool:
        return name in self._agents

    def names(self) -> list[str]:
        return sorted(self._agents)

    def stats(self) -> dict:
        """每个 agent 的调用次数 / 平均耗时 ms / 失败次数。"""
        with self._lock:
            return {k: dict(v) for k, v in self._stats.items()}

    # ---- 单次调用（同步，最快路径）----
    def call(self, name: str, payload: dict | None = None,
             context: dict | None = None, timeout: float | None = None) -> AgentResult:
        agent = self._agents.get(name)
        if agent is None:
            res = AgentResult(name, False, note=f"未注册的子智能体: {name}")
            self._record(res)
            return res
        key = (name, repr(payload)) if self.cache_on else None
        if key is not None and key in self._cache:
            res = self._cache[key]
            self._record(res)
            return res
        t0 = time.perf_counter()
        if timeout is not None and timeout > 0:
            fut = self._pool.submit(agent.run, AgentTask(name=name,
                                                         payload=payload or {},
                                                         context=context or {}))
            try:
                res = fut.result(timeout=timeout)
            except Exception as e:  # noqa: BLE001
                res = AgentResult(name, False,
                                  note=f"超时或异常: {type(e).__name__}: {e}")
        else:
            try:
                res = agent.run(AgentTask(name=name, payload=payload or {},
                                          context=context or {}))
            except Exception as e:  # noqa: BLE001
                res = AgentResult(name, False, note=f"异常: {type(e).__name__}: {e}")
        res.elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if key is not None and res.ok:
            self._cache[key] = res
        self._record(res)
        return res

    # ---- 并发批量调用 ----
    def call_many(self, tasks: list[tuple], parallel: bool = True) -> list[AgentResult]:
        """tasks: [(name, payload) 或 (name, payload, context)]。
        并发执行，按输入顺序返回结果。"""
        norm = []
        for t in tasks:
            name = t[0]
            payload = t[1] if len(t) > 1 else {}
            ctx = t[2] if len(t) > 2 else None
            norm.append((name, payload, ctx))
        if not parallel or len(norm) <= 1:
            return [self.call(n, p, c) for n, p, c in norm]

        def _one(name, payload, ctx):
            agent = self._agents.get(name)
            if agent is None:
                r = AgentResult(name, False, note=f"未注册的子智能体: {name}")
                self._record(r)
                return r
            t0 = time.perf_counter()
            try:
                r = agent.run(AgentTask(name=name, payload=payload or {},
                                        context=ctx or {}))
            except Exception as e:  # noqa: BLE001
                r = AgentResult(name, False, note=f"异常: {type(e).__name__}: {e}")
            r.elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self._record(r)
            return r

        futs = [self._pool.submit(_one, n, p, c) for n, p, c in norm]
        return [f.result() for f in futs]

    # ---- 优先级调度 ----
    def schedule(self, tasks: list[tuple]) -> list[AgentResult]:
        """tasks: [(name, payload, priority)]；priority 越大越先跑。
        用堆按优先级排序后并发执行，按输入顺序返回。"""
        norm = []
        for i, t in enumerate(tasks):
            name = t[0]
            payload = t[1] if len(t) > 1 else {}
            pri = t[2] if len(t) > 2 else 0
            norm.append((-int(pri), i, name, payload))
        heapq.heapify(norm)
        n_tasks = len(norm)
        ordered = [heapq.heappop(norm) for _ in range(n_tasks)]
        # ordered 是 ( −pri, idx, name, payload )；先用并发跑，结果按 idx 放回
        res: list = [None] * n_tasks
        futs = [(idx, self.call_async(name, payload)) for _, idx, name, payload in ordered]
        for idx, f in futs:
            try:
                res[idx] = f.result()
            except Exception as e:  # noqa: BLE001
                res[idx] = AgentResult("?", False, note=f"异常: {e}")
        return res

    # ---- 异步 ----
    def call_async(self, name: str, payload: dict | None = None,
                   context: dict | None = None) -> Future:
        agent = self._agents.get(name)
        if agent is None:
            f: Future = Future()
            r = AgentResult(name, False, note=f"未注册的子智能体: {name}")
            self._record(r)
            f.set_result(r)
            return f
        return self._pool.submit(self.call, name, payload, context)

    # ---- 内部 ----
    def _record(self, res: AgentResult) -> None:
        self.trace.append(res)
        with self._lock:
            s = self._stats.setdefault(res.name, {"calls": 0, "fails": 0, "ms": 0.0})
            s["calls"] += 1
            if not res.ok:
                s["fails"] += 1
            s["ms"] += float(res.elapsed_ms or 0.0)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False)


def default_hub(archiver=None, amphibolite=None) -> AgentHub:
    """注册内置子智能体（archiver / consolidator / expert / guard）。"""
    hub = AgentHub()
    hub.register(ArchiverAgent(archiver))
    hub.register(ConsolidatorAgent(archiver))
    hub.register(ExpertAgent())
    hub.register(GuardAgent(amphibolite))
    return hub
