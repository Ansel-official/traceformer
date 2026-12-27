"""Trace MOE Master —— 主脑 + 专家席（摊平一个广场）。

规范来源：2026-12-26 微信「Trace MOE Master」长文。

- **中央主脑**：理解、拆意图、调度、仲裁、收束（只持有主记忆：全局长期 / 关系锚点 / 权限 / 审计 / 跨任务事实）
- **四周专家席**：数学、代码、逻辑、感知、手控、安全审计、记忆管理……按需接入、随时插拔
  （统一底座、标准接口：`Expert.can_handle()` + `Expert.run()`）
- **算力自适应伸缩**：低配 → 少调专家（top-1）；中配 top-2；高配 top-3
- **专家只配轻量局部记忆（L1）**：`Expert.local_memory` 干完回收，只回传摘要
- **回写要过闸**：主记忆写入前过 TSC
- **防塌陷**：调用分布统计 + 硬地板（floor）+ 探索配额（explore）
- **部门契约**：`ExpertSpec{label, tools, memory_levels, output}`
- **工具调用 / 高风险动作**：永远强制过 TSC（`tsc.tool_gate`）

用法::

    from traceformer.moe_master import TraceMoEMaster, MathExpert, CodeExpert
    m = TraceMoEMaster()
    m.register(MathExpert())
    m.register(CodeExpert())
    r = m.run("算一下 (3+4)*5 等于几")
    print(r.text, r.experts)
"""
from __future__ import annotations

import ast
import operator
import random
import time
from collections import Counter
from dataclasses import dataclass, field

from .tsc import TSC

__all__ = [
    "ExpertSpec", "ExpertResult", "Expert", "MasterResult",
    "MathExpert", "CodeExpert", "LogicExpert", "MemoryExpert",
    "PerceptionExpert", "SafetyExpert", "GeneralExpert", "CallableExpert",
    "TraceMoEMaster",
]


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #
@dataclass
class ExpertSpec:
    """部门契约：这个专家是谁、能干什么、能碰什么。"""

    name: str
    label: str = ""
    duties: str = ""
    tools: tuple[str, ...] = ()
    memory_levels: tuple[str, ...] = ("L1",)
    output: str = "text"


@dataclass
class ExpertResult:
    expert: str = ""
    text: str = ""
    confidence: float = 0.5
    tokens: int = 0
    meta: dict = field(default_factory=dict)


@dataclass
class MasterResult:
    text: str = ""
    experts: list[str] = field(default_factory=list)
    blocked: bool = False
    trace: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# 专家基类（标准接口 + 轻量局部记忆 L1）
# --------------------------------------------------------------------------- #
class Expert:
    """专家基类。子类实现 can_handle / run。"""

    spec: ExpertSpec = ExpertSpec(name="base")

    def __init__(self, name: str | None = None, label: str | None = None):
        self.spec = ExpertSpec(
            name=name or self.spec.name,
            label=label or self.spec.label,
            duties=self.spec.duties,
            tools=self.spec.tools,
            memory_levels=self.spec.memory_levels,
            output=self.spec.output,
        )
        self.local_memory: list[dict] = []   # 轻量局部记忆（L1）

    @property
    def name(self) -> str:
        return self.spec.name

    def can_handle(self, request: str) -> float:  # 0..1
        return 0.0

    def run(self, request: str, ctx: dict | None = None) -> ExpertResult:
        raise NotImplementedError

    # ---- 局部记忆（L1）：干完回收，只留摘要 ----
    def remember(self, summary: str, maxlen: int = 16) -> None:
        self.local_memory.append({"summary": str(summary)[:200], "ts": time.time()})
        if len(self.local_memory) > maxlen:
            self.local_memory = self.local_memory[-maxlen:]

    def recall(self) -> list[str]:
        return [m["summary"] for m in self.local_memory]

    def clear_memory(self) -> None:
        self.local_memory = []


# --------------------------------------------------------------------------- #
# 内置专家（默认阵容，可插拔替换）
# --------------------------------------------------------------------------- #
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.USub: operator.neg, ast.FloorDiv: operator.floordiv}


def _safe_eval(expr: str) -> float | None:
    try:
        node = ast.parse(expr, mode="eval")

        def ev(n):
            if isinstance(n, ast.Expression):
                return ev(n.body)
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                return n.value
            if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
                return _OPS[type(n.op)](ev(n.operand))
            if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
                return _OPS[type(n.op)](ev(n.left), ev(n.right))
            raise ValueError("bad node")

        return float(ev(node))
    except Exception:
        return None


class MathExpert(Expert):
    spec = ExpertSpec(name="math", label="数学", duties="算术 / 表达式",
                      tools=(), memory_levels=("L1",), output="number")

    def can_handle(self, request: str) -> float:
        return 0.9 if any(c in request for c in "0123456789") and any(
            c in request for c in "+-*/^%") else 0.0

    def run(self, request: str, ctx: dict | None = None) -> ExpertResult:
        import re
        s = request.replace("^", "**")
        # 只保留数学字符，把中文/字母当分隔
        s = re.sub(r"[^0-9\+\-\*/\(\)\.\s%]", " ", s)
        s = re.sub(r"\s+", "", s)
        if s:
            v = _safe_eval(s)
            if v is not None:
                return ExpertResult("math", f"{s} = {v:g}", 0.95)
        # 回退：从末尾逐段截短再试
        for i in range(len(s)):
            v = _safe_eval(s[:len(s) - i])
            if v is not None:
                return ExpertResult("math", f"{s[:len(s) - i]} = {v:g}", 0.9)
        return ExpertResult("math", "（数学专家：没算出来）", 0.2)


class CodeExpert(Expert):
    spec = ExpertSpec(name="code", label="代码", duties="代码 / 程序",
                      tools=(), memory_levels=("L1",), output="text")

    def can_handle(self, request: str) -> float:
        kw = ("代码", "函数", "python", "def ", "程序", "脚本", "bug", "实现一个", "类")
        return 0.85 if any(k in request.lower() for k in kw) else 0.0

    def run(self, request: str, ctx: dict | None = None) -> ExpertResult:
        return ExpertResult(
            "code",
            "（代码专家）建议先写最小可运行版本，再补测试；需要我贴具体实现请说明语言与输入输出。",
            0.6,
        )


class LogicExpert(Expert):
    spec = ExpertSpec(name="logic", label="逻辑", duties="推理 / 判断",
                      tools=(), memory_levels=("L1",), output="text")

    def can_handle(self, request: str) -> float:
        kw = ("为什么", "推理", "因为", "逻辑", "所以", "是否", "真假", "矛盾")
        return 0.7 if any(k in request for k in kw) else 0.0

    def run(self, request: str, ctx: dict | None = None) -> ExpertResult:
        return ExpertResult("logic", "（逻辑专家）先列前提，再逐步推导结论。", 0.5)


class MemoryExpert(Expert):
    spec = ExpertSpec(name="memory", label="记忆管理", duties="记忆检索 / 摘要",
                      tools=(), memory_levels=("L1",), output="text")

    def __init__(self, master_memory: list | None = None):
        super().__init__()
        self.master_memory = master_memory if master_memory is not None else []

    def can_handle(self, request: str) -> float:
        kw = ("记不记得", "之前", "上次", "还记得", "记忆", "回忆")
        return 0.85 if any(k in request for k in kw) else 0.0

    def run(self, request: str, ctx: dict | None = None) -> ExpertResult:
        if self.master_memory:
            return ExpertResult("memory", "（记忆管理）主记忆里有 " + str(len(self.master_memory)) + " 条。", 0.6)
        return ExpertResult("memory", "（记忆管理）主记忆目前为空。", 0.4)


class PerceptionExpert(Expert):
    spec = ExpertSpec(name="perception", label="感知", duties="视觉 / 听觉 / 手",
                      tools=(), memory_levels=("L1",), output="text")

    def __init__(self, hub=None):
        super().__init__()
        self.hub = hub

    def can_handle(self, request: str) -> float:
        kw = ("看看", "屏幕", "看到", "听到", "眼睛", "耳朵", "感知", "截图")
        return 0.8 if any(k in request for k in kw) else 0.0

    def run(self, request: str, ctx: dict | None = None) -> ExpertResult:
        if self.hub is None:
            try:
                from .perception import PerceptionHub
                self.hub = PerceptionHub()
            except Exception:
                return ExpertResult("perception", "（感知）未接感知 Hub。", 0.3)
        if getattr(self.hub, "screen", None) is not None and self.hub.screen.available:
            obs = self.hub.perceive_screen()
            return ExpertResult("perception", f"（感知）{obs.summary}", 0.6)
        obs = self.hub.eye.observe("未锁定")
        return ExpertResult("perception", f"（感知）{obs.summary}", 0.4)


class SafetyExpert(Expert):
    spec = ExpertSpec(name="safety", label="安全审计", duties="TSC 安全闸",
                      tools=(), memory_levels=("L1",), output="text")

    def __init__(self, tsc: TSC | None = None):
        super().__init__()
        self.tsc = tsc

    def can_handle(self, request: str) -> float:
        kw = ("安全", "审计", "越狱", "攻击", "漏洞", "审查")
        return 0.7 if any(k in request for k in kw) else 0.0

    def run(self, request: str, ctx: dict | None = None) -> ExpertResult:
        t = self.tsc or TSC()
        r = t.input_gate(request)
        return ExpertResult("safety", f"（安全审计）TSC: {r.action} {r.reasons}", 0.7)


class GeneralExpert(Expert):
    spec = ExpertSpec(name="general", label="通才", duties="兜底",
                      tools=(), memory_levels=("L1",), output="text")

    def can_handle(self, request: str) -> float:
        return 0.1

    def run(self, request: str, ctx: dict | None = None) -> ExpertResult:
        return ExpertResult("general", f"（通才）收到：{request[:60]}", 0.3)


class CallableExpert(Expert):
    """把任意 callable（本地模型 / 远程 LLM / 函数）包装成专家（兼容层）。

    usage: CallableExpert("lm", "语言模型", fn=generate, keyword=("写","续写"))
    """

    def __init__(self, name: str, label: str, fn, keyword: tuple | None = None,
                 boost: float = 0.6, output: str = "text"):
        super().__init__(name=name, label=label)
        self.spec = ExpertSpec(name=name, label=label, duties="callable 兼容专家",
                               tools=(), memory_levels=("L1",), output=output)
        self.fn = fn
        self.keyword = tuple(keyword) if keyword else None
        self.boost = float(boost)

    def can_handle(self, request: str) -> float:
        if self.keyword is None:
            return self.boost
        return self.boost if any(k in request for k in self.keyword) else 0.1

    def run(self, request: str, ctx: dict | None = None) -> ExpertResult:
        try:
            out = self.fn(request)
        except Exception as e:  # noqa: BLE001
            return ExpertResult(self.name, f"（{self.name} 调用失败：{e}）", 0.0)
        return ExpertResult(self.name, str(out), 0.7)


DEFAULT_EXPERTS = (MathExpert, CodeExpert, LogicExpert, MemoryExpert,
                   PerceptionExpert, SafetyExpert, GeneralExpert)


# --------------------------------------------------------------------------- #
# 主脑
# --------------------------------------------------------------------------- #
class TraceMoEMaster:
    """Trace MOE Master：主脑路由 + 专家席 + 仲裁 + 防塌陷 + TSC 闸。"""

    def __init__(self, tsc: TSC | None = None, explore_ratio: float = 0.15,
                 floor: float = 0.05, rng: random.Random | None = None):
        self.tsc = tsc or TSC()
        self.experts: dict[str, Expert] = {}
        self.usage: Counter = Counter()
        self.calls = 0
        self.explore_ratio = float(explore_ratio)
        self.floor = float(floor)
        self.rng = rng or random.Random(1234)
        self.memory: list[dict] = []     # 主记忆（只归主脑）
        self.audit: list[dict] = []      # 每次调度的留痕
        self._init_defaults()

    def _init_defaults(self) -> None:
        for cls in DEFAULT_EXPERTS:
            try:
                e = cls()
            except TypeError:
                continue
            self.experts[e.name] = e
        me = self.experts.get("memory")
        if me is not None:
            me.master_memory = self.memory
        se = self.experts.get("safety")
        if se is not None:
            se.tsc = self.tsc

    # ---- 专家插拔 ----
    def register(self, expert: Expert) -> None:
        self.experts[expert.name] = expert

    def unregister(self, name: str) -> bool:
        return self.experts.pop(name, None) is not None

    def list_experts(self) -> list[str]:
        return sorted(self.experts)

    # ---- 路由 ----
    def route(self, request: str, tier: str = "mid") -> list[str]:
        top_k = {"low": 1, "mid": 2, "high": 3}.get(tier, 2)
        scores = {}
        for n, e in self.experts.items():
            try:
                s = float(e.can_handle(request))
            except Exception:
                s = 0.0
            scores[n] = s
        if not scores:
            return []
        # 防塌陷：探索配额 —— 按概率把最冷门的专家塞进来
        if self.rng.random() < self.explore_ratio and len(scores) > top_k:
            cold = sorted(scores, key=lambda n: self.usage.get(n, 0))[0]
            scores[cold] = max(scores[cold], 0.05)
        ranked = sorted(scores, key=lambda n: (-scores[n], n))
        chosen = [n for n in ranked if scores[n] > 0.05][:top_k]
        if not chosen:
            chosen = [ranked[0]]
        return chosen

    # ---- 仲裁 ----
    def arbitrate(self, rs: list[ExpertResult]) -> ExpertResult:
        if not rs:
            return ExpertResult("none", "（没有专家能处理）", 0.0)
        return max(rs, key=lambda r: (r.confidence, r.tokens))

    # ---- 执行 ----
    def run(self, request: str, tier: str | None = None) -> MasterResult:
        text = str(request or "")
        gate = self.tsc.input_gate(text)
        if gate.action == "block":
            return MasterResult(text="[TSC BLOCK] " + ";".join(gate.reasons),
                                 experts=[], blocked=True,
                                 trace={"tsc": gate.action, "reasons": gate.reasons})
        scrubbed = gate.redacted or text

        if tier is None:
            tier = "low" if len(text) < 40 else ("high" if len(text) > 200 else "mid")
        chosen = self.route(scrubbed, tier=tier)

        results: list[ExpertResult] = []
        for n in chosen:
            try:
                r = self.experts[n].run(scrubbed)
            except Exception as e:  # noqa: BLE001
                r = ExpertResult(n, f"（{n} 出错：{e}）", 0.0)
            results.append(r)
            self.usage[n] += 1
        self.calls += 1
        best = self.arbitrate(results)

        out = self.tsc.output_gate(best.text)
        answer = out.redacted if out.action == "redact" else best.text
        if out.action == "block":
            answer = "[TSC BLOCK] " + ";".join(out.reasons)

        self.audit.append({"tier": tier, "chosen": chosen,
                           "best": best.expert, "ts": time.time()})
        return MasterResult(text=answer, experts=chosen,
                            blocked=(out.action == "block"),
                            trace={"tier": tier, "scores": {e: round(r.confidence, 2) for e, r in
                                                             zip(chosen, results)}})

    # ---- 防塌陷统计 ----
    def stats(self) -> dict:
        n = sum(self.usage.values())
        if n == 0:
            return {"calls": self.calls, "usage": {}, "shares": {}, "entropy": 0.0,
                    "collapse": False, "starved": []}
        import math
        shares = {k: v / n for k, v in self.usage.items()}
        ent = -sum(p * math.log(p, 2) for p in shares.values() if p > 0)
        top = max(shares.items(), key=lambda kv: kv[1])
        starved = [e for e in self.experts if self.usage.get(e, 0) / max(1, self.calls) < self.floor]
        return {"calls": self.calls, "usage": dict(self.usage),
                "shares": {k: round(v, 3) for k, v in shares.items()},
                "entropy": round(ent, 3), "collapse": top[1] > 0.7, "top": top[0],
                "starved": starved}

    def remember(self, fact: str) -> bool:
        """写主记忆：回写要过闸（先 TSC 脱敏）。"""
        r = self.tsc.input_gate(fact)
        if r.action == "block":
            return False
        self.memory.append({"fact": (r.redacted or fact)[:300], "ts": time.time()})
        return True

    def reset_stats(self) -> None:
        self.usage.clear()
        self.calls = 0
