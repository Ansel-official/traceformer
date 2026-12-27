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


def _num_fmt(v) -> str:
    """数字格式化：大整数不用科学计数法（12345*6789 → 83810205）。"""
    try:
        if abs(float(v)) >= 1e6 and float(v).is_integer():
            return str(int(v))
        return f"{v:g}"
    except Exception:
        return str(v)


class MathExpert(Expert):
    spec = ExpertSpec(name="math", label="数学", duties="算术 / 方程 / 统计",
                      tools=(), memory_levels=("L1",), output="number")

    _KW = ("计算", "等于", "多少", "解方程", "平方", "开方", "根号", "阶乘",
           "最大公约数", "最小公倍数", "平均", "百分比", "百分之", "面积", "周长")

    def can_handle(self, request: str) -> float:
        has_digit = any(c in request for c in "0123456789")
        has_op = any(c in request for c in "+-*/^%")
        if has_digit and has_op:
            return 0.9
        if has_digit and any(k in request for k in self._KW):
            return 0.85
        if has_digit and ("!" in request or "！" in request):
            return 0.78
        return 0.0

    def run(self, request: str, ctx: dict | None = None) -> ExpertResult:
        import math
        import re
        req = str(request)
        s0 = (req.replace("乘以", "*").replace("×", "*").replace("÷", "/")
              .replace("除以", "/").replace("加上", "+").replace("减去", "-"))
        # ① 一次方程 ax + b = c
        m = re.search(r"(-?\d*\.?\d*)\s*[xX]\s*([+-])\s*(\d+\.?\d*)\s*=\s*(-?\d+\.?\d*)", req)
        if m:
            a_s = m.group(1)
            a = 1.0 if a_s in ("", "+") else (-1.0 if a_s == "-" else float(a_s))
            b = float(m.group(3)) * (1.0 if m.group(2) == "+" else -1.0)
            c = float(m.group(4))
            if a:
                return ExpertResult("math", f"解方程：x = {_num_fmt((c - b) / a)}", 0.92)
        # ② 阶乘
        m = re.search(r"(\d+)\s*(?:的)?\s*(?:阶乘|[!！])", req) or re.search(r"阶乘[^0-9]*(\d+)", req)
        if m:
            n = int(m.group(1))
            if 0 <= n <= 20:
                return ExpertResult("math", f"{n}! = {math.factorial(n)}", 0.92)
        # ③ 开方
        m = re.search(r"(?:根号|开方|sqrt)\s*(\d+\.?\d*)", req)
        if m:
            v = float(m.group(1))
            return ExpertResult("math", f"√{v:g} = {_num_fmt(math.sqrt(v))}", 0.92)
        # ④ 百分比
        m = re.search(r"(\d+\.?\d*)\s*的\s*(\d+\.?\d*)\s*[%％]", req)
        if m:
            v = float(m.group(1)) * float(m.group(2)) / 100
            return ExpertResult("math", f"{m.group(1)} 的 {m.group(2)}% = {_num_fmt(v)}", 0.92)
        # ⑤ 最大公约数 / 最小公倍数
        if "最大公约数" in req or "最小公倍数" in req:
            nums = [int(float(x)) for x in re.findall(r"\d+", req)[:2]]
            if len(nums) == 2:
                g = math.gcd(nums[0], nums[1])
                if "最大公约数" in req:
                    return ExpertResult("math", f"gcd({nums[0]}, {nums[1]}) = {g}", 0.92)
                l = abs(nums[0] * nums[1]) // g if g else 0
                return ExpertResult("math", f"lcm({nums[0]}, {nums[1]}) = {l}", 0.92)
        # ⑥ 平均数
        if "平均" in req:
            nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", req)]
            if nums:
                return ExpertResult("math", f"平均 = {_num_fmt(sum(nums) / len(nums))}", 0.9)
        # ⑦ 算术表达式
        s = s0.replace("^", "**")
        s = re.sub(r"[^0-9\+\-\*/\(\)\.\s%]", " ", s)
        s = re.sub(r"\s+", "", s)
        if s:
            v = _safe_eval(s)
            if v is not None:
                return ExpertResult("math", f"{s} = {_num_fmt(v)}", 0.95)
        for i in range(len(s)):
            v = _safe_eval(s[:len(s) - i])
            if v is not None:
                return ExpertResult("math", f"{s[:len(s) - i]} = {_num_fmt(v)}", 0.9)
        return ExpertResult("math", "（数学专家：没算出来）", 0.2)


class CodeExpert(Expert):
    spec = ExpertSpec(name="code", label="代码", duties="代码 / 程序 / 算法",
                      tools=(), memory_levels=("L1",), output="text")

    _KW = ("代码", "函数", "python", "def ", "程序", "脚本", "bug", "实现", "算法", "写一个", "写段")

    def can_handle(self, request: str) -> float:
        low = request.lower()
        return 0.85 if any(k in low for k in self._KW) else 0.0

    _SNIPPETS = (
        (("冒泡",), "def bubble_sort(a):\n    a = list(a)\n    for i in range(len(a)):\n        for j in range(len(a) - 1 - i):\n            if a[j] > a[j + 1]:\n                a[j], a[j + 1] = a[j + 1], a[j]\n    return a"),
        (("快排", "快速排序", "quicksort"), "def quick_sort(a):\n    if len(a) <= 1:\n        return a\n    p = a[len(a) // 2]\n    return quick_sort([x for x in a if x < p]) + [x for x in a if x == p] + quick_sort([x for x in a if x > p])"),
        (("排序", "sort"), "def sort_list(a):\n    return sorted(a)  # 或 sorted(a, key=..., reverse=True)"),
        (("斐波那契", "fib"), "def fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a"),
        (("阶乘", "factorial"), "def fact(n):\n    r = 1\n    for i in range(2, n + 1):\n        r *= i\n    return r"),
        (("二分", "binary"), "def bsearch(a, x):\n    lo, hi = 0, len(a) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if a[mid] == x:\n            return mid\n        if a[mid] < x:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1"),
        (("反转", "reverse"), "s = s[::-1]  # 字符串反转；列表反转用 a[::-1] 或 a.reverse()"),
        (("回文", "palindrome"), "def is_pal(s):\n    s = ''.join(c.lower() for c in s if c.isalnum())\n    return s == s[::-1]"),
        (("质数", "素数", "prime"), "def is_prime(n):\n    if n < 2:\n        return False\n    i = 2\n    while i * i <= n:\n        if n % i == 0:\n            return False\n        i += 1\n    return True"),
        (("求和", "累加", "sum"), "total = sum(a)  # 列表求和；自己写循环也行"),
        (("去重", "unique", "set"), "uniq = list(dict.fromkeys(a))  # 保序去重"),
        (("读取文件", "读文件", "open("), "with open('file.txt', encoding='utf-8') as f:\n    text = f.read()"),
        (("写文件", "写入文件"), "with open('out.txt', 'w', encoding='utf-8') as f:\n    f.write(text)"),
        (("正则", "regex", "re."), "import re\nms = re.findall(r'\\d+', text)  # 全部数字"),
        (("json",), "import json\nobj = json.loads(text)\ntext = json.dumps(obj, ensure_ascii=False)"),
        (("http", "请求", "requests"), "import requests\nr = requests.get(url, timeout=10)\nprint(r.status_code, r.text[:200])"),
    )

    def run(self, request: str, ctx: dict | None = None) -> ExpertResult:
        low = str(request).lower()
        for keys, code in self._SNIPPETS:
            if any(k in low for k in keys):
                return ExpertResult("code", f"（代码专家）Python 示例：\n{code}", 0.88)
        return ExpertResult(
            "code",
            "（代码专家）建议先写最小可运行版本，再补输入/输出/边界三类测试；说明语言与输入输出我可以给具体实现。",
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


class EmotionExpert(Expert):
    """情感专家：情绪识别 + 共情回应（Ansel 2026-12-28 要求「情感做到最好的加强」）。"""

    spec = ExpertSpec(name="emotion", label="情感", duties="情绪识别 / 共情回应",
                      tools=(), memory_levels=("L1",), output="text")

    _POS = ("开心", "高兴", "快乐", "幸福", "满意", "喜欢", "兴奋", "感动", "放心",
            "好消息", "顺利", "成功", "轻松", "踏实", "骄傲", "期待")
    _NEG = ("难过", "伤心", "痛苦", "焦虑", "紧张", "害怕", "生气", "愤怒", "讨厌",
            "崩溃", "孤独", "绝望", "失眠", "压力", "烦", "累", "委屈", "失落", "抑郁", "无助")
    _KW = ("情感", "情绪", "心情", "安慰", "难过", "伤心", "开心", "焦虑", "生气",
           "喜欢", "压力", "失眠", "情绪化", "心情不好", "emo")

    def can_handle(self, request: str) -> float:
        if any(k in request for k in self._KW):
            return 0.85
        return 0.0

    def run(self, request: str, ctx: dict | None = None) -> ExpertResult:
        req = str(request)
        pos = sum(req.count(w) for w in self._POS)
        neg = sum(req.count(w) for w in self._NEG)
        if pos == 0 and neg == 0:
            return ExpertResult("emotion", "（情感专家）没检测到明显情绪词，可以先说说发生了什么。", 0.45)
        if pos >= neg:
            return ExpertResult(
                "emotion",
                f"（情感专家）情绪偏积极（正 {pos} / 负 {neg}）。很好——把这份感觉记下来："
                "最让你开心的是哪件事？要不要顺手告诉我在担心什么，我帮你理一理。",
                min(0.92, 0.6 + 0.08 * (pos + neg)),
            )
        return ExpertResult(
            "emotion",
            f"（情感专家）听起来你现在偏低落/有压力（正 {pos} / 负 {neg}）。先别硬扛："
            "① 深呼吸 3 次；② 把最担心的一件事写下来；③ 找一位信任的人说说。"
            "我在，慢慢讲，不讲也没关系。",
            min(0.92, 0.6 + 0.08 * (pos + neg)),
        )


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
                   PerceptionExpert, SafetyExpert, EmotionExpert, GeneralExpert)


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
