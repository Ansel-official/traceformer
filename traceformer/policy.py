"""§1.2 意图分流 + §2 动态锁容/逐级唤醒 + §6 token 预算

手稿原文：
    1.2 轻量级意图分类（分流机制）| 由小型神经网络作为分流/路由层，判断当前请求
        属于什么（如：短对话、长文分析、复杂逻辑推理）
    2.1 动态锁容 | 设定文本长度和对话轮数双重阈值；短文本状态下，将处理锁至 L2
        一个记忆池，仅保留 L1 极速处理，实现极限响应速度
    2.2 逐级唤醒机制 | 当对话长度超过限制 tokens 数量/对话轮数，解除容量锁，
        按需分级使用 L2（短期）、L3（长期）及 L4（高层框架）网格记忆

闭环清单里对应的两条：
    D6  §2 与 §6 职责重叠 → 本文件里切成两层：
            TokenBudget  = §6，给"总量"（上游约束）
            CapacityLock = §2，在总量内分配"可用性"（下游执行）
    D9  预算耗尽时砍哪一级没写 → degrade_order 固定为 L4 → L3 → L2，L1 永不降级

关于 2.1 的两种读法（见 docs/00 待确认 #2）：
    (a) 锁定 L1+L2 两级
    (b) L2 冻结为只写不读，实际只有 L1 在读
    本实现取 (b)：locked=("L2","L3","L4") 表示"只写不读"，
    但把 locked 做成配置项，改一行就能切回 (a)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .config import TraceFormerConfig


class Intent(str, Enum):
    """手稿 1.2 明确点名的三类。"""

    SHORT_CHAT = "short_chat"          # 短对话
    LONG_ANALYSIS = "long_analysis"    # 长文分析
    COMPLEX_REASONING = "complex_reasoning"  # 复杂逻辑推理


class MemoryMode(str, Enum):
    """记忆模式的开关：normal（轻） / work（工作记忆，全量）。

    normal —— 只看 L1/L2，快、省，适合闲聊、问答、短请求；
    work   —— 放开 L3/L4 + 全部层级，适合项目、代码、实验、论文、报告等"要产出东西"的请求。
    模式由意图分流层判断（规则版，可换成小模型）。
    """

    NORMAL = "normal"
    WORK = "work"


# "要产出东西"的强信号词 —— 命中就切 Work 模式（工作记忆）
_WORK_HINTS = (
    "项目", "代码", "实现", "修复", "重构", "调试", "部署", "实验", "论文", "报告",
    "方案", "设计", "计划", "任务", "调研", "写完", "做完", "改一下", "优化", "跑通",
    "上线", "交付", "测试", "适配", "开发", "帮我做", "整理成",
    "build", "implement", "refactor", "debug", "design", "plan", "deploy", "fix",
    "project", "report", "paper", "experiment",
)


# 复杂推理的触发词/符号（规则版，可被神经网络替换）
_COMPLEX_HINTS = (
    "为什么", "分析", "推理", "证明", "对比", "比较", "规划", "步骤", "推导",
    "计算", "论证", "假设", "如果那么", "因果", "求", "解",
    "why", "prove", "derive", "analyze", "compare", "step by step",
)
_MATH_HINTS = ("=", "∫", "∑", "√", "≈", "≠", "≤", "≥", "+", "×", "÷")
# 明确表示"要读懂并处理一段材料"的动词 —— 命中就至少是长文分析
_LONG_HINTS = ("总结", "梳理", "整理", "列出", "列出来", "提取", "归纳", "概括",
               "要点", "逐条", "每个函数", "展开讲", "读一下", "过一遍")
# 强推理动词：一个顶两个普通提示词（光"对比"两个字就已经是复杂请求了）
_STRONG_COMPLEX = ("对比", "证明", "推导", "论证", "为什么")


@dataclass
class CapacityPlan:
    """§2 的唯一输出物。本轮内不可再改，保证成本可预测。"""

    intent: Intent
    levels: tuple[str, ...]          # 本轮**允许读**的层
    locked: tuple[str, ...]          # 本轮**只写不读**的层
    quotas: dict[str, int] = field(default_factory=dict)  # 每层 token 配额
    reasons: dict = field(default_factory=dict)
    decode_anchors: list[int] = field(default_factory=list)  # §3.2 预留（闭环 D1）
    mode: MemoryMode = MemoryMode.NORMAL  # normal / work（工作记忆）
    write_levels: tuple[str, ...] = ("L2",)  # §2 分水岭路由：本轮允许**写**入的层

    @property
    def top_level(self) -> str:
        return self.levels[-1] if self.levels else "L1"


class IntentRouter:
    """§1.2 分流层。

    现在是规则版（零成本、可解释、可单测）；
    接口 `classify(features, n_turns) -> (Intent, reasons)` 与神经网络版完全一致，
    以后换成 TinyMLP 时，CapacityLock 不用改。
    """

    def __init__(self, long_len: int = 48, complex_len: int = 192, complex_turns: int = 6,
                 fluff_gate: float = 0.5, nn_model=None):
        self.long_len = long_len
        self.complex_len = complex_len
        self.complex_turns = complex_turns
        self.fluff_gate = float(fluff_gate)   # 废话占比 >= 它 → 走极速短对话
        self.nn_model = nn_model               # §1.2 TinyMLP（None = 规则版）

    def classify(self, features, n_turns: int = 1) -> tuple[Intent, dict]:
        if self.nn_model is not None:
            # §1.2 小型神经网络分流（手稿要求）：6 维特征 → 3 类
            name, probs = self.nn_model.predict(features, n_turns)
            return Intent(name), {"model": "nn_mlp", "probs": probs,
                                 "n_tokens": features.n_tokens, "n_turns": n_turns}
        text = " ".join(features.words[:512]).lower()
        n = features.n_tokens

        n_complex = sum(1 for h in _COMPLEX_HINTS if h in text)
        n_math = sum(1 for h in _MATH_HINTS if h in text)
        n_long = sum(1 for h in _LONG_HINTS if h in text)
        n_strong = sum(1 for h in _STRONG_COMPLEX if h in text)
        has_question = any(q in text for q in ("?", "？", "为什么", "如何", "怎么"))

        # 注意：本项目的 tokenizer 是**按字切**的，一个汉字 = 1 token，
        # 所以阈值要按"字数"来定，不能照搬 BPE 的 256/1024。
        score = 0
        score += 3 if n >= self.complex_len else 0
        score += 2 if n_turns >= self.complex_turns else 0
        score += 2 * min(3, n_complex) + 2 * min(2, n_strong)   # 强推理动词再叠一层
        score += min(2, n_math)

        reasons = {
            "n_tokens": n,
            "n_turns": n_turns,
            "complex_hints": n_complex,
            "strong_complex": n_strong,
            "long_hints": n_long,
            "math_hints": n_math,
            "has_question": has_question,
            "score": score,
            "fluff_ratio": float(getattr(features, "fluff_ratio", 0.0)),
        }

        # 筛选分水岭：废话太多（删掉后没剩多少）→ 直接走极速短对话，不开记忆
        if reasons["fluff_ratio"] >= self.fluff_gate:
            return Intent.SHORT_CHAT, reasons

        if score >= 4:
            return Intent.COMPLEX_REASONING, reasons
        # 疑问句 / 分析动词 / 够长 / 多轮 —— 任一命中就不是"短对话"
        if score >= 1 or n_long >= 1 or has_question or n >= self.long_len or n_turns >= 2:
            return Intent.LONG_ANALYSIS, reasons
        return Intent.SHORT_CHAT, reasons

    def classify_mode(self, features, intent: Intent, n_turns: int = 1) -> tuple[MemoryMode, dict]:
        """判断这一轮用 normal 还是 work（工作记忆）版。

        规则（可换小模型）：
          · intent == COMPLEX_REASONING        → work
          · 命中 _WORK_HINTS（项目/代码/实验…） → work
          · 多轮（n_turns >= complex_turns）    → work
          · 其它                                → normal
        """
        text = " ".join(features.words[:512]).lower()
        hits = [h for h in _WORK_HINTS if h in text]
        if intent == Intent.COMPLEX_REASONING or hits or n_turns >= self.complex_turns:
            return MemoryMode.WORK, {"mode": "work", "work_hits": hits}
        return MemoryMode.NORMAL, {"mode": "normal", "work_hits": hits}


class TokenBudget:
    """§6 的预算闸门（上游约束）。

    `total` 是一轮允许消耗的 token 上限；按层分配，并在超支时按固定顺序降级。
    对应闭环 D9：降级顺序 L4 → L3 → L2，L1 永不降级。
    """

    def __init__(self, total: int = 8192, mix: dict[str, float] | None = None):
        self.total = int(total)
        self.mix = mix or {"L1": 0.50, "L2": 0.25, "L3": 0.15, "L4": 0.10}

    def allocate(self, levels: tuple[str, ...], need: dict[str, int] | None = None) -> dict[str, int]:
        need = need or {}
        out: dict[str, int] = {}
        remaining = self.total
        for lv in ("L1", "L2", "L3", "L4"):
            if lv not in levels:
                continue
            cap = int(self.total * self.mix.get(lv, 0.1))
            want = need.get(lv, cap)
            give = min(cap, want, remaining)
            out[lv] = max(0, give)
            remaining -= give
        return out

    def degrade(self, levels: tuple[str, ...], used: int) -> tuple[tuple[str, ...], str]:
        """按 L4→L3→L2 的顺序逐级关闭，直到回到预算内。L1 不动。"""
        levels = tuple(levels)
        for victim in ("L4", "L3", "L2"):
            if used <= self.total:
                break
            if victim in levels:
                levels = tuple(l for l in levels if l != victim)
                used = int(used * 0.7)  # 关掉一级，估算省 30%
                if levels == ():
                    levels = ("L1",)
        return levels, ("budget_ok" if used <= self.total else "budget_forced_L1")


class CapacityLock:
    """§2.1 锁容 + §2.2 逐级唤醒。

    决策顺序：先看预算（§6），再看阈值（§2），最后按 profile 能力裁剪。
    """

    LEVEL_BY_INTENT = {
        Intent.SHORT_CHAT: ("L1",),
        Intent.LONG_ANALYSIS: ("L1", "L2"),
        Intent.COMPLEX_REASONING: ("L1", "L2", "L3", "L4"),
    }
    LOCKED_BY_INTENT = {
        Intent.SHORT_CHAT: ("L2", "L3", "L4"),
        Intent.LONG_ANALYSIS: ("L3", "L4"),
        Intent.COMPLEX_REASONING: (),
    }

    def __init__(self, cfg: TraceFormerConfig, budget: TokenBudget | None = None):
        self.cfg = cfg
        self.budget = budget or TokenBudget(getattr(cfg, "token_budget", 8192))
        self.len_threshold = getattr(cfg, "lock_len_threshold", 256)
        self.turn_threshold = getattr(cfg, "lock_turn_threshold", 3)

    def decide(
        self,
        features,
        intent: Intent,
        n_turns: int = 1,
        allow_levels: tuple[str, ...] = ("L1", "L2", "L3", "L4"),
        mode: MemoryMode | None = None,
    ) -> CapacityPlan:
        levels = self.LEVEL_BY_INTENT[intent]
        locked = self.LOCKED_BY_INTENT[intent]

        if mode == MemoryMode.WORK:
            # 工作记忆（Work 版）：放开到 profile 允许的全部层级
            levels = tuple(allow_levels)
            locked = ()
        elif mode == MemoryMode.NORMAL:
            # normal 版：只看 L1/L2；短文本 & 少轮次 → 只留 L1
            levels = tuple(l for l in levels if l in ("L1", "L2")) or ("L1",)
            locked = self.LOCKED_BY_INTENT[intent] or ("L3", "L4")
            if features.n_tokens < self.len_threshold and n_turns < self.turn_threshold:
                levels, locked = ("L1",), ("L2", "L3", "L4")
        else:
            # 未指定模式：旧行为（阈值约束）
            if features.n_tokens < self.len_threshold and n_turns < self.turn_threshold:
                if Intent.SHORT_CHAT == intent:
                    levels, locked = ("L1",), ("L2", "L3", "L4")

        # profile 能力裁剪（V1.0 没有 L3/L4）
        levels = tuple(l for l in levels if l in allow_levels) or ("L1",)
        locked = tuple(l for l in locked if l not in levels)

        # §2 分水岭路由（双阈值：文本长度 × 对话轮数）—— 不仅决定读哪些层，
        # 也决定**数据存进哪些层**：
        #   未过阈值（锁容）→ 只写 L2（一个记忆池），L3/L4 不写；读只留 L1 / L2
        #   过阈值（逐级唤醒）→ 按 intent 写 L2 / L2+L3 / L2+L3+L4
        unlocked = (features.n_tokens >= self.len_threshold
                    or n_turns >= self.turn_threshold)
        if not unlocked and mode != MemoryMode.WORK:
            write_levels: tuple[str, ...] = ("L2",)
        else:
            if intent == Intent.COMPLEX_REASONING:
                write_levels = ("L2", "L3", "L4")
            elif intent == Intent.LONG_ANALYSIS:
                write_levels = ("L2", "L3")
            else:
                write_levels = ("L2",)
            write_levels = tuple(l for l in write_levels if l in allow_levels)

        # 成本模型：每层"实际需要多少 token"由输入规模推出，而不是无脑吃满配额。
        # 这是 docs/01 里"成本随复杂度分级"的落地点。
        need = {
            "L1": features.n_tokens,
            "L2": max(1, features.n_tokens // 2),
            "L3": max(1, features.n_tokens // 4),
            "L4": 64,
        }
        quotas = self.budget.allocate(levels, need)
        reasons = {
            "n_tokens": features.n_tokens,
            "n_turns": n_turns,
            "len_threshold": self.len_threshold,
            "turn_threshold": self.turn_threshold,
            "budget_total": self.budget.total,
            "mode": mode.value if mode is not None else None,
            "unlocked": unlocked,
            "write_levels": list(write_levels),
        }
        return CapacityPlan(intent=intent, levels=levels, locked=locked, quotas=quotas,
                            reasons=reasons, mode=mode or MemoryMode.NORMAL,
                            write_levels=write_levels)
