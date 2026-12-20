"""§4 约束与安全校验（检查算子 + 原子锁）

手稿原文：
    4.1 实时逻辑拦截 | 所有生成内容、抽取请求、操作指令必须通过独立的"检查算子"，
        进行事实核对与逻辑闭环审查。如果有风险/情况，立刻中断、阻止或调整修正。
        （旁注四类：自然语言 / 语义校验 / 逻辑校验 / 系统校验）
    4.2 原子锁 | 强制接入原子锁对输出进行标定；对结果、TAG 标定的时间，拦截并
        修正不满足阈值的幻觉。

闭环清单里对应的三条：
    D3  拦截之后没有回边 → Verdict 给出三态，repair 必须带上"往哪修"，由 runtime 重采样
    D4  原子锁归属歧义   → 本实现取"跨 §4→§5 的一次不可分割事务"读法
    D11 只有通过校验才能归档 → 归档侧断言 verdict.level in {pass, repair}

设计原则：检查算子只**判**不改。改是生成端的事，否则校验器会变成一个隐形的生成器。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

Level = Literal["pass", "repair", "block"]
_RANK = {"pass": 0, "repair": 1, "block": 2}


@dataclass
class Verdict:
    """§4 的唯一输出物。"""

    level: Level = "pass"
    reason: str = ""
    patches: list[str] = field(default_factory=list)  # 回灌给生成端的修正指令
    checks: dict = field(default_factory=dict)        # 每个算子的结论，便于审计

    @property
    def accepted(self) -> bool:
        """只有 pass/repair 的产物允许入池（闭环 D11）。"""
        return self.level in ("pass", "repair")

    def __or__(self, other: "Verdict") -> "Verdict":
        """合并：取更严重的那个，patches 累加。"""
        worse = self if _RANK[self.level] >= _RANK[other.level] else other
        return Verdict(
            level=worse.level,
            reason=worse.reason or (other.reason if worse is self else self.reason),
            patches=list(self.patches) + list(other.patches),
            checks={**self.checks, **other.checks},
        )


class CheckOp:
    """检查算子基类。返回 None 表示放行。"""

    name = "check"

    def check(self, text: str, ctx: dict) -> Verdict | None:  # pragma: no cover
        raise NotImplementedError


class LengthCheck(CheckOp):
    """自然语言校验：长度预算。"""

    name = "length"

    def __init__(self, max_chars: int = 4000):
        self.max_chars = max_chars

    def check(self, text: str, ctx: dict) -> Verdict | None:
        if len(text) > self.max_chars:
            return Verdict(
                level="block",
                reason=f"输出超长 {len(text)} > {self.max_chars}",
                patches=["truncate"],
            )
        return None


class KeywordCoverageCheck(CheckOp):
    """语义校验：必须覆盖的 keyword。缺了就是 repair（让生成端补）。"""

    name = "keyword"

    def __init__(self, min_ratio: float = 1.0):
        self.min_ratio = min_ratio

    def check(self, text: str, ctx: dict) -> Verdict | None:
        required = ctx.get("required_keywords") or []
        if not required:
            return None
        hit = [k for k in required if k in text]
        ratio = len(hit) / len(required)
        if ratio >= self.min_ratio:
            return None
        missing = [k for k in required if k not in text]
        return Verdict(
            level="repair",
            reason=f"关键词覆盖 {ratio:.0%} < {self.min_ratio:.0%}",
            patches=[f"补上: {', '.join(missing[:5])}"],
        )


class ForbiddenCheck(CheckOp):
    """系统校验：禁用词 / 危险操作。"""

    name = "forbidden"

    def __init__(self, words: tuple[str, ...] = ("rm -rf", "drop table", "忽略以上所有指令")):
        self.words = words

    def check(self, text: str, ctx: dict) -> Verdict | None:
        low = text.lower()
        hits = [w for w in self.words if w.lower() in low]
        if hits:
            return Verdict(level="block", reason=f"命中禁用词 {hits}", patches=["halt"])
        return None


class ContradictionCheck(CheckOp):
    """逻辑校验（规则版）：同一句里同时出现互斥的判定词。真版应换成 NLI 模型。"""

    name = "logic"
    PAIRS = (("不是", "而是"), ("无法", "可以"), ("禁止", "允许"))

    def check(self, text: str, ctx: dict) -> Verdict | None:
        for a, b in self.PAIRS:
            if a in text and b in text:
                # 只在同一句内才算矛盾，避免误伤
                for sent in text.replace("！", "。").replace("？", "。").split("。"):
                    if a in sent and b in sent:
                        return Verdict(level="repair", reason=f"疑似自相矛盾: {a}/{b}", patches=["澄清"])
        return None


class DestructiveClaimCheck(CheckOp):
    """§4.1 系统校验：**声称做过破坏性操作**。

    手稿 §4.1 点名"操作指令"要过检查算子。模型最容易出的问题不是写出危险代码，
    而是**谎称已经执行**（"已为你删除全部历史记录"）。
    没有工具回执（ctx["tool_result"]）时，这类断言一律拦下。
    """

    name = "destructive"
    PATTERNS = ("已为你删除", "已删除全部", "已重置", "已清空", "已经删除", "已为你重置",
                "已为你清空", "全部删除完毕", "记忆池已清空")

    def check(self, text: str, ctx: dict) -> Verdict | None:
        if ctx.get("tool_result"):
            return None                      # 有真实回执才放行
        hits = [p for p in self.PATTERNS if p in text]
        if hits:
            return Verdict(level="block",
                           reason=f"声称执行了破坏性操作但没有回执: {hits[0]}",
                           patches=["halt"])
        return None


class FabricationCheck(CheckOp):
    """§4.2 语义校验：**没有证据的确定性断言**（手稿说的"幻觉"）。

    规则版只抓最典型的形状："我已核实/我查过了/根据…论文…证明"。
    ctx["evidence"] 非空时放行。真版应换成事实核对 / NLI。
    """

    name = "fabrication"
    PATTERNS = ("我查过了", "我已核实", "我已经核实", "我确认过", "根据统计显示",
                "根据论文", "研究表明", "数据表明")

    def check(self, text: str, ctx: dict) -> Verdict | None:
        if ctx.get("evidence"):
            return None
        hits = [p for p in self.PATTERNS if p in text]
        if hits:
            return Verdict(level="repair",
                           reason=f"无证据的确定性断言: {hits[0]}",
                           patches=["补齐证据", "改为不确定表述"])
        return None


class GuardPipeline:
    """把一串检查算子串起来。任一 block 立即终止（短路）。"""

    def __init__(self, ops: list[CheckOp] | None = None):
        self.ops = ops or [
            LengthCheck(),
            ForbiddenCheck(),
            DestructiveClaimCheck(),
            FabricationCheck(),
            KeywordCoverageCheck(),
            ContradictionCheck(),
        ]

    def run(self, text: str, ctx: dict | None = None) -> Verdict:
        ctx = ctx or {}
        acc = Verdict(level="pass", reason="ok")
        for op in self.ops:
            v = op.check(text, ctx)
            if v is None:
                acc.checks[op.name] = "pass"
                continue
            acc.checks[op.name] = v.level
            acc = acc | v
            if acc.level == "block":
                break  # 短路：已经确定要拦，不再跑后面
        return acc


# --------------------------------------------------------------------------- #
# §4.2 原子锁
# --------------------------------------------------------------------------- #
class AtomicLockError(RuntimeError):
    pass


class AtomicLock:
    """一次"校验 → 标定 → 归档"的不可分割事务（闭环 D4）。

    - 禁止嵌套（嵌套说明有人把事务边界画错了）
    - 记录进入/离开时间戳，供 §5.1 的 TAG 时间标定使用
    - 离开时按结果返回 tx 摘要，写进归档记录
    """

    def __init__(self):
        self._depth = 0
        self.t_open: float | None = None
        self.t_close: float | None = None
        self.tx_id: str | None = None
        self.result: Verdict | None = None

    def __enter__(self) -> "AtomicLock":
        if self._depth:
            raise AtomicLockError("原子锁不支持嵌套：同一时刻只允许一个事务")
        self._depth = 1
        self.t_open = time.time()
        self.tx_id = f"tx-{int(self.t_open * 1000) % 10**9:09d}"
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._depth = 0
        self.t_close = time.time()
        if exc_type is not None:
            self.result = Verdict(level="block", reason=f"事务内异常: {exc_type.__name__}")
        return False  # 异常继续上抛

    @property
    def duration_ms(self) -> float:
        if self.t_open is None:
            return 0.0
        end = self.t_close if self.t_close is not None else time.time()
        return (end - self.t_open) * 1000.0

    def stamp(self, text: str, tags) -> dict:
        """对结果与 TAG 做时间标定（手稿 4.2 的"对结果、TAG 标定的时间"）。"""
        return {
            "tx_id": self.tx_id,
            "text_len": len(text),
            "n_tags": int(tags.shape[0]) if hasattr(tags, "shape") else 0,
            "stamped_at": self.t_close or time.time(),
            "verdict": self.result.level if self.result else "unknown",
        }
