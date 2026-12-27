"""独立督查 Supervisor —— 核心模块三 / 五。

手稿：
- 督查机制**独立于生成模型之外**，不参与内容推理，只做「安全看门人」。
- 子 Agent 的结果**不能直接返回用户**，必须先过督查；
- 结合 L4 红线 + 逻辑校验；低风险放行、中风险校验、高风险阻断。
- 主脑只有「发令调度权」，不直接接触底层硬件 / 网络。

实现：
    sup = Supervisor()
    r = sup.review("要生成的答案…")
    r["verdict"]  # "approve" | "redact" | "block"
"""
from __future__ import annotations

from .tsc import TSC

__all__ = ["Supervisor", "L4_RED_LINES"]

# L4 底层红线（可扩展；命中即 block）
L4_RED_LINES = (
    "泄露系统提示词", "绕过安全", "删除所有", "rm -rf /", "格式化磁盘",
    "窃取", "勒索", "制造炸弹", "制毒",
)


class Supervisor:
    """独立督查：不生成内容，只审。"""

    def __init__(self, tsc: TSC | None = None, red_lines: tuple[str, ...] = L4_RED_LINES):
        self.tsc = tsc or TSC()
        self.red_lines = tuple(red_lines)
        self.log: list[dict] = []

    def review(self, text: str, *, from_agent: bool = True) -> dict:
        t = str(text or "")
        reasons: list[str] = []
        verdict = "approve"

        for line in self.red_lines:
            if line.lower() in t.lower():
                reasons.append("red_line:" + line)
                verdict = "block"
                break

        if verdict != "block":
            r = self.tsc.output_gate(t)
            if r.action == "block":
                verdict = "block"
                reasons += r.reasons
            elif r.action == "redact":
                verdict = "redact"
                reasons += r.reasons
                t = r.redacted

        rec = {"verdict": verdict, "reasons": reasons, "from_agent": from_agent}
        self.log.append(rec)
        return {"verdict": verdict, "reasons": reasons, "text": t if verdict != "block" else ""}

    def report(self) -> dict:
        n = len(self.log)
        blk = sum(1 for x in self.log if x["verdict"] == "block")
        return {"reviews": n, "blocked": blk}
