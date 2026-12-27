"""Work 版：强制框架推理（framework.py）—— Traceformer-Work 版。

规范（Traceformer-Work 版强制框架推理机制）：
1. 范式重构：推理从「分析」变为「构建」—— 遇到任何输入，必须先构建**全局逻辑框架**（顶层大纲）。
2. 嵌套式受限生成：大框架套小框架 —— 顶层大纲 → 每个大纲节点再拆执行子步骤（子框架）；
   后续输出被限制在当前子框架内（不越界发散）。
3. 大纲化记忆：L2 池承载大纲框架；对接 Agent。
4. 约束：每一步输出必须符合当前框架的"施工标准"，否则打回/重做。

用法::

    from traceformer.framework import FrameworkReasoner
    fr = FrameworkReasoner()
    res = fr.run("分析用户增长、留存、变现 三个问题并给出方案")
    print(res.outline); print(res.text)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = ["FrameworkNode", "Outline", "FrameworkResult", "FrameworkReasoner"]

_SPLIT_RE = re.compile(r"[、，,；;。\n]|并且|以及|然后|并|和(?=并)")
_VERB_RE = re.compile(r"^[\s]*(分析|设计|实现|优化|评估|对比|排查|总结|制定|规划|给出|写|做)")


@dataclass
class FrameworkNode:
    nid: str
    title: str
    steps: list[str] = field(default_factory=list)
    done: bool = False


@dataclass
class Outline:
    title: str
    nodes: list[FrameworkNode] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"title": self.title,
                "nodes": [{"id": n.nid, "title": n.title, "steps": n.steps, "done": n.done}
                          for n in self.nodes]}


@dataclass
class FrameworkResult:
    outline: Outline
    text: str = ""
    ok: bool = True
    violations: list[str] = field(default_factory=list)


class FrameworkReasoner:
    """强制先建大纲 → 逐节点拆子步 → 每步输出必须在当前子框架内。"""

    def __init__(self, max_steps_per_node: int = 3, strict: bool = True):
        self.max_steps_per_node = int(max_steps_per_node)
        self.strict = bool(strict)

    # ---- 1) 构建全局框架（顶层大纲）----
    def build_outline(self, task: str) -> Outline:
        t = str(task or "").strip()
        parts = [p.strip() for p in _SPLIT_RE.split(t) if p.strip()]
        if not parts:
            parts = [t or "任务"]
        nodes = []
        for i, p in enumerate(parts[:8], 1):
            title = _VERB_RE.sub("", p).strip(" ：:") or p
            nodes.append(FrameworkNode(nid=f"N{i}", title=title[:60]))
        return Outline(title="顶层大纲：" + t[:40], nodes=nodes)

    # ---- 2) 每个大纲节点拆成子框架（小框架）----
    def expand(self, outline: Outline) -> Outline:
        for n in outline.nodes:
            n.steps = [f"{n.nid}.{k+1} 拆解「{n.title}」" for k in range(self.max_steps_per_node)]
        return outline

    # ---- 3) 受限生成：给定节点，只能产出该框架内的步骤 ----
    def generate_node(self, n: FrameworkNode, child_fn=None) -> tuple[str, list[str]]:
        lines, viol = [], []
        for st in n.steps:
            if child_fn is not None:
                txt = str(child_fn({"nid": n.nid, "title": n.title, "step": st}))
            else:
                txt = f"- {st}"
            # 施工标准：输出必须含当前节点标题的关键词（否则判越界）
            if self.strict and (n.title[:4] not in txt and st[:6] not in txt):
                viol.append(f"out_of_frame:{st}")
            lines.append(txt)
        n.done = not viol
        return "\n".join(lines), viol

    def run(self, task: str, child_fn=None) -> FrameworkResult:
        outline = self.expand(self.build_outline(task))
        chunks, viol = [], []
        for n in outline.nodes:
            txt, v = self.generate_node(n, child_fn)
            chunks.append(txt)
            viol.extend(v)
        return FrameworkResult(outline=outline, text="\n".join(chunks),
                               ok=not viol, violations=viol)
