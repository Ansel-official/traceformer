"""§5 记忆归档与标签化（Archiver Agent）

手稿原文：
    5.1 智能体归档 | 推理任务结束，子智能体自动提取本轮结论，打上时间戳、TAG 标签、
        keyword 提取，归档入池
    5.2 分层沉淀 | 对提取内容的顺序/处理优先级、keyword 写入 L2/L3/L4，
        完成系统标定（自触发调整）

闭环清单里对应的两条：
    D5  L4 存的不该是 keyword，而是"由 keyword 归纳出的框架" —— 本文件把它拆成
        archive_segment()（片段级，进 L2）和 consolidate()（任务级，进 L4）
    D8  同一轮内"写后读"的时序没定义 —— 段末 write-through 进 L2（本轮可读），
        任务末 consolidate 进 L3/L4（下轮可读）
    D11 只有通过校验的产物才能入池 —— 每个入口第一行就断言
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .guard import Verdict
from .modules.grid_memory import GridMemory, MemoryState


@dataclass
class ArchiveRecord:
    """一次归档的审计记录（写什么、凭什么写、什么时候写）。"""

    kind: str                     # "segment" | "frame"
    target: str                   # "L2" | "L3" | "L4"
    keywords: list[str] = field(default_factory=list)
    timestamp: int = 0
    verdict: str = "pass"
    n_tokens: int = 0


class Archiver:
    """把"结论"变成"可检索的记忆"的那一层。

    它不生成内容，只做三件事：
        1. 校验产物是否允许入池（D11）
        2. 把 §1.1 的 TAG 交给 GridMemory，保证写/读同一个标签空间（A2）
        3. 把片段级（L2）和任务级（L4）的沉淀分开（D5 / D8）
    """

    def __init__(self, memory: GridMemory, cfg):
        self.memory = memory
        self.cfg = cfg
        self.history: list[ArchiveRecord] = []

    # ------------------------------------------------------------------ #
    # 片段级：段末 write-through，本轮立即可读（闭环 D8）
    # ------------------------------------------------------------------ #
    def archive_segment(
        self,
        state: MemoryState,
        hidden: torch.Tensor,
        keywords: list[str],
        tags: torch.Tensor | None,
        verdict: Verdict,
        timestamp: int | None = None,
    ) -> ArchiveRecord:
        """hidden: [B,T,D]   tags: [B,tag_dim] 或 None"""
        if not verdict.accepted:
            # 闭环 D11：脏数据不许入池。这里宁可丢一张卡也不要污染检索空间。
            raise PermissionError(f"校验未通过（{verdict.level}: {verdict.reason}），拒绝归档")

        ts = state.step if timestamp is None else timestamp
        self.memory.write(state, hidden, tag_hint=tags, target="L2")
        if timestamp is None:
            # 写完之后 state.step 才递增；记录的时间戳要跟槽位的 age 对齐
            ts = state.step
        rec = ArchiveRecord(
            kind="segment", target="L2", keywords=list(keywords),
            timestamp=ts, verdict=verdict.level, n_tokens=int(hidden.shape[1]),
        )
        self.history.append(rec)
        return rec

    # ------------------------------------------------------------------ #
    # 任务级：把 keyword 归纳成"框架"，写 L4（闭环 D5）
    # ------------------------------------------------------------------ #
    def build_frame(self, keywords: list[str], n_turns: int, intent: str) -> dict:
        """L4 存的是框架，不是关键词列表。

        框架 = {目标, 约束, 已覆盖要点, 待办} —— 让下一轮知道"这个任务做到哪了"。
        """
        return {
            "intent": intent,
            "n_turns": int(n_turns),
            "covered": list(dict.fromkeys(keywords))[:8],
            "open": max(0, 8 - len(list(dict.fromkeys(keywords)))),
        }

    def consolidate(
        self,
        state: MemoryState,
        hidden_episode: torch.Tensor,
        keywords: list[str],
        intent: str,
        verdict: Verdict,
        n_turns: int = 1,
        seg_ids: torch.Tensor | None = None,
        slot_source: torch.Tensor | None = None,
        owner: torch.Tensor | None = None,
    ) -> ArchiveRecord | None:
        """任务结束时的长沉淀：framework → L4。没有 L4 池就静默跳过。

        seg_ids 一定要传：不传的话槽内容会退回 `compress()`（冻住的 Perceiver，
        存进去等于固定随机投影）。传了才会走 §1.1 的 IDF 挑 token。
        """
        if not verdict.accepted:
            raise PermissionError(f"校验未通过（{verdict.level}），拒绝沉淀")
        if state.l4 is None:
            return None

        frame = self.build_frame(keywords, n_turns, intent)
        ts = state.step + 1
        # 框架的 TAG 用 keyword 的确定性哈希，保证下一轮能被同样的关键词索引到
        from .ingest import hash_vector

        tag = torch.stack([hash_vector(k, self.cfg.tag_dim, salt="kw") for k in frame["covered"]]) \
            if frame["covered"] else torch.zeros(0, self.cfg.tag_dim)
        # hash_vector 在 CPU 上算，模型在 CUDA 上时必须搬过去（否则 _tagspace 里相加会炸）
        tag = tag.to(hidden_episode.device)
        tag_hint = tag.mean(dim=0, keepdim=True).expand(hidden_episode.shape[0], -1) if tag.numel() else None

        self.memory.write(state, hidden_episode, tag_hint=tag_hint, target="L4",
                          seg_ids=seg_ids, slot_source=slot_source, owner=owner)
        rec = ArchiveRecord(
            kind="frame", target="L4", keywords=frame["covered"],
            timestamp=ts, verdict=verdict.level, n_tokens=int(hidden_episode.shape[1]),
        )
        self.history.append(rec)
        return rec

    # ------------------------------------------------------------------ #
    def report(self) -> dict:
        """给 §6 的"系统标定（自触发调整）"提供观测值。"""
        n_seg = sum(1 for r in self.history if r.kind == "segment")
        n_frame = sum(1 for r in self.history if r.kind == "frame")
        return {
            "records": len(self.history),
            "segments": n_seg,
            "frames": n_frame,
            "blocked": sum(1 for r in self.history if r.verdict == "block"),
        }
