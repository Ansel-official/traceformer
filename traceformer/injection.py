"""记忆的「主动注入」—— 把历史文档 / 图片按需注入当前请求（可重复注入）。

手稿 §5 旁注：
    → LOCK ON | 锁定页面中 keyword 的关键要素，以补充输出 / 补充通知
    （归档后有一个"回写输出"的动作，把锁定要素补进当前回答）

设计（与 Grid Core 一致：**不用 attention**）：
  · 注入是"检索 + 拼接"：按关键词/字 n-gram 重合度做相似度（无 attention）
  · 记录带 kind = "doc"（文本）或 "image"（图片路径/描述）
  · `build_context(query)` 返回拼好的历史片段文本，直接塞进请求的上下文
  · **可重复注入**：build_context 只读不删，同一文档可以被注入任意多次

用法：
    inj = MemoryInjector()
    inj.add_document("Traceformer 的蜂窝记忆池……", tag="architecture")
    inj.add_image("docs/assets/grid.png", desc="蜂窝池示意图")
    ctx = inj.build_context("蜂窝记忆池是怎么分层的")
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class InjectRecord:
    id: int
    kind: str                 # "doc" | "image"
    content: str              # 文档正文 / 图片路径
    tag: str = ""
    desc: str = ""            # 图片描述 / 文档摘要
    hits: int = 0
    extra: dict = field(default_factory=dict)


def _grams(text: str, n: int = 2) -> set[str]:
    text = text.strip().lower()
    if len(text) <= n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


class MemoryInjector:
    """主动注入：历史文档 / 图片 → 按 query 相似度召回 → 拼进请求上下文。"""

    def __init__(self, top_k: int = 2, max_chars: int = 1200):
        self.records: list[InjectRecord] = []
        self._by_id: dict[int, InjectRecord] = {}
        self._next_id = 0
        self.top_k = int(top_k)
        self.max_chars = int(max_chars)

    # ---- 写入（可重复：同一个文档可以加多次）----
    def add_document(self, text: str, tag: str = "", desc: str = "") -> int:
        return self._add("doc", text, tag=tag, desc=desc or text[:60])

    def add_image(self, path: str, desc: str = "", tag: str = "") -> int:
        return self._add("image", path, tag=tag, desc=desc)

    def _add(self, kind: str, content: str, tag: str = "", desc: str = "") -> int:
        rid = self._next_id
        self._next_id += 1
        rec = InjectRecord(id=rid, kind=kind, content=content, tag=tag, desc=desc)
        self.records.append(rec)
        self._by_id[rid] = rec
        return rid

    # ---- 检索（无 attention：字 2-gram 重叠）----
    def search(self, query: str, top_k: int | None = None) -> list[InjectRecord]:
        k = self.top_k if top_k is None else int(top_k)
        q = _grams(query)
        scored = []
        for r in self.records:
            body = " ".join(x for x in (r.tag, r.desc, r.content) if x)
            g = _grams(body)
            if not g:
                continue
            inter = len(q & g)
            score = inter / (len(q) + len(g) - inter + 1e-6)
            if score > 0:
                scored.append((score, r))
        scored.sort(key=lambda x: (-x[0], x[1].id))
        return [r for _, r in scored[:k]]

    # ---- 注入：把召回的历史片段拼进请求上下文（只读、可重复）----
    def build_context(self, query: str, top_k: int | None = None,
                      max_chars: int | None = None) -> str:
        mc = self.max_chars if max_chars is None else int(max_chars)
        hits = self.search(query, top_k)
        parts: list[str] = []
        used = 0
        for r in hits:
            r.hits += 1
            if r.kind == "doc":
                piece = f"[历史文档 #{r.id} {r.tag}] {r.content}"
            else:
                piece = f"[历史图片 #{r.id}] {r.content} — {r.desc}"
            if used + len(piece) > mc:
                piece = piece[: max(0, mc - used)]
            if piece:
                parts.append(piece)
                used += len(piece)
        return "\n".join(parts)

    def stats(self) -> dict:
        return {"records": len(self.records),
                "docs": sum(1 for r in self.records if r.kind == "doc"),
                "images": sum(1 for r in self.records if r.kind == "image"),
                "injected": sum(r.hits for r in self.records)}
