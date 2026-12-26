"""核心模块六：对话跳转与状态快照协议（上下文接桥）。

手稿《核心模块六：对话跳转与状态快照协议》三条：

1. **余量监控 / 触发**：上下文占用接近上限（预留约 20KB 物理余量）→ 主动触发「快照生成」；
2. **状态序列化**：核心逻辑框架 / 未决问题 / 人物关系 / 时间戳 / 高频 keyword
   → 打包成轻量 JSON —— 跨对话转移的「数字桥梁」；
3. **L4 固化 / 无缝迁移**：新对话导入快照 → 解析 JSON → 作为绝对事实写入 L4；
   启动只调用 L1（极速池）+ L4（固化底层池）恢复状态，随后再逐步解锁 L2/L3。

本模块实现协议本体：触发判断 / 提炼 / JSON 序列化 / 校验 / 注入文本。
真正写入 GridMemory L4 走 `MemoryInjector.add_document(render_injection(snapshot))`
与 `GridMemory.write(..., allow_l3=True)`。
"""
from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone

RESERVE_BYTES = 20 * 1024   # 手稿：预留约 20KB 物理余量
SCHEMA_VERSION = "bridge-v1"

_Q_RE = re.compile(r"[^。！？!?\n]*[？?]")
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]{2,4}|[A-Za-z][A-Za-z0-9_]{2,}")
_STOP = set(
    "的 了 和 是 在 我 你 他 她 它 们 这 那 就 都 也 又 很 与 及 或 而 之 于 以 为 对 把 被 让 给 从 到 中 上 下 里 外 有 个 还 只 再 更 最 没 不 要 会 能 可 想 说 做 去 来 看 好 多 少 一 二 三 四 五 六 七 八 九 十".split()
)


class DialogueBridge:
    """上下文接桥：触发判断 → 快照生成 → JSON → 注入文本。"""

    def __init__(self, reserve_bytes: int = RESERVE_BYTES, top_keywords: int = 12):
        self.reserve_bytes = int(reserve_bytes)
        self.top_keywords = int(top_keywords)

    # ---- 1. 余量监控 ----
    def should_snapshot(self, used_bytes: float, limit_bytes: float) -> bool:
        """剩余空间 <= 预留 20KB 时触发快照。"""
        return (float(limit_bytes) - float(used_bytes)) <= self.reserve_bytes

    def remaining(self, used_bytes: float, limit_bytes: float) -> float:
        return float(limit_bytes) - float(used_bytes)

    # ---- 2. 状态提炼 / 序列化 ----
    @staticmethod
    def _norm_turns(turns) -> list[dict]:
        out = []
        for t in turns or []:
            if isinstance(t, str):
                out.append({"role": "user", "text": t})
            elif isinstance(t, dict):
                out.append({"role": t.get("role", "user"), "text": str(t.get("text", "")),
                            **({"ts": t["ts"]} if "ts" in t else {})})
        return out

    def extract_keywords(self, text: str, k: int | None = None) -> list[str]:
        k = self.top_keywords if k is None else int(k)
        toks = [w for w in _TOKEN_RE.findall(text) if w not in _STOP and len(w) >= 2]
        cnt = Counter(toks)
        return [w for w, _ in cnt.most_common(k)]

    def build_snapshot(self, turns, *, core_logic=None, open_questions=None,
                       relations=None, high_freq_keywords=None, now=None) -> dict:
        """把当前对话提炼成快照 dict（JSON 可序列化）。"""
        ts = self._norm_turns(turns)
        text = "\n".join(t["text"] for t in ts)
        qs = [m.strip() for m in _Q_RE.findall(text) if m.strip()][:10]
        if open_questions is not None:
            qs = list(open_questions)
        if high_freq_keywords is None:
            kws = self.extract_keywords(text)
        else:
            kws = list(high_freq_keywords)
        if core_logic is None:
            core_logic = [t["text"][:240] for t in ts[-3:]]
        created = now or datetime.now(timezone.utc).isoformat()
        snap = {
            "schema": SCHEMA_VERSION,
            "created_at": created,
            "n_turns": len(ts),
            "n_chars": len(text),
            "core_logic": list(core_logic),
            "open_questions": qs,
            "relations": list(relations or []),
            "keywords": kws,
            "timestamps": [t["ts"] for t in ts if "ts" in t],
        }
        snap["size_bytes"] = len(self.to_json(snap).encode("utf-8"))
        return snap

    @staticmethod
    def to_json(snapshot: dict) -> str:
        return json.dumps(snapshot, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def from_json(text: str) -> dict:
        if isinstance(text, dict):
            return text
        return json.loads(text)

    @staticmethod
    def validate(snapshot: dict) -> bool:
        need = ("schema", "created_at", "core_logic", "open_questions",
                "relations", "keywords")
        return isinstance(snapshot, dict) and all(k in snapshot for k in need)

    # ---- 3. L4 固化（渲染成注入文本 / 唤醒） ----
    @staticmethod
    def wake_levels() -> tuple[str, ...]:
        """新对话启动只调 L1 + L4（手稿：恢复约 90% 状态）。"""
        return ("L1", "L4")

    @staticmethod
    def render_injection(snapshot: dict) -> str:
        """把快照渲染成一段可写入 L4 的「绝对事实」文本。"""
        lines = [
            "[对话快照 · 上下文接桥 bridge-v1]",
            f"created_at: {snapshot.get('created_at', '')}",
            "core_logic:",
        ]
        lines += [f"- {x}" for x in snapshot.get("core_logic", [])]
        if snapshot.get("open_questions"):
            lines.append("open_questions:")
            lines += [f"- {x}" for x in snapshot["open_questions"]]
        if snapshot.get("keywords"):
            lines.append("keywords: " + ", ".join(snapshot["keywords"]))
        return "\n".join(lines)
