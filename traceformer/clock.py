"""物理时间锚定（原子钟）—— 核心模块一 / 三。

手稿：在每次从 L2/L3 提取记忆、以及生成任何包含时序逻辑的内容前，强制注入
「服务器真实物理时间」（`[SystemTime: 2026-12-27 18:40:00]`），根治时间幻觉。
"""
from __future__ import annotations

import datetime
import time

__all__ = ["now_str", "stamp", "system_time_block", "inject_time", "AtomicClock"]


def now_str() -> str:
    """本地（服务器）物理时间，格式 YYYY-MM-DD HH:MM:SS。"""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def stamp(ts: str | None = None) -> str:
    """绝对时间戳，如 `[2026-12-27 18:40:00]`。"""
    return f"[{ts or now_str()}]"


def system_time_block(ts: str | None = None) -> str:
    return f"[SystemTime: {ts or now_str()}]"


def inject_time(text: str, ts: str | None = None) -> str:
    """给一段记忆/内容强制加时间戳前缀。"""
    return f"{stamp(ts)} {text}"


class AtomicClock:
    """可注入偏移/时区的时钟（测试/分布式对齐用）。"""

    def __init__(self, offset_s: float = 0.0):
        self.offset_s = float(offset_s)

    def now(self) -> float:
        return time.time() + self.offset_s

    def now_str(self) -> str:
        return datetime.datetime.fromtimestamp(self.now()).strftime("%Y-%m-%d %H:%M:%S")

    def stamp(self) -> str:
        return stamp(self.now_str())

    def system_time_block(self) -> str:
        return system_time_block(self.now_str())

    def inject(self, text: str) -> str:
        return inject_time(text, self.now_str())
