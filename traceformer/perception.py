"""感知组织（Perception Hub）：PeakEye PRO / PeakEar PRO / AdaFinger / FoxNose。

对应规范（「三、感知组织」）：

- **眼锁定 PeakEye PRO**：先锁定目标区域/物体 → 持续跟踪 → 抗背景干扰 → 锁定状态可被主脑查询。
- **耳锁定 PeakEar PRO**：锁声源 / 锁关键词 / 锁说话人；区分环境噪音（低于阈值忽略）。
- **手 AdaFinger**：现在先用电脑点击（鼠标/键盘/UI 控件）；**动作必须可验证**——做完确认界面变化，
  没变就重试或报错；以后接物理手，接口先留好。
- **触觉 / 嗅觉**：现在只做接口占位 + 训练方案入口（不硬凑硬件）。
- 锁定两种模式：
  - ``formal`` —— 给用户 / 正式场景：锁得稳，盯住目标、声源、界面，不跑偏（要可靠）。
  - ``learning`` —— 学习训练时：锁深层（参数、原理逻辑、隐藏事件、触发条件），即「表面看到啥 /
    背后靠啥在跑 / 哪些隐藏状态在变」。
- 感知输出带来源/置信度；**进记忆前须过 TSC 安全闸与脱敏**（``Observation.tsc_required = True``）。
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable

MODES = ("formal", "learning")


@dataclass
class Observation:
    """一次感知输出（带来源 / 置信度；进记忆前必须过 TSC）。"""

    modality: str            # vision / audio / hand / touch / smell
    target: str = ""
    summary: str = ""
    confidence: float = 0.0
    locked: bool = False
    mode: str = "formal"
    detail: dict = field(default_factory=dict)
    ts: float = 0.0
    tsc_required: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def _now() -> float:
    return time.time()


# --------------------------------------------------------------------------- #
# 眼：PeakEye PRO
# --------------------------------------------------------------------------- #
class PeakEyePRO:
    """眼锁定：先锁目标区域/物体 → 持续跟踪 → 抗背景干扰 → 状态可查。"""

    name = "PeakEye PRO"

    def __init__(self, min_conf: float = 0.5):
        self.min_conf = float(min_conf)
        self.lock: dict | None = None

    def acquire(self, target: str, mode: str = "formal", conf: float = 0.8,
                depth: dict | None = None) -> dict:
        """锁定目标。learning 模式可带 depth（参数/原理/隐藏事件/触发条件）。"""
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")
        self.lock = {"target": target, "mode": mode, "conf": float(conf),
                     "ts": _now(), "depth": dict(depth or {})}
        return dict(self.lock)

    def release(self) -> None:
        self.lock = None

    def state(self) -> dict | None:
        return dict(self.lock) if self.lock else None

    def track(self, candidates: Iterable[tuple[str, float]]) -> str | None:
        """候选 (label, score) → 取最高分；低于 min_conf 视为干扰（保持原锁定或忽略）。"""
        cands = list(candidates)
        if not cands:
            return self.lock["target"] if self.lock else None
        best_label, best_score = max(cands, key=lambda x: x[1])
        if best_score < self.min_conf:
            # 抗背景干扰：证据不足，不动锁定
            return self.lock["target"] if self.lock else None
        if self.lock is None or self.lock["target"] != best_label:
            self.acquire(best_label, mode=self.lock["mode"] if self.lock else "formal",
                         conf=best_score, depth=self.lock["depth"] if self.lock else None)
        else:
            self.lock["conf"] = float(best_score)
        return self.lock["target"]

    def observe(self, scene: str = "", conf: float | None = None,
                detail: dict | None = None) -> Observation:
        if self.lock is None:
            return Observation("vision", summary="未锁定", locked=False, ts=_now())
        c = float(conf if conf is not None else self.lock["conf"])
        d = dict(self.lock.get("depth") or {})
        if detail:
            d.update(detail)
        return Observation("vision", target=self.lock["target"], summary=scene or f"锁定 {self.lock['target']}",
                           confidence=c, locked=True, mode=self.lock["mode"], detail=d, ts=_now())

    def layer_report(self) -> dict:
        """learning 模式：拆「表面看到啥 / 背后靠啥在跑 / 哪些隐藏状态在变」。"""
        if not self.lock:
            return {}
        d = self.lock.get("depth") or {}
        return {"surface": self.lock["target"],
                "underlying": d.get("principle") or d.get("params") or "",
                "hidden_state": d.get("hidden") or d.get("trigger") or ""}


# --------------------------------------------------------------------------- #
# 耳：PeakEar PRO
# --------------------------------------------------------------------------- #
class PeakEarPRO:
    """耳锁定：锁声源 / 锁关键词 / 锁说话人；区分环境噪音。"""

    name = "PeakEar PRO"

    def __init__(self, min_conf: float = 0.5):
        self.min_conf = float(min_conf)
        self.lock: dict | None = None

    def acquire(self, kind: str, value: str, mode: str = "formal", conf: float = 0.8) -> dict:
        if kind not in ("source", "keyword", "speaker"):
            raise ValueError(f"unknown ear lock kind: {kind}")
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")
        self.lock = {"kind": kind, "target": value, "mode": mode,
                     "conf": float(conf), "ts": _now()}
        return dict(self.lock)

    def release(self) -> None:
        self.lock = None

    def state(self) -> dict | None:
        return dict(self.lock) if self.lock else None

    def observe(self, events: Iterable[dict]) -> list[Observation]:
        """events: [{text, speaker?, source?, db?}] → 命中锁定的片段。"""
        out: list[Observation] = []
        if not self.lock:
            return out
        kind, val = self.lock["kind"], self.lock["target"]
        for ev in events:
            text = str(ev.get("text", ""))
            hit = False
            if kind == "keyword":
                hit = val in text
            elif kind == "speaker":
                hit = ev.get("speaker") == val
            elif kind == "source":
                hit = ev.get("source") == val
            if not hit:
                continue
            db = ev.get("db")
            if db is not None and db < -60:      # 环境噪音过滤
                continue
            out.append(Observation("audio", target=val, summary=text[:120],
                                   confidence=float(ev.get("conf", self.lock["conf"])),
                                   locked=True, mode=self.lock["mode"],
                                   detail={k: v for k, v in ev.items() if k != "text"},
                                   ts=_now()))
        return out


# --------------------------------------------------------------------------- #
# 手：AdaFinger
# --------------------------------------------------------------------------- #
class AdaFinger:
    """手（现在先用电脑点击）：动作必须可验证 —— 做完确认变化，没变重试或报错。"""

    name = "AdaFinger"

    def __init__(self, max_retry: int = 2):
        self.max_retry = int(max_retry)

    def act(self, perform: Callable[[], Any],
            verify: Callable[[], bool] | None = None,
            retries: int | None = None) -> dict:
        """执行动作并校验回执；verify=None 视为无需校验（如纯键盘输入）。"""
        tries, ok, err = 0, False, None
        r = self.max_retry if retries is None else int(retries)
        while tries <= r:
            tries += 1
            try:
                perform()
                ok = True if verify is None else bool(verify())
            except Exception as e:      # noqa: BLE001 - 执行失败也当作一次尝试
                ok = False
                err = f"{type(e).__name__}: {e}"
            if ok:
                break
        return {"ok": bool(ok), "tries": tries, "verified": verify is not None,
                "error": err, "ts": _now()}


# --------------------------------------------------------------------------- #
# 触觉 / 嗅觉占位
# --------------------------------------------------------------------------- #
class _Placeholder:
    name = ""
    modality = ""

    def __init__(self):
        self.available = False

    def observe(self, data: dict | None = None) -> Observation:
        return Observation(self.modality, summary=f"{self.name}：接口占位，未接硬件",
                           confidence=0.0, locked=False, detail=dict(data or {}), ts=_now())

    def train_plan(self) -> dict:
        """训练方案入口（先占位，等眼耳手跑稳再接）。"""
        return {"module": self.name, "available": False,
                "status": "interface-placeholder"}


class FoxNose(_Placeholder):
    """嗅觉（占位）。"""

    name = "FoxNose"
    modality = "smell"


class TouchSense(_Placeholder):
    """触觉（占位）。"""

    name = "AdaFinger-Touch"
    modality = "touch"


# --------------------------------------------------------------------------- #
# Hub
# --------------------------------------------------------------------------- #
class PerceptionHub:
    """感知组织总入口：眼 / 耳 / 手 / 触觉 / 嗅觉。"""

    def __init__(self):
        self.eye = PeakEyePRO()
        self.ear = PeakEarPRO()
        self.finger = AdaFinger()
        self.nose = FoxNose()
        self.touch = TouchSense()

    def query_eye(self) -> str | None:
        """主脑查询「我现在盯的是谁」。"""
        s = self.eye.state()
        return s["target"] if s else None

    def query(self, modality: str) -> dict | None:
        if modality == "vision":
            return self.eye.state()
        if modality == "audio":
            return self.ear.state()
        return None

    def to_memory_anchor(self, obs: Observation) -> dict:
        """把感知输出转成记忆「过程锚点」（带 tsc_required 标记，须先过 TSC/脱敏）。"""
        return {"kind": "perception_anchor", "modality": obs.modality,
                "target": obs.target, "confidence": obs.confidence,
                "ts": obs.ts, "tsc_required": True, "detail": obs.detail}
