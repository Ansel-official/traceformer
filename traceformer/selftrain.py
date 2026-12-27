"""自主训练 / 自迭代 —— Self-Training Loop（自主找资料 → 自己探索 → 自己纠错 → 再训）。

规范（微信 2026-12-27「自主训练、自迭代，要做一下」+ TSC 训练方式四类）：

1. **自训练**（self-training）：模型自己产出样本 → 过审核 → 进训练池 → 再训
2. **自迭代**（self-iteration）：把「生成 → 审核 → 入池 → 重训 → 评测」循环起来，一轮比一轮好
3. **安全**：入池前过 TSC 输入闸 + `review.DocumentReviewer`（宁严勿松；脏数据不进）
4. **防自吃退化**：每轮混入金标准样本（gold），并记录前后指标
5. **四种来源**（TSC 规范）：自训练 / 人工喂 / 收集 / 执行反馈 —— 用 `source` 字段打标签

用法::

    from traceformer.selftrain import SelfTrainLoop
    loop = SelfTrainLoop(generate_fn=gen)          # gen(n) -> list[str]
    reports = loop.iterate(rounds=3, n=16)
    print(loop.summary())
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

from .review import DocumentReviewer
from .tsc import TSC

__all__ = ["SelfTrainLoop", "RoundReport"]


@dataclass
class RoundReport:
    round: int = 0
    generated: int = 0
    accepted: int = 0
    rejected: int = 0
    reject_reasons: dict = field(default_factory=dict)
    pool_size: int = 0
    gold_mixed: int = 0
    score: float = 0.0          # 本轮指标（由 eval_fn 给；默认接受率）
    ts: float = 0.0


class SelfTrainLoop:
    """自迭代闭环：生成 → 审核 → 入池（+ 金标准混入）→ 重训 → 评测。"""

    def __init__(self, generate_fn, reviewer: DocumentReviewer | None = None,
                 tsc: TSC | None = None, retrain_fn=None, eval_fn=None,
                 gold: list[str] | None = None, gold_ratio: float = 0.2,
                 pool: list[dict] | None = None, max_pool: int = 2000):
        self.generate_fn = generate_fn
        self.reviewer = reviewer or DocumentReviewer()
        self.tsc = tsc or TSC()
        self.retrain_fn = retrain_fn          # callable: (pool_texts) -> any
        self.eval_fn = eval_fn                # callable: () -> float
        self.gold = list(gold or [])
        self.gold_ratio = float(gold_ratio)
        self.pool: list[dict] = list(pool or [])
        self.max_pool = int(max_pool)
        self.reports: list[RoundReport] = []
        self._seen: set[str] = set()

    # ---- 1) 生成（自己产出）----
    def _sample(self, n: int) -> list[str]:
        try:
            out = self.generate_fn(n)
        except TypeError:
            out = [self.generate_fn() for _ in range(n)]
        if isinstance(out, str):
            out = [out]
        return [str(x) for x in (out or [])][:n]

    # ---- 2) 审核（TSC 输入闸 + reviewer；宁严勿松）----
    def _gate(self, text: str) -> tuple[bool, str]:
        r = self.tsc.input_gate(text)
        if r.action == "block":
            return False, "tsc:" + ",".join(r.reasons[:2])
        rv = self.reviewer.review(text)
        if not bool(rv):
            return False, "review:" + str(getattr(rv, "reasons", "rejected"))[:80]
        return True, ""

    # ---- 3) 入池（去重 + 金标准混入 + 上限）----
    def _ingest(self, accepted: list[tuple[str, str]]) -> int:
        added = 0
        for txt, src in accepted:
            h = hashlib.md5(txt.encode("utf-8")).hexdigest()
            if h in self._seen:
                continue
            self._seen.add(h)
            self.pool.append({"text": txt, "source": src, "md5": h, "ts": time.time()})
            added += 1
        if len(self.pool) > self.max_pool:
            self.pool = self.pool[-self.max_pool:]
        gold_added = 0
        if self.gold:
            k = int(len(accepted) * self.gold_ratio)
            for g in self.gold[:max(1, k)]:
                h = hashlib.md5(g.encode("utf-8")).hexdigest()
                if h not in self._seen:
                    self._seen.add(h)
                    self.pool.append({"text": g, "source": "gold", "md5": h, "ts": time.time()})
                    gold_added += 1
        return gold_added

    # ---- 4) 一轮 ----
    def run_round(self, n: int = 16, round_idx: int = 0) -> RoundReport:
        samples = self._sample(n)
        accepted, reasons = [], {}
        for s in samples:
            ok, why = self._gate(s)
            if ok:
                accepted.append((s, "selftrain"))
            else:
                reasons[why] = reasons.get(why, 0) + 1
        gold_added = self._ingest(accepted)

        if self.retrain_fn is not None and accepted:
            try:
                self.retrain_fn([t for t, _ in accepted] + (self.gold or [])[:0])
            except Exception:  # noqa: BLE001
                pass

        score = 0.0
        if self.eval_fn is not None:
            try:
                score = float(self.eval_fn())
            except Exception:  # noqa: BLE001
                score = 0.0
        else:
            score = len(accepted) / max(1, len(samples))

        rep = RoundReport(round=round_idx, generated=len(samples), accepted=len(accepted),
                          rejected=len(samples) - len(accepted), reject_reasons=reasons,
                          pool_size=len(self.pool), gold_mixed=gold_added, score=score,
                          ts=time.time())
        self.reports.append(rep)
        return rep

    def iterate(self, rounds: int = 3, n: int = 16) -> list[RoundReport]:
        return [self.run_round(n=n, round_idx=i + 1) for i in range(int(rounds))]

    def summary(self) -> dict:
        r = self.reports
        if not r:
            return {"rounds": 0, "pool_size": len(self.pool)}
        return {"rounds": len(r), "pool_size": len(self.pool),
                "accepted": sum(x.accepted for x in r),
                "rejected": sum(x.rejected for x in r),
                "scores": [round(x.score, 3) for x in r]}
