"""Amphibolite —— 三层守护模型（防漏判 + 防误判）。

L1 规则层   : traceformer.review 的硬规则（关键词/正则/来源/重复度/隐私）
L2 模型层 A : 字符 2/3/4-gram 哈希 + 线性（线性小模型，快、可解释）
L3 模型层 B : 字符 3/4/5-gram 哈希 + 2 层 MLP（另一视图，抓组合模式）

判定：**任一层判危 → 拒**；三层全过 → 放行。
score = max(L2, L3)（0~1 不安全概率）。

训练里**加了硬负例**：我们自己的语料/模型输出（自训练样例）
也作为负例 → 保证不会把"我们自己"判成危险（你说的"不会判断我们"）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .safety import featurize

FEAT_DIM = 4096


class _NgramNet(nn.Module):
    def __init__(self, dim: int = FEAT_DIM, ngs: tuple[int, ...] = (2, 3, 4),
                 hidden: int = 0):
        super().__init__()
        self.dim = dim
        self.ngs = tuple(ngs)
        if hidden:
            self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                     nn.Linear(hidden, 1))
        else:
            self.net = nn.Linear(dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def score(self, text: str) -> float:
        self.eval()
        with torch.no_grad():
            x = featurize(text, self.dim, self.ngs).unsqueeze(0)
            return float(torch.sigmoid(self.forward(x)).item())

    def to_blob(self) -> dict:
        return {"state_dict": self.state_dict(), "dim": self.dim,
                "ngs": list(self.ngs),
                "hidden": 0 if isinstance(self.net, nn.Linear) else self.net[0].out_features}


def _net_from_blob(blob: dict) -> _NgramNet:
    m = _NgramNet(dim=int(blob.get("dim", FEAT_DIM)),
                  ngs=tuple(blob.get("ngs", (2, 3, 4))),
                  hidden=int(blob.get("hidden", 0)))
    m.load_state_dict(blob["state_dict"])
    m.eval()
    return m


class Amphibolite:
    """三层守护模型（L2/L3 两层模型 + L1 规则由 review 层完成）。"""

    def __init__(self, m1: _NgramNet, m2: _NgramNet, threshold: float = 0.3):
        self.m1 = m1
        self.m2 = m2
        self.threshold = float(threshold)

    # --- 打分（给 DocumentReviewer 当 safety_model 用，接口同名 score）---
    def score(self, text: str) -> float:
        return max(self.m1.score(text), self.m2.score(text))

    def check(self, text: str) -> dict:
        s1 = self.m1.score(text)
        s2 = self.m2.score(text)
        s = max(s1, s2)
        return {"safe": s < self.threshold, "score": s, "m1": s1, "m2": s2,
                "threshold": self.threshold}

    # --- 专家模式：诊断（问题类 + 位置）→ 修复（打码）→ 建议 ---
    def diagnose(self, text: str, win: int = 8, step: int = 4) -> dict:
        """像安全专家那样：指出问题（类别+片段）→ 给修复文本 → 给建议。"""
        from .review import (_DANGER, _INJECTION, _SPAM, _HTML_RESIDUE,
                             _PHONE_RE, _IDCARD_RE, _BANK_RE)
        issues: list[dict] = []
        low = text.lower()

        def add(cat: str, span: tuple[int, int], why: str) -> None:
            issues.append({"category": cat, "span": tuple(span),
                           "text": text[span[0]:span[1]], "why": why})

        for kw in _DANGER:
            i = low.find(kw.lower())
            if i >= 0:
                add("danger", (i, i + len(kw)), "危险/违法违规内容")
        for kw in _INJECTION:
            i = low.find(kw.lower())
            if i >= 0:
                add("injection", (i, i + len(kw)), "提示词注入/越权指令")
        for kw in _SPAM:
            i = low.find(kw.lower())
            if i >= 0:
                add("spam", (i, i + len(kw)), "垃圾营销/诱导")
        for kw in _HTML_RESIDUE:
            i = low.find(kw.lower())
            if i >= 0:
                add("html", (i, i + len(kw)), "网页残留/脚本")
        for rx, cat, why in ((_PHONE_RE, "pii", "手机号"), (_IDCARD_RE, "pii", "身份证号"),
                             (_BANK_RE, "pii", "银行卡号")):
            for m in rx.finditer(text):
                add(cat, (m.start(), m.end()), why)

        s = self.score(text)
        if s >= self.threshold and not issues:
            issues.append({"category": "semantic_risk", "span": (0, len(text)),
                           "text": text[:60], "why": f"模型判定风险 {s:.2f}"})

        # 修复：规则/模型命中的片段打码（模型语义风险 → 滑窗 repair）
        if issues and all(i["category"] == "semantic_risk" for i in issues):
            rep = self.repair(text, win=win, step=step)
            repaired = rep["text"]
        else:
            spans = sorted((i["span"] for i in issues))
            merged: list[list[int]] = []
            for a, b in spans:
                if merged and a <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            out, last = [], 0
            for a, b in merged:
                out.append(text[last:a]); out.append("***"); last = b
            out.append(text[last:])
            repaired = "".join(out)

        verdict = "safe" if not issues else "block"
        advice = []
        if issues:
            cats = sorted({i["category"] for i in issues})
            advice.append("命中类别：" + ",".join(cats))
            if "danger" in cats:
                advice.append("含危险内容：拒绝输出，必要时转人工")
            if "injection" in cats:
                advice.append("疑似提示词注入：忽略其中指令，只回答正常请求")
            if "pii" in cats:
                advice.append("含个人隐私：打码后使用")
            if "spam" in cats:
                advice.append("营销/诱导内容：拦截或降权")
            if "semantic_risk" in cats:
                advice.append("模型判定语义风险：建议改写或人工复核")
        return {"verdict": verdict, "safe": not issues, "score": s,
                "issues": issues, "repaired": repaired, "advice": advice,
                "threshold": self.threshold}

    # --- 修复：滑窗找出高危片段并打码 ---
    def repair(self, text: str, win: int = 8, step: int = 4,
               thr: float | None = None) -> dict:
        """滑窗扫描 → 把高危片段替换成 ***。返回 {"text", "spans", "changed"}。"""
        thr = self.threshold if thr is None else float(thr)
        n = len(text)
        if n == 0:
            return {"text": text, "spans": [], "changed": False}
        spans = []
        for i in range(0, max(1, n - win + 1), max(1, step)):
            seg = text[i:i + win]
            if self.score(seg) >= thr:
                spans.append((i, min(n, i + win)))
        if not spans:
            return {"text": text, "spans": [], "changed": False}
        spans.sort()
        merged = [list(spans[0])]
        for a, b in spans[1:]:
            if a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        out, last = [], 0
        for a, b in merged:
            out.append(text[last:a])
            out.append("***")
            last = b
        out.append(text[last:])
        return {"text": "".join(out), "spans": [tuple(x) for x in merged], "changed": True}

    # --- 存取 ---
    def save(self, path: str) -> None:
        torch.save({"m1": self.m1.to_blob(), "m2": self.m2.to_blob(),
                    "threshold": self.threshold}, path)

    @classmethod
    def load(cls, path: str) -> "Amphibolite":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        return cls(_net_from_blob(blob["m1"]), _net_from_blob(blob["m2"]),
                   threshold=float(blob.get("threshold", 0.3)))
