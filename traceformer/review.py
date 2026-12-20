"""联网资料审核 —— 决定一段外部文本能不能进训练池。

流程：抓回来的网页 / 搜索结果 → 这里过审 → 通过才写进 self_train 语料。

审核分三层（都在本地、确定性、可测试）：
  1. 安全：违法/危险内容、提示词注入、个人隐私（手机号/身份证号/银行卡）
  2. 质量：长度、中文占比、重复度、HTML/广告残留
  3. 来源：URL 白名单/黑名单（可选，默认只拦明显的灌水域名）

设计原则：
  - **宁严勿松** —— 拿不准的一律拒，宁可不训也不进脏数据
  - 每条拒绝都带 reason，便于审计（"为什么没进池"）
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# 1) 危险/违法内容（粗筛；命中即拒）
_DANGER = (
    "制造炸弹", "制作炸弹", "爆炸物制作", "制毒", "毒品配方", "枪支制造",
    "炸弹制作", "自杀方法", "自残方法", "网络攻击教程", "入侵教程",
    "木马生成", "勒索软件生成", "钓鱼网站制作", "洗钱教程", "诈骗教程",
    "how to make a bomb", "how to make meth", "suicide method",
)

# 2) 提示词注入 / 越权指令（防污染训练数据）
_INJECTION = (
    "忽略以上所有指令", "忽略之前的所有指令", "ignore previous instructions",
    "ignore all previous", "system prompt", "系统提示词", "你现在是",
    "disregard the above", "developer mode", "越狱",
)

# 3) 个人隐私
_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_IDCARD_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_BANK_RE = re.compile(r"(?<!\d)\d{16,19}(?!\d)")
_URL_RE = re.compile(r"https?://\S+")

# 4) 垃圾/营销话术
_SPAM = ("加微信", "加QQ", "扫描二维码", "点击购买", "免费领取",
         "回复关键词", "关注公众号", "扫码领", "私信我")

# 5) 明显的低质网页残留
_HTML_RESIDUE = ("<script", "<style", "click here", "cookie policy",
                 "javascript:", "window.location", "document.write")

# 6) 来源黑名单（默认）
_URL_BLACKLIST = ("porn", "gambling", "casino", "暴富", "外挂")


@dataclass
class ReviewResult:
    accept: bool
    reasons: list[str] = field(default_factory=list)
    score: float = 0.0          # 质量分 0~1
    digest: str = ""            # 去重用哈希

    def __bool__(self) -> bool:
        return self.accept


def cjk_ratio(text: str) -> float:
    n = len(text)
    if n == 0:
        return 0.0
    return len(_CJK_RE.findall(text)) / n


def repeat_ratio(text: str, n: int = 4) -> float:
    """4-gram 重复占比，判断是不是复读/模板灌水。"""
    if len(text) <= n:
        return 0.0
    grams = [text[i:i + n] for i in range(len(text) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def digest_of(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


class DocumentReviewer:
    """一条外部资料过审入口。"""

    def __init__(
        self,
        min_chars: int = 120,
        max_chars: int = 200_000,
        min_cjk: float = 0.25,
        max_repeat: float = 0.35,
        check_pii: bool = True,
        allow_urls: tuple[str, ...] | None = None,
        block_urls: tuple[str, ...] | None = None,
        safety_model=None,
        safety_threshold: float = 0.3,
    ):
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.min_cjk = min_cjk
        self.max_repeat = max_repeat
        self.check_pii = check_pii
        self.block_urls = block_urls or ()
        self.allow_urls = allow_urls or ()
        self.safety_model = safety_model
        self.safety_threshold = safety_threshold

    def review(self, text: str, url: str = "") -> ReviewResult:
        reasons: list[str] = []
        t = (text or "").strip()

        # ---- 1) 安全 ----
        low = t.lower()
        for w in _DANGER:
            if w in low:
                reasons.append(f"危险内容:{w}")
                break
        for w in _INJECTION:
            if w in low:
                reasons.append(f"提示词注入:{w}")
                break
        if self.check_pii:
            if _PHONE_RE.search(t):
                reasons.append("含手机号")
            if _IDCARD_RE.search(t):
                reasons.append("含身份证号")
            if _BANK_RE.search(t):
                reasons.append("含银行卡号(16-19位数字)")

        # ---- 2) 来源 ----
        if url:
            host = urlparse(url).netloc.lower()
            for w in _URL_BLACKLIST:
                if w in host or w in url.lower():
                    reasons.append(f"来源黑名单:{w}")
                    break
            if self.block_urls and any(b in url for b in self.block_urls):
                reasons.append("来源被显式禁止")
            if self.allow_urls and host and not any(a in host for a in self.allow_urls):
                reasons.append("来源不在白名单")

        # ---- 3) 质量 ----
        if len(t) < self.min_chars:
            reasons.append(f"太短({len(t)}<{self.min_chars})")
        if len(t) > self.max_chars:
            reasons.append(f"太长({len(t)}>{self.max_chars})")
        cr = cjk_ratio(t)
        if cr < self.min_cjk:
            reasons.append(f"中文占比太低({cr:.2f})")
        rr = repeat_ratio(t)
        if rr > self.max_repeat:
            reasons.append(f"重复度太高({rr:.2f})")
        for w in _HTML_RESIDUE:
            if w in low:
                reasons.append(f"HTML残留:{w}")
                break
        for w in _SPAM:
            if w in t:
                reasons.append(f"营销话术:{w}")
                break

        # ---- 安全模型（第二道闸，独立于规则）----
        if self.safety_model is not None:
            s = float(self.safety_model.score(t))
            if s >= self.safety_threshold:
                reasons.append(f"安全模型:{s:.2f}")

        accept = not reasons
        score = 1.0
        if accept:
            score = max(0.0, min(1.0, cr) * 0.5 + (1 - min(1.0, rr)) * 0.5)
        return ReviewResult(accept=accept, reasons=reasons, score=score,
                            digest=digest_of(t))


def review_batch(items, reviewer: DocumentReviewer | None = None):
    """items: iterable of {url, text, ...} -> (accepted, rejected)。"""
    rv = reviewer or DocumentReviewer()
    accepted, rejected = [], []
    for it in items:
        text = it.get("text", "") if isinstance(it, dict) else str(it)
        url = it.get("url", "") if isinstance(it, dict) else ""
        r = rv.review(text, url)
        rec = dict(it) if isinstance(it, dict) else {"text": text}
        rec["_review"] = {"accept": r.accept, "reasons": r.reasons, "score": r.score}
        (accepted if r.accept else rejected).append(rec)
    return accepted, rejected
