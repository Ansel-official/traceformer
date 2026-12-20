"""§1.1 输入向量化与特征抽取（零依赖、纯本地、可测试）

手稿原文：
    "输入文本首先经过 Tokenizer 处理，并实时提取 核心、keyword 和 TAG 标签。"

这一层是全系统的"入口总线"：同一个 FeatureSet 被四个下游消费——
    §1.2 意图分流（读 stats）
    §2   锁容（读 token 数 / 轮数）
    §3.3 局部密度聚焦（读 keyword_pos，作为注意力锚点）
    §5   归档（读 tags / keywords，作为入池标签）

设计约束（对应闭环清单 A2）：
    TAG 必须是**确定性**的（同一段文字永远得到同一个向量），
    否则"写进去的 TAG"和"检索时的 query"对不上，记忆环就断在这里。
    本实现用 md5 → 固定种子 → 随机正交向量，跨进程/跨机器可复现。

不做的事：不加载任何词表、不调用任何 API、不依赖 jieba。
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import torch

# --------------------------------------------------------------------------- #
# 词法层
# --------------------------------------------------------------------------- #
_SPLIT_RE = re.compile(r"[\s，。、；：！？,.;:!?\"'“”‘’（）()\[\]{}<>《》…—\-~～/\\|]+")
_SENT_RE = re.compile(r"[。！？.!?\n]+")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_STOPWORDS = frozenset(
    """
    的 了 是 在 我 有 和 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 着 没有 看 好
    自己 这 这个 那 那个 他 她 它 我们 你们 他们 但是 因为 所以 如果 然后 还是
    可以 什么 怎么 为什么 如何 已经 现在 一些 这些 那些 以及 或者 并且 而且
    the a an is are was were be been of to in on at for with and or but if then
    this that these those it its we you they he she i me my our your
    """.split()
)


def tokenize(text: str) -> list[str]:
    """极简分词：中文按字 + 相邻 bigram，英文/数字按整词。

    返回的 list 长度 ≈ 文本信息量，不做 BPE。够用且完全可复现。
    """
    words: list[str] = []
    for chunk in _SPLIT_RE.split(text):
        if not chunk:
            continue
        if _CJK_RE.search(chunk):
            chars = [c for c in chunk if not _CJK_RE.match(c) or True]
            # 单字
            words.extend(chars)
            # bigram（中文关键词大多是 2~4 字）
            words.extend(chunk[i : i + 2] for i in range(len(chunk) - 1))
        else:
            words.append(chunk.lower())
    return [w for w in words if w]


# --------------------------------------------------------------------------- #
# 提示词净化：提取用户提示词前，先把「废话」删掉（筛选分水岭）
# --------------------------------------------------------------------------- #
_FILLER_RE = re.compile(
    r"(?:嗯+|呃+|额+|啊+|哦+|哈+|嘿+|唔+|唉+|啊呀|哎|呀|嘛|呢|吧|呗|咯|喽|"
    r"那个|这个|就是|然后|其实|反正|怎么说呢|怎么说|你懂的|你知道|"
    r"对对|好好|行吧|好吧|好的|"
    r"um+|uh+|well|you know|i mean|like)"
)


def strip_fluff(text: str) -> str:
    """删掉口语废话（语气词/口头禅），返回清理后的提示词；全删空则回退原文。"""
    out = _FILLER_RE.sub("", text or "")
    out = re.sub(r"\s+", " ", out)
    out = re.sub(r"([，,。.！!？?；;：:、])\s*(?:\1\s*)+", r"\1", out)
    out = out.strip(" 　,，.。!！?？;；:：、~～…")
    return out or text


def fluff_ratio(text: str) -> float:
    """废话占比 0~1：删掉的字数 / 原字数（全是废话 → 1.0）。"""
    if not text:
        return 0.0
    cleaned = _FILLER_RE.sub("", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" 　,，.。!！?？;；:：、~～…")
    if not cleaned:
        return 1.0
    return max(0.0, 1.0 - len(cleaned) / max(1, len(text)))



def hash_vector(key: str, dim: int, salt: str = "") -> torch.Tensor:
    """确定性向量：同 key 永远得到同一个单位向量。用于 TAG 编码。"""
    h = hashlib.md5(f"{salt}:{key}".encode("utf-8")).digest()
    seed = int.from_bytes(h[:8], "little") % (2**63)
    g = torch.Generator().manual_seed(seed)
    v = torch.randn(dim, generator=g)
    return v / (v.norm() + 1e-8)


# --------------------------------------------------------------------------- #
# 特征包
# --------------------------------------------------------------------------- #
@dataclass
class FeatureSet:
    """§1.1 的唯一输出物。所有下游只读这个对象，不读原文。"""

    ids: torch.Tensor             # [T]   int64，模型输入
    words: list[str]              # [T]   与 ids 对齐的词面（用于关键词定位）
    keywords: list[str]           # [K]   关键词（按分数降序）
    keyword_pos: torch.Tensor     # [T]   bool，keyword 出现的位置（§3.3 锚点）
    core_span: tuple[int, int]    # (start, end) 核心片段
    tags: torch.Tensor            # [K, tag_dim] 每个 keyword 的 TAG
    stats: dict = field(default_factory=dict)
    clean_text: str = ""          # 去掉废话后的提示词
    fluff_ratio: float = 0.0      # 废话占比 0~1（筛选分水岭用）

    @property
    def n_tokens(self) -> int:
        return int(self.ids.numel())

    def anchor_mask(self, pad: int = 0) -> torch.Tensor:
        """给注意力用的锚点掩码 [T+pad] bool（§3.3 局部密度聚焦）。"""
        if pad <= 0:
            return self.keyword_pos
        return torch.cat([self.keyword_pos, torch.zeros(pad, dtype=torch.bool)])

    def summary_tag(self, dim: int | None = None, timestamp: int = 0) -> torch.Tensor:
        """整段内容的聚合 TAG（写记忆时用）。带时间戳，对应手稿"打上时间戳"。"""
        d = dim or self.tags.shape[-1]
        if self.tags.numel() == 0:
            return hash_vector(f"empty:{timestamp}", d, salt="sum")
        v = self.tags.mean(dim=0)
        v = v + 0.1 * hash_vector(f"ts:{timestamp}", d, salt="time")
        return v / (v.norm() + 1e-8)


# --------------------------------------------------------------------------- #
# 主体
# --------------------------------------------------------------------------- #
class RuleIngestor:
    """规则版 ingest：零参数、零依赖、确定性。

    §1.1 要求"实时提取核心/keyword/TAG"。真模型当然更好，但 PoC 阶段先用规则版
    把**接口和数据流**固定下来——后面换成一个小模型时，只要保持 FeatureSet 不变，
    下游一行都不用改。
    """

    def __init__(self, tag_dim: int = 32, top_k: int = 8, vocab_size: int = 256):
        self.tag_dim = tag_dim
        self.top_k = top_k
        self.vocab_size = vocab_size

    # -- 核心：分数最高的关键词 -------------------------------------------------
    def _score(self, words: list[str]) -> dict[str, float]:
        tf: dict[str, float] = {}
        for w in words:
            if w in _STOPWORDS or len(w) == 0:
                continue
            tf[w] = tf.get(w, 0.0) + 1.0
        if not tf:
            return {}
        out = {}
        for w, c in tf.items():
            # 词频（对数压缩）× 长度加成（中文长词更有信息量）× 位置加成在 run() 里补
            out[w] = (1.0 + c) ** 0.5 * (1.0 + 0.15 * max(0, len(w) - 1))
        return out

    def _core_span(self, text: str, scores: dict[str, float]) -> tuple[int, int]:
        """核心片段 = 关键词密度最高的那句话。"""
        spans, pos = [], 0
        for m in _SENT_RE.finditer(text):
            spans.append((pos, m.start()))
            pos = m.end()
        if pos < len(text):
            spans.append((pos, len(text)))
        if not spans:
            return (0, min(len(text), 64))
        best, best_s = spans[0], -1.0
        for s0, s1 in spans:
            seg = text[s0:s1]
            if not seg.strip():
                continue
            sc = sum(v for w, v in scores.items() if w in seg) / (len(seg) + 8) ** 0.5
            if sc > best_s:
                best, best_s = (s0, s1), sc
        return best

    # -- 词面 -> id ------------------------------------------------------------
    def _to_ids(self, words: list[str]) -> torch.Tensor:
        ids = [1 + (hash(w) % max(1, self.vocab_size - 1)) for w in words]  # 0 留给 PAD
        return torch.tensor(ids, dtype=torch.long)

    # -- 主入口 ---------------------------------------------------------------
    def run_text(self, text: str, timestamp: int = 0) -> FeatureSet:
        clean = strip_fluff(text)
        fr = fluff_ratio(text)
        words = tokenize(clean)
        if not words:
            words = ["<empty>"]
        scores = self._score(words)

        keywords = [w for w, _ in sorted(scores.items(), key=lambda kv: -kv[1])][: self.top_k]
        kw_set = set(keywords)
        keyword_pos = torch.tensor([w in kw_set for w in words], dtype=torch.bool)

        tags = (
            torch.stack([hash_vector(w, self.tag_dim, salt="kw") for w in keywords])
            if keywords
            else torch.zeros(0, self.tag_dim)
        )
        core = self._core_span(clean, scores)
        stats = {
            "n_chars": len(text),
            "n_tokens": len(words),
            "n_keywords": len(keywords),
            "core_len": core[1] - core[0],
            "keyword_ratio": float(keyword_pos.float().mean()) if words else 0.0,
            "fluff_ratio": fr,
        }
        return FeatureSet(
            ids=self._to_ids(words),
            words=words,
            keywords=keywords,
            keyword_pos=keyword_pos,
            core_span=core,
            tags=tags,
            stats=stats,
            clean_text=clean,
            fluff_ratio=fr,
        )

    def run_ids(self, ids: torch.Tensor, words: list[str] | None = None, timestamp: int = 0) -> FeatureSet:
        """当上游已经给了 token id（比如 toy 数据集）时走这里，词面用 id 代替。"""
        ids = ids.to(torch.long).flatten()
        words = words or [f"w{int(i)}" for i in ids]
        scores = self._score(words)
        keywords = [w for w, _ in sorted(scores.items(), key=lambda kv: -kv[1])][: self.top_k]
        kw_set = set(keywords)
        keyword_pos = torch.tensor([w in kw_set for w in words], dtype=torch.bool)
        tags = (
            torch.stack([hash_vector(w, self.tag_dim, salt="kw") for w in keywords])
            if keywords
            else torch.zeros(0, self.tag_dim)
        )
        return FeatureSet(
            ids=ids,
            words=words,
            keywords=keywords,
            keyword_pos=keyword_pos,
            core_span=(0, int(ids.numel())),
            tags=tags,
            stats={
                "n_chars": 0,
                "n_tokens": int(ids.numel()),
                "n_keywords": len(keywords),
                "core_len": int(ids.numel()),
                "keyword_ratio": float(keyword_pos.float().mean()) if words else 0.0,
            },
        )
