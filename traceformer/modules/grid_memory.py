"""§3 支撑层 + §5 存储层：蜂窝分层记忆池（V2）

相对 V1 的改动（都是为了对齐手稿第 B 页）：
    1. 新增 **L4 高层框架池**（手稿 2.2 / 第 A 页"L4 层级框架池 / system core"）
    2. `read()` 支持 `levels` 门控 —— 只有 §2 的 CapacityPlan 允许的池才被检索（闭环 D6）
    3. 新增 **记忆衰减**：score = sim + β·log(1+hits) − λ·log(1+age)（闭环 D7）
    4. 命中即刷新 age（LFU/LRU 混合，对应 A 页"高频关键词优先"）
    5. `tag_hint`：把 §1.1 ingest 的 TAG 混进同一个检索空间（闭环 A2 的落地点）
    6. `write(target=...)`：L2 环形缓冲 / L3、L4 空位优先 + 重要度驱逐

V1 的简化依然保留（写进代码避免自欺）：
    记忆在 d_model 隐空间、跨层共享；段末归档；写入路径 detach（段间截断 BPTT）。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import merge_heads, split_heads
from ..ingest import hash_vector

L1 = "L1"  # 局部窗口，不落池


# --------------------------------------------------------------------------- #
# 状态容器
# --------------------------------------------------------------------------- #
@dataclass
class MemoryPool:
    """单个池的批量化状态。L2 / L3 / L4 共用同一套结构。

    tags       [B, C, tag_dim]  语义检索向量（写入时已归一化）
    lex_tags   [B, C, tag_dim]  词法检索向量（段内 IDF 加权 + 哈希，§1.1 词法通道）
    tokens     [B, C, S, D]     槽位内容：S 个 d_model 隐向量
    importance [B, C]           写入时的新颖度
    hits       [B, C]           被检索命中次数（LFU）
    age        [B, C]           最近一次"被写入或被命中"的 step（LRU 的 age 会刷新）
    valid      [B, C]           bool
    """

    tags: torch.Tensor
    tokens: torch.Tensor
    importance: torch.Tensor
    hits: torch.Tensor
    age: torch.Tensor
    valid: torch.Tensor
    lex_tags: torch.Tensor | None = None
    owners: torch.Tensor | None = None   # [B,C] 该槽由第几个段写入（分析/评测用）

    @classmethod
    def empty(cls, batch: int, cap: int, cfg, device, dtype=torch.float32) -> "MemoryPool":
        return cls(
            tags=torch.zeros(batch, cap, cfg.tag_dim, device=device, dtype=dtype),
            tokens=torch.zeros(batch, cap, cfg.n_slot_tokens, cfg.d_model, device=device, dtype=dtype),
            importance=torch.zeros(batch, cap, device=device, dtype=dtype),
            hits=torch.zeros(batch, cap, device=device, dtype=dtype),
            age=torch.zeros(batch, cap, device=device, dtype=torch.long),
            valid=torch.zeros(batch, cap, device=device, dtype=torch.bool),
            lex_tags=torch.zeros(batch, cap, cfg.tag_dim, device=device, dtype=dtype),
            owners=torch.full((batch, cap), -1, device=device, dtype=torch.long),
        )

    @property
    def cap(self) -> int:
        return self.tags.shape[1]

    def detach_(self) -> "MemoryPool":
        for name in ("tags", "tokens", "importance", "hits", "age", "valid", "lex_tags"):
            t = getattr(self, name, None)
            if t is not None:
                setattr(self, name, t.detach())
        return self


@dataclass
class MemoryState:
    """整块记忆板。

    n_l2 / n_l3 / n_l4 是纯 Python 计数器（已写入多少段），
    存在的唯一理由：不要为了判断"池子满没满"而 tensor.item() 强制 GPU 同步。
    """

    l2: MemoryPool
    l3: MemoryPool
    l4: MemoryPool | None = None
    ptr2: int = 0
    step: int = 0
    n_l2: int = 0
    n_l3: int = 0
    n_l4: int = 0

    def detach_(self) -> "MemoryState":
        self.l2.detach_()
        self.l3.detach_()
        if self.l4 is not None:
            self.l4.detach_()
        return self

    def stats(self) -> dict:
        out = {
            "l2_filled": int(self.l2.valid.sum().item()),
            "l3_filled": int(self.l3.valid.sum().item()),
            "step": self.step,
        }
        if self.l4 is not None:
            out["l4_filled"] = int(self.l4.valid.sum().item())
        return out


@dataclass
class SlotPack:
    """一个待写入/待晋升的槽位。"""

    tokens: torch.Tensor   # [B,S,D]
    tag: torch.Tensor      # [B,tag_dim]
    importance: torch.Tensor  # [B]
    age: torch.Tensor      # [B]
    lex: torch.Tensor | None = None  # [B,tag_dim] §1.1 词法 TAG
    owner: torch.Tensor | None = None  # [B] 最初由哪个段写入（晋升时要带过去）


# --------------------------------------------------------------------------- #
# 主模块
# --------------------------------------------------------------------------- #
class GridMemory(nn.Module):
    """蜂窝分层记忆池：可读写、可跨段传递状态。"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        d, s = cfg.d_model, cfg.n_slot_tokens

        # 压缩器：Perceiver 式 cross-attention，把 T 个 token 压成 S 个槽 token
        self.query_tokens = nn.Parameter(torch.randn(s, d) * 0.02)   # [S, D]
        self.c_q = nn.Linear(d, d, bias=False)
        self.c_k = nn.Linear(d, d, bias=False)
        self.c_v = nn.Linear(d, d, bias=False)
        self.c_o = nn.Linear(d, d, bias=False)
        self.c_norm = nn.LayerNorm(d)

        # TAG 投影：把槽位内容投到检索空间
        self.tag_proj = nn.Linear(d, cfg.tag_dim, bias=False)        # [B,D] -> [B,tag_dim]

        # 段级池化：可学习的 attention pooling。
        # 不能用 mean-pool —— 一个 64 token 的段里只有 1~2 个 token 是真正的"查询意图"，
        # 均值会把它们稀释掉（实测：mean-pool 下检索损失根本降不下来）。
        # 读侧和写侧共用同一个 _pool()，保证 TAG 同源（闭环 A2）。
        self.q_pool = nn.Linear(d, 1, bias=False)                    # [B,T,D] -> [B,T,1]

        # §1.1 ingest TAG 的注入强度（0 = 不用外部标签，纯模型自己学）
        self.tag_hint_scale = float(getattr(cfg, "tag_hint_scale", 0.5))

        # ---- §1.1 词法通道 ----
        # 词表里每个 token 一个确定性的单位向量；段内 IDF 加权求和即为该段的词法 TAG。
        # 它不需要训练、天然能匹配"同一个 key 出现在两段里"，正好补上语义通道的冷启动。
        self.lex_weight = float(getattr(cfg, "lex_weight", 0.0))
        table = torch.stack([hash_vector(f"w{i}", cfg.tag_dim, salt="lex")
                             for i in range(cfg.vocab_size)])         # [V, tag_dim]
        self.register_buffer("lex_hash", table, persistent=False)

    # ------------------------------------------------------------------ #
    def init_state(self, batch: int, device, dtype=torch.float32, with_l4: bool = False) -> MemoryState:
        cfg = self.cfg
        return MemoryState(
            l2=MemoryPool.empty(batch, cfg.n_l2, cfg, device, dtype),
            l3=MemoryPool.empty(batch, cfg.n_l3, cfg, device, dtype),
            l4=MemoryPool.empty(batch, cfg.n_l4, cfg, device, dtype) if with_l4 else None,
        )

    # ------------------------------------------------------------------ #
    # 压缩
    # ------------------------------------------------------------------ #
    def compress(self, seg: torch.Tensor) -> torch.Tensor:
        """[B,T,D] -> [B,S,D]"""
        b = seg.shape[0]
        h = self.cfg.mem_heads
        q0 = self.c_q(self.query_tokens).unsqueeze(0).expand(b, -1, -1)   # [B,S,D]
        q = split_heads(q0, h)
        k = split_heads(self.c_k(seg), h)
        v = split_heads(self.c_v(seg), h)
        attn = torch.softmax((q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5), dim=-1)
        out = merge_heads(attn @ v)                                       # [B,S,D]
        return self.c_norm(q0 + self.c_o(out))

    def _pool(self, h: torch.Tensor) -> torch.Tensor:
        """可学习池化：[B,T,D] -> [B,D]。

        初始化为近似均值池（logits ≈ 0 → softmax 均匀），训练中可以把权重
        集中到真正承载"我要找什么"的那几个 token 上（比如查询里的 key）。
        读侧、写侧都走这一个函数 —— 这是 A2 公理的物理实现。
        """
        w = torch.softmax(self.q_pool(h).squeeze(-1), dim=1)          # [B,T]
        return (w.unsqueeze(-1) * h).sum(dim=1)                       # [B,D]

    def _idf_pack(self, seg_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """一次算出 §1.1 需要的两样东西，避免重复 scatter。

        返回:
            wt  [B,T]    每个位置的 IDF 权重（挑槽位用）
            lex [B,Dg]   该段的词法 TAG（检索用）
        """
        ids = seg_ids.long()
        b, t = ids.shape
        v = self.lex_hash.shape[0]
        cnt = torch.zeros(b, v, device=ids.device, dtype=torch.float32)
        cnt.scatter_add_(1, ids, torch.ones_like(ids, dtype=torch.float32))
        idf_v = torch.log1p(t / cnt.clamp(min=1.0)) * (cnt > 0).to(torch.float32)   # [B,V]
        wt = idf_v.gather(1, ids)                                                   # [B,T]
        w = wt / wt.sum(dim=1, keepdim=True).clamp(min=1e-6)                        # [B,T]
        tok_vec = self.lex_hash.to(ids.device)[ids]                                 # [B,T,Dg]
        lex = F.normalize((w.unsqueeze(-1) * tok_vec).sum(dim=1), dim=-1)           # [B,Dg]
        return wt, lex

    def idf_weights(self, seg_ids: torch.Tensor) -> torch.Tensor:
        """段内 IDF 权重：[B,T] -> [B,T]。越罕见的 token 权重越高。"""
        return self._idf_pack(seg_ids)[0]

    def lex_tag(self, seg_ids: torch.Tensor) -> torch.Tensor:
        """§1.1 词法 TAG：[B,T] token id -> [B,tag_dim] 单位向量。

        段内 IDF：越罕见越重要（填充词重复 8~15 次 → 权重低；key/value 只出现一次 → 权重高）。
        这不是"词袋检索"的退化实现，而是手稿 §1.1"实时提取 keyword 和 TAG"的最省算力版本：
        不需要分词器、不需要词表、不需要训练，且跨机器可复现。
        """
        return self._idf_pack(seg_ids)[1]

    def _tagspace(self, vec: torch.Tensor, tag_hint: torch.Tensor | None) -> torch.Tensor:
        """把模型学到的 tag 与 §1.1 的外部 TAG 混到同一个空间（闭环 A2）。

        vec: [B, tag_dim]（已过 tag_proj）；tag_hint: [B, tag_dim] 或 None
        """
        if tag_hint is not None and self.tag_hint_scale > 0:
            hint = F.normalize(tag_hint, dim=-1)
            vec = vec + self.tag_hint_scale * hint
        return F.normalize(vec, dim=-1)

    def _novelty(self, state: MemoryState, tag: torch.Tensor) -> torch.Tensor:
        if state.n_l2 == 0 and state.n_l3 == 0 and state.n_l4 == 0:
            return torch.ones(tag.shape[0], device=tag.device, dtype=tag.dtype)
        pools = [p for p in (state.l2, state.l3, state.l4) if p is not None]
        all_tags = torch.cat([p.tags for p in pools], dim=1)       # [B,C,Dg]
        all_valid = torch.cat([p.valid for p in pools], dim=1)     # [B,C]
        sim = (tag.unsqueeze(1) @ all_tags.transpose(1, 2)).squeeze(1)
        best = sim.masked_fill(~all_valid, -1.0).max(dim=-1).values
        return (1.0 - best.clamp(min=0.0)).clamp(0.0, 1.0)

    # ------------------------------------------------------------------ #
    # 写
    # ------------------------------------------------------------------ #
    def _push_ring(self, state: MemoryState, pack: SlotPack) -> SlotPack | None:
        """L2 环形缓冲；该位已占用时返回被顶掉的槽包。"""
        pool, i = state.l2, state.ptr2
        evicted = None
        if state.n_l2 >= pool.cap:
            evicted = SlotPack(
                tokens=pool.tokens[:, i].clone(),
                tag=pool.tags[:, i].clone(),
                importance=pool.importance[:, i].clone(),
                age=pool.age[:, i].clone(),
                lex=pool.lex_tags[:, i].clone() if pool.lex_tags is not None else None,
                owner=pool.owners[:, i].clone() if pool.owners is not None else None,
            )
        pool.tokens[:, i] = pack.tokens
        pool.tags[:, i] = pack.tag
        if pack.lex is not None and pool.lex_tags is not None:
            pool.lex_tags[:, i] = pack.lex
        pool.importance[:, i] = pack.importance
        pool.hits[:, i] = 0.0
        pool.age[:, i] = state.step
        pool.valid[:, i] = True
        if pool.owners is not None:
            pool.owners[:, i] = (state.step - 1) if pack.owner is None else pack.owner
        state.ptr2 = (i + 1) % pool.cap
        state.n_l2 += 1
        return evicted

    def _push_free(self, pool: MemoryPool, pack: SlotPack, step: int) -> None:
        """空位优先；满了按 importance − 0.01·age 驱逐。"""
        b = pack.tokens.shape[0]
        bidx = torch.arange(b, device=pool.tags.device)
        full = bool(pool.valid.all())
        if full:
            age = (step - pool.age).to(pool.importance.dtype)
            idx = (pool.importance - 0.01 * age).argmin(dim=-1)      # [B]
        else:
            idx = (~pool.valid).float().argmax(dim=-1)               # [B]
        pool.tokens[bidx, idx] = pack.tokens
        pool.tags[bidx, idx] = pack.tag
        if pack.lex is not None and pool.lex_tags is not None:
            pool.lex_tags[bidx, idx] = pack.lex
        pool.importance[bidx, idx] = pack.importance
        pool.hits[bidx, idx] = 0.0
        pool.age[bidx, idx] = step
        pool.valid[bidx, idx] = True
        if pool.owners is not None:
            # 晋升进 L3 的槽要保留**原来的** owner，不能记成晋升时刻的步数
            pool.owners[bidx, idx] = (step - 1) if pack.owner is None else pack.owner

    @torch.no_grad()
    def write(
        self,
        state: MemoryState,
        hidden_seg: torch.Tensor,
        tag_hint: torch.Tensor | None = None,
        target: str = "L2",
        tag_source: torch.Tensor | None = None,
        seg_ids: torch.Tensor | None = None,
        slot_source: torch.Tensor | None = None,
        owner: torch.Tensor | None = None,
        allow_l3: bool = True,
    ) -> MemoryState:
        """归档。

        hidden_seg: [B,T,D]  （内部 detach）—— 用来压缩成"内容槽"
        tag_hint:   [B,tag_dim] 来自 §1.1 的 TAG，与模型 tag 同空间混合
        target:     "L2"（段末）/ "L3"（长期）/ "L4"（框架，由 Archiver 调用）
        tag_source: [B,T,D] 可选，专门用来算 TAG 的表示。

        为什么要有 tag_source：读侧的 query 是"本段经过第 0 层之后"的表示，
        如果写侧用"本段经过全部层+LayerNorm 之后"的表示算 TAG，
        两边分布差得太远，线性投影对不齐 —— 实测检索损失怎么练都不降。
        把写侧的 TAG 也换成同一个位置（第 0 层之后）的表示，两边同分布，才学得动。
        """
        state.step += 1
        seg = hidden_seg.detach()
        src = seg if tag_source is None else tag_source.detach()
        # 槽内容：有 §1.1 的 IDF 权重时，直接挑"最罕见的 S 个 token"的真实隐状态，
        # 而不是让一个**冻住的** Perceiver 去压缩。
        # 为什么：Perceiver 在 no_grad 下永远拿不到梯度（截断 BPTT 的副作用），
        # 它输出的槽内容等于一个固定随机投影，模型训练几步就学会"别理记忆"
        # （实测：带记忆/不带记忆的 loss 差 0.0001）。挑 IDF 最高的 token 则保证
        # key/value 这类罕见内容一定被搬进槽里 —— 这正是手稿 §1.1 "先打标签再存" 的本意。
        if seg_ids is not None:
            wt, lex = self._idf_pack(seg_ids)      # 一次算完，挑槽位和词法 TAG 共用
        else:
            wt, lex = None, None

        if seg_ids is not None and getattr(self.cfg, "idf_slots", True):
            s = min(self.cfg.n_slot_tokens, wt.shape[1])
            idx = wt.topk(s, dim=1).indices                            # [B,S]
            src_slot = seg if slot_source is None else slot_source.detach()
            slot = src_slot.gather(1, idx.unsqueeze(-1).expand(-1, -1, src_slot.shape[-1]))  # [B,S,D]
        else:
            slot = self.compress(seg)                                 # [B,S,D]
        tag = self._tagspace(self.tag_proj(self._pool(src)), tag_hint)   # [B,tag_dim]
        imp = self._novelty(state, tag)
        pack = SlotPack(
            tokens=slot,
            tag=tag,
            importance=imp,
            age=torch.full((slot.shape[0],), state.step, device=slot.device, dtype=torch.long),
            lex=lex if (lex is not None and self.lex_weight > 0) else None,
            owner=owner,
        )
        if target == "L4":
            if state.l4 is None:
                raise ValueError("state 没有 L4 池，请用 init_state(with_l4=True)")
            self._push_free(state.l4, pack, state.step)
            state.n_l4 += 1
        elif target == "L3":
            self._push_free(state.l3, pack, state.step)
            state.n_l3 += 1
        else:
            evicted = self._push_ring(state, pack)
            if evicted is not None and allow_l3:
                self._push_free(state.l3, evicted, state.step)           # L2 -> L3 晋升
                state.n_l3 += 1
        return state

    # ------------------------------------------------------------------ #
    # 记忆压缩：把池里的槽按 factor 个合成 1 个（省容量 / 保留要点）
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def compress_state(self, state: MemoryState, target: str = "L3",
                       factor: int = 2) -> int:
        """把一个池里相邻的槽按 `factor` 个合成 1 个。

        - tokens / tags / lex_tags：组内平均（tags 归一化）
        - importance：取最大；hits：求和；age：取最大（最近一次）
        - 槽数变为 ceil(n / factor)，valid 重排；返回被压掉的有效槽数
        """
        pool = {"L2": state.l2, "L3": state.l3, "L4": state.l4}.get(target)
        if pool is None:
            return 0
        factor = max(2, int(factor))
        b, _cap = pool.valid.shape
        removed = 0
        for bi in range(b):
            idx = pool.valid[bi].nonzero(as_tuple=False).flatten()
            n = int(idx.numel())
            if n == 0:
                continue
            n_new = (n + factor - 1) // factor
            toks = pool.tokens[bi, idx]
            tags = pool.tags[bi, idx]
            lex = pool.lex_tags[bi, idx] if pool.lex_tags is not None else None
            imp = pool.importance[bi, idx]
            hits = pool.hits[bi, idx]
            age = pool.age[bi, idx]
            own = pool.owners[bi, idx] if pool.owners is not None else None
            new_t = pool.tokens.new_zeros(n_new, *toks.shape[1:])
            new_tag = pool.tags.new_zeros(n_new, tags.shape[-1])
            new_lex = pool.lex_tags.new_zeros(n_new, tags.shape[-1]) if lex is not None else None
            new_imp = pool.importance.new_zeros(n_new)
            new_hits = pool.hits.new_zeros(n_new)
            new_age = pool.age.new_zeros(n_new)
            new_own = pool.owners.new_full((n_new,), -1) if own is not None else None
            for g in range(n_new):
                sl = slice(g * factor, min((g + 1) * factor, n))
                new_t[g] = toks[sl].mean(0)
                new_tag[g] = F.normalize(tags[sl].mean(0), dim=-1)
                if new_lex is not None:
                    new_lex[g] = F.normalize(lex[sl].mean(0), dim=-1)
                new_imp[g] = imp[sl].max()
                new_hits[g] = hits[sl].sum()
                new_age[g] = age[sl].max()
                if new_own is not None:
                    new_own[g] = own[sl][0]
            pool.tokens[bi, :n_new] = new_t
            pool.tags[bi, :n_new] = new_tag
            if new_lex is not None:
                pool.lex_tags[bi, :n_new] = new_lex
            pool.importance[bi, :n_new] = new_imp
            pool.hits[bi, :n_new] = new_hits
            pool.age[bi, :n_new] = new_age
            if new_own is not None:
                pool.owners[bi, :n_new] = new_own
            pool.valid[bi, :] = False
            pool.valid[bi, :n_new] = True
            removed += n - n_new
        # 同步计数器（读侧用 n_* 判断池是否为空）
        filled = int(pool.valid.sum().item()) if b == 1 else int(pool.valid.any(dim=0).sum().item())
        if target == "L2":
            state.n_l2 = min(state.n_l2, filled) if state.n_l2 else filled
        elif target == "L3":
            state.n_l3 = min(state.n_l3, filled) if state.n_l3 else filled
        else:
            state.n_l4 = min(state.n_l4, filled) if state.n_l4 else filled
        return removed

    # ------------------------------------------------------------------ #
    # 读
    # ------------------------------------------------------------------ #
    def _active_pools(self, state: MemoryState, levels) -> list[tuple[str, MemoryPool, int]]:
        """只返回本轮允许读、且确实写过东西的池。"""
        cand = [("L2", state.l2, state.n_l2), ("L3", state.l3, state.n_l3)]
        if state.l4 is not None:
            cand.append(("L4", state.l4, state.n_l4))
        if levels is not None:
            allowed = set(levels)
            cand = [c for c in cand if c[0] in allowed]
        return [c for c in cand if c[2] > 0]

    def read(
        self,
        state: MemoryState,
        hidden_seg: torch.Tensor,
        stats: bool = False,
        levels=None,
        tag_hint: torch.Tensor | None = None,
        return_scores: bool = False,
        seg_ids: torch.Tensor | None = None,
    ):
        """段首检索。

        hidden_seg: [B,T,D]
        levels:     允许检索的层，如 ("L1","L2")；None = 全部
        tag_hint:   [B,tag_dim] 来自 §1.1，与写侧同一个 _tagspace
        return_scores: 把最终打分 [B, ΣC] 塞进 info["scores"]（训练检索器时要用）
        返回: (mem [B,M,D] | None, mem_mask [B,M] | None, info)
        """
        cfg = self.cfg
        b = hidden_seg.shape[0]
        info = {"l2_hit": 0.0, "retrieved": 0, "pools": []}

        pools = self._active_pools(state, levels)
        if not pools:
            if return_scores:
                info["scores"] = None
                info["slot_pool"] = []
            return None, None, info

        # 段级 router（模型学到的部分 + §1.1 的 TAG）
        qvec = self._tagspace(self.tag_proj(self._pool(hidden_seg)), tag_hint)  # [B,tag_dim]

        sims: list[torch.Tensor] = []
        for name, pool, _n in pools:
            # ⚠️ clone 是必须的：检索损失让 scores 进了计算图，autograd 会保存 tags 用于
            # 反传；而段末写入会 in-place 改 tags，版本号一变 backward 就炸。
            # tags 本身永远是 no_grad 产物，detach+clone 不影响任何梯度。
            tag_matrix = pool.tags.detach().clone()                      # [B,C,Dg]
            s = torch.bmm(qvec.unsqueeze(1), tag_matrix.transpose(1, 2)).squeeze(1)  # [B,C]
            s = s.masked_fill(~pool.valid, -1.0)

            # §1.1 词法通道：段内 IDF 哈希 TAG 的余弦相似度。
            # 它不需要训练就能匹配"同一个 token 出现在两段里"，
            # 正好补上语义通道的冷启动（实测：纯语义通道 ret_loss 停在 ln N）。
            if seg_ids is not None and self.lex_weight > 0 and pool.lex_tags is not None:
                q_lex = self.lex_tag(seg_ids)                            # [B,Dg]
                lex_mat = pool.lex_tags.detach().clone()                 # [B,C,Dg]
                lex_sim = torch.bmm(q_lex.unsqueeze(1), lex_mat.transpose(1, 2)).squeeze(1)
                s = s + self.lex_weight * lex_sim

            # §5 衰减（闭环 D7）：越老越吃亏，越常被检索越占便宜
            # 整个 bonus 放在 no_grad 里算，避免它和后面的 in-place 更新纠缠
            with torch.no_grad():
                age = (state.step - pool.age).clamp(min=0).to(s.dtype)   # [B,C]
                bonus = cfg.hit_bonus * torch.log1p(pool.hits) - cfg.decay_lambda * torch.log1p(age)
            s = s + bonus
            sims.append(s)

        # §2 的 L2 命中判定：命中就锁死更高层（手稿"L1 can't find -> L2 -> L3"）
        names = [p[0] for p in pools]
        if "L2" in names and len(pools) > 1:
            s2 = sims[names.index("L2")]
            p2 = torch.softmax(s2 / cfg.gate_tau, dim=-1)
            hit = p2.max(dim=-1).values >= cfg.l2_gate
            if stats:
                info["l2_hit"] = float(hit.float().mean().item())
            if cfg.hierarchical:
                for i, nm in enumerate(names):
                    if nm != "L2":
                        sims[i] = sims[i].masked_fill(hit.unsqueeze(-1), -1e4)

        scores = torch.cat(sims, dim=-1)                                 # [B, ΣC]
        valid_cat = torch.cat([p[1].valid for p in pools], dim=1)
        scores = scores.masked_fill(~valid_cat, -1e4)
        info["pools"] = names

        # ★ recency 机制：最近 recency_slots 个写入的槽必定入选（长上下文里“上一段”永远有用）
        rs = int(getattr(cfg, "recency_slots", 0) or 0)
        if rs > 0 and scores.shape[-1] > 0:
            ages = torch.cat([p[1].age for p in pools], dim=1).float()   # [B, sum C]
            ages = ages.masked_fill(~valid_cat, -1e9)
            rs = min(rs, scores.shape[-1])
            idx = ages.topk(rs, dim=-1).indices
            ok = torch.gather(valid_cat.float(), 1, idx) > 0
            boost = torch.zeros_like(scores)
            boost.scatter_(1, idx, ok.float())
            scores = scores.masked_fill(boost > 0, 1e3)
        if return_scores:
            # 训练检索器时，这里就是"路由 logits"。位置 i 对应第 i 个槽，
            # 在本项目的用法里（n_l2 >= 段数，不发生环形覆盖）槽号 == 段号。
            info["scores"] = scores
            info["n_slots"] = scores.shape[-1]
            info["owner"] = (
                torch.cat([p[1].owners for p in pools], dim=1)
                if pools[0][1].owners is not None else None
            )

        k = min(cfg.mem_topk, scores.shape[-1])
        top = scores.topk(k, dim=-1)                                     # [B,k]
        slot_tokens = torch.cat([p[1].tokens for p in pools], dim=1)     # [B,ΣC,S,D]
        bb, _, ss, dd = slot_tokens.shape
        gather_idx = top.indices.view(bb, k, 1, 1).expand(bb, k, ss, dd)
        mem = slot_tokens.gather(1, gather_idx).reshape(bb, k * ss, dd)  # [B,k*S,D]
        slot_ok = top.values > -1e3
        mem_mask = slot_ok.view(bb, k, 1).expand(bb, k, ss).reshape(bb, k * ss)
        if stats:
            info["retrieved"] = int(slot_ok.sum().item())

        # 命中计数 + age 刷新（高频记忆保持"年轻"）
        with torch.no_grad():
            inc = torch.zeros_like(scores)
            inc.scatter_(1, top.indices, 1.0)
            off = 0
            for i, (name, pool, _n) in enumerate(pools):
                w = inc[:, off : off + pool.cap]
                pool.hits += w
                if cfg.refresh_on_hit:
                    age_new = torch.full_like(pool.age, state.step)
                    pool.age = torch.where(w.bool(), age_new, pool.age)
                off += pool.cap

        return mem, mem_mask, info
