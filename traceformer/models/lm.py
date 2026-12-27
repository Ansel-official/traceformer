"""两个微型 LM：同一副骨架，只换中间的 block。

    TinyStandardLM   : 全量因果注意力（对照组）
    TinyTraceformerLM: 稀疏聚焦注意力 + Grid Memory（实验组）

两者词表、层数、宽度、FFN、位置编码全部一致，
唯一差别是"注意力的输入范围"，所以参数量/耗时/显存可以直接对比。
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.grid_memory import GridMemory
from ..modules.grid_memory_layer import GridMemoryLayer
from ..modules.transformer_layer import TransformerLayer


class _LMBase(nn.Module):
    """共享骨架：token embedding + 位置 embedding + 反投影（权重绑定）。"""

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)          # [B,N] -> [B,N,D]
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)         # [N]   -> [N,D]
        self.norm_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)  # [B,N,D] -> [B,N,V]
        self.lm_head.weight = self.tok_emb.weight                         # 权重绑定，省 1/3 参数

        # GPT-2 式小初始化：绑定的词表/反投影必须小，
        # 否则 t=0 时 logits 会在 ±40 量级，初始 loss 直接飙到 80+（实测踩过）
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def _embed(self, idx: torch.Tensor, pos_start: int = 0) -> torch.Tensor:
        b, n = idx.shape
        pos = torch.arange(pos_start, pos_start + n, device=idx.device)   # [N]
        return self.tok_emb(idx) + self.pos_emb(pos).unsqueeze(0)         # [B,N,D]

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class TinyStandardLM(_LMBase):
    """基线：标准全量注意力 LM。

    输入:  idx [B, N]  （int64 token id）
    输出:  logits [B, N, V]
    复杂度: 注意力 O(N^2) 时间 + O(N^2) 显存（eager 实现下）
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = nn.ModuleList([TransformerLayer(cfg) for _ in range(cfg.n_layers)])

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, n = idx.shape
        assert n <= self.cfg.max_seq_len, f"序列长度 {n} 超过 max_seq_len {self.cfg.max_seq_len}"
        x = self._embed(idx)                                  # [B,N,D]
        for blk in self.blocks:
            x = blk(x)                                        # [B,N,D]
        return self.lm_head(self.norm_f(x))                   # [B,N,V]


class TinyTraceformerLM(_LMBase):
    """实验组：Grid Memory + 稀疏聚焦注意力。

    输入:  idx [B, N]
    输出:  logits [B, N, V]（和基线完全同形状，可直接换掉）
    复杂度: 每段 O(T*(T+M))，总 O(N*T + N*M)，与 N 近似线性
    """

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = nn.ModuleList([GridMemoryLayer(cfg) for _ in range(cfg.n_layers)])
        _cyc = tuple(getattr(cfg, "conv_dilation_cycle", ()) or ())
        if _cyc:
            for _i, _blk in enumerate(self.blocks):
                if getattr(_blk, "conv", None) is not None:
                    _blk.conv.set_dilation(int(_cyc[_i % len(_cyc)]))
        self.memory = GridMemory(cfg)                         # 全模型共享一块记忆板

    def forward(self, idx: torch.Tensor, collect_stats: bool = False, levels=None,
                return_routing: bool = False, state=None, return_state: bool = False,
                return_hidden: bool = False):
        """levels: 允许检索的记忆层（由 §2 的 CapacityPlan 下发）；None = 全部。

        return_routing=True 时额外返回每个段的**路由打分**，用于训练检索器：
            routing["scores"]: list of [B, C] 或 None（C = 记忆槽总数）
            routing["n_segments"]: int
        训练 TAG 编码器靠的就是这个 —— 没有它，tag_proj 拿不到任何梯度。
        """
        cfg = self.cfg
        b, n = idx.shape
        t = cfg.segment_len

        # 不足一个 segment 时右侧补 PAD，算完再切回来（保证任意长度都能跑）
        pad = (-n) % t
        if pad:
            idx = F.pad(idx, (0, pad), value=0)
        total = idx.shape[1]

        # 记忆板：可以传进来（跨会话续接），也可以新建
        if state is None:
            state = self.memory.init_state(
                b, idx.device,
                with_l4=cfg.l4_closeout or cfg.episode_segments > 0,
            )
        outs: list[torch.Tensor] = []
        hits: list[float] = []
        route: list = []
        owners: list = []
        ep_h: list[torch.Tensor] = []
        ep_i: list[torch.Tensor] = []
        ep_count = 0

        # 两层及以上：第 0 层只做 L1 自注意力，先把"本段在说什么"读明白，
        #              再用这个表示去检索（见下方注释）。
        # 只有一层：退回"先检索再算"的简单路径，保证模型对层数不敏感。
        if len(self.blocks) >= 2:
            first, rest = self.blocks[0], list(self.blocks)[1:]
        else:
            first, rest = None, list(self.blocks)

        for s in range(0, total, t):
            seg = idx[:, s : s + t]                            # [B,T]   L1 处理池
            x = self._embed(seg, pos_start=0)                  # [B,T,D] 位置在段内从 0 开始

            # §3.3 局部密度聚焦（anchor_topk>0 时生效）：IDF 最高的 k 个位置作锚点
            anchor_mask = None
            if getattr(cfg, "anchor_topk", 0) > 0:
                wt = self.memory.idf_weights(seg)              # [B,T]
                kk = min(int(cfg.anchor_topk), wt.shape[1])
                top_idx = wt.topk(kk, dim=1).indices
                anchor_mask = torch.zeros_like(wt, dtype=torch.bool)
                anchor_mask.scatter_(1, top_idx, True)

            # 第 0 层只在本段内做自注意力（L1 稠密）：先把"这一段在说什么"读明白。
            # 没有这一步，检索 query 就只能从原始 embedding 里做均值 ——
            # 一个 64 token 的段里 60 个是填充词，信号会被稀释到学不动。
            if first is not None:
                x = first(x, None, None, anchor_mask)
            entry = x.detach()                                 # 段级表示：读写两侧共用

            # 段首：用"已经读明白的段表示"去记忆板捞 top-k 槽位
            # §2 的 plan.levels 在这里生效 —— 没被唤醒的层根本不会被检索（闭环 D6）
            if getattr(self, "memory_off", False):
                mem, mem_mask, info = None, None, {"l2_hit": 0.0}
            else:
                mem, mem_mask, info = self.memory.read(
                    state, entry, stats=collect_stats, levels=levels,
                    return_scores=return_routing, seg_ids=seg,
                )
            if return_routing:
                route.append(info.get("scores"))
                owners.append(info.get("owner"))
            if collect_stats:
                hits.append(info["l2_hit"])

            for blk in rest:
                x = blk(x, mem, mem_mask, anchor_mask)         # [B,T,D]
            x = self.norm_f(x)
            outs.append(x)

            # 段末：把本段压成一个槽位归档进 L2（满了自动晋升 L3）
            # - 内容槽：用 §1.1 的 IDF 权重挑出最罕见的 token，存它们的**原始 embedding**
            #   （不是深层隐状态，也不是冻住的 Perceiver 压缩）。这样"记忆里就是那个词本身"，
            #   与权重绑定的 lm_head 天然对齐 —— 直接解决了"记忆分支一开始没用→被学掉"的死锁。
            # - TAG：用 entry（与读侧同分布，才学得动）
            if not getattr(self, "memory_off", False):
                self.memory.write(state, x, tag_source=entry, seg_ids=seg,
                                  slot_source=self.tok_emb(seg),
                                  owner=torch.full((b,), s // t, device=idx.device, dtype=torch.long),
                                  allow_l3=(levels is None or "L3" in tuple(levels)))

            # §5.2 分层沉淀：每 episode_segments 个段归并成一个**框架**写进 L4。
            # 框架的粒度和 L2 不同 —— L2 是"这一段说了什么"，L4 是"这个任务块说到哪了"。
            if cfg.episode_segments > 0:
                ep_h.append(x)
                ep_i.append(seg)
                if len(ep_h) >= cfg.episode_segments:
                    cat_ids = torch.cat(ep_i, dim=1)
                    self.memory.write(
                        state, torch.cat(ep_h, dim=1), target="L4", seg_ids=cat_ids,
                        tag_source=torch.cat(ep_h, dim=1),
                        slot_source=self.tok_emb(cat_ids),
                        # 用 +100 偏移和 L2 的段号区分开，评测时才不会搞混
                        owner=torch.full((b,), 100 + ep_count, device=idx.device, dtype=torch.long),
                    )
                    ep_h, ep_i = [], []
                    ep_count += 1

        # 会话结束：把整段会话归并成**一个** L4 框架（注入次数极少，符合手稿）
        if cfg.l4_closeout and state.l4 is not None:
            cat_ids = idx[:, :n]                                # [B,N]
            cat_h = torch.cat(outs, dim=1)[:, :n]               # [B,N,D]
            self.memory.write(state, cat_h, target="L4", seg_ids=cat_ids,
                              tag_source=cat_h, slot_source=self.tok_emb(cat_ids),
                              owner=torch.full((b,), 100, device=idx.device, dtype=torch.long))

        h = torch.cat(outs, dim=1)[:, :n]                      # [B,N,D]
        logits = self.lm_head(h)                               # [B,N,V]
        if collect_stats:
            self.last_stats = {
                "segments": total // t,
                "l2_hit": sum(hits) / max(len(hits), 1),
                **state.stats(),
            }
        if return_hidden and return_routing:
            routing = {"scores": route, "n_segments": total // t, "owners": owners}
            return logits, h, routing
        if return_hidden:
            return logits, h
        if return_routing:
            routing = {"scores": route, "n_segments": total // t, "owners": owners}
            return (logits, routing, state) if return_state else (logits, routing)
        return (logits, state) if return_state else logits
