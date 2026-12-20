"""GridOnlyLM：**完全没有注意力**的语言模型。

它只由三样东西组成：
    1. 因果深度卷积   —— 段内的局部混合（不是注意力）
    2. Grid Memory    —— 跨段的信息通路（唯一的长程机制）
    3. SwiGLU         —— 前馈

设计动机（docs/19）：在带注意力的模型里，记忆被实测为 0 贡献 ——
模型总能靠注意力绕开它。那就把注意力拿掉，**逼它必须用记忆**。
所以这个模型既是"没有 transformer 的推理框架"，也是一次对照实验。

对外接口：
    GridOnlyLM(cfg)
    .forward(idx)                     -> logits [B,N,V]（训练用，整段循环）
    .generate(idx, max_new_tokens)    -> [B, N+new]   （推理用，逐 token）
    .init_state(batch, device)        -> MemoryState  （会话记忆，可跨调用复用）
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..modules.grid_memory import GridMemory
from ..modules.noattn import GridOnlyBlock
from .lm import _LMBase


class GridOnlyLM(_LMBase):
    """无注意力 LM。词表/位置/反投影和基线共用同一副骨架，方便直接对比。"""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.blocks = torch.nn.ModuleList([GridOnlyBlock(cfg) for _ in range(cfg.n_layers)])
        _cyc = tuple(getattr(cfg, "conv_dilation_cycle", ()) or ())
        if _cyc:
            for _i, _blk in enumerate(self.blocks):
                _blk.conv.set_dilation(int(_cyc[_i % len(_cyc)]))
        self.memory = GridMemory(cfg)      # 全模型共享一块记忆板

    # ---------------- 内部：最近 K 段的槽 ----------------
    def _recent(self, state, k: int):
        """无条件取出最近写入的 k 个段（环形缓冲里倒着数）。

        为什么需要它：纯 TAG 相似度检索经常捞回很久以前的段，
        而"上一段刚说完的话"反而排不进 top-k。加一条 recency 通路，
        记忆才真的有可能被用起来（docs/20）。
        """
        if k <= 0 or state.n_l2 <= 0:
            return None, None
        pool = state.l2
        cap = pool.cap
        k = min(k, int(state.n_l2), cap)
        idx = [(state.ptr2 - 1 - i) % cap for i in range(k)]
        toks = pool.tokens[:, idx]            # [B,k,S,D]
        valid = pool.valid[:, idx]            # [B,k]
        b, kk, s, d = toks.shape
        return toks.reshape(b, kk * s, d), valid.repeat_interleave(s, dim=1)

    # ---------------- 内部：跑一个段 ----------------
    def _chunk(self, seg: torch.Tensor, state, write: bool,
               levels=None, query_pos: torch.Tensor | None = None):
        """跑一个 segment（位置从 0 开始，与训练时一致）。

        seg: [B,T]  ->  (logits [B,T,V], hidden [B,T,D])

        levels     : §2 下发，本轮允许读的记忆层（None=全部，()=一层都不读）
        query_pos  : §3.3 局部密度聚焦 —— 只用这些位置的隐状态当检索 query。
                     None 时退化成"整段池化"。
        """
        x = self._embed(seg, pos_start=0)          # [B,T,D]
        # 第 0 层没有记忆可查：先把"这一段在说什么"读出来，再去检索
        x = self.blocks[0](x)                      # [B,T,D]
        entry = x.detach() if not torch.is_grad_enabled() else x

        # §3.3：query 只从 keyword 锚点上取，而不是全段平均 —— 密度是分配出来的
        if query_pos is not None and query_pos.numel() > 0:
            idx = query_pos.to(x.device).long()
            idx = idx[(idx >= 0) & (idx < x.shape[1])]      # 越界保护：锚点索引可能来自别的分词器
            q = x[:, idx].mean(dim=1, keepdim=True).expand(-1, x.shape[1], -1) \
                if idx.numel() > 0 else entry
        else:
            q = entry

        if getattr(self, "memory_off", False):
            mem, mem_mask = None, None
        else:
            mem, mem_mask, _ = self.memory.read(state, q, levels=levels, seg_ids=seg)

            rec, rec_mask = self._recent(state, self.cfg.recency_slots)
            if rec is not None:
                if mem is None:
                    mem, mem_mask = rec, rec_mask
                else:
                    mem = torch.cat([mem, rec], dim=1)                       # [B,M+k*S,D]
                    mem_mask = torch.cat([mem_mask, rec_mask], dim=1)        # [B,M+k*S]

        for blk in self.blocks[1:]:
            x = blk(x, mem, mem_mask)              # [B,T,D]
        h = self.norm_f(x)                         # [B,T,D]
        if write:
            # 槽里存**原始 token embedding**（docs/05 的结论：与绑定的 lm_head 对齐才学得动）
            self.memory.write(state, h, tag_source=entry, seg_ids=seg,
                              slot_source=self.tok_emb(seg))
        return self.lm_head(h), h

    # ---------------- 训练：整段循环 ----------------
    def forward(self, idx: torch.Tensor, state=None, return_state: bool = False,
                levels=None, query_pos: torch.Tensor | None = None,
                return_hidden: bool = False):
        cfg = self.cfg
        b, n = idx.shape
        t = cfg.segment_len
        pad = (-n) % t
        if pad:
            idx = F.pad(idx, (0, pad), value=0)
        total = idx.shape[1]
        if state is None:
            state = self.memory.init_state(b, idx.device)

        outs: list[torch.Tensor] = []
        hiddens: list[torch.Tensor] = []
        for s in range(0, total, t):
            seg = idx[:, s: s + t]                 # [B,T]
            qp = None
            if query_pos is not None:
                qp = query_pos[(query_pos >= s) & (query_pos < s + t)] - s
            logits, h = self._chunk(seg, state, write=True, levels=levels, query_pos=qp)
            outs.append(logits)
            if return_hidden:
                hiddens.append(h)
        out = torch.cat(outs, dim=1)[:, :n]        # [B,N,V]
        if return_hidden:
            hid = torch.cat(hiddens, dim=1)[:, :n]
            return (out, hid, state) if return_state else (out, hid)
        return (out, state) if return_state else out

    # ---------------- 推理：逐 token 生成 ----------------
    def init_state(self, batch: int = 1, device=None):
        return self.memory.init_state(batch, device or self.tok_emb.weight.device,
                                      with_l4=self.cfg.l4_closeout)

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 1.0, top_k: int | None = None,
                 state=None, stop_tokens: set[int] | None = None,
                 on_token=None, levels=None, query_pos: torch.Tensor | None = None) -> torch.Tensor:
        """自回归生成。**不使用 KV cache** —— 因为压根没有注意力。

        做法：维护一条 token 缓冲，每次只把"当前段的已有前缀"喂进去，
        位置编号始终是 0..r（与训练完全一致）；段写满就归档进记忆。

        levels    : §2 下发，本轮允许读的记忆层
        query_pos : §3.3 keyword 锚点（全局位置），只在这些位置做高密度查询
        """
        cfg = self.cfg
        seg = cfg.segment_len
        b = idx.shape[0]
        if state is None:
            state = self.init_state(b, idx.device)
        buf = idx

        # 1) 先把 prompt 里**完整**的段吃掉并写进记忆
        n_full = (buf.shape[1] // seg) * seg
        for s in range(0, n_full, seg):
            chunk = buf[:, s: s + seg]
            self._chunk(chunk, state, write=True)

        # 2) 逐 token 解码
        device = buf.device
        for step in range(max_new_tokens):
            pos = buf.shape[1]
            k, r = pos // seg, pos % seg          # 第 k 段、段内第 r 个位置
            if r == 0:
                window = buf[:, pos: pos]          # 空窗口（段首）
                if window.shape[1] == 0:
                    window = buf[:, -1:]
                    k, r = (pos - 1) // seg, (pos - 1) % seg
            # 当前段的已有前缀（位置 0..r）
            start = k * seg
            window = buf[:, start: start + r + 1]
            qp = None
            if query_pos is not None:
                win = query_pos[(query_pos >= start) & (query_pos <= start + r)]
                if win.numel() > 0:
                    qp = win - start
            logits, hidden = self._chunk(window, state, write=False,
                                         levels=levels, query_pos=qp)
            if temperature <= 0:
                nxt = logits[:, -1, :].argmax(-1, keepdim=True)           # 贪心
            else:
                last = logits[:, -1, :].float() / max(temperature, 1e-5)   # [B,V]
                if top_k:
                    kth = torch.topk(last, min(top_k, last.shape[-1]), dim=-1).values[..., -1:]
                    last = last.masked_fill(last < kth, float("-inf"))
                probs = torch.softmax(last, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)              # [B,1]
            buf = torch.cat([buf, nxt], dim=1)

            # 这一段刚好写满 -> 归档进记忆（下一个 token 属于新段）
            if (r + 1) == seg:
                self.memory.write(state, hidden, tag_source=hidden, seg_ids=window,
                                  slot_source=self.tok_emb(window))
            if on_token is not None:
                on_token(nxt)
            if stop_tokens and all(int(x) in stop_tokens for x in nxt.flatten()):
                break
        return buf

    # ---------------- 自检 ----------------
    @torch.no_grad()
    def memory_report(self, state) -> dict:
        """给 CLI/网页用：看一眼记忆板被用成什么样了。

        注意 n_l2/n_l3 是"写过多少段"，不是槽位数；真正的占用看 valid。
        """
        return {
            "L2 槽位占用": int(state.l2.valid.sum()),
            "L2 容量": state.l2.cap,
            "L3 槽位占用": int(state.l3.valid.sum()),
            "L3 容量": state.l3.cap,
            "L4 框架数": int(state.l4.valid.sum()) if state.l4 is not None else 0,
            "写入段数": int(state.n_l2) + int(state.n_l3),
        }
