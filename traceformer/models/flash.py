"""TraceInfer Flash —— GridOnlyLM 的增量推理器。

为什么需要它：
  旧的 `GridOnlyLM.generate` 每生成 1 个 token，都要把**当前段**的整个窗口
  `[0..r]` 重新 `_chunk` 跑一遍。512 上下文 = 8 段 × 8 层 × 64 token 重复计算，
  速度全耗在"段内重算"上（实测 186 tok/s，不到同尺寸 Transformer 的 1/1.7）。

Flash 做的事：
  1. **卷积状态缓存**：每层只保留左侧 k-1 个输入（`conv_norm` 之后），
     新 token 只需要 1 次 depthwise 短卷积 —— O(1) 而不是 O(seg)
  2. **entry 累加**：段内 entry 均值（memory 查询的 q）增量维护
  3. **memory 读**：用当前段的 q 做检索（和旧实现一致，但只算 1 个位置）
  4. **段写回**：段满时把累积的 hidden / tokens 一次性写进记忆

用法：
    from traceformer.models.flash import TraceInferFlash
    fl = TraceInferFlash(model)
    out = fl.generate(prompt_ids, max_new_tokens=64, temperature=0.0)
"""
from __future__ import annotations

import torch


class TraceInferFlash:
    def __init__(self, model, segment_cache: bool = False):
        self.model = model
        self.cfg = model.cfg
        self.seg = int(model.cfg.segment_len)
        self.k = int(model.cfg.conv_kernel)
        self.device = model.tok_emb.weight.device
        self.levels = None
        self.state = None
        # segment_cache=True 时：memory 检索**每段只做一次**（段首用第一个 token 的
        # entry 当 query），段内复用 —— 省掉每步的 _pool + tag mm（约 1.5~2×）。
        # 代价是 query 从"窗口均值"变成"段首 token"，和旧实现有轻微语义差异。
        self.segment_cache = segment_cache
        self.seg_mem = (None, None)

    # ------------------------------------------------------------ #
    def reset(self, batch: int, device=None, state=None):
        m = self.model
        d = m.cfg.d_model
        device = device or self.device
        self.batch = batch
        self.device = device
        self.state = state if state is not None else m.init_state(batch, device)
        self.hist = [torch.zeros(batch, d, self.k - 1, device=device)
                     for _ in range(len(m.blocks))]
        self.entries: list[torch.Tensor] = []
        self.seg_tokens: list[torch.Tensor] = []
        self.seg_hidden: list[torch.Tensor] = []
        self.seg_mem = (None, None)
        self.r = 0          # 当前段内位置（下一个要喂的 token 的位置）

    # ------------------------------------------------------------ #
    def _conv_step(self, blk, x, hist):
        """x [B,1,D] → (x + conv(x), 新 hist [B,D,k-1])。"""
        conv = blk.conv
        xin = blk.conv_norm(x)                                    # [B,1,D]
        h = conv.norm(xin).transpose(1, 2)                        # [B,D,1]
        hh = torch.cat([hist, h], dim=-1)                         # [B,D,k]
        y = conv.dw(hh)                                           # [B,D,1]
        new_hist = hh[..., 1:]
        y = y.transpose(1, 2)                                     # [B,1,D]
        # ⚠️ gate 吃的是 conv_norm 之后的 xin（和 CausalConvMixer.forward 一致）
        y = conv.pw(y) * torch.sigmoid(conv.gate(xin))
        return x + y, new_hist

    # ------------------------------------------------------------ #
    @torch.no_grad()
    def step(self, tok: torch.Tensor) -> torch.Tensor:
        """喂一个 token [B,1]，返回**下一个 token** 的 logits [B,1,V]。"""
        m = self.model
        r = self.r
        pos = torch.arange(r, r + 1, device=self.device)
        x = m.tok_emb(tok) + m.pos_emb(pos).unsqueeze(0)          # [B,1,D]

        # block 0：只有 conv + ff（mem=None 时 fuse 跳过）
        blk0 = m.blocks[0]
        x, self.hist[0] = self._conv_step(blk0, x, self.hist[0])
        x = x + blk0.ff(blk0.ff_norm(x))
        entry = x
        self.entries.append(entry)
        if self.segment_cache and len(self.entries) > 1:
            # 段内：复用段首算好的 memory
            mem, mem_mask = self.seg_mem
        else:
            # memory.read 内部用可学习池化 `_pool(hidden_seg)` 来取 query，
            # 所以这里必须把**整个窗口**的 entry 拼起来，不能做简单平均（会不等价）
            if self.segment_cache:
                q = entry                                      # 段首：只用当前 token
            else:
                q = torch.cat(self.entries, dim=1)            # [B,r+1,D]
            mem = mem_mask = None
            if not getattr(m, "memory_off", False):
                mem, mem_mask, _ = m.memory.read(self.state, q, levels=self.levels)
                rec, rec_mask = m._recent(self.state, m.cfg.recency_slots)
                if rec is not None:
                    if mem is None:
                        mem, mem_mask = rec, rec_mask
                    else:
                        mem = torch.cat([mem, rec], dim=1)
                        mem_mask = torch.cat([mem_mask, rec_mask], dim=1)
            if self.segment_cache:
                self.seg_mem = (mem, mem_mask)

        for li in range(1, len(m.blocks)):
            blk = m.blocks[li]
            x, self.hist[li] = self._conv_step(blk, x, self.hist[li])
            fused = blk.fuse(blk.fuse_norm(x), mem, mem_mask)
            if fused is not None:
                x = x + fused
            x = x + blk.ff(blk.ff_norm(x))

        h = m.norm_f(x)                                            # [B,1,D]
        self.seg_tokens.append(tok)
        self.seg_hidden.append(h)

        # 段满 → 写进记忆并开始新段
        self.r += 1
        if self.r >= self.seg:
            hidden = torch.cat(self.seg_hidden, dim=1)             # [B,seg,D]
            window = torch.cat(self.seg_tokens, dim=1)             # [B,seg]
            m.memory.write(self.state, hidden, tag_source=hidden,
                           seg_ids=window, slot_source=m.tok_emb(window))
            self.hist = [torch.zeros_like(hh) for hh in self.hist]
            self.entries = []
            self.seg_tokens = []
            self.seg_hidden = []
            self.seg_mem = (None, None)
            self.r = 0

        return m.lm_head(h)                                        # [B,1,V]

    # ------------------------------------------------------------ #
    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int = 64,
                 temperature: float = 1.0, top_k: int | None = None,
                 state=None, stop_tokens: set[int] | None = None) -> torch.Tensor:
        m = self.model
        b, n = idx.shape
        self.reset(b, idx.device, state=state)

        n_full = (n // self.seg) * self.seg
        for s in range(0, n_full, self.seg):
            m._chunk(idx[:, s:s + self.seg], self.state, write=True)

        buf = idx
        # 余下的不完整段：喂到只剩最后一个 token
        start = n_full
        for j in range(start, n - 1):
            self.step(buf[:, j:j + 1])
        logits = self.step(buf[:, n - 1:n]) if n > 0 else None
        if logits is None:
            logits = torch.zeros(b, 1, m.cfg.vocab_size, device=idx.device)

        for _ in range(max_new_tokens):
            if temperature <= 0:
                nxt = logits[:, -1, :].argmax(-1, keepdim=True)
            else:
                last = logits[:, -1, :].float() / max(temperature, 1e-5)
                if top_k:
                    kth = torch.topk(last, min(top_k, last.shape[-1]), dim=-1).values[..., -1:]
                    last = last.masked_fill(last < kth, float("-inf"))
                probs = torch.softmax(last, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            buf = torch.cat([buf, nxt], dim=1)
            if stop_tokens and all(int(x) in stop_tokens for x in nxt.flatten()):
                break
            logits = self.step(nxt)
        return buf
