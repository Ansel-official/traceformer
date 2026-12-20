"""P3b 换芯 + 自适应微调：门控从 0 开始，只训记忆，看能不能补回损失

设计：
    · 门控 gate 初始化为 **0** —— 换芯后的模型在训练前等价于"滑动窗口版"的原模型，
      不会因为随机初始化的记忆注入而炸（docs/17 的教训）。
    · 只训 GridMemory + 门控（占全模型参数不到 1%），冻结 494M 主干。
      这样既便宜，又能回答"记忆层能不能自己学会补上下文"。
    · 指标：seg=256 窗口下，训练前后的验证 loss。

用法：
    python tools/p3_finetune.py --seq 1024 --seg 256 --steps 400
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.modules.grid_memory import GridMemory  # noqa: E402
from tools.p3_swap import CURRENT_MEM, apply_rope, load_text, repeat_kv  # noqa: E402

GATE: torch.Tensor | None = None


class TorchRoPE(torch.nn.Module):
    """纯 torch 的 RoPE，替掉 transformers 5 里那个要走 kernels hub 的实现。

    transformers 5.x 默认会去 hub 拉 `kernels-community/rotary`，国内/离线环境直接报
    "could not verify publisher trust" 或 "not available in local cache"。
    这里按 Qwen2 的约定（cat 复制 + rotate_half）自己算，完全不依赖 kernels。
    """

    def __init__(self, cfg):
        super().__init__()
        dim = cfg.hidden_size // cfg.num_attention_heads
        theta = getattr(cfg, "rope_theta", 10000.0)
        self.register_buffer(
            "inv_freq", 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim)),
            persistent=False,
        )
        self.dim = dim

    def forward(self, x, position_ids):
        inv = position_ids.float().unsqueeze(-1) * self.inv_freq.to(x.device)  # [B,T,dim/2]
        emb = torch.cat([inv, inv], dim=-1)                                   # [B,T,dim]
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def patched_forward(orig, layer_idx: int):
    head_dim = getattr(orig, "head_dim", None)
    if head_dim is None:
        head_dim = orig.q_proj.out_features // getattr(orig, "num_heads", 1) or 64
    n_heads = orig.q_proj.out_features // head_dim
    n_kv = orig.k_proj.out_features // head_dim
    n_rep = n_heads // n_kv

    def forward(hidden_states, position_embeddings=None, attention_mask=None, **kw):
        b, t, _ = hidden_states.shape
        q = orig.q_proj(hidden_states).view(b, t, n_heads, head_dim).transpose(1, 2)
        k = orig.k_proj(hidden_states).view(b, t, n_kv, head_dim).transpose(1, 2)
        v = orig.v_proj(hidden_states).view(b, t, n_kv, head_dim).transpose(1, 2)
        if position_embeddings is not None:
            q, k = apply_rope(q, k, position_embeddings[0], position_embeddings[1])
        a1 = F.scaled_dot_product_attention(
            q, repeat_kv(k, n_rep), repeat_kv(v, n_rep), is_causal=True)

        mem = CURRENT_MEM.get(layer_idx)
        if mem is not None and GATE is not None:
            mh, mmask = mem
            bm, m, _ = mh.shape
            mk = repeat_kv(orig.k_proj(mh).view(bm, m, n_kv, head_dim).transpose(1, 2), n_rep)
            mv = repeat_kv(orig.v_proj(mh).view(bm, m, n_kv, head_dim).transpose(1, 2), n_rep)
            mask = mmask[:, None, None, :].expand(b, -1, t, -1) if mmask is not None else None
            a2 = F.scaled_dot_product_attention(q, mk, mv, attn_mask=mask)
            out = a1 + GATE[layer_idx] * a2
        else:
            out = a1

        out = out.transpose(1, 2).reshape(b, t, n_heads * head_dim)
        return orig.o_proj(out), None

    return forward


@torch.no_grad()
def eval_loss(model, grid, state, ids, seg_len):
    b, n = ids.shape
    outs = []
    for s in range(0, n, seg_len):
        seg = ids[:, s: s + seg_len]
        if seg.shape[1] < seg_len:
            break
        pos = torch.arange(s, s + seg_len, device=ids.device).unsqueeze(0).expand(b, -1)
        emb = model.get_input_embeddings()(seg).float()
        mem, mmask, _ = grid.read(state, emb, levels=None, seg_ids=seg)
        CURRENT_MEM.clear()
        if mem is not None:
            for i in range(len(model.model.layers)):
                CURRENT_MEM[i] = (mem, mmask)
        out = model(input_ids=seg, position_ids=pos, use_cache=False, output_hidden_states=True)
        outs.append(out.logits)
        grid.write(state, out.hidden_states[-1].detach(), seg_ids=seg,
                   slot_source=model.get_input_embeddings()(seg).detach())
    logits = torch.cat(outs, dim=1)
    return float(F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)),
                                 ids[:, 1:].reshape(-1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/models/Qwen--Qwen2.5-0.5B/snapshots/master")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--seg", type=int, default=256)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    global GATE
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, trust_remote_code=True
    ).to(args.device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    cfg = model.config
    text = load_text(400_000)
    all_ids = tok(text, return_tensors="pt").input_ids[0].to(args.device)
    cut = int(all_ids.numel() * 0.95)
    train_ids, val_ids = all_ids[:cut], all_ids[cut:][: args.seq].unsqueeze(0)

    mem_cfg = TraceFormerConfig(
        vocab_size=cfg.vocab_size, d_model=cfg.hidden_size,
        n_heads=cfg.num_attention_heads, n_layers=cfg.num_hidden_layers, d_ff=cfg.hidden_size,
        segment_len=args.seg, max_seq_len=args.seq, n_slot_tokens=args.slots,
        tag_dim=64, n_l2=64, n_l3=128, mem_topk=args.topk,
        decay_lambda=0.0, hit_bonus=0.0, lex_weight=2.0,
    )
    grid = GridMemory(mem_cfg).to(args.device)
    GATE = torch.zeros(cfg.num_hidden_layers, device=args.device, requires_grad=True)

    for i, layer in enumerate(model.model.layers):
        layer.self_attn.forward = patched_forward(layer.self_attn, i)

    # 换掉会去 kernels hub 的 RoPE
    try:
        model.model.rotary_emb = TorchRoPE(cfg).to(args.device)
        print("RoPE 已替换为纯 torch 实现")
    except Exception as exc:  # noqa: BLE001
        print("RoPE 替换跳过:", exc)

    print(f"换芯完成：{cfg.num_hidden_layers} 层，gate 初始化为 0（=纯滑动窗口）")
    st = grid.init_state(1, args.device)
    before = eval_loss(model, grid, st, val_ids, args.seg)
    print(f"[训练前] val loss={before:.4f} ppl={math.exp(before):.2f}")

    params = list(grid.parameters()) + [GATE]
    n_train = sum(p.numel() for p in params)
    print(f"可训练参数 {n_train:,}（占全模型 {n_train / 5e8:.3%}）")
    opt = torch.optim.AdamW(params, lr=args.lr)
    # ⚠️ 不要调 model.train()：transformers 5 会顺手触发 kernelize()，
    # 去 hub 拉 kernels-community/rotary，离线环境直接炸。
    # Qwen2 没有 dropout，保持 eval() 训练完全没问题。
    grid.train()

    for step in range(1, args.steps + 1):
        start = torch.randint(0, train_ids.numel() - args.batch * args.seq - 1, (1,)).item()
        ids = train_ids[start: start + args.batch * args.seq].view(args.batch, args.seq)
        st = grid.init_state(args.batch, args.device)
        logits = None
        outs = []
        for s in range(0, args.seq, args.seg):
            seg = ids[:, s: s + args.seg]
            pos = torch.arange(s, s + args.seg, device=ids.device).unsqueeze(0).expand(args.batch, -1)
            emb = model.get_input_embeddings()(seg).float()
            mem, mmask, _ = grid.read(st, emb, levels=None, seg_ids=seg)
            CURRENT_MEM.clear()
            if mem is not None:
                for i in range(cfg.num_hidden_layers):
                    CURRENT_MEM[i] = (mem, mmask)
            out = model(input_ids=seg, position_ids=pos, use_cache=False, output_hidden_states=True)
            outs.append(out.logits)
            grid.write(st, out.hidden_states[-1].detach(), seg_ids=seg,
                       slot_source=model.get_input_embeddings()(seg).detach())
        logits = torch.cat(outs, dim=1)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 50 == 0 or step == 1:
            print(f"  step {step:>4} train={float(loss.detach()):.4f} "
                  f"gate_mean={float(GATE.mean()):.4f} ({time.time() - t0:.0f}s)", flush=True)

    st = grid.init_state(1, args.device)
    after = eval_loss(model, grid, st, val_ids, args.seg)
    print(f"[训练后] val loss={after:.4f} ppl={math.exp(after):.2f}   "
          f"Δ vs 训练前={after - before:+.4f}")
    print(f"gate 最终值: {[round(float(x), 3) for x in GATE.detach()][:6]} ...")


if __name__ == "__main__":
    main()
