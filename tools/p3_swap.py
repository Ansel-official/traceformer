"""P3 换芯：把预训练小模型（Qwen / R1 蒸馏系）的注意力换成 Grid Memory

为什么可行：q/k/v/o 的形状天然兼容（hidden x hidden，GQA 时是 hidden x kv_dim），
权重可以直接继承，不用重训。要补的只有三样：

    1. RoPE     —— 预训练模型靠它编码位置，换芯后必须保留（按段传 position_ids）
    2. GQA      —— KV 头数可能少于 Q 头数，sdpa 前要 repeat_kv
    3. 分段     —— L1 只在当前段内做因果注意力，跨段靠 Grid Memory 检索

做法：运行时 monkey-patch 每层 attention 的 forward，外层用分段循环驱动，
段间通过全局 CURRENT_MEM 传递检索到的记忆。

用法：
    python tools/p3_swap.py --model /root/autodl-tmp/models/Qwen/Qwen2.5-0.5B --seq 1024 --seg 256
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

CURRENT_MEM: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def load_text(n_chars: int = 60_000) -> str:
    """拿一段真实文本（解释器自带的 .py 源码），不依赖外部语料。"""
    import sysconfig

    root = sysconfig.get_paths().get("stdlib", "/root/miniconda3/lib/python3.12")
    buf: list[str] = []
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            p = os.path.join(dirpath, fn)
            try:
                with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                    t = fh.read()
            except OSError:
                continue
            buf.append(t)
            total += len(t)
            if total >= n_chars:
                return "".join(buf)
    return "".join(buf)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """[B, n_kv, T, Dh] -> [B, n_kv*n_rep, T, Dh]（GQA 标准展开）"""
    if n_rep == 1:
        return x
    b, nkv, t, d = x.shape
    return x[:, :, None].expand(b, nkv, n_rep, t, d).reshape(b, nkv * n_rep, t, d)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """q/k: [B,H,T,Dh]   cos/sin: [B,T,Dh]

    ⚠️ 必须用 rotate_half（前一半/后一半）而不是 偶数位/奇数位：
    Qwen2/Llama 系的 RoPE 都是 rotate_half 约定，用错约定换芯后 loss 会直接炸
    （实测 seg=seq 时应与基线完全一致，错了就是 4.95 vs 1.81）。
    """
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)

    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)

    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s


def make_patched_forward(orig, layer_idx: int, gate: float):
    # 不同 transformers 版本给 attention 起的属性名不一样（num_heads / head_dim 有的没有），
    # 直接从投影层的 out_features 反推，最稳。
    head_dim = getattr(orig, "head_dim", None) or getattr(orig, "head_size", None)
    if head_dim is None:
        head_dim = orig.q_proj.out_features // getattr(orig, "num_heads", 1) or 64
    n_heads = orig.q_proj.out_features // head_dim
    n_kv = orig.k_proj.out_features // head_dim
    n_rep = n_heads // n_kv
    print(f"  layer {layer_idx}: heads={n_heads} kv={n_kv} head_dim={head_dim} rep={n_rep}")

    def forward(hidden_states, position_embeddings=None, attention_mask=None, **kw):
        b, t, _ = hidden_states.shape
        q = orig.q_proj(hidden_states).view(b, t, n_heads, head_dim).transpose(1, 2)
        k = orig.k_proj(hidden_states).view(b, t, n_kv, head_dim).transpose(1, 2)
        v = orig.v_proj(hidden_states).view(b, t, n_kv, head_dim).transpose(1, 2)

        if position_embeddings is not None:
            q, k = apply_rope(q, k, position_embeddings[0], position_embeddings[1])

        # L1：段内因果注意力
        a1 = F.scaled_dot_product_attention(
            q, repeat_kv(k, n_rep), repeat_kv(v, n_rep), is_causal=True)

        # 记忆：独立分支 + 门控。mem 在"模型隐空间"，每层用自己的 k/v 投影
        mem = CURRENT_MEM.get(layer_idx)
        if mem is not None:
            mh, mmask = mem
            bm, m, _ = mh.shape
            mk = orig.k_proj(mh).view(bm, m, n_kv, head_dim).transpose(1, 2)
            mv = orig.v_proj(mh).view(bm, m, n_kv, head_dim).transpose(1, 2)
            mk = repeat_kv(mk, n_rep)
            mv = repeat_kv(mv, n_rep)
            mask = mmask[:, None, None, :].expand(b, -1, t, -1) if mmask is not None else None
            a2 = F.scaled_dot_product_attention(q, mk, mv, attn_mask=mask)
            out = a1 + gate * a2
        else:
            out = a1

        out = out.transpose(1, 2).reshape(b, t, n_heads * head_dim)
        # 这个版本的 Qwen2Attention 返回 (attn_output, attn_weights)
        return orig.o_proj(out), None

    return forward


@torch.no_grad()
def run_segments(model, grid, state, ids, seg_len, gate):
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

        h = out.hidden_states[-1].detach()
        grid.write(state, h, seg_ids=seg, slot_source=model.get_input_embeddings()(seg).detach())
    return torch.cat(outs, dim=1)


def patch_model(model, gate):
    for i, layer in enumerate(model.model.layers):
        attn = layer.self_attn
        attn.forward = make_patched_forward(attn, i, gate)
    return len(model.model.layers)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen/Qwen2.5-0.5B")
    ap.add_argument("--seq", type=int, default=1024)
    ap.add_argument("--seg", type=int, default=256)
    ap.add_argument("--tag-dim", type=int, default=64, dest="tag_dim")
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--topk", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, trust_remote_code=True
    ).to(args.device).eval()

    cfg = model.config
    print(f"模型 hidden={cfg.hidden_size} layers={cfg.num_hidden_layers} "
          f"heads={cfg.num_attention_heads} kv={cfg.num_key_value_heads}")
    print(f"参数量 {sum(p.numel() for p in model.parameters()) / 1e6:.0f}M ({time.time() - t0:.0f}s)")

    text = load_text(80_000)
    ids = tok(text, return_tensors="pt").input_ids[:, : args.seq].to(args.device)

    def loss_of(logits):
        return float(F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1)))

    with torch.no_grad():
        l_base = loss_of(model(input_ids=ids).logits)
    print(f"[baseline] loss={l_base:.4f}  ppl={math.exp(l_base):.2f}")

    mem_cfg = TraceFormerConfig(
        vocab_size=cfg.vocab_size, d_model=cfg.hidden_size,
        n_heads=cfg.num_attention_heads, n_layers=cfg.num_hidden_layers, d_ff=cfg.hidden_size,
        segment_len=args.seg, max_seq_len=args.seq, n_slot_tokens=args.slots,
        tag_dim=args.tag_dim, n_l2=64, n_l3=128, mem_topk=args.topk,
        decay_lambda=0.0, hit_bonus=0.0, lex_weight=2.0,
    )
    grid = GridMemory(mem_cfg).to(args.device)
    print(f"已替换 {patch_model(model, 1.0)} 层注意力为 Grid Memory")

    state = grid.init_state(ids.shape[0], args.device)
    with torch.no_grad():
        logits2 = run_segments(model, grid, state, ids, args.seg, 1.0)
    l_swap = loss_of(logits2)
    print(f"[换芯后 ] loss={l_swap:.4f}  ppl={math.exp(l_swap):.2f}   Δ={l_swap - l_base:+.4f}")
    print(f"记忆板 {state.stats()}  总耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
