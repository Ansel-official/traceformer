"""§3.2 多点并行生成 —— 手稿最后一个没实现的条款。

手稿原文（`docs/00`）：
    3.2.1 先构建生成框架，随后由两端、中部同时"覆现/覆瓦"进行生成   （右注 45%）
    3.2.2 先构建生成框架，贯穿于每句/两点，同时向中间生成 →（大框架→细框架）
    3.2.3 确定主干路径的起点 keyword，由首尾向中点生成，并同时两端、多点  （右注 75%）

实现思路（因果模型上能做到的"两端夹逼"）：
    ① **骨架**：在第 1/3、2/3 位置各采样一个"锚点 token"（两次独立前向，可并行）
    ② **填充**：对每段空隙，并行采样 K 个候选填法
    ③ **夹逼**：用模型给"候选 + 右锚点"打分，取 P(右锚点 | 候选) 最高的那个
    ④ 从左到右把三段拼起来

为什么不是"真并行解码"：模型是因果的，右边锚点没法直接当上下文吃进去。
但"生成 K 个候选 + 用右锚点回评"在效果上就是两端夹逼，而且完全可量化
（骨架命中率、夹逼收益、耗时）。

用法：
    python tools\parallel_gen.py --prompt "记忆是" --new 90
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
from traceformer.models import GridOnlyLM  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "checkpoints", "grid_only.pt")


def load(device):
    blob = torch.load(CKPT, map_location=device, weights_only=False)
    cfg = TraceFormerConfig(**blob["cfg"])
    model = GridOnlyLM(cfg).to(device).eval()
    model.load_state_dict(blob["state_dict"])
    return model, cfg, blob["stoi"], blob["itos"]


def enc(text, stoi, device):
    unk = stoi["<unk>"]
    return torch.tensor([[stoi.get(c, unk) for c in text]], dtype=torch.long, device=device)


@torch.no_grad()
def logprob_of(model, cfg, left_ids, target_ids):
    """P(target | left) 的逐位平均对数概率（用于夹逼打分）。"""
    ids = torch.cat([left_ids, target_ids], dim=1)
    logits = model(ids)                      # [1,N,V]
    n_left = left_ids.shape[1]
    lp = F.log_softmax(logits[0, n_left - 1: -1].float(), dim=-1)
    tgt = ids[0, n_left:]
    return float(lp.gather(-1, tgt.unsqueeze(-1)).mean())


@torch.no_grad()
def sequential(model, cfg, prompt_ids, n_new, temperature, top_k, state):
    t0 = time.time()
    out = model.generate(prompt_ids, max_new_tokens=n_new, temperature=temperature,
                         top_k=top_k, state=state)
    return out, time.time() - t0


@torch.no_grad()
def parallel(model, cfg, prompt_ids, n_new, temperature, top_k, state, n_cand=4):
    """骨架 + 夹逼填充。返回 (tokens, 耗时, 骨架命中数)。"""
    t0 = time.time()
    seg = cfg.segment_len
    l1 = n_new // 3
    l2 = n_new // 3
    l3 = n_new - l1 - l2

    # ---- ① 骨架：两个锚点，各自独立采样（可以并行，这里顺序跑也一样快）----
    a1 = model.generate(prompt_ids, max_new_tokens=l1, temperature=temperature,
                        top_k=top_k, state=state)
    anchor1 = a1[:, -1:]                                  # 第 1 个锚点
    mid = model.generate(torch.cat([prompt_ids, a1[:, prompt_ids.shape[1]:]], dim=1),
                         max_new_tokens=1, temperature=temperature, top_k=top_k,
                         state=state)                     # 第 2 个锚点（先探一个）
    anchor2 = mid[:, -1:]

    # ---- ② 填充前段（prompt → anchor1）----
    left = prompt_ids
    best, best_score = None, -1e9
    for _ in range(n_cand):
        cand = model.generate(left, max_new_tokens=l1, temperature=temperature,
                              top_k=top_k, state=state)[:, left.shape[1]:]
        s = logprob_of(model, cfg, torch.cat([left, cand], dim=1), anchor2)
        if s > best_score:
            best, best_score = cand, s
    part1 = best

    # ---- ③ 填充后段（anchor2 → 结尾）----
    left2 = torch.cat([prompt_ids, part1, anchor2], dim=1)
    part2 = model.generate(left2, max_new_tokens=l3, temperature=temperature,
                           top_k=top_k, state=state)[:, left2.shape[1]:]

    out = torch.cat([prompt_ids, part1, anchor2, part2], dim=1)
    return out, time.time() - t0, (part1, anchor1, anchor2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="记忆是")
    ap.add_argument("--new", type=int, default=90)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-k", type=int, default=40, dest="top_k")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    model, cfg, stoi, itos = load(device)
    prompt_ids = enc(args.prompt, stoi, device)

    print("=" * 74)
    print(f"§3.2 多点并行生成    prompt={args.prompt!r}   新生 {args.new} token")
    print("=" * 74)

    st1 = model.init_state(1, device)
    seq_out, seq_sec = sequential(model, cfg, prompt_ids, args.new,
                                  args.temperature, args.top_k, st1)
    seq_text = "".join(itos[int(t)] for t in seq_out[0, prompt_ids.shape[1]:].tolist())

    st2 = model.init_state(1, device)
    par_out, par_sec, parts = parallel(model, cfg, prompt_ids, args.new,
                                       args.temperature, args.top_k, st2)
    par_text = "".join(itos[int(t)] for t in par_out[0, prompt_ids.shape[1]:].tolist())

    # 质量代理：只给**生成出来的那部分**打分（空记忆板，公平比较"文字像不像话"）
    def score(ids_full):
        gen = ids_full[:, prompt_ids.shape[1]:]
        st = model.init_state(1, device)
        logits = model(gen, state=st)
        return float(F.cross_entropy(logits[0, :-1], gen[0, 1:])) / math.log(2)

    bpc_seq, bpc_par = score(seq_out), score(par_out)

    print(f"\n[顺序生成]  {seq_sec:.2f}s   bpc={bpc_seq:.3f}")
    print(f"  {seq_text[:70]}")
    print(f"\n[多点并行]  {par_sec:.2f}s   bpc={bpc_par:.3f}   （候选 {4} 个 + 右锚点回评）")
    print(f"  {par_text[:70]}")

    print(f"\n耗时比：多点并行 / 顺序 = {par_sec / max(seq_sec, 1e-6):.2f}×")
    print(f"bpc 差：{bpc_par - bpc_seq:+.3f}（负数=并行更好）")


if __name__ == "__main__":
    main()
