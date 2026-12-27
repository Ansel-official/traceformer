"""§3.2.1 多点并行生成 —— 先建骨架 → 两端+中部覆瓦（"做出来的概率"）。

手稿（docs/00）：
    3.2.1 先构建生成框架，随后由两端、中部同时"覆现/覆瓦"进行生成   （右注 45%）
    3.2.2 先构建生成框架，贯穿于每句/两点，同时向中间生成
    3.2.3 确定主干路径的起点 keyword，由首尾向中点生成，并同时两端、多点（右注 75%）

Ansel 的解读：45%/55%/75% = **做出来的概率**（成功率），不是加速比。

因果模型上怎么"两端夹逼"：
  ① 骨架：先自回归跑一条草稿，在固定位置（首、1/4、1/2、3/4）取锚点 token
  ② 覆瓦：对每个空隙并行采 K 个候选填法
  ③ 夹逼：给"候选 + 右锚点"打分 P(右锚点 | 左上下文 + 候选)，取最高
  ④ 成功判据：填完后模型对下一 token 的 argmax == 右锚点 → 算"做出来了"

输出：**命中率（做出来的概率）**、bpc、耗时，对比纯顺序生成。

用法：
    python tools\\gen_321.py --ckpt checkpoints\\grid_c4_xl.pt --prompt "据报道，" --new 96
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
# arch-aware loader (grid / trace / transformer / moe)
from traceformer.models import GridOnlyLM  # noqa: E402
from traceformer.tokenizer import load_tokenizer  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _build_lm(cfg, sd):
    keys = set(sd)
    if any(k.startswith("blocks.0.attn.") for k in keys):
        from traceformer.models.lm import TinyTraceformerLM as M
    elif any(k.startswith("blocks.0.ff.experts.") for k in keys):
        from traceformer.models.moe_master_lm import MoeMasterLM as M
    elif any(k.startswith("blocks.0.ffn.") for k in keys):
        from traceformer.models.lm import TinyStandardLM as M
    else:
        M = GridOnlyLM
    return M(cfg)


def load(path, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = TraceFormerConfig(**blob["cfg"])
    model = _build_lm(cfg, blob["state_dict"]).to(device).eval()
    model.load_state_dict(blob["state_dict"])
    tk = load_tokenizer(blob, os.path.join(ROOT, "checkpoints"))
    return model, cfg, tk


@torch.no_grad()
def bpc_of(model, ids, device):
    st = model.init_state(1, device)
    logits = model(ids, state=st)
    return float(F.cross_entropy(logits[0, :-1], ids[0, 1:])) / math.log(2)


@torch.no_grad()
def sequential(model, prompt_ids, n_new, temperature, top_k, device):
    st = model.init_state(1, device)
    out = model.generate(prompt_ids, max_new_tokens=n_new, temperature=temperature,
                         top_k=top_k, state=st)
    return out


@torch.no_grad()
def fill_gap(model, prefix_ids, gap_len, anchor_id, n_cand, temperature, top_k, device,
             latent_weight=0.0, anchor_vec=None, self_weight=0.0):
    """从 prefix 之后填 gap_len 个 token，用右锚点回评取最优。

    **真批量并发**：K 个候选拼成一个 batch，一次 generate 全出来；
    评分 = 候选自身对数似然 + 右锚点对数概率（两端夹逼）+ latent 相似度（JEPA 式）。
    每个输出端（候选）都带一个 latent = 候选 token 的 embedding 均值（单位化）。
    返回 (best_gap_tensor[1,gap_len], hit_bool)。
    hit = 填完后模型对下一 token 的 argmax 是否 == 右锚点。
    """
    if gap_len <= 0:
        return torch.empty(1, 0, dtype=torch.long, device=device), True
    B = n_cand
    pref = prefix_ids.expand(B, -1)                     # [B, P]
    st = model.init_state(B, device)
    out = model.generate(pref, max_new_tokens=gap_len, temperature=temperature,
                         top_k=top_k, state=st)           # [B, P+gap_len]
    P = prefix_ids.shape[1]
    cand = out[:, P:]                                   # [B, gap_len]
    full = torch.cat([pref, cand], dim=1)
    st2 = model.init_state(B, device)
    logits = model(full, state=st2)                     # [B, P+gap_len, V]
    last = torch.log_softmax(logits[:, -1, :].float(), dim=-1)   # [B, V]
    anchor_lp = last[:, anchor_id]                      # [B]
    # 候选自身似然：用同一个 logits 的移位 CE，按候选平均
    self_lp = torch.zeros(B, device=device)
    if gap_len > 1:
        lp_all = F.log_softmax(logits[:, P - 1:P - 1 + gap_len].float(), dim=-1)
        self_lp = -lp_all.gather(-1, cand.unsqueeze(-1)).squeeze(-1).mean(1)

    # latent：每个候选一个向量（token embedding 均值，单位化）
    lat = model.tok_emb(cand).mean(dim=1)               # [B, d]
    lat = lat / (lat.norm(dim=-1, keepdim=True) + 1e-8)
    lat_score = torch.zeros(B, device=device)
    if latent_weight > 0 and anchor_vec is not None:
        av = anchor_vec.to(device).float()
        av = av / (av.norm() + 1e-8)
        lat_score = lat @ av                            # cos 相似度 [B]

    score = anchor_lp - self_weight * self_lp + latent_weight * lat_score
    bi = int(score.argmax())
    best = cand[bi:bi + 1]
    hit = int(last[bi].argmax()) == anchor_id
    return best, hit



@torch.no_grad()
def fill_gap_rounds(model, prefix_ids, gap_len, anchor_id, n_cand, temperature, top_k,
                    device, latent_weight=0.0, anchor_vec=None, rounds=1, self_weight=0.0):
    """多轮覆瓦（3.2.1 提升）：同一个 gap 采多轮候选，任一轮命中就提前返回该轮。"""
    best, best_hit = None, False
    for _ in range(max(1, int(rounds))):
        best, best_hit = fill_gap(model, prefix_ids, gap_len, anchor_id, n_cand,
                                  temperature, top_k, device,
                                  latent_weight=latent_weight, anchor_vec=anchor_vec,
                                  self_weight=self_weight)
        if best_hit:
            break
    return best, best_hit

@torch.no_grad()
def pick_anchors(model, prompt_ids, n_new, n_anchors, device, mode="confidence", tk=None):
    """采样一条草稿，然后在草稿上选锚点。

    mode="position"   : 固定位置（首/1/4/1/2/3/4）
    mode="confidence" : 选**模型最确定**的 k 个位置（骨架 = 主干路径）
    mode="keyword"    : §3.2.3 —— 用 §1.1 抽的 keyword 出现位置当锚点
    """
    draft = sequential(model, prompt_ids, n_new, temperature=0.8, top_k=40, device=device)
    P = prompt_ids.shape[1]
    new = draft[0, P:]
    if mode == "position":
        idx = sorted(set([(n_new - 1) * i // max(n_anchors - 1, 1) for i in range(n_anchors)]))
    elif mode == "dynamic" and tk is not None:
        # 「中间无固定点、活动」：锚点选在句读处（。！？；，\\n 的**后一个 token**），
        # 位置由内容决定，不落在固定分数位上
        tok_strs = [tk.decode([int(t)]) for t in new.tolist()]
        punct = set("。！？；，,.!?;\n」』”")
        cand = [i for i, s in enumerate(tok_strs) if any(c in punct for c in s)]
        cand = [i + 1 for i in cand if i + 1 < n_new]           # 锚点放在句读之后
        if not cand:
            cand = sorted(set([(n_new - 1) * i // max(n_anchors - 1, 1)
                               for i in range(n_anchors)]))
        # 在这些候选里按最远间距挑 n_anchors 个（动态分布）
        chosen = []
        for c in cand:
            if all(abs(c - x) >= max(6, n_new // (n_anchors * 3)) for x in chosen):
                chosen.append(c)
            if len(chosen) == n_anchors:
                break
        idx = sorted(chosen) if chosen else sorted(cand[:n_anchors])
    elif mode == "keyword" and tk is not None:
        # 用 §1.1 的规则抽取器取 keyword，再映射回 BPE token 位置
        from traceformer.ingest import RuleIngestor
        text = tk.decode(new.tolist())
        ing = RuleIngestor(tag_dim=32, top_k=8, vocab_size=16384)
        feats = ing.run_text(text)
        kws = [w for w in feats.keywords if w]
        # 每个 token 的文本长度 → 字符位置
        tok_strs = [tk.decode([int(t)]) for t in new.tolist()]
        cum, pos_set = 0, []
        starts = {}
        for i, s in enumerate(tok_strs):
            starts[cum] = i
            cum += len(s)
        for kw in kws:
            c = text.find(kw)
            if c < 0:
                continue
            # 找 <= c 且最近的 token 起点
            cand = [p for p in starts if abs(p - c) < 4]
            if cand:
                pos_set.append(starts[min(cand, key=lambda p: abs(p - c))])
        chosen = []
        min_gap = max(6, n_new // (n_anchors * 2))
        for p in sorted(set(pos_set)):
            if all(abs(p - c) >= min_gap for c in chosen):
                chosen.append(p)
            if len(chosen) == n_anchors:
                break
        idx = chosen if chosen else sorted(
            [(n_new - 1) * i // max(n_anchors - 1, 1) for i in range(n_anchors)])
    else:
        # 草稿各位置的置信度 = 该位置 token 的 softmax 概率
        st = model.init_state(1, device)
        logits = model(draft, state=st)[0]                       # [T, V]
        probs = torch.softmax(logits[P - 1:-1].float(), dim=-1)  # 预测 new 的每个位置
        conf = probs.gather(-1, new.unsqueeze(-1)).squeeze(-1)    # [n_new]
        order = torch.argsort(conf, descending=True).tolist()
        chosen, min_gap = [], max(8, n_new // (n_anchors * 2))
        for p in order:
            if all(abs(p - c) >= min_gap for c in chosen):
                chosen.append(p)
            if len(chosen) == n_anchors:
                break
        idx = sorted(chosen)
    return draft, idx


@torch.no_grad()
def gen_321(model, prompt_ids, n_new, n_anchors, n_cand, temperature, top_k, device,
            anchor_mode="confidence", tk=None, latent_weight=0.0, rounds=1, self_weight=0.0):
    """骨架 → 两端/中部覆瓦。返回 (输出 ids, 命中率, 骨架 anchors)。

    latent_weight > 0 时，每个候选的 latent（embedding 均值）会和右锚点的
    embedding 算余弦相似度，作为评分的一项（JEPA 味的表示一致性）。
    """
    P = prompt_ids.shape[1]
    draft, idx = pick_anchors(model, prompt_ids, n_new, n_anchors, device, anchor_mode, tk=tk)
    anchors = [(p, int(draft[0, P + p])) for p in idx]

    out = prompt_ids.clone()
    hits = 0
    cur_pos = 0  # 已生成的新 token 数
    for p, aid in anchors:
        gap_len = p - cur_pos
        anchor_vec = model.tok_emb(torch.tensor([aid], device=device))[0]
        gap, hit = fill_gap_rounds(model, out, gap_len, aid, n_cand, temperature, top_k, device,
                                   latent_weight=latent_weight, anchor_vec=anchor_vec,
                                   rounds=rounds, self_weight=self_weight)
        out = torch.cat([out, gap, torch.tensor([[aid]], dtype=torch.long, device=device)], dim=1)
        hits += 1 if hit else 0
        cur_pos = p + 1
    # 最后一个锚点之后：顺序补完
    tail = n_new - cur_pos
    if tail > 0:
        out = sequential(model, out, tail, temperature, top_k, device)
    hit_rate = hits / max(len(anchors), 1)
    return out, hit_rate, anchors


@torch.no_grad()
def eval_real(model, ids, device, windows=8, gap=32, n_anchors=3, n_cand=4,
              temperature=0.8, top_k=40):
    """在真实文本上量"做出来的概率"：留锚点，填空隙，看能否命中下一个锚点。

    window = [prefix(gap) | anchor0 | gap0 | anchor1 | gap1 | anchor2 | ...]
    每个 anchor 是真实文本里的 token；填 gap 用 K 个候选 + 右锚点回评
    （即 3.2.1 的"覆瓦 + 两端夹逼"）。
    命中 = 填完 gap 后模型对下一 token 的 argmax == 右锚点。
    """
    seq_len = gap * (n_anchors + 1)
    n_windows = max(1, (ids.numel() - seq_len - 1) // seq_len)
    windows = min(windows, n_windows)
    g = torch.Generator(device=device).manual_seed(0)
    hits, gaps = 0, 0
    for w in range(windows):
        s = w * seq_len
        window = ids[s: s + seq_len]
        prefix = window[:gap].unsqueeze(0)
        # 锚点在 gap 的边界上：位置 gap-1, 2gap-1, ...
        anchors = [int(window[(i + 1) * gap]) for i in range(n_anchors)]
        cur = prefix
        for i, aid in enumerate(anchors):
            gap_len = gap - 1
            if gap_len > 0:
                _, hit = fill_gap(model, cur, gap_len, aid, n_cand,
                                  temperature, top_k, device)
                gaps += 1
                hits += 1 if hit else 0
            cur = torch.cat([cur, torch.tensor([[aid]], dtype=torch.long,
                                                device=device)], dim=1)
            # 为下一个锚点保留：把真实中间段拼回去（teacher forcing）
            nxt = (i + 2) * gap
            if nxt < window.numel():
                cur = torch.cat([cur, window[cur.shape[1]:nxt].unsqueeze(0)], dim=1)
    return hits, gaps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "grid_c4_xl.pt"))
    ap.add_argument("--prompt", default="据报道，")
    ap.add_argument("--new", type=int, default=96)
    ap.add_argument("--anchors", type=int, default=4)
    ap.add_argument("--cand", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40, dest="top_k")
    ap.add_argument("--trials", type=int, default=6, help=">1 时多次试验取平均")
    ap.add_argument("--rounds", type=int, default=1, help="多轮覆瓦：同一 gap 采几轮（命中即停）")
    ap.add_argument("--self-weight", type=float, default=0.0, dest="self_weight",
                    help="候选自身似然的惩罚权重（默认 0：只按右锚点概率打分）")
    ap.add_argument("--latent-weight", type=float, default=0.0, dest="latent_weight",
                    help="JEPA latent 一致性权重")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    model, cfg, tk = load(args.ckpt, device)
    prompt_ids = torch.tensor([tk.encode(args.prompt)], dtype=torch.long, device=device)

    print("=" * 74)
    print(f"§3.2.1 骨架→覆瓦   prompt={args.prompt!r}  new={args.new}  "
          f"anchors={args.anchors}  cand={args.cand}")
    print("=" * 74)

    t0 = time.time()
    seq = sequential(model, prompt_ids, args.new, args.temperature, args.top_k, device)
    t_seq = time.time() - t0
    seq_text = tk.decode(seq[0, prompt_ids.shape[1]:].tolist())

    t0 = time.time()
    out, hit, anchors = gen_321(model, prompt_ids, args.new, args.anchors, args.cand,
                                args.temperature, args.top_k, device, rounds=args.rounds,
                                self_weight=args.self_weight, latent_weight=args.latent_weight)
    t_321 = time.time() - t0
    text_321 = tk.decode(out[0, prompt_ids.shape[1]:].tolist())

    print(f"\n[顺序]   {t_seq:.2f}s  bpc={bpc_of(model, seq, device):.3f}")
    print(f"  {seq_text[:80]}")
    print(f"\n[3.2.1]  {t_321:.2f}s  bpc={bpc_of(model, out, device):.3f}  "
          f"命中率={hit:.1%}（做出来的概率）")
    print(f"  anchors={[(p, tk.decode([a])) for p, a in anchors]}")
    print(f"  {text_321[:80]}")
    print(f"\n耗时比 {t_321 / max(t_seq, 1e-6):.2f}×")


if __name__ == "__main__":
    main()
