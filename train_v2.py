"""P0 关卡：证明 TAG 编码器"能被训起来"

背景（docs/02 的核心结论）：
    写/读都在不可导路径上 → tag_proj 拿不到梯度 → 检索永远是随机的
    → 300 步实测：基线 5.43→1.92，Traceformer 5.43→3.73 卡死

本脚本做三组对照训练，任务用 kv_recall（每段埋一个键值对，末尾用 key 查 value）：
    A  标准 Transformer          —— 它是上界：看得到全部 512 token
    B  Traceformer, 无检索监督    —— 复现"卡死"
    C  Traceformer, 有检索监督    —— 看能不能救回来

用法：
    python train_v2.py --steps 600 --device cuda
    python train_v2.py --steps 300 --device cpu     # 没有 GPU 时的退路
"""
from __future__ import annotations

import argparse
import gc
import time

import torch
import torch.nn.functional as F

from traceformer.config import TraceFormerConfig
from traceformer.data.toy import make_kv_batch
from traceformer.models import TinyStandardLM, TinyTraceformerLM
from traceformer.training import recall_at_1, retrieval_loss

IGNORE = -100


# --------------------------------------------------------------------------- #
def build_cfg(args) -> TraceFormerConfig:
    seq_len = (args.n_pairs + 1) * args.segment_len
    return TraceFormerConfig(
        vocab_size=256,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_model * 4,
        max_seq_len=max(2048, seq_len),
        attn_impl="sdpa",
        segment_len=args.segment_len,
        n_slot_tokens=args.slot_tokens,
        tag_dim=32,
        n_l2=64,          # >= 段数，保证不发生环形覆盖 → 槽号 == 段号
        n_l3=64,
        mem_topk=args.mem_topk,
        decay_lambda=0.0,  # 这个对照实验先关掉衰减，只测检索能不能学
        hit_bonus=0.0,
        lex_weight=args.lex_weight,
    )


def make_data(args, device, gen=None):
    return make_kv_batch(
        batch=args.batch, segment_len=args.segment_len,
        n_pairs=args.n_pairs, device=device, generator=gen,
    )


def lm_loss_of(logits, labels):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=IGNORE)


# --------------------------------------------------------------------------- #
def evaluate(model, kind, ids, labels, meta) -> tuple[float, float, int]:
    model.eval()
    with torch.no_grad():
        if kind == "trace":
            logits, routing = model(ids, return_routing=True)
            rec = recall_at_1(routing, meta["answer_seg"])
        else:
            logits = model(ids)
            rec = {"acc": float("nan"), "n": 0}
        loss = float(lm_loss_of(logits, labels))
    model.train()
    return loss, rec["acc"], rec["n"]


def train_one(kind: str, cfg: TraceFormerConfig, args, device, ret_weight: float, eval_batch):
    torch.manual_seed(args.seed)
    model = (TinyStandardLM(cfg) if kind == "std" else TinyTraceformerLM(cfg)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    gen = torch.Generator(device=device).manual_seed(args.seed + 7)

    hist = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        ids, labels, meta = make_data(args, device, gen)
        opt.zero_grad(set_to_none=True)

        if kind == "trace":
            logits, routing = model(ids, return_routing=True)
            loss_lm = lm_loss_of(logits, labels)
            if ret_weight > 0:
                loss_ret, ret_stats = retrieval_loss(routing, meta["answer_seg"], tau=args.tau)
            else:
                loss_ret, ret_stats = torch.zeros((), device=device), {"ret_acc": float("nan")}
            loss = loss_lm + ret_weight * loss_ret
        else:
            logits = model(ids)
            loss_lm = lm_loss_of(logits, labels)
            loss, ret_stats = loss_lm, {"ret_acc": float("nan")}

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % args.log_every == 0 or step == 1:
            ev_lm, ev_rec, ev_n = evaluate(
                model, kind, eval_batch[0], eval_batch[1], eval_batch[2]
            )
            row = {
                "step": step,
                "train_lm": float(loss_lm.detach()),
                "eval_lm": ev_lm,
                "recall": ev_rec,
                "ret_acc": ret_stats.get("ret_acc", float("nan")),
            }
            hist.append(row)
            rec_s = "  -  " if ev_n == 0 else f"{ev_rec:5.1%}"
            print(f"    {kind:<5} w={ret_weight:<4} step {step:>4}  "
                  f"train_lm={row['train_lm']:.3f}  eval_lm={ev_lm:.3f}  recall@1={rec_s}")

    dt = time.time() - t0
    final_lm, final_rec, final_n = evaluate(model, kind, *eval_batch)
    n_par = sum(p.numel() for p in model.parameters())
    out = {
        "kind": kind, "w": ret_weight, "params": n_par,
        "eval_lm": final_lm, "recall": final_rec, "recall_n": final_n,
        "sec": dt, "hist": hist,
    }
    del model, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Traceformer P0：TAG 编码器能不能训起来")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--log-every", type=int, default=100, dest="log_every")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--n-pairs", type=int, default=7, dest="n_pairs", help="内容段数（答案落在 0..n_pairs-1）")
    ap.add_argument("--segment-len", type=int, default=64, dest="segment_len")
    ap.add_argument("--mem-topk", type=int, default=2, dest="mem_topk", help="每段检索几个槽；必须 << 段数，否则检索形同虚设")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--ret-weight", type=float, default=1.0, dest="ret_weight")
    ap.add_argument("--lex-weight", type=float, default=0.0, dest="lex_weight",
                    help="§1.1 词法通道强度；0 = 纯语义检索（会冷启动失败）")
    ap.add_argument("--slot-tokens", type=int, default=2, dest="slot_tokens",
                    help="每段压成几个记忆 token；太小则检索对了也抄不出内容")
    ap.add_argument("--d-model", type=int, default=128, dest="d_model")
    ap.add_argument("--n-heads", type=int, default=4, dest="n_heads")
    ap.add_argument("--n-layers", type=int, default=4, dest="n_layers")
    args = ap.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available())
        else ("cpu" if args.device == "auto" else args.device)
    )
    cfg = build_cfg(args)
    seq_len = (args.n_pairs + 1) * args.segment_len

    # 一份固定的评测集，三组共用
    eg = torch.Generator(device=device).manual_seed(999)
    eval_batch = make_kv_batch(batch=32, segment_len=args.segment_len,
                               n_pairs=args.n_pairs, device=device, generator=eg)

    print("=" * 74)
    print(f"任务 kv_recall: {args.n_pairs} 个内容段 + 1 个查询段, seq={seq_len}, "
          f"segment={args.segment_len}, topk={args.mem_topk}")
    print(f"device={device}  steps={args.steps}  batch={args.batch}  lr={args.lr}")
    print(f"d_model={cfg.d_model} layers={cfg.n_layers} heads={cfg.n_heads}")
    print("=" * 74)

    results = []
    print("\n[A] 标准 Transformer（上界：看得到全部序列）")
    results.append(train_one("std", cfg, args, device, 0.0, eval_batch))

    print("\n[B] Traceformer · 无检索监督（复现卡死）")
    results.append(train_one("trace", cfg, args, device, 0.0, eval_batch))

    print("\n[C] Traceformer · 有检索监督（本次要验证的）")
    results.append(train_one("trace", cfg, args, device, args.ret_weight, eval_batch))

    print("\n" + "=" * 74)
    print(f"{'组':<26}{'参数量':>10}{'最终LM loss':>13}{'recall@1':>11}{'耗时':>8}")
    print("-" * 74)
    names = ["A 标准Transformer", "B Traceformer(无监督)", "C Traceformer(有监督)"]
    for nm, r in zip(names, results):
        rec = "   -  " if r["recall_n"] == 0 else f"{r['recall']:6.1%}"
        print(f"{nm:<26}{r['params']:>10,}{r['eval_lm']:>13.3f}{rec:>11}{r['sec']:>7.0f}s")
    print("=" * 74)

    b, c = results[1], results[2]
    print(f"\n判定：LM loss {b['eval_lm']:.3f} → {c['eval_lm']:.3f} "
          f"（{'改善' if c['eval_lm'] < b['eval_lm'] else '未改善'} "
          f"{(b['eval_lm'] - c['eval_lm']):+.3f}）")
    print(f"      检索 recall@1 {b['recall']:.1%} → {c['recall']:.1%}")
    print(f"      与上界差距：{(c['eval_lm'] - results[0]['eval_lm']):+.3f}（越小越接近全量注意力）")


if __name__ == "__main__":
    main()
