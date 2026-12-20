"""Traceformer V1.0 PoC —— 标准 Transformer  vs  Grid Memory 的实测对比

用法：
    # 1) 冒烟：确认接口跑通（约 30 秒）
    python train_poc.py --steps 20 --seq-len 256 --batch 4

    # 2) 完整对比（训练 + 长度扫描）
    python train_poc.py --steps 200 --seq-len 512 --batch 4

    # 3) 只跑长度扫描（不训练）
    python train_poc.py --bench-only --lengths 256 512 1024 2048

    # 4) 用 eager 注意力把 O(N^2) 显存逼出来看
    python train_poc.py --bench-only --attn-impl eager --lengths 512 1024 2048
"""
from __future__ import annotations

import argparse
import gc
import time

import torch
import torch.nn.functional as F

from traceformer.config import TraceFormerConfig
from traceformer.data import make_batch
from traceformer.models import TinyStandardLM, TinyTraceformerLM
from traceformer.utils.metrics import attn_units, count_params, peak_vram_mb, reset_peak, sync, timed

KINDS = {"std": "标准Transformer", "trace": "Traceformer"}


# --------------------------------------------------------------------------- #
# 基础构件
# --------------------------------------------------------------------------- #
def build(kind: str, cfg: TraceFormerConfig) -> torch.nn.Module:
    return TinyStandardLM(cfg) if kind == "std" else TinyTraceformerLM(cfg)


def compute_loss(model, ids, labels) -> torch.Tensor:
    """logits [B,N,V] vs labels [B,N]（labels 已经右移过，-100 忽略）"""
    logits = model(ids)
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)


def make_cfg(args) -> TraceFormerConfig:
    return TraceFormerConfig(
        vocab_size=256,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        d_ff=args.d_model * 4,
        max_seq_len=max(4096, max(args.lengths) if args.lengths else args.seq_len),
        attn_impl=args.attn_impl,
        segment_len=args.segment_len,
        n_slot_tokens=args.slot_tokens,
        mem_topk=args.mem_topk,
        n_l2=args.n_l2,
        n_l3=args.n_l3,
    )


# --------------------------------------------------------------------------- #
# 阶段 1：参数量
# --------------------------------------------------------------------------- #
def phase_params(cfg: TraceFormerConfig) -> None:
    std = count_params(build("std", cfg))
    trace = count_params(build("trace", cfg))
    print("\n[1/3] 参数量")
    print(f"  {'模型':<16}{'参数量':>12}{'相对基线':>12}")
    print(f"  {'-' * 40}")
    print(f"  {KINDS['std']:<16}{std:>12,}{'-':>12}")
    print(f"  {KINDS['trace']:<16}{trace:>12,}{f'+{trace / std - 1:.1%}':>12}")


# --------------------------------------------------------------------------- #
# 阶段 2：训练对比
# --------------------------------------------------------------------------- #
def phase_train(kind: str, cfg: TraceFormerConfig, args, device) -> dict:
    torch.manual_seed(args.seed)
    model = build(kind, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    reset_peak(device)
    losses: list[float] = []
    times: list[float] = []

    for step in range(1, args.steps + 1):
        ids, labels = make_batch(args.task, args.batch, args.seq_len, device)

        sync(device)
        t0 = time.perf_counter()

        opt.zero_grad(set_to_none=True)
        loss = compute_loss(model, ids, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        sync(device)
        times.append(time.perf_counter() - t0)
        losses.append(loss.item())

        if step % args.log_every == 0 or step == 1:
            print(f"    {kind:<6} step {step:>4}/{args.steps}  loss={loss.item():.4f}")

    info = {
        "first_loss": sum(losses[:5]) / 5,
        "last_loss": sum(losses[-5:]) / 5,
        "ms_step": 1000 * sum(times) / len(times),
        "peak_mb": peak_vram_mb(device),
    }
    if kind == "trace":
        # 记忆板填充情况：确认 L2/L3 真的在工作，而不是摆设
        model.eval()
        with torch.no_grad():
            ids, _ = make_batch(args.task, args.batch, args.seq_len, device)
            model(ids, collect_stats=True)
        info["mem"] = model.last_stats
        model.train()

    del model, opt
    gc.collect()
    torch.cuda.empty_cache()
    return info


# --------------------------------------------------------------------------- #
# 阶段 3：长度扫描（forward + backward，不含优化器状态）
# --------------------------------------------------------------------------- #
def phase_sweep(kind: str, cfg: TraceFormerConfig, args, device) -> dict[int, dict]:
    torch.manual_seed(args.seed)
    model = build(kind, cfg).to(device)
    model.train()
    rows: dict[int, dict] = {}

    for n in args.lengths:
        if n > cfg.max_seq_len:
            rows[n] = {"skip": True}
            continue
        ids, labels = make_batch(args.task, args.batch_sweep, n, device)

        def one_step():
            model.zero_grad(set_to_none=True)
            loss = compute_loss(model, ids, labels)     # 前向 + 反向
            loss.backward()
            return loss.item()

        try:
            reset_peak(device)
            sec, _ = timed(one_step, device, warmup=args.warmup, iters=args.iters)
            rows[n] = {"ms": sec * 1000, "mb": peak_vram_mb(device)}
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows[n] = {"oom": True}

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return rows


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description="Traceformer V1.0 PoC")
    ap.add_argument("--task", default="copy", choices=["copy", "needle"])
    ap.add_argument("--seq-len", type=int, default=256, dest="seq_len", help="训练用序列长度")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--log-every", type=int, default=20, dest="log_every")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "eager"], dest="attn_impl")
    ap.add_argument("--bench-only", action="store_true", dest="bench_only")
    ap.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024, 2048])
    ap.add_argument("--batch-sweep", type=int, default=2, dest="batch_sweep")
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--iters", type=int, default=3)
    # 模型宽度
    ap.add_argument("--d-model", type=int, default=128, dest="d_model")
    ap.add_argument("--n-heads", type=int, default=4, dest="n_heads")
    ap.add_argument("--n-layers", type=int, default=4, dest="n_layers")
    # Grid Memory 超参
    ap.add_argument("--segment-len", type=int, default=64, dest="segment_len")
    ap.add_argument("--slot-tokens", type=int, default=4, dest="slot_tokens")
    ap.add_argument("--mem-topk", type=int, default=8, dest="mem_topk")
    ap.add_argument("--n-l2", type=int, default=32, dest="n_l2")
    ap.add_argument("--n-l3", type=int, default=256, dest="n_l3")
    args = ap.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    cfg = make_cfg(args)

    print("=" * 72)
    print(f"Traceformer V1.0 PoC   device={device}  task={args.task}  attn={cfg.attn_impl}")
    print(f"d_model={cfg.d_model}  layers={cfg.n_layers}  heads={cfg.n_heads}  "
          f"segment={cfg.segment_len}  L2={cfg.n_l2}  L3={cfg.n_l3}  topk={cfg.mem_topk}")

    phase_params(cfg)

    if not args.bench_only:
        print(f"\n[2/3] 训练 {args.steps} 步（seq={args.seq_len}, batch={args.batch}, lr={args.lr}）")
        res = {}
        for kind in ("std", "trace"):
            res[kind] = phase_train(kind, cfg, args, device)
            m = res[kind].get("mem")
            extra = f"   L2={m['l2_filled']} L3={m['l3_filled']} seg={m['segments']} L2命中={m['l2_hit']:.0%}" if m else ""
            print(f"    -> {KINDS[kind]}  loss {res[kind]['first_loss']:.3f} -> {res[kind]['last_loss']:.3f}"
                  f"  {res[kind]['ms_step']:.1f} ms/step  peak {res[kind]['peak_mb']:.0f} MB{extra}")

        print(f"\n  {'模型':<16}{'loss(前5)':>11}{'loss(后5)':>11}{'ms/step':>10}{'峰值显存':>11}")
        print(f"  {'-' * 60}")
        for kind in ("std", "trace"):
            r = res[kind]
            print(f"  {KINDS[kind]:<16}{r['first_loss']:>11.3f}{r['last_loss']:>11.3f}"
                  f"{r['ms_step']:>10.1f}{r['peak_mb']:>10.0f}MB")

    print(f"\n[3/3] 长度扫描（forward+backward, batch={args.batch_sweep}, "
          f"warmup={args.warmup}, iters={args.iters}）")
    sweep = {k: phase_sweep(k, cfg, args, device) for k in ("std", "trace")}

    print(f"\n  {'seq':>6}{'标准耗时':>11}{'记忆耗时':>11}{'加速比':>9}"
          f"{'标准显存':>11}{'记忆显存':>11}{'显存比':>9}{'算力比':>9}")
    print(f"  {'-' * 84}")
    for n in args.lengths:
        s, t = sweep["std"].get(n, {}), sweep["trace"].get(n, {})
        if s.get("oom") or t.get("oom"):
            print(f"  {n:>6}   OOM")
            continue
        if s.get("skip") or t.get("skip"):
            continue
        speed = s["ms"] / t["ms"] if t["ms"] > 0 else float("nan")
        vram = s["mb"] / t["mb"] if t["mb"] > 0 else float("nan")
        units = attn_units("std", n, cfg) / attn_units("trace", n, cfg)
        print(f"  {n:>6}{s['ms']:>10.1f}ms{t['ms']:>10.1f}ms{speed:>8.2f}x"
              f"{s['mb']:>10.0f}MB{t['mb']:>10.0f}MB{vram:>8.2f}x{units:>8.1f}x")

    print("\n注：'显存比' 在 sdpa 下主要反映激活张量；想直观看 O(N^2) 请加 --attn-impl eager。")


if __name__ == "__main__":
    main()
