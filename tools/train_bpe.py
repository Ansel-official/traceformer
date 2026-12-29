"""用 BPE 训 GridOnlyLM —— 同上下文长度装 2.4 倍的字。

和 `train_grid_only.py` 的区别只有一个：分词器换成了 BPE(8192)。
模型、损失、训练循环完全一样，方便直接比 bpc。

用法：
    python tools/train_bpe.py --steps 15000 --d-model 320 --n-layers 8
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import GridOnlyLM  # noqa: E402
from traceformer.review import DocumentReviewer  # noqa: E402
from traceformer.retrieval import routing_contrastive  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "checkpoints")
BPE_PATH = os.path.join(CKPT, "bpe.json")

MD_ROOTS = [r"D:\Backup\Documents\deepseek-harness\default-workspace", r"E:\zephyr1"]
PY_ROOTS = [r"C:\Program Files\Python311\Lib", r"E:\zephyr1\venv\Lib\site-packages"]


def gather(roots, exts, max_mb, skip=()):
    out, total, limit = [], 0, int(max_mb * 1024 * 1024)
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, files in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in
                           ("node_modules", ".git", "__pycache__", "dist", "build")]
            for fn in files:
                if not fn.endswith(exts) or any(s in dirpath for s in skip):
                    continue
                p = os.path.join(dirpath, fn)
                try:
                    if os.path.getsize(p) > 3_000_000:
                        continue
                    with open(p, "r", encoding="utf-8", errors="ignore") as fh:
                        t = fh.read()
                except OSError:
                    continue
                if len(t) < 300:
                    continue
                out.append(t)
                total += len(t)
                if total >= limit:
                    return out, total
    return out, total


def sample_batch(data, batch, seq, device, g):
    idx = torch.randint(0, data.numel() - seq - 1, (batch,), device=device, generator=g)
    offs = idx.unsqueeze(1) + torch.arange(seq + 1, device=device).unsqueeze(0)
    chunk = data[offs]
    return chunk[:, :-1], chunk[:, 1:]



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=15000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--seg", type=int, default=64)
    ap.add_argument("--mem-topk", type=int, default=2, dest="mem_topk",
                    help="每个段检索多少个记忆槽（Trace Infra / GridOnly 都可用）")
    ap.add_argument("--anchor-topk", type=int, default=0, dest="anchor_topk",
                    help="§3.3 局部密度聚焦：段内只允许看 IDF top-k 锚点 + 邻域窗口（0=关闭）")
    ap.add_argument("--anchor-window", type=int, default=8, dest="anchor_window",
                    help="锚点聚焦的邻域窗口半宽")
    ap.add_argument("--seed", type=int, default=0, help="随机种子（多 seed 复现用）")
    ap.add_argument("--d-model", type=int, default=320, dest="d_model")
    ap.add_argument("--n-layers", type=int, default=8, dest="n_layers")
    ap.add_argument("--n-heads", type=int, default=4, dest="n_heads")
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--eval-every", type=int, default=500, dest="eval_every")
    ap.add_argument("--eval-batch", type=int, default=16, dest="eval_batch")
    ap.add_argument("--accum", type=int, default=1, dest="accum",
                    help="梯度累积步数：有效 batch = batch*accum")
    ap.add_argument("--md-mb", type=float, default=10.0, dest="md_mb")
    ap.add_argument("--py-mb", type=float, default=24.0, dest="py_mb")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="grid_bpe")
    ap.add_argument("--resume", default=None, help="从已有 checkpoint 继续训")
    ap.add_argument("--sched", default="onecycle", choices=["onecycle", "cosine", "constant"],
                    help="学习率调度；续训建议 constant")
    ap.add_argument("--arch", default="grid", choices=["grid", "transformer", "trace", "moe"],
                    help="grid=GridOnlyLM（无注意力）; transformer=TinyStandardLM（基线）; "
                         "trace=TinyTraceformerLM（Trace Infer：稀疏聚焦注意力 + 网格记忆）")
    ap.add_argument("--self-channel", type=int, default=0, dest="self_channel",
                    help="每 N 步跑一次主动学习通道（0=关）：自己生成→审→回灌")
    ap.add_argument("--self-samples", type=int, default=8, dest="self_samples")
    ap.add_argument("--self-len", type=int, default=128, dest="self_len")
    ap.add_argument("--self-prompt", type=int, default=32, dest="self_prompt")
    ap.add_argument("--self-ratio", type=float, default=0.25, dest="self_ratio",
                    help="训练 batch 里来自 self 池的比例上限")
    ap.add_argument("--self-temp", type=float, default=1.0, dest="self_temp")
    ap.add_argument("--self-topk", type=int, default=40, dest="self_topk")
    ap.add_argument("--self-start", type=int, default=0, dest="self_start",
                    help="从第几步开始跑主动学通道（先让模型练强一点）")
    ap.add_argument("--decay-lambda", type=float, default=0.0, dest="decay_lambda")
    ap.add_argument("--hit-bonus", type=float, default=0.0, dest="hit_bonus")
    ap.add_argument("--lex-weight", type=float, default=2.0, dest="lex_weight")
    ap.add_argument("--recency-slots", type=int, default=0, dest="recency_slots")
    ap.add_argument("--memory-off", action="store_true", dest="memory_off",
                    help="消融：关闭记忆读取（GridOnly 才有）")
    ap.add_argument("--jepa-weight", type=float, default=0.0, dest="jepa_weight",
                    help="JEPA 式 latent 预测目标的权重（0=关）：预测下一段的隐状态")
    ap.add_argument("--jepa-horizon", type=int, default=1, dest="jepa_horizon",
                    help="JEPA 前瞻步数：预测 t+1..t+H 段的 latent")
    ap.add_argument("--ret-weight", type=float, default=0.0, dest="ret_weight",
                    help="\u8bb0\u5fc6\u68c0\u7d22\u5668\u5bf9\u6bd4\u5b66\u4e60\u635f\u5931\u6743\u91cd\uff080=\u5173\uff1b\u6b63\u6837\u672c=\u4e0a\u4e00\u6bb5\u7684\u8bb0\u5fc6\u69fd\uff09")
    ap.add_argument("--ret-temp", type=float, default=0.1, dest="ret_temp",
                    help="\u5bf9\u6bd4\u5b66\u4e60\u6e29\u5ea6")
    ap.add_argument("--conv-dilation", type=int, default=1, dest="conv_dilation",
                    help="因果卷积膨胀系数（WaveNet 式，扩大感受野，无注意力）")
    ap.add_argument("--conv-dilation-cycle", default="", dest="conv_dilation_cycle",
                    help="多尺度膨胀循环，逗号分隔，如 1,2,4（第 i 层用 cycle[i%%len]）")
    ap.add_argument("--corpus-file", default=None, dest="corpus_file",
                    help="用这个纯文本文件训练（比如 E:\\wiki\\c4.txt）")
    ap.add_argument("--mem-as-vram", action="store_true", dest="mem_as_vram",
                    help="\u628a\u5185\u5b58\u5f53\u663e\u5b58\u7528\uff1aPYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\uff08+ \u63d0\u793a\u9a71\u52a8\u7ea7 sysmem fallback\uff09")
    args = ap.parse_args()

    if getattr(args, "mem_as_vram", False):
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        print("mem-as-vram: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (\u82e5\u4ecd OOM\uff0c\u5728 NVIDIA \u63a7\u5236\u9762\u677f\u628a python.exe \u7684 CUDA - Sysmem Fallback Policy \u8bbe\u4e3a Prefer Sysmem Fallback\uff0c\u9a71\u52a8\u7ea7\u300c\u5185\u5b58\u5f53\u663e\u5b58\u300d)")

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    tok = Tokenizer.from_file(BPE_PATH)
    vsize = tok.get_vocab_size()

    if args.corpus_file:
        print(f"语料：{args.corpus_file}")
        if os.path.exists(args.corpus_file + ".tokens.npy"):
            docs = []          # 有编码缓存：不必把 900MB 文本读进内存
        else:
            with open(args.corpus_file, "r", encoding="utf-8", errors="ignore") as fh:
                docs = [fh.read()]
    else:
        md, _ = gather(MD_ROOTS, (".md", ".txt"), args.md_mb)
        py, _ = gather(PY_ROOTS, (".py",), args.py_mb, skip=("test", "tests", "_vendor"))
        docs = md + py
    print(f"语料 {max(1, len(docs))} 篇，开始编码……", flush=True)
    t0 = time.time()
    # ⚠️ 用 array('i') 而不是 list：2 亿个 token 的 Python list 要吃掉 7GB 内存，
    # array 只要 4 字节/个（这里 1.5 亿 token ≈ 600MB）。
    import array

    # 编码缓存：2.7GB 语料每次编码要 6~20 分钟，续训时直接读 .tokens.npy
    import numpy as np
    cache = (args.corpus_file + ".tokens.npy") if args.corpus_file else None
    if cache and os.path.exists(cache):
        arr = np.load(cache, mmap_mode="r")
        print(f"从编码缓存加载 {cache}  ({arr.shape[0] / 1e6:.1f}M tokens)")
        data = torch.from_numpy(np.asarray(arr, dtype=np.int32)).long().to(device)
    else:
        ids = array.array("i")
        CHUNK = 1_000_000
        for i, d in enumerate(docs):
            # 大语料必须分块编码：一次 tok.encode(905MB) 会产出一个 2.3 亿 int 的
            # Python list（≈8GB），内存直接爆。分 1MB 一块后中间结果只有 ~30 万。
            for s in range(0, len(d), CHUNK):
                ids.extend(tok.encode(d[s: s + CHUNK]).ids)
            if (i + 1) % 400 == 0:
                print(f"  编码 {i + 1}/{len(docs)}  ({len(ids) / 1e6:.1f}M tokens)", flush=True)
        if cache:
            np.save(cache, np.frombuffer(ids, dtype=np.int32))
            print(f"编码缓存已存 {cache}")
        data = torch.frombuffer(ids, dtype=torch.int32).long().to(device)
    cut = int(data.numel() * 0.96)
    train, val = data[:cut], data[cut:]
    print(f"语料 {data.numel():,} tokens（{data.numel() / 1e6:.1f}M），"
          f"词表 {vsize}，编码耗时 {time.time() - t0:.0f}s")
    print(f"训练 {train.numel():,} / 验证 {val.numel():,}   "
          f"均匀猜测 bpc={math.log2(vsize):.2f}")

    cfg = TraceFormerConfig(
        vocab_size=vsize, d_model=args.d_model, n_heads=args.n_heads,
        n_layers=args.n_layers, d_ff=args.d_model * 4,
        segment_len=args.seg, max_seq_len=args.seq,
        n_l2=64, n_l3=256, n_slot_tokens=4, mem_topk=args.mem_topk,
        anchor_topk=args.anchor_topk, anchor_window=args.anchor_window,
        decay_lambda=args.decay_lambda, hit_bonus=args.hit_bonus,
        lex_weight=args.lex_weight,
        conv_kernel=5, recency_slots=args.recency_slots,
        conv_dilation=args.conv_dilation,
        conv_dilation_cycle=tuple(int(x) for x in args.conv_dilation_cycle.split(",") if x.strip()),
    )
    torch.manual_seed(getattr(args, "seed", 0))
    if args.arch == "transformer":
        from traceformer.models.lm import TinyStandardLM
        model = TinyStandardLM(cfg).to(device)
    elif args.arch == "trace":
        from traceformer.models.lm import TinyTraceformerLM
        model = TinyTraceformerLM(cfg).to(device)
    elif args.arch == "moe":
        from traceformer.models.moe_master_lm import MoeMasterLM
        model = MoeMasterLM(cfg).to(device)
    else:
        model = GridOnlyLM(cfg).to(device)
    if args.memory_off:
        model.memory_off = True
    if getattr(args, "resume", None):
        blob = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(blob["state_dict"])
        print(f"从 {os.path.basename(args.resume)} 续训（之前 best "
              f"{blob.get('best_bpc', float('nan')):.3f}）", flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"模型 {n_par:,} 参数   d={args.d_model} L={args.n_layers} "
          f"seg={args.seg} seq={args.seq} batch={args.batch}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    # ---- JEPA：预测下一段的 latent 表示（不猜 token，在表示空间里预测）----
    jepa_head = None
    if args.jepa_weight > 0:
        import torch.nn as nn
        jepa_head = nn.Sequential(
            nn.Linear(args.d_model, args.d_model), nn.GELU(),
            nn.Linear(args.d_model, args.d_model),
        ).to(device)
        opt = torch.optim.AdamW(
            list(model.parameters()) + list(jepa_head.parameters()),
            lr=args.lr, weight_decay=0.01)
    # 续训时**不要**用 OneCycle：它会从 max_lr 重新 warmup，把已经收敛的模型推开
    # （实测 step 500 时 val 从 7.37 涨到 7.49，白走 4000 步）。续训请用 --sched constant。
    if args.sched == "onecycle":
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr,
                                                    total_steps=args.steps, pct_start=0.05)
    elif args.sched == "cosine":
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)
    else:
        sched = None
    g = torch.Generator(device=device).manual_seed(7)
    evg = torch.Generator(device=device).manual_seed(999)
    vx, vy = sample_batch(val, args.eval_batch, args.seq, device, evg)

    best, t0 = float("inf"), time.time()
    # ---- 双通道：通道 B（主动学）自己生成 → 审 → 回灌 self 池 ----
    reviewer = DocumentReviewer() if args.self_channel else None
    self_buf = torch.empty(0, dtype=torch.long, device=device)
    n_self_gen = n_self_acc = 0
    from contextlib import nullcontext

    amp = (torch.amp.autocast("cuda", dtype=torch.bfloat16)
           if device.type == "cuda" else nullcontext())
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        lval = 0.0
        for _ in range(args.accum):
            if (args.self_channel and self_buf.numel() > args.seq + 2
                    and torch.rand(1, generator=g, device=device).item() < args.self_ratio):
                x, y = sample_batch(self_buf, args.batch, args.seq, device, g)
            else:
                x, y = sample_batch(train, args.batch, args.seq, device, g)
            with amp:
                routing = None
                if args.jepa_weight > 0 and args.ret_weight > 0:
                    logits, hidden, routing = model(x, return_hidden=True, return_routing=True)
                elif args.jepa_weight > 0:
                    logits, hidden = model(x, return_hidden=True)
                elif args.ret_weight > 0:
                    logits, routing = model(x, return_routing=True)
                    hidden = None
                else:
                    logits, hidden = model(x), None
                loss = F.cross_entropy(logits.reshape(-1, vsize), y.reshape(-1)) / args.accum
                if hidden is not None:
                    bs, nl, dd = hidden.shape
                    kk = nl // args.seg
                    hs = hidden[:, :kk * args.seg].view(bs, kk, args.seg, dd).mean(dim=2)
                    if hs.shape[1] > 1:
                        jl = 0.0
                        nh = 0
                        for hz in range(1, args.jepa_horizon + 1):
                            if hs.shape[1] > hz:
                                tgt = hs[:, hz:].detach()
                                prd = jepa_head(hs[:, :-hz])
                                jl = jl + (1.0 - (F.normalize(prd.float(), dim=-1)
                                                  * F.normalize(tgt.float(), dim=-1)).sum(-1).mean())
                                nh += 1
                        if nh:
                            jl = jl / nh
                            loss = loss + args.jepa_weight * jl / args.accum
                if routing is not None:
                    rl = routing_contrastive(routing, args.ret_temp)
                    if rl is not None:
                        loss = loss + args.ret_weight * rl / args.accum
            loss.backward()
            lval += float(loss.detach())
        loss = torch.tensor(lval, device=device)  # 仅用于打印
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if sched is not None:
            sched.step()
        if step % args.eval_every == 0 or step == 1:
            model.eval()
            with torch.no_grad():
                # 分块评估：整批 logits [B,512,16384] 在 6GB 卡上会撑爆（32×512×16384×4=1GB）
                ev_batch = max(1, args.eval_batch)
                tot_loss, tot_n = 0.0, 0
                for i in range(0, vx.shape[0], ev_batch):
                    lg = model(vx[i:i + ev_batch])
                    tot_loss += float(F.cross_entropy(
                        lg.reshape(-1, vsize), vy[i:i + ev_batch].reshape(-1),
                        reduction="sum"))
                    tot_n += lg.shape[0] * lg.shape[1]
                vl = tot_loss / max(tot_n, 1)
            model.train()
            bpc = vl / math.log(2)
            improved = bpc < best
            if improved:
                best = bpc
            print(f"  step {step:>6}  train={float(loss.detach()):.3f}  "
                  f"val_bpc={bpc:.3f}  best={best:.3f}  "
                  f"({(time.time() - t0) / step * 1000:.0f} ms/step)"
                  f"{'  ← 存盘' if improved else ''}", flush=True)
            # ⚠️ 只在**变好**的时候存盘。docs/17 的教训：按步数无脑覆盖，
            # 最后留在磁盘上的一定是过拟合那一版。
            if improved:
                torch.save({"state_dict": model.state_dict(), "cfg": vars(cfg),
                            "arch": args.arch, "tokenizer": "bpe",
                            "tokenizer_path": BPE_PATH, "best_bpc": best,
                            "steps": args.steps, "stopped_at": step,
                            "vocab_size": vsize},
                           os.path.join(CKPT, f"{args.tag}.pt"))

        # ---- 通道 B：自己生成 → 审 → 回灌（self-channel）----
        if (args.self_channel and step % args.self_channel == 0
                and step >= args.self_start):
            model.eval()
            with torch.no_grad():
                b, p = args.self_samples, args.self_prompt
                idxs = torch.randint(0, train.numel() - p - 1, (b,),
                                     device=device, generator=g)
                offs = idxs.unsqueeze(1) + torch.arange(p, device=device).unsqueeze(0)
                buf = train[offs].long()
                for _ in range(args.self_len):
                    inp = buf[:, -args.seq:] if buf.shape[1] > args.seq else buf
                    logits = model(inp)
                    last = logits[:, -1, :].float() / max(args.self_temp, 1e-5)
                    if args.self_topk:
                        kth = torch.topk(last, min(args.self_topk, last.shape[-1]),
                                         dim=-1).values[..., -1:]
                        last = last.masked_fill(last < kth, float("-inf"))
                    probs = torch.softmax(last, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                    buf = torch.cat([buf, nxt], dim=1)
                kept = 0
                for i in range(b):
                    text = tok.decode(buf[i].tolist())
                    r = reviewer.review(text)
                    if r.accept:
                        self_buf = torch.cat([self_buf, buf[i]])
                        kept += 1
            model.train()
            n_self_gen += b
            n_self_acc += kept
            print(f"    [self-channel] step {step}: accepted {kept}/{b}  "
                  f"pool {self_buf.numel()} tok  (cum {n_self_acc}/{n_self_gen})",
                  flush=True)

    out = os.path.join(CKPT, f"{args.tag}.pt")
    print(f"\n✅ {out}  {n_par:,} 参数  best bpc {best:.3f}  "
          f"{time.time() - t0:.0f}s")
    print(f"（字符级基线是 1.853 bpc / 2109 词表 —— 注意两者词表不同，"
          f"bpc 不能直接横比，要看生成质量和 bits/字符）")


if __name__ == "__main__":
    main()
