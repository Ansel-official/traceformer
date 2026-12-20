"""GridOnlyLM 推理 CLI —— 没有 Transformer 的生成 + 记忆。

三种用法：

1) 直接续写
     python tools/infer.py --prompt "记忆是" --max-new 200

2) 先读一段材料进记忆，再续写
     python tools/infer.py --read docs/01-design-thesis-revised.md --prompt "记忆是"

3) 量化记忆：同一段文本冷启动 vs 读过之后的 bpc / 召回率
     python tools/infer.py --probe docs/19-memory-contributes-zero.md
     python tools/infer.py --memtest docs/01-design-thesis-revised.md

换了 BPE 之后，checkpoint 里带 `"tokenizer": "bpe"`，这里会自动识别。
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import GridOnlyLM  # noqa: E402
from traceformer.tokenizer import load_tokenizer  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path: str, device):
    blob = torch.load(path, map_location=device, weights_only=False)
    cfg = TraceFormerConfig(**blob["cfg"])
    model = GridOnlyLM(cfg).to(device).eval()
    model.load_state_dict(blob["state_dict"])
    tk = load_tokenizer(blob, os.path.join(ROOT, "checkpoints"))
    return model, cfg, tk, blob


def enc(text: str, tk, device) -> torch.Tensor:
    return torch.tensor([tk.encode(text)], dtype=torch.long, device=device)


@torch.no_grad()
def score(model, ids: torch.Tensor, state=None) -> float:
    """token 级 bits-per-token（不是 per-char，跨词表不可比）。"""
    if ids.shape[1] < 2:
        return float("nan")
    logits = model(ids, state=state)
    return float(F.cross_entropy(logits[0, :-1], ids[0, 1:])) / math.log(2)


def memtest(model, cfg, tk, device, text: str, trials: int = 8, need: int = 12) -> None:
    """记忆召回：从材料里挑片段，给前半段当提示，看能不能接出后半段。"""
    import random

    rng = random.Random(0)
    seg = cfg.segment_len
    hits_cold = hits_warm = total = 0
    for _ in range(trials):
        start = rng.randint(seg, max(seg + 1, len(text) - seg - need - 1))
        clue, truth = text[start - seg: start], text[start: start + need]
        if "\n" in truth or len(truth) < need:
            continue

        def run(warm: bool) -> int:
            st = model.init_state(1, device)
            if warm:
                model.forward(enc(text[: cfg.max_seq_len * 4], tk, device), state=st)
            ids = enc(clue + truth[:1], tk, device)
            out = model.generate(ids, max_new_tokens=need - 1, temperature=0.0, state=st)
            got = tk.decode(out[0, ids.shape[1]:].tolist())
            return sum(1 for a, b in zip(got, truth[1:]) if a == b)

        hits_cold += run(False)
        hits_warm += run(True)
        total += need - 1

    print("记忆召回测试（给前一段当提示，接出后面）")
    print(f"  冷启动   逐位命中 {hits_cold}/{total} = {hits_cold / max(total, 1):.1%}")
    print(f"  读过之后 逐位命中 {hits_warm}/{total} = {hits_warm / max(total, 1):.1%}")
    print(f"  记忆提升 = {(hits_warm - hits_cold) / max(total, 1):+.1%}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "grid_only.pt"))
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--read", default=None, help="先把这个文件读进记忆")
    ap.add_argument("--probe", default=None, help="对这段文本做冷/热两遍 bpc 对比")
    ap.add_argument("--memtest", default=None, help="记忆召回测试：从这份文件里挑片段")
    ap.add_argument("--max-new", type=int, default=200, dest="max_new")
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--top-k", type=int, default=40, dest="top_k")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    if not os.path.exists(args.ckpt):
        raise SystemExit(f"找不到模型：{args.ckpt}\n先跑 tools/train_grid_only.py")

    model, cfg, tk, blob = load(args.ckpt, device)
    torch.manual_seed(args.seed)
    print(f"模型 {os.path.basename(args.ckpt)}")
    print(f"  架构      GridOnlyLM（**无注意力**：因果卷积 + 记忆查表 + SwiGLU）")
    print(f"  分词      {tk.kind}  词表 {tk.vocab_size}")
    print(f"  参数      {sum(p.numel() for p in model.parameters()):,}")
    print(f"  段长/层数 {cfg.segment_len} / {cfg.n_layers}")
    print(f"  训练 bpc  {blob.get('best_bpc', float('nan')):.3f}"
          f"（{blob.get('steps', '?')} 步，token 级）")
    print()

    if args.memtest:
        raw = open(args.memtest, "r", encoding="utf-8", errors="ignore").read()
        memtest(model, cfg, tk, device, raw[: cfg.max_seq_len * 8])
        return

    if args.probe:
        text = open(args.probe, "r", encoding="utf-8", errors="ignore").read()
        text = text[: cfg.max_seq_len * 4]
        ids = enc(text, tk, device)
        cold = score(model, ids)
        warm_state = model.init_state(1, device)
        model.forward(ids[:, :-1], state=warm_state)
        warm = score(model, ids, state=warm_state)
        print("记忆收益测试（同一段文本，token 级 bpc）")
        print(f"  冷启动 bpc = {cold:.3f}")
        print(f"  读过之后 bpc = {warm:.3f}")
        print(f"  记忆带来的下降 = {cold - warm:+.3f}  （正数=记忆有用）")
        print(f"  记忆板：{model.memory_report(warm_state)}")
        return

    state = model.init_state(1, device)
    if args.read:
        text = open(args.read, "r", encoding="utf-8", errors="ignore").read()
        text = text[: cfg.max_seq_len * 8]
        model.forward(enc(text, tk, device), state=state)
        print(f"已读入 {args.read}（{len(text)} 字符） -> {model.memory_report(state)}\n")

    if args.prompt is None:
        print("没有 --prompt。加 --prompt \"...\" 来生成。")
        return

    ids = enc(args.prompt, tk, device)
    out = model.generate(ids, max_new_tokens=args.max_new, temperature=args.temperature,
                         top_k=args.top_k, state=state)
    print("=" * 70)
    print(args.prompt + tk.decode(out[0, ids.shape[1]:].tolist()))
    print("=" * 70)
    print(f"\n记忆板：{model.memory_report(state)}")


if __name__ == "__main__":
    main()
