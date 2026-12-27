"""JEPA 表示塌缩检查（防塌陷监视）。

用法：
    python tools/collapse_check.py --ckpt checkpoints/grid_30m_jepa.pt

指标（对验证集的段级隐表示 [B,K,D]）：
  - latent_std   逐维标准差均值（塌缩 → 0）
  - eff_rank     有效秩 = exp(熵 of 归一化奇异值) / D
  - mean_cos     段表示两两余弦的均值（塌缩 → 1）
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from traceformer.config import TraceFormerConfig  # noqa: E402


def _build_model(cfg, sd):
    """按 state_dict 自动选架构（grid / trace / transformer / moe）。"""
    keys = set(sd.keys())
    if any(k.startswith("blocks.0.attn.") for k in keys):
        from traceformer.models.lm import TinyTraceformerLM as M
    elif any(k.startswith("blocks.0.ff.experts.") for k in keys):
        from traceformer.models.moe_master_lm import MoeMasterLM as M
    elif any(k.startswith("blocks.0.ffn.") for k in keys):
        from traceformer.models.lm import TinyStandardLM as M
    else:
        from traceformer.models.grid_only import GridOnlyLM as M
    return M(cfg)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--corpus", default=r"E:\wiki\c4_all.txt")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = TraceFormerConfig(**blob["cfg"])
    model = _build_model(cfg, blob["state_dict"]).to(args.device)
    model.load_state_dict(blob["state_dict"])
    model.eval()

    arr = np.load(args.corpus + ".tokens.npy", mmap_mode="r")
    data = torch.from_numpy(np.asarray(arr, dtype=np.int32)).long().to(args.device)
    n = data.numel()
    offs = torch.arange(args.seq + 1, device=args.device).unsqueeze(0) + \
        torch.randint(0, n - args.seq - 2, (args.batch, 1), device=args.device)
    x = data[offs][:, :-1]

    with torch.no_grad():
        _, hid = model(x, return_hidden=True)              # [B,N,D]
        seg = cfg.segment_len
        b, L, d = hid.shape
        k = L // seg
        hs = hid[:, :k * seg].view(b, k, seg, d).mean(2)   # [B,K,D]
        hs = hs.reshape(-1, d).float()
        hs = hs - hs.mean(0, keepdim=True)
        latent_std = float(hs.std(0).mean())
        # effective rank from singular values
        sv = torch.linalg.svdvals(hs)
        sv = sv / sv.sum().clamp_min(1e-8)
        ent = float(-(sv * sv.log().clamp_min(-30)).sum())
        eff_rank = float(math.exp(ent) / d)
        hn = torch.nn.functional.normalize(hs, dim=-1)
        cos = hn @ hn.T
        mean_cos = float((cos.sum() - cos.diag().sum()) / (cos.numel() - cos.shape[0]))

    print(f"ckpt={os.path.basename(args.ckpt)}")
    print(f"  latent_std  = {latent_std:.4f}   (塌缩→0)")
    print(f"  eff_rank    = {eff_rank:.4f}   (塌缩→0，满秩→1)")
    print(f"  mean_cos    = {mean_cos:.4f}   (塌缩→1)")


if __name__ == "__main__":
    main()
