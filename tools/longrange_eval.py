"""长程重复测试：当答案出现在**局部窗口之外**时，记忆到底帮不帮忙？

思路：在真实中文 C4 文档里找"同一个 token 前面出现过、但间隔超过一个段"的位置。
这些位置光靠卷积（感受野 ~33）+ 段内窗口（64）是看不到答案的 —— 只有记忆能拿过去。

对每个这样的位置，比记忆 ON / OFF 的负对数似然（NLL）。

    python tools/longrange_eval.py --ckpt checkpoints/grid_c4.pt --windows 24
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from traceformer.config import TraceFormerConfig  # noqa: E402
from traceformer.models import GridOnlyLM  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "checkpoints", "grid_c4.pt"))
    ap.add_argument("--corpus", default=r"E:\wiki\c4.txt")
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--seg", type=int, default=64)
    ap.add_argument("--windows", type=int, default=24)
    ap.add_argument("--tail-mb", type=float, default=4.0, dest="tail_mb")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))
    blob = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = TraceFormerConfig(**blob["cfg"])
    model = GridOnlyLM(cfg).to(device).eval()
    model.load_state_dict(blob["state_dict"])

    tok = Tokenizer.from_file(os.path.join(ROOT, "checkpoints", "bpe.json"))
    size = os.path.getsize(args.corpus)
    with open(args.corpus, "r", encoding="utf-8", errors="ignore") as fh:
        fh.seek(int(size * 0.96))
        text = fh.read(int(args.tail_mb * 1024 * 1024))
    ids = torch.tensor(tok.encode(text).ids, dtype=torch.long, device=device)

    seq, seg = args.seq, args.seg
    g = torch.Generator(device=device).manual_seed(0)
    starts = [int(torch.randint(0, max(1, ids.numel() - seq - 1), (1,),
                                generator=g, device=device).item())
              for _ in range(args.windows)]

    def run(memory_on: bool):
        """返回 (远距离重复位置 NLL 均值, 其它位置 NLL 均值, 计数)"""
        model.memory_off = not memory_on
        far_nll = far_cnt = near_nll = near_cnt = 0.0
        with torch.no_grad():
            for s in starts:
                chunk = ids[s: s + seq + 1]
                x, y = chunk[:-1].unsqueeze(0), chunk[1:].unsqueeze(0)      # [1,seq]
                st = model.init_state(1, device)
                logits = model(x, state=st)
                nll = F.cross_entropy(logits[0], y[0], reduction="none")    # [seq]

                # 判断每个位置 y[t] 是否在更早（> seg 之外）出现过
                seen: dict[int, int] = {}
                toks = y[0].tolist()
                for t, tv in enumerate(toks):
                    last = seen.get(tv, -10**9)
                    if last >= 0 and (t - last) > seg:
                        far_nll += float(nll[t])
                        far_cnt += 1
                    else:
                        near_nll += float(nll[t])
                        near_cnt += 1
                    seen[tv] = t
        model.memory_off = False
        return (far_nll / max(far_cnt, 1), far_cnt,
                near_nll / max(near_cnt, 1), near_cnt)

    on_far, on_fcnt, on_near, on_ncnt = run(True)
    off_far, off_fcnt, off_near, off_ncnt = run(False)

    import math

    print("=" * 70)
    print(f"长程重复测试   seq={seq} seg={seg} windows={args.windows}")
    print("=" * 70)
    print(f"  远距离重复位置（答案在 >{seg} token 之前出现过）  共 {int(on_fcnt)} 个")
    print(f"    记忆 ON  NLL = {on_far:.4f}")
    print(f"    记忆 OFF NLL = {off_far:.4f}")
    print(f"    记忆带来的下降 = {off_far - on_far:+.4f}"
          f"  （正数 = 记忆有用）")
    print()
    print(f"  其它位置（局部可见）  共 {int(on_ncnt)} 个")
    print(f"    记忆 ON  NLL = {on_near:.4f}")
    print(f"    记忆 OFF NLL = {off_near:.4f}")
    print()
    print(f"  折算成 bpc（÷ln2）：远距离 {on_far / math.log(2):.3f} vs "
          f"{off_far / math.log(2):.3f}")


if __name__ == "__main__":
    main()
