"""一条命令跑起来：检查模型 -> 起网页 demo -> 打印地址。

    python tools/quickstart.py

如果还没有 checkpoint，会先训一个"够看"的小模型（约 3 分钟），再起服务。
"""
from __future__ import annotations

import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT_DIR = os.path.join(ROOT, "checkpoints")
# 优先用中文 C4 版（真实语料，生成最像话）；其次 BPE 版；最后字符级
CANDIDATES = ["grid_c4_xl.pt", "grid_c4_big.pt", "grid_c4.pt", "grid_bpe.pt", "grid_only.pt"]
PY = sys.executable


def pick_ckpt() -> str | None:
    for name in CANDIDATES:
        p = os.path.join(CKPT_DIR, name)
        if os.path.exists(p):
            return p
    return None


def main() -> None:
    os.chdir(ROOT)
    ckpt = pick_ckpt()
    if ckpt is None:
        print("没有找到模型，先训一个（约 3 分钟）……")
        subprocess.run([PY, "tools/train_grid_only.py", "--steps", "1500",
                        "--d-model", "192", "--n-layers", "6"], check=False)
        ckpt = pick_ckpt()
    if ckpt is None:
        raise SystemExit("训练失败，请手动跑 tools/train_grid_only.py")
    print(f"使用模型：{os.path.basename(ckpt)}")

    print("\n" + "=" * 60)
    print("  打开浏览器访问： http://127.0.0.1:8910/")
    print("  按 Ctrl+C 退出")
    print("=" * 60 + "\n")
    subprocess.run([PY, "tools/web_demo.py", "--port", "8910", "--ckpt", ckpt])


if __name__ == "__main__":
    main()
