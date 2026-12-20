"""周期性把云上训练日志拉回本地 .work/（给看板用）。

python tools/sync_logs.py          # 每 300s 拉一次
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.dirname(ROOT)

JOBS = [
    ("remote_creds_6000dnew.json", "/root/autodl-tmp/train_dil1248.log",
     os.path.join(WORK, ".work", "train_c6000d_dil1248.log")),
    ("remote_creds_6000dnew.json", "/root/autodl-tmp/train_340m.log",
     os.path.join(WORK, ".work", "train_c6000d_340m.log")),
    ("remote_creds_6000dnew.json", "/root/autodl-tmp/train_530m.log",
     os.path.join(WORK, ".work", "train_c6000d_530m.log")),
    ("remote_creds_6000dnew.json", "/root/autodl-tmp/train_1300m.log",
     os.path.join(WORK, ".work", "train_c6000d_1300m.log")),
    ("remote_creds_6000dnew.json", "/root/autodl-tmp/train_trace_500m.log",
     os.path.join(WORK, ".work", "train_c6000d_trace500m.log")),
    ("remote_creds_3080new.json", "/root/autodl-tmp/train_dil1248.log",
     os.path.join(WORK, ".work", "train_c3080_dil1248.log")),
    ("remote_creds_2080x2.json", "/root/autodl-tmp/train_dil1248.log",
     os.path.join(WORK, ".work", "train_c2080x2_dil1248.log")),
    ("remote_creds_2080x2.json", "/root/autodl-tmp/train_dil1248_b.log",
     os.path.join(WORK, ".work", "train_c2080x2_dil1248_b.log")),
    ("remote_creds_2080x2.json", "/root/autodl-tmp/train_trace.log",
     os.path.join(WORK, ".work", "train_c2080x2_trace.log")),
    ("remote_creds_2080x2.json", "/root/autodl-tmp/train_trace_seg128.log",
     os.path.join(WORK, ".work", "train_c2080x2_trace_seg128.log")),
    ("remote_creds_3080new.json", "/root/autodl-tmp/train_trace_mem8.log",
     os.path.join(WORK, ".work", "train_c3080_trace_mem8.log")),
    ("remote_creds_4090d.json", "/root/autodl-tmp/train_trace_seg256.log",
     os.path.join(WORK, ".work", "train_c4090d_trace_seg256.log")),
    ("remote_creds_4090d.json", "/root/autodl-tmp/train_trace_seg256_topk8.log",
     os.path.join(WORK, ".work", "train_c4090d_seg256_topk8.log")),
    ("remote_creds_4090d.json", "/root/autodl-tmp/train_trace_seg512.log",
     os.path.join(WORK, ".work", "train_c4090d_seg512.log")),
    ("remote_creds_4090d.json", "/root/autodl-tmp/train_trace_60k.log",
     os.path.join(WORK, ".work", "train_c4090d_trace_60k.log")),
    ("remote_creds_4090d.json", "/root/autodl-tmp/train_tf_60k.log",
     os.path.join(WORK, ".work", "train_c4090d_tf_60k.log")),
    ("remote_creds_4090d.json", "/root/autodl-tmp/train_trace_340m_60k.log",
     os.path.join(WORK, ".work", "train_c4090d_trace_340m_60k.log")),
    ("remote_creds_4090d.json", "/root/autodl-tmp/train_trace_anchor_60k.log",
     os.path.join(WORK, ".work", "train_c4090d_trace_anchor_60k.log")),
    ("remote_creds_4090d.json", "/root/autodl-tmp/train_trace_seed1_60k.log",
     os.path.join(WORK, ".work", "train_c4090d_trace_seed1_60k.log")),
    ("remote_creds_4090d.json", "/root/autodl-tmp/train_trace_340m_b.log",
     os.path.join(WORK, ".work", "train_c4090d_trace_340m_b.log")),
    ("remote_creds_4090d.json", "/root/autodl-tmp/train_trace_seed1_fresh.log",
     os.path.join(WORK, ".work", "train_c4090d_trace_seed1_fresh.log")),
    ("remote_creds_4090d.json", "/root/autodl-tmp/train_tf_290m_lr15.log",
     os.path.join(WORK, ".work", "train_c4090d_tf_290m_lr15.log")),
    ("remote_creds_4090d.json", "/root/autodl-tmp/train_trace_seed1_b.log",
     os.path.join(WORK, ".work", "train_c4090d_trace_seed1_b.log")),
    ("remote_creds_6000d_a.json", "/root/autodl-tmp/train_trace_340m_s1.log",
     os.path.join(WORK, ".work", "train_c6000d_a_trace_340m_s1.log")),
    ("remote_creds_6000d_b.json", "/root/autodl-tmp/train_tf_150m_s1.log",
     os.path.join(WORK, ".work", "train_c6000d_b_tf_150m_s1.log")),
    ("remote_creds_6000d_b.json", "/root/autodl-tmp/train_trace_150m_seed2.log",
     os.path.join(WORK, ".work", "train_c6000d_b_trace_150m_seed2.log")),
    ("remote_creds_3080new.json", "/root/autodl-tmp/train_dil1248_9s.log",
     os.path.join(WORK, ".work", "train_c3080_9s.log")),
    ("remote_creds_2080.json", "/root/autodl-tmp/train_dil1248.log",
     os.path.join(WORK, ".work", "train_c2080_dil1248.log")),
    ("remote_creds_v100.json", "/root/autodl-tmp/train_dil1248.log",
     os.path.join(WORK, ".work", "train_cv100_dil1248.log")),
    ("remote_creds_3080c.json", "/root/autodl-tmp/train_dil1248_9s.log",
     os.path.join(WORK, ".work", "train_c555_9s.log")),
]


def main() -> None:
    rp = os.path.join(ROOT, "tools", "remote.py")
    while True:
        for cf, src, dst in JOBS:
            try:
                env = dict(os.environ)
                env["REMOTE_CREDS"] = os.path.join(ROOT, ".work", cf)
                tmp = dst + ".tmp"
                rc = subprocess.run([sys.executable, rp, "get", src, tmp],
                                    cwd=ROOT, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL, timeout=90, env=env).returncode
                if rc != 0 or not os.path.exists(tmp):
                    continue
                old = open(dst, "rb").read() if os.path.exists(dst) else None
                new = open(tmp, "rb").read()
                if old != new:
                    os.replace(tmp, dst)      # 内容变了才写 → mtime 反映"最后一次进展"
                else:
                    os.remove(tmp)
            except Exception:
                pass
        time.sleep(300)


if __name__ == "__main__":
    main()
