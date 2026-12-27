"""数据看板（PNG）—— 汇总本地 + 远端训练进度，供微信汇报截图。

用法：
    python tools/board.py --out ../board/board.png
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WORK = os.path.join(os.path.dirname(ROOT), ".work")
CREDS_DIR = os.path.join(ROOT, ".work")

STEP_RE = re.compile(r"step\s+(\d+)\s+train=([\d.]+)\s+val_bpc=([\d.]+)\s+best=([\d.]+)\s+\((\d+) ms/step\)")
DONE_RE = re.compile(r"✅.*best bpc ([\d.]+)\s+(\d+)s")

# job → (creds file, log path, 标签)
REMOTE_JOBS = [
    ("new5", "/root/autodl-tmp/traceformer/chain_510d.log", "510 · 4090D · TF 4096 60k"),
    ("new6", "/root/autodl-tmp/chain_389c.log", "389 · 3090 · TF 2048 60k s1"),
    ("new7", "/root/autodl-tmp/chain_115b.log", "115 · 3080Ti · MoeMasterLM 30M 1024 60k"),
]
LOCAL_JOBS = [
    (os.path.join(WORK, "local_trace30m_seq2048_60k.log"), "本地 · 3050 · 30M Trace 2048 60k"),
    (os.path.join(WORK, "local_tf30m_seq2048_60k.log"), "本地 · 3050 · 30M TF 2048 60k"),
]


def _tail_remote(creds: str, path: str) -> str:
    env = dict(os.environ, REMOTE_CREDS=os.path.join(CREDS_DIR, f"remote_creds_{creds}.json"))
    try:
        out = subprocess.run([sys.executable, os.path.join(HERE, "remote.py"), "run",
                              f"grep -E 'step|✅|模型' {path} | tail -n 3"],
                             capture_output=True, text=True, timeout=90, env=env, encoding="utf-8", errors="ignore")
        return out.stdout or ""
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def _tail_file(p: str) -> str:
    try:
        raw = open(p, "rb").read()
        if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
            txt = raw.decode("utf-16", errors="ignore")
        else:
            try:
                txt = raw.decode("utf-8")
            except UnicodeDecodeError:
                txt = raw.decode("utf-16-le", errors="ignore")
        return "\n".join(txt.splitlines()[-8:])
    except Exception as e:  # noqa: BLE001
        return f"ERR {e}"


def parse_one(text: str):
    best_step, best_bpc, ms, done = 0, None, None, None
    for ln in text.splitlines():
        m = STEP_RE.search(ln)
        if m:
            best_step = int(m.group(1))
            best_bpc = float(m.group(4))
            ms = int(m.group(5))
        m2 = DONE_RE.search(ln)
        if m2:
            done = float(m2.group(1))
    if done is not None:
        best_bpc = done
    return best_step, best_bpc, ms, done


def collect():
    rows = []
    for creds, path, label in REMOTE_JOBS:
        txt = _tail_remote(creds, path)
        rows.append((label, *parse_one(txt)))
    for path, label in LOCAL_JOBS:
        txt = _tail_file(path)
        rows.append((label, *parse_one(txt)))
    return rows


KEY_RESULTS = [
    ("seq4096 · 60k", "Trace 5.165（完成）· TF 60k 在跑"),
    ("seq2048 · 60k", "Trace 5.244/5.258/5.247（均值 5.250）· TF 5.309/5.369 → −0.059 / −0.119"),
    ("seq4096 · 15k", "Trace 5.676 · TF 5.907 → −0.231"),
    ("seq1024 · 60k", "Trace 5.914 · TF 5.801 → +0.113（TF 好）"),
    ("seq2048 · 15k", "Trace 5.680 · TF 5.769 → −0.089"),
    ("seq512 · 60k", "Trace 5.743 · TF 5.767 → −0.024"),
    ("30M seq1024 · 60k", "Trace 6.489 · TF 6.454 → +0.035"),
    ("A800 消融", "seq2048 memON 6.819 · seq128 memON 9.686（memOFF 重跑中）"),
]


def render(rows, out_path: str, title: str = "Traceformer 数据看板"):
    from PIL import Image, ImageDraw, ImageFont

    W, H = 1280, 860
    img = Image.new("RGB", (W, H), (250, 250, 252))
    d = ImageDraw.Draw(img)
    try:
        f_big = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 34)
        f_mid = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 24)
        f = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 20)
        f_sm = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 17)
    except Exception:
        f_big = f_mid = f = f_sm = ImageFont.load_default()

    d.rectangle([0, 0, W, 70], fill=(32, 60, 110))
    d.text((24, 16), title, font=f_big, fill=(255, 255, 255))
    now = time.strftime("%Y-%m-%d %H:%M")
    d.text((W - 230, 26), now, font=f_mid, fill=(200, 220, 255))

    y = 92
    d.text((24, y), "① 正在跑 / 最新进度", font=f_mid, fill=(20, 30, 60))
    y += 38
    hdr = ["任务", "步数", "best bpc", "ms/步", "状态"]
    xs = [24, 500, 660, 800, 930]
    for x, h in zip(xs, hdr):
        d.text((x, y), h, font=f_sm, fill=(90, 100, 120))
    y += 26
    d.line([24, y, W - 24, y], fill=(200, 205, 215))
    y += 8
    for label, step, bpc, ms, done in rows:
        status = "完成" if done is not None else ("跑着" if step else "—")
        d.text((24, y), label, font=f, fill=(20, 30, 50))
        d.text((500, y), f"{step:,}" if step else "—", font=f, fill=(20, 30, 50))
        d.text((660, y), f"{bpc:.3f}" if bpc is not None else "—", font=f, fill=(200, 40, 40) if done is not None else (20, 30, 50))
        d.text((800, y), f"{ms}" if ms else "—", font=f, fill=(20, 30, 50))
        d.text((930, y), status, font=f, fill=(20, 120, 40) if done is not None else (180, 120, 20))
        y += 34
    y += 14
    d.text((24, y), "② 今日关键结果（同 tokens 245.8M，bpc↓）", font=f_mid, fill=(20, 30, 60))
    y += 38
    for k, v in KEY_RESULTS:
        d.text((24, y), k, font=f, fill=(20, 30, 50))
        d.text((300, y), v, font=f, fill=(60, 70, 90))
        y += 32
    y += 10
    d.text((24, y), "Traceformer · Trace Infer / Grid Core / TSC / Perception / MoE Master · © Ansel", font=f_sm, fill=(120, 130, 150))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    img.save(out_path)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(ROOT), "board", "board.png"))
    ap.add_argument("--json", default=None, help="从 JSON 读 rows（调试用）")
    a = ap.parse_args()
    rows = json.load(open(a.json, encoding="utf-8")) if a.json else collect()
    p = render(rows, a.out)
    print("board:", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
