"""发布前收尾自检：跑分汇总 + 自审查（测试/安全红队）+ 对比图 → docs/release-report.md

    python tools/release_check.py
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.dirname(ROOT)
OUT = os.path.join(ROOT, "docs", "release-report.md")

STEP_RE = re.compile(
    r"step\s+(\d+)\s+train=([\d.]+)\s+val_bpc=([\d.]+)\s+best=([\d.]+)\s+\((\d+) ms/step\)")
MODEL_RE = re.compile(r"模型\s+([\d,]+)\s+参数")


def collect():
    rows = []
    w = os.path.join(WORK, ".work")
    for fn in os.listdir(w):
        if not (fn.startswith("train_") and fn.endswith(".log")):
            continue
        name = fn[6:-4]
        raw = open(os.path.join(w, fn), "rb").read()
        text = raw.decode("utf-16", "ignore") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") \
            else (raw.decode("utf-16-le", "ignore") if b"\x00" in raw[:200] else raw.decode("utf-8", "ignore"))
        best = None
        steps = 0
        ms = None
        params = None
        for line in text.splitlines():
            m = STEP_RE.search(line)
            if m:
                steps = int(m.group(1))
                v = float(m.group(4))
                best = v if best is None else min(best, v)
                ms = int(m.group(5))
            mm = MODEL_RE.search(line)
            if mm:
                params = int(mm.group(1).replace(",", ""))
        if best is not None:
            rows.append((name, best, steps, ms, params))
    rows.sort(key=lambda r: r[1])
    return rows


def main() -> None:
    rows = collect()
    lines = ["# 发布自检报告（release_check）", "",
             f"生成时间：{time.strftime('%Y-%m-%d %H:%M')}", "",
             "## 1. 跑分汇总（best bpc，越低越好）", "",
             "| run | best bpc | 步数 | ms/step | 参数 |", "|---|---|---|---|---|"]
    for name, best, steps, ms, params in rows[:30]:
        lines.append(f"| {name} | {best} | {steps} | {ms or '-'} | "
                     f"{(params or 0)/1e6:.1f}M |")

    # 自审查：单测
    r = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
                       cwd=ROOT, capture_output=True, text=True)
    tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
    lines += ["", "## 2. 自审查：单元测试", "", f"```\n{' '.join(tail)}\n```"]

    # 自审查：安全红队
    r2 = subprocess.run([sys.executable, "tools/redteam_amphibolite.py"], cwd=ROOT,
                        capture_output=True, text=True)
    first = (r2.stdout or "").strip().splitlines()[:2]
    lines += ["", "## 3. 自审查：安全红队（Amphibolite）", "",
              f"```\n{chr(10).join(first)}\n```"]

    # 对比图
    subprocess.run([sys.executable, "tools/make_compare_chart.py"], cwd=ROOT,
                   capture_output=True)
    lines += ["", "## 4. 对比图", "", "![compare](compare.svg)", ""]

    open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
