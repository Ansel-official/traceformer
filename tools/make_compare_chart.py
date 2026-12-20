"""把 .work/train_*.log 里的 val_bpc 曲线画成一张 SVG 对比图（给 docs 用）。"""
from __future__ import annotations

import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.dirname(ROOT)
OUT = os.path.join(ROOT, "docs", "compare.svg")

STEP_RE = re.compile(
    r"step\s+(\d+)\s+train=([\d.]+)\s+val_bpc=([\d.]+)\s+best=([\d.]+)")

SERIES = [
    ("train_c4090d_tf_60k.log", "Transformer 126M (60k)", "#79c0ff"),
    ("train_c4090d_trace_60k.log", "Trace 150M seg256+topk8 (60k)", "#7ee787"),
    ("train_c4090d_trace_340m_60k.log", "Trace 340M seg256+topk8 (60k)", "#ffa657"),
    ("train_c4090d_trace_anchor_60k.log", "Trace 150M anchor (60k)", "#d2a8ff"),
    ("train_c4090d_seg256_topk8.log", "Trace 150M seg256+topk8 (30k)", "#8b949e"),
]


def read_curve(path: str):
    xs, ys = [], []
    if not os.path.exists(path):
        return xs, ys
    raw = open(path, "rb").read()
    text = raw.decode("utf-16", "ignore") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") \
        else (raw.decode("utf-16-le", "ignore") if b"\x00" in raw[:200] else raw.decode("utf-8", "ignore"))
    for line in text.splitlines():
        m = STEP_RE.search(line)
        if m:
            xs.append(int(m.group(1)))
            ys.append(float(m.group(3)))
    return xs, ys


def main() -> None:
    curves = []
    for fn, name, color in SERIES:
        xs, ys = read_curve(os.path.join(WORK, ".work", fn))
        if xs:
            curves.append((name, color, xs, ys))

    W, H = 980, 460
    L, R, T, B = 64, 200, 30, 46
    lo, hi = 5.6, 9.0
    max_s = max(max(c[2]) for c in curves)

    def X(s):
        return L + s / max_s * (W - L - R)

    def Y(v):
        return T + (hi - v) / (hi - lo) * (H - T - B)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}">',
             f'<rect width="{W}" height="{H}" fill="#0d1117"/>',
             f'<text x="{L}" y="20" fill="#e6edf3" font-size="15" font-family="Segoe UI">'
             f'Trace Infer vs Transformer — val bpc (C4, 3 shards)</text>']
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        y = Y(v)
        parts.append(f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="#30363d"/>')
        parts.append(f'<text x="{L - 8}" y="{y + 4:.1f}" fill="#8b949e" font-size="11" '
                     f'text-anchor="end" font-family="Segoe UI">{v:.2f}</text>')
    parts.append(f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H - B}" stroke="#30363d"/>')
    parts.append(f'<line x1="{L}" y1="{H - B}" x2="{W - R}" y2="{H - B}" stroke="#30363d"/>')
    parts.append(f'<text x="{(L + W - R) / 2}" y="{H - 12}" fill="#8b949e" font-size="11" '
                 f'text-anchor="middle" font-family="Segoe UI">step</text>')

    for i, (name, color, xs, ys) in enumerate(curves):
        pts = " ".join(f"{X(s):.1f},{Y(v):.1f}" for s, v in zip(xs, ys))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="1.8"/>')
        parts.append(f'<text x="{W - R + 8}" y="{T + 16 + i * 18}" fill="{color}" '
                     f'font-size="11" font-family="Segoe UI">{name}  ({min(ys):.3f})</text>')

    parts.append("</svg>")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(parts))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
