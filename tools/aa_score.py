"""AA 式加权评分（Artificial Analysis 风格 · Traceformer 版）。

权重（同 docs/37）：质量 40% / 速度 20% / 成本 20% / 记忆 10% / 安全 10%

- 质量：Q = clamp(100 × (6.70 − bpc) / 1.10)   # 5.60 → 100，6.70 → 0
- 速度：S = clamp(100 × 50 / ms_step)            # 50ms/step → 100
- 成本：C = clamp(100 × 130M / params)
- 记忆 / 安全：实测代理指标（见 docs/44）

用法：python tools/aa_score.py
"""
from __future__ import annotations

TABLE_WIDTH = 96

MODELS = [
    # name, params, bpc, ms/step, mem_score, safety_score, note
    ("Transformer 126M", 126_260_736, 5.774, 52, 0, 50, "c4_all 3 片 · 150M 档 2 seed 均值"),
    ("Trace 150M", 128_674_572, 5.751, 57, 60, 90, "c4_all 3 片 · 150M 档 3 seed 均值"),
    ("Transformer 290M", 285_804_544, 5.666, 110, 0, 50, "c4_all 3 片 · 290M 档"),
    ("Trace 340M", 290_071_568, 5.658, 89, 60, 90, "c4_all 3 片 · 290M 档 seed1"),
    ("Transformer 30M", 29_600_000, 6.369, 150, 0, 50, "c4_all · 30M 档 · 20k"),
    ("Trace 30M", 25_992_584, 6.655, 150, 40, 90, "c4_all · 30M 档 · 20k"),
    ("GridOnly 150M", 150_037_248, 6.503, 470, 40, 50, "无注意力变体"),
    ("GridOnly 530M", 526_716_160, 6.372, 340, 40, 50, "无注意力变体"),
]


def clamp(x: float) -> float:
    return max(0.0, min(100.0, x))


def quality(bpc: float) -> float:
    return clamp(100.0 * (6.70 - bpc) / 1.10)


def speed(ms: float) -> float:
    return clamp(100.0 * 50.0 / ms)


def cost(params: int) -> float:
    return clamp(100.0 * 130_000_000 / params)


def score(bpc: float, ms: float, params: int, mem: float, safety: float) -> tuple[float, float, float, float, float, float]:
    q, s, c = quality(bpc), speed(ms), cost(params)
    total = 0.4 * q + 0.2 * s + 0.2 * c + 0.1 * mem + 0.1 * safety
    return q, s, c, mem, safety, total


def main() -> None:
    rows = []
    for name, params, bpc, ms, mem, safety, note in MODELS:
        q, s, c, m, sa, total = score(bpc, ms, params, mem, safety)
        rows.append((name, params, bpc, ms, q, s, c, m, sa, total, note))
    rows.sort(key=lambda r: -r[9])
    print(f"{'模型':<22}{'参数':>12}{'bpc':>8}{'ms/step':>9}{'质量':>7}{'速度':>7}{'成本':>7}{'记忆':>7}{'安全':>7}{'总分':>8}")
    print("-" * TABLE_WIDTH)
    for name, params, bpc, ms, q, s, c, m, sa, total, note in rows:
        print(f"{name:<22}{params/1e6:>10.1f}M{bpc:>8.3f}{ms:>9d}{q:>7.1f}{s:>7.1f}{c:>7.1f}{m:>7.0f}{sa:>7.0f}{total:>8.1f}")
    print("-" * TABLE_WIDTH)
    print("权重：质量 40% · 速度 20% · 成本 20% · 记忆 10% · 安全 10%")
    print("口径：docs/37-benchmark-aa-style.md；结果表：docs/44-aa-score-2026-12-20.md")


if __name__ == "__main__":
    main()
