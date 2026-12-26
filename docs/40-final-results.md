# 最终结果（2026-12-20 14:55 · 发布版）

数据：c4_all（3 shard，221.9M train / 9.24M val tokens；bpc 越低越好，随机=14.0）。

## 150M 档（d768 · L12 · 60k steps · onecycle）

| 模型 | seed | best bpc |
|---|---|---|
| Transformer 126M | 0 | 5.767 |
| Transformer 126M | 1 | 5.780 |
| **Trace 150M · seg256+topk8** | 0 | **5.743** |
| Trace 150M · seg256+topk8 | 1 | 5.765 |
| Trace 150M · seg256+topk8 | 2 | 5.746 |

→ 均值：**Trace 5.751 vs Transformer 5.774** → Trace 领先 **0.023**；3 个 seed 全部低于两个 Transformer seed。

## 290M 档（d1024 · L16 · 60k steps）

| 模型 | 说明 | best bpc |
|---|---|---|
| **Trace 340M · seed1** | 干净 60k onecycle（6000D）| **5.658** |
| Transformer 290M | lr 1.5e-4，60k（4090D）| 5.666 |
| Trace 340M · seed0 | 中断后续训（非干净 schedule）| 5.734 |

→ 干净对照：Trace 领先 **0.008**（几乎打平）。

## 30M 档（d384 · L8 · 20k steps）

| 配置 | best bpc |
|---|---|
| Trace 30M · seg256+topk8 | 6.655 |
| Trace 30M + decay/hit（0.1/0.1）| 6.651 |
| Trace 30M + JEPA 辅助损失（0.5）| 6.749 |
| Trace 30M 段长扫描 | seg64 6.885 / seg128 6.757 / **seg256 6.655** / seg512 6.703 |

## 其它已完成对比

| 模型 | best bpc |
|---|---|
| Transformer 60k（126M）| 5.767 |
| Trace 150M seg128（30k）| 6.207 |
| Trace 150M seg64（30k）| 6.360 |
| Trace 150M seg512（15k）| 7.174 |
| Trace 150M anchor 锚定（60k）| 6.020 |
| GridOnly 530M | 6.372 |
| GridOnly 340M | 6.450 |
| GridOnly 150M | 6.503 |
| GridOnly 30M | 6.767 |

## 结论（诚实版）

- **150M：Trace 小赢 0.023 bpc（3 seed 一致）**
- **290M：Trace 小赢 0.008 bpc（≈打平）**
- 20k/30k 步级的消融：JEPA 无效（+0.09 变差）、decay/hit 无效（−0.004）、anchor 无效（+0.28 变差）、seg512 变差
- 目前没有“大赢 Transformer”；优势是个位数~百分位级的

## V2-1 长上下文（2026-12-27，详见 docs/49）

| 同 tokens 245.8M | seq512 | seq1024 | seq2048 | seq4096 |
|---|---:|---:|---:|---:|
| Trace − TF（bpc）| −0.024 | +0.034 | −0.089 | **−0.231** |

- seq2048 · 60k 步（983M tokens）：**Trace 5.244** vs TF 5.369（lr3e-4）/ 5.309（lr1.5e-4）→ **−0.125 / −0.065**
- 注：2026-12-27 07:50 AutoDL 欠费关机，seq2048 s1/s2 与 seq1024 60k 未完成（数据保留在实例盘）
