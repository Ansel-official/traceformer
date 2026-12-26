# 失败记录与负结果（全部公开，2026-12-20）

> 本文件记录所有**没效果 / 变差**的尝试，方便外部复核。数据：c4_all（3 shard，221.9M train / 9.24M val tokens），bpc 越低越好。

## 一、30M 档（d384 · L8 · 20k steps）机制消融

| 配置 | best bpc | 对比基线 6.655 | 结论 |
|---|---:|---|---|
| Trace 30M · seg256+topk8（基线）| 6.655 | — | — |
| + decay/hit（0.1/0.1）| 6.651 | −0.004 | 噪声，无效 |
| + JEPA 辅助损失（0.5）| 6.749 | +0.094 | **变差** |
| + recency_slots 2 | 6.652 | −0.003 | 噪声，无效 |
| + mem_topk 16 | 6.683 | +0.028 | **变差** |
| 段长 seg64 | 6.885 | +0.230 | 差 |
| 段长 seg128 | 6.757 | +0.102 | 差 |
| 段长 seg512 | 6.703 | +0.048 | 差 |

→ **seg256 是最优段长**；各增强机制均无正收益。

## 二、150M 档（d768 · L12 · 60k steps）

| 配置 | best bpc | 对比基线（seed0 5.743）| 结论 |
|---|---:|---|---|
| Trace 150M · seg256+topk8 · seed0 | **5.743** | — | 基线 |
| Trace 150M · seed1 | 5.765 | — | — |
| Trace 150M · seed2 | 5.746 | — | — |
| Trace 150M · recency_slots 2 · seed3 | 5.755 | vs 均值 5.751：+0.004 | 无效 |
| Trace 150M · mem_topk 16 · seed0 | 5.772 | +0.029 | **变差** |
| Trace 150M · anchor IDF top-k（60k）| 6.020 | +0.277 | **大幅变差** |
| Trace 150M · seg128（30k）| 6.207 | — | 差 |
| Trace 150M · seg64（30k）| 6.360 | — | 差 |
| Trace 150M · seg512（15k）| 7.174 | — | 差 |

## 三、30M 档：Trace 输给 Transformer

| 模型 | best bpc |
|---|---:|
| Transformer 30M（基线，d384 L8 20k）| **6.369** |
| Trace 30M | 6.655 |

→ 30M 档 **Trace 比 Transformer 差 0.286** —— 小规模下记忆机制还没学会读。

## 四、GridOnly（无注意力变体）对照

| 模型 | best bpc |
|---|---:|
| GridOnly 30M | 6.767 |
| GridOnly 150M | 6.503 |
| GridOnly 340M | 6.450 |
| GridOnly 530M | 6.372 |
| Transformer 126M | 5.774（均值）|
| Trace 150M | 5.751（均值）|

→ GridOnly 全线弱于 Trace 与 Transformer（无注意力代价大）。
- GridOnly 里加的 dilation conv（1,2,4,8）曾让 30M 从 ~6.82 改善到 ~6.76（−0.058）——**这条已按你的要求对齐到 Trace**（`--conv-dilation-cycle 1,2,4,8`，见 `traceformer/modules/grid_memory_layer.py` + `models/lm.py`），正在跑 150M 验证（tag `trace_150m_convdil`）。

## 五、其它未成正果的探索

- **长上下文**：seq2048 的 Trace 150M（30k 步 = 491M tokens）best **5.796**；与 seq512 不同 tokens 不可直比，Transformer seq2048 因 2080Ti 太慢（~2350ms/步）未跑完。
- **GridOnly 覆瓦补缺（gen_321 `--rounds`）**：150M GridOnly ckpt 上两轮 hit 0%，无增益。
- **JEPA 局部预训练**：本地 30M 6.749（vs 6.655）→ 负。
- **anchor_topk 锚定注意力**：150M 6.020（vs 5.743）→ 负。
- **decay/hit 检索偏置**：30M 6.651（vs 6.655）→ 噪声。

## 六、结论

- 150M：Trace 5.751 vs Transformer 5.774（−0.023）——**唯一稳定的小优势**
- 290M：Trace 340M 5.658 vs Transformer 290M 5.666（−0.008）——**几乎打平**
- 30M：Trace 输（6.655 vs 6.369）
- 所有增强机制（JEPA / decay / anchor / recency / topk16 / seg 变换）目前都没有正收益

- **M3-1 检索器对比学习（上一段作正样本，routing scores InfoNCE）**：30M seq1024 1500 步 A/B —— baseline 10.126 / ret 0.1 = 10.127 / ret 0.5 = 10.143 → 无增益（且 1500 步偏短），默认关。
