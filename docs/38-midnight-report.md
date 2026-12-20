# 午夜汇报（2026-12-20 00:00）

## 1. 最新数据

| run | 步数 | best bpc | ms/step | 备注 |
|---|---|---|---|---|
| **Transformer 126M · 60k** | 60000 | **5.767** | 52 | 公平基线（4090D）|
| **Trace 150M · seg256+topk8 · 60k** | 60000 | **5.743** | 58 | −0.024 vs TF |
| Trace 340M · seg256+topk8 · 60k | 32000 | 5.976 | 225 | 并行中，还在降 |
| Trace 150M · anchor · 60k | 51000 | 6.043 | 135 | **锚定稀疏落后**（同期基线 5.772）|
| Trace 150M · seg512 | 15000 | 7.174 | 53 | 差，弃 |
| GridOnly 530M | 30000 | 6.372 | 340 | 记忆侧无注意力 |
| Trace 30M（本地 3050）| step 1 起 | — | 754 | 刚开 |

对比图：`docs/compare.svg`（Transformer 60k / Trace 60k / Trace 340M / anchor / 30k 基线）

## 2. 安全：Amphibolite vs 市面安全模型

| 项 | 我们的 Amphibolite | 市面（Llama Guard / ShieldGemma / WildGuard / Qwen3Guard 等）|
|---|---|---|
| 规模 | 2 个 n-gram 线性/MLP（**~4096 维哈希**，CPU 毫秒级）| 0.5B~27B Transformer |
| 规则层 | 有（危险/注入/隐私/HTML/垃圾）| 一般靠微调模型 |
| 红队 | 133 条混淆攻击 → **漏 0** | 未在本地测（需下载/算力）|
| 正常误报 | C4 正常文本 max 0.162（阈值 0.25）| 未知 |
| 专家模式 | `diagnose()`：类别+位置+修复文本+建议；`repair()` 打码 | 一般只给 0/1 |
| 能否本地实时 | ✅ CPU | 需要 GPU |

**诚实说明**：没有在同一基准上跑过它们（要下载大模型），上面的“我们”数据是实测，“市面”一栏是能力/规模对比，不是分数对比。

## 3. 记忆 vs 全量 attention & 自消融

| 对比 | bpc | 说明 |
|---|---|---|
| 全量 attention（Transformer 126M 60k）| 5.767 | 512 窗口全量 |
| Trace seg256 + 记忆（60k）| **5.743** | 窗口 256 + 记忆槽 |
| Trace seg128（30k）| 6.207 | 窗口 128 |
| Trace seg64（30k）| 6.360 | 窗口 64 |
| Trace seg512（15k）| 7.174 | 全窗口反而差 |
| GridOnly 记忆关（10k）| 7.168 | 对照 7.141（10k）→ **记忆贡献 0.027** |

→ 窗口不是越大越好；记忆还是只贡献 ~0.03。

## 4. 视觉 / 听觉（V-JEPA 式 latent 预测，同一套配方）

| 模态 | 模型 | 数据 | 步数 | latent loss |
|---|---|---|---|---|
| 视觉 | `traceformer/vision.py` | MNIST 28×28（patch 4×4, mask 40%）| 1200 | 0.0017 → **0.0006** |
| 听觉 | `traceformer/audio.py` | 合成音频（正弦波+噪声，1s@16k → log-mel 64×64）| 500 | 0.1253 → **0.1034** |

两者结构一致（PatchEmbed → mask 40% → 1D 卷积编码器 → predictor → stop-grad target，smooth-L1+余弦）。

## 5. 当前在跑的

| 机器 | 任务 |
|---|---|
| 4090D | Trace 340M 60k（32k/60k）+ Trace anchor 60k（51k/60k）|
| 本地 3050 | Trace 30M seg64（刚开）|
