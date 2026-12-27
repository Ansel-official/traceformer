# JEPA 研究参考笔记（2026-12-27）

> Ansel 提示：「JEPA 研究成果（最新）有学习价值，可以参考。」

## JEPA 的核心思想

- 预测**表示（latent）**而不是像素/词：编码器把输入变成表征，predictor 预测被遮/未来位置的表示，
  target 用 stop-grad（或 EMA）。—— 避免模型把容量浪费在重建细节上，专注语义与可预测结构。
- 代表工作：I-JEPA（图像）、**V-JEPA / V-JEPA 2**（视频；latent 预测 + 世界模型）、
  Audio-JEPA 类（log-mel patch 预测）。
- V-JEPA 2 的方向：大规模自监督视频表征 + **action-conditioned 预测** → 可当世界模型做规划（model-based planning）。

## Traceformer 里已经在用的（对齐 JEPA）

| 模块 | 做法 |
|---|---|
| `traceformer/vision.py` `VisionJEPA` | patch 级 latent 预测（遮住部分 patch，predictor 预测其 latent），**不预测像素** |
| `traceformer/audio.py` `AudioJEPA` | log-mel → patch 级 latent 预测（同样不重建波形）|
| `traceformer/multimodal.py` | 视觉/听觉 JEPA 编码器 → 统一嵌入空间（文本用 n-gram 哈希向量）|

## 我们的已有结果（老实说）

- JEPA 辅助损失（GridOnly 30M）：weight 0.5 → 打平（6.503 vs 6.503）；weight 2.0 → **变差**（docs/43）
  → JEPA 在我们的小数据/小模型上**没带来增益**，但方向正确、接口保留。

## 下一步（借鉴最新 JEPA 的方向）

1. **sandbox 里的世界模型**：用「当前状态 latent + 动作 → 下一状态 latent」的**action-conditioned JEPA**
   作为 sandbox（`traceformer/sandbox.py`）的预测器，让 agent 做 model-based planning（不用 Q 表硬搜）。
2. **多模态动作条件预测**：视觉（屏幕/摄像头帧）+ 动作（手部点击）→ 预测下一帧 latent，
   对应 `perception.py` 的眼锁 + `AdaFinger.click_at` 的「点完确认界面变化」。
3. 保持「不预测像素」的省算力特性：latent 空间做长程预测，比 token 级生成便宜。
