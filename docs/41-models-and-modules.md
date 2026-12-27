# 模型与板块总表（V1.0）

## 一、模型（c4_all 3 shards；bpc 越低越好，随机=14.0）

| 模型 | 结构 | 参数 | best bpc | 备注 |
|---|---|---:|---:|---|
| **Trace 340M** | d1024 L16 · seg256 topk8 | 290.1M | **5.658** | 60k · 干净 onecycle |
| Trace 340M（seed0 续训）| d1024 L16 | 290.1M | 5.734 | 非干净 schedule |
| **Trace 150M** | d768 L12 · seg256 topk8 | 128.7M | 5.743 / 5.765 / 5.746 | seed0/1/2 · 60k |
| Trace 150M · seg128 | d768 L12 | 128.7M | 6.207 | 30k |
| Trace 150M · seg64 | d768 L12 | 128.7M | 6.360 | 30k |
| Trace 150M · seg512 | d768 L12 | 128.7M | 7.174 | 15k |
| Trace 150M · anchor | d768 L12 | 128.7M | 6.020 | 60k · 锚定稀疏 |
| Trace 30M | d384 L8 · seg256 | 26.0M | 6.655 | 20k |
| Transformer 126M | d768 L12 | 126.3M | 5.767 / 5.780 | seed0/1 · 60k |
| Transformer 290M | d1024 L16 · lr1.5e-4 | 285.8M | 5.666 | 60k |
| Transformer 30M | — | 25.4M | 6.369 | 20k |
| GridOnly 530M | — | 526.7M | 6.372 | 30k |
| GridOnly 340M | — | 340.6M | 6.450 | 30k |
| GridOnly 150M | — | 150.0M | 6.503 / 6.508 | dil1248 |
| GridOnly 30M | — | 30.0M | 6.767 | dil1248（基线 6.825）|

## 二、板块（代码 → 文件）

| 板块 | 文件 |
|---|---|
| Trace Infer 主推理 | `traceformer/models/lm.py` · `modules/sparse_focus.py` · `modules/grid_memory_layer.py` |
| Grid Core 记忆 | `traceformer/modules/grid_memory.py`（L1–L4、compress_state） |
| 主动注入 | `traceformer/injection.py`（文档/图片，可重复） |
| 分水岭路由 / 记忆模式 | `traceformer/policy.py`（levels + write_levels + normal/work） |
| 输入与去废话 | `traceformer/ingest.py`（strip_fluff / fluff_ratio） |
| Amphibolite 安全 | `traceformer/amphibolite.py` · `review.py` · `guard.py` |
| **TSC** 全链路安全闸 | `traceformer/tsc.py`（输入/内核/对抗/输出/审计熔断 5 层）· `tools/tsc_audit.py` · docs/50 |
| **Trace MOE Master** | `traceformer/moe_master.py`（主脑 + 专家席可插拔 / 算力自适应 / 防塌陷）· docs/52 |
| **多模态融合** | `traceformer/multimodal.py`（V-JEPA 视觉 + 听觉 + 文本）|
| **开放 API** | `traceformer/api.py`（`python -m traceformer.api --port 8788`，零依赖）|
| **沙盒虚拟世界** | `traceformer/sandbox.py`（Q-learning 类人训练环境）|
| 数据看板 | `tools/board.py`（PNG 看板，微信汇报用）|
| Aero Plasma Agent | `traceformer/agents.py`（AgentHub + 4 agents） |
| 视觉 JEPA | `traceformer/vision.py` · `tools/train_vision.py` |
| 听觉 JEPA | `traceformer/audio.py` · `tools/train_audio.py` |
| 感知组织 PerceptionHub | `traceformer/perception.py` · `tools/perception_demo.py`（PeakEye PRO / PeakEar PRO / AdaFinger / FoxNose，docs/48）|
| 意图模型 IntentMLP | `traceformer/intent_model.py` · `tools/train_intent_mlp.py` |
| 对话桥接 DialogueBridge | `traceformer/bridge.py`（快照/注入，docs/45）|
| 检索对比学习 | `traceformer/retrieval.py` · `traceformer/training/retrieval.py` |
| 风眼预算 §6 | `traceformer/vision.py: FENGYAN / fengyan_budget` |
| 多点并行生成 §3.2 | `tools/gen_321.py` |
| 训练 | `tools/train_bpe.py --arch grid|transformer|trace` |
| 看板 / 监控 | `tools/dashboard.py`（:8777）· `/mini` |
| 发布自检 | `tools/release_check.py` · `tools/pipeline_metrics.py` |

## 三、记忆层语义（2026-12-27 手写批注）

| 层 | 语义 | 说明 |
|---|---|---|
| **L1** | 当前近义集（当前上下文）| 段内稠密注意力窗口（T×T）|
| **L2** | 单点 / 要点 | 段末写入的短期池（环形 64）|
| **L3** | 项目 / 事项 | L2→L3 晋升（需 `"L3" in levels`）|
| **L4** | 大点 / 框架（思维导图）| 任务末沉淀（需 `"L4" in write_levels`）|
| 模式 | `normal` 仅 L1/L2；`work` 放开全部 | `policy.py CapacityLock.decide(mode=)` |
