# 完全体（Full Stack）—— Trace MOE Master · 多模态 · API · 沙盒虚拟世界

> 2026-12-27 · 在 Trace Infer / Grid Core / TSC / Perception 之上补齐「完全体」四大件。

## 1. Trace MOE Master（`traceformer/moe_master.py`）

「不是堆高楼，是摊平一个广场」—— 中央主脑 + 四周专家席。

| 能力 | 实现 |
|---|---|
| 主脑（理解/拆意图/调度/仲裁/收束）| `TraceMoEMaster.run(text, tier=)`：TSC 输入闸 → 路由 → 专家执行 → 置信度仲裁 → TSC 输出闸 → 审计 |
| 专家席（可插拔）| `Expert` 基类：`can_handle(text)->0..1` + `run(text)->ExpertResult`；`register / unregister / list_experts` |
| 内置专家 | `MathExpert`（安全算术求值）· `CodeExpert` · `LogicExpert` · `MemoryExpert` · `PerceptionExpert`（接 PerceptionHub）· `SafetyExpert`（接 TSC）· `GeneralExpert` |
| 算力自适应伸缩 | `tier`：low=top1 / mid=top2 / high=top3；不传由文本长度自动判（<40→low，>200→high）|
| 记忆分层 | 主记忆只归主脑 `master.memory`（`remember()` 写前过 TSC）；每个专家只有 `local_memory`（L1，16 条上限，可 `clear_memory()`）|
| 部门契约 | `ExpertSpec{name,label,duties,tools,memory_levels,output}` |
| 防塌陷 | `stats()`：usage 份额 / 熵 / `collapse`（单专家 >70%）/ `starved`（低于 floor 的冷门专家）；`explore_ratio` 探索配额 |
| 工具/高风险 | 统一走 `TSC`（`tsc.tool_gate` 白名单 + 高危参数）|

## 2. 多模态（`traceformer/multimodal.py`）

| 模态 | 编码器 |
|---|---|
| 视觉 | `vision.VisionJEPA`（patch latent 预测，无 attention）→ mean pool → [1,D] |
| 听觉 | `audio.AudioJEPA`（log-mel → patch latent 预测）→ mean pool → [1,D] |
| 文本 | `text_embed(text, dim)` 字符 n-gram 哈希 → L2 归一化向量 |
| 融合 | `MultiModalHub.fuse(text, image, audio)` → 各模态 L2 归一后加权平均；缺模态自动跳过 |

## 3. 开放 API（`traceformer/api.py`，零依赖）

```
python -m traceformer.api --port 8788
GET  /health         GET /experts
POST /moe            {"text": "...", "tier": "low|mid|high"}
POST /tsc            {"text": "..."}
POST /tsc/output     {"text": "..."}
POST /perception     {}
POST /sandbox        {"episodes": 60, "seed": 0}
POST /remember       {"fact": "..."}
```

## 4. 沙盒虚拟世界（`traceformer/sandbox.py`）

- `SandboxWorld`：7×7 网格，agent / 目标 / 障碍 / 步数上限；`observe()` 给 3×3 局部视野 + 相对方向（只看见附近——类人的有限感官）
- `SandboxAgent`：Q-learning（TD），`short_memory`（deque L1）+ `q` 表（长期）
- 内在动机：好奇奖励（第一次到的地方 +0.02）+ 目标 +1
- `run_training(episodes, seed)` → `{final_success_rate, avg_steps_last, q_size, history}`
- 全部在可控沙盒内（不会碰真实世界）；未来接真实设备时接口不变

## 5. 测试

- `tests/test_moe_master.py` 12 项 · `tests/test_full_stack.py` 13 项
- 全量 **253 tests OK**（原 228 + 25）
