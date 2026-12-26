# 核心模块六：对话跳转与状态快照协议（上下文接桥）

> 对应手稿《核心模块六：对话跳转与状态快照协议》（Dialogue Snapshot & Seamless Transfer Protocol）
> 代码：`traceformer/bridge.py` · 接入：`traceformer/runtime.py` · 测试：`tests/test_bridge.py`

## 手稿三条 → 代码

| 手稿 | 代码 |
|---|---|
| **1. 余量监控 / 触发**：上下文占用接近上限（预留约 20KB 物理余量）→ 主动触发快照 | `DialogueBridge.should_snapshot(used_bytes, limit_bytes)`（`RESERVE_BYTES = 20*1024`）|
| **2. 状态序列化**：核心逻辑框架 / 未决问题 / 人物关系 / 时间戳 / 高频 keyword → 轻量 JSON「数字桥梁」| `build_snapshot(turns, core_logic=…, open_questions=…, relations=…, high_freq_keywords=…)` → dict；`to_json / from_json / validate` |
| **3. L4 固化 / 无缝迁移**：新对话导入快照 → 作为绝对事实写入 L4；启动只调 **L1 + L4**，再逐步解锁 L2/L3 | `wake_levels() == ("L1","L4")`；`render_injection(snapshot)` 生成可注入 L4 的文本（经 `MemoryInjector.add_document` + `GridMemory.write(..., allow_l3=True)`）|

## 快照字段（JSON）

```json
{
  "schema": "bridge-v1",
  "created_at": "2026-12-20T…+00:00",
  "n_turns": 2,
  "n_chars": 64,
  "core_logic": ["…最后 3 轮摘录…"],
  "open_questions": ["要不要对齐？"],
  "relations": [],
  "keywords": ["Traceformer", "GridMemory"],
  "timestamps": [1],
  "size_bytes": 231
}
```

## Runtime 接入（`TraceformerRuntime`）

```python
rt = TraceformerRuntime(cfg)
rt.should_snapshot(used_bytes, limit_bytes)   # → bool（余量 ≤ 20KB）
snap = rt.make_snapshot(turns)                 # → dict
rt.save_snapshot("snap.json", turns)           # 写 JSON（数字桥梁）
snap = rt.load_snapshot("snap.json")           # 新对话导入
txt  = rt.inject_snapshot(json_str_or_dict)    # → 可写入 L4 的「绝对事实」文本
```

## 测试

`tests/test_bridge.py` 6 项：20KB 余量边界、快照字段、JSON 往返、L1+L4 唤醒、注入文本、runtime 方法。全量 **193 tests OK**。
