# R1「换架构」DLC 外壳（2026-12-27 晚）

> 微信 20:17：「晚点把 DS 的 R1 找台机子换架构，看看行不行，对比下怎么样」

## 已完成的「外壳」层：`traceformer/dlc/ollama_dlc.py`

把我们自己的外壳套到别人的引擎上（不改权重、不改模型结构）：

| 外壳（我们的）| 引擎（他们的）|
|---|---|
| TSC 输入 / 输出安全闸 | Ollama 本地 `deepseek-r1:8b-6g` |
| 分水岭路由（`TraceMoEMaster` 专家席路由）| `/api/chat` |
| 主记忆（`master.memory`，写前过 TSC）| R1 推理 |
| 专家契约（`CallableExpert`）| 只作为一枚可插拔专家 |

```python
from traceformer.dlc.ollama_dlc import OllamaDLC
from traceformer.moe_master import TraceMoEMaster
m = TraceMoEMaster()
m.register(OllamaDLC().as_expert())     # 名字 ollama_r1
print(m.run("请解释一下量子纠缠是什么").text)
```

- `OllamaDLC`：`generate()`（/api/chat 非流式）· `as_expert()` · `available()`（/api/tags）
- 实测：本地 Ollama 可达（模型 `deepseek-r1:8b-6g`、`deepseek-r1:8b`）；R1 是**思考模型**，`num_predict=64` 会被 thinking 吃光 → 要 300+ 才出正式回答（CPU 慢，`num_gpu:0` 可强制）。
- 测试：`tests/test_alignment_docs.py::TestOllamaDLC`（mock chat：generate + 挂专家路由）✅

## 还没做的（等有卡）

- **真正换架构**：把 R1 的 attention / 结构替换成我们的（CausalConvMixer + MemoryFuse + MoE）——这是大工程，需要 GPU 与权重改造；现在完成的是"用我们的外壳跑他们的引擎"这一层（DLC 的本意）。
