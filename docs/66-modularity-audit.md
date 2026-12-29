# 模块化复核清单（2026-12-29 13:05）

> Ansel 2026-12-28 21:15：「这个本来我们做的就是模块化路线，你再复核一遍有没有完全模块化，每一个板块都可以被拆下来换成其他模型与厂商的东西」

## 一、可换的板块（逐块核对，老实版）

| # | 板块 | 位置 | 怎么换 | 现状 |
|---|---|---|---|---|
| 1 | **专家席** | `moe_master.py` `DEFAULT_EXPERTS` / `CallableExpert` | 传自己的 expert 对象（name/spec/can_handle/run）→ 替换或新增 | ✅ 可插拔（tests/test_experts*） |
| 2 | **主干（backbone）** | `models/lm.py`(Trace) / `models/grid_only.py` / `moe_master_lm.py` / `tools/train_bpe.py --arch` | `--arch grid|trace|transformer|moe` | ✅ 4 条实现共存（Transformer 仅基线/DLC） |
| 3 | **记忆机制** | `modules/grid_memory.py` / `reservoir.py`(蓄水池) | 换 GridMemory 子类 或 换 ParamReservoir 后端（JSON→别的） | 🟡 结构可换，但还没做“换厂商记忆后端”的适配器 |
| 4 | **蓄水池** | `reservoir.py` `ParamReservoir` | `put/get/search/compose/reinforce` 接口固定 | ✅ JSON 版；真参数池分片在 TODO |
| 5 | **安全闸** | `tsc.py` / `amphibolite.py` / `supervisor.py` / `guard.py` | 换 TSC 实现 / 调 guard 策略 | ✅ 独立模块，可单独替换 |
| 6 | **感知** | `perception.py` `PerceptionHub`（PeakEye PRO 视觉 / PeakEar PRO 听觉 / 拍摄）| 换 hub 里的子实现 | ✅ 独立 |
| 7 | **语音** | `speech.py`（Windows SAPI）| 换 TTS/ASR 后端函数 | ✅ 独立 |
| 8 | **多模态融合** | `multimodal.py` `MultiModalHub` | dim 可配；各模态编码器可换 | ✅ |
| 9 | **沙盒** | `sandbox.py` | 换环境实现 | ✅ |
| 10 | **自训练** | `selftrain.py` `SelfTrainLoop` | 注入 generate_fn / retrain_fn / eval_fn | ✅ 回调式 |
| 11 | **API / MCP** | `api.py` / `mcp_bridge.py` | HTTP 17 端点 + MCP 10 工具 | ✅ |
| 12 | **外部模型适配** | `dlc/transformer_dlc.py` / `dlc/ollama_dlc.py` | 换厂商/本地模型（DLC = 外接） | ✅ 但按 Ansel 铁律「不适配，自己造」→ 不再扩 DLC |

## 二、还没做到的（诚实结论）

1. **记忆机制**只有结构可换，没有「换第三方记忆后端」的现成胶水；
2. 蓄水池还是 JSON 技能包，**不是真参数分片（LoRA/专家权重）**；
3. 主干换架构要重训（没有热切换 checkpoint 的适配层）；
4. 专家席的 `CallableExpert` 是最小可插拔面，但没有统一的「专家注册表 + 版本管理」；
5. **还没做到“每个板块都能一键换”**——目前是“代码层可换”，不是“配置层可换”。

## 三、结论

- **模块化程度**：接口层面基本模块化（12 个板块互相独立）；**配置层面尚未完全模块化**（换要改代码/重训，没有注册表 + 配置驱动）。
- 下一步（若继续）：给每个板块做**注册表 + 配置驱动**（`registry.py` + `configs/*.json`），做到“改一行配置换厂商”。
