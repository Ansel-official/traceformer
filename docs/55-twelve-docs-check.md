# 十二份手稿文档 → 实现对照（2026-12-27）

来源：`docs/manuscript/logic-trace-2026-12-24/`（12 个 docx）。

| # | 文档 | 关键要求 | 状态 | 代码 / 证据 |
|---|---|---|---|---|
| 1 | 核心模块一：Grid Memory V2.0 | L1–L4 分层记忆池；物理时间锚定（原子钟）；语义关联 | ✅ | `modules/grid_memory.py`；**新** `clock.py`（`AtomicClock` / `inject_time` / `SystemTime`）；`lex/IDF` 槽 |
| 2 | 核心模块二：高精度融合推理算法 | 三种生成策略（轻量自回归 / 首尾双向并行 / 霉斑繁衍多端网状）；Sparse High-Density Focus（零 attention）；动态知识融合 | 🟡 | `modules/sparse_focus.py` ✅；`tools/gen_321.py`（多点并行）✅；「首尾双向」&「霉斑繁衍」= gen_321 的多端并行原型（未做成独立开关）|
| 3 | 核心模块三：安全风控·原子钟·物理隔离 | 独立督查（不参与推理）；L1–L4 风险分级；主脑无执行权；数据二极管 + 物理沙箱 | ✅ | **新** `supervisor.py`（独立督查 + L4 红线）；`tsc.py` 5 层（20/20）；`tsc.KernelGuard`（白名单/沙盒/递归预算/双签）；redteam 133→0 |
| 4 | 核心模块四：分水岭路由与动态锁容 | 轻量意图分类（小脑）；双阈值（长度/轮数）；动态锁容 | ✅ | `policy.py`（`IntentRouter` / `CapacityLock` / `MemoryMode`）；`intent_model.py`（IntentMLP 0.946 acc）|
| 5 | 核心模块五：多智能体发令制 | 主从角色分离；JSON 指令；沙箱执行；独立督查闭环 | ✅ | `agents.py`（AgentHub + Archiver/Consolidator/Expert/Guard）；**新** `supervisor.py`；`sandbox.py` |
| 6 | 核心模块六：对话跳转与状态快照 | 余量监控（20KB）；JSON 快照；L4 固化注入；L1/L4 唤醒 | ✅ | `bridge.py`（`RESERVE_BYTES=20*1024`，`wake_levels()==("L1","L4")`）；`runtime.py` 桥接方法 |
| 7 | 核心模块七：Transformer DLC | 独立插件层（物理代码解耦）；用我们的外壳跑他们的引擎；非核心依赖 | ✅ **新** | `dlc/transformer_dlc.py`（`TransformerDLC` + `as_expert()` 挂 MoE Master；未加载即不依赖）|
| 8 | 核心模块八：LOCK ON STORM 感知 | Peak Eyes（10FPS / 20W px / 2W tokens / 120s）；Peak Ear（120s）；LOCK ON 关键词/TAG 锁定 | ✅ | `perception.py`（PeakEye PRO / PeakEar PRO / AdaFinger / FoxNose）；`vision.FENGYAN` 预算；`audio.py` |
| 9 | Traceformer-Work 版强制框架推理 | 强制先建全局框架；大框架套小框架；受限生成（不越界）；L2 承载大纲 | ✅ **新** | `framework.py`（`FrameworkReasoner`：outline → 子框架 → `generate_node` + 越界检查）|
| 10 | 42-paper V1.1 | 论文修订（降级结论、局限 9 条…）| 📄 | `docs/42` + `docs/49`（V2 数据：长上下文 −0.089/−0.231）；docx 未重排（文字版已同步）|
| 11 | 数据整合包 V1.0 | 数据资产、口径冲突消解、缺口清单 | 📄 | 数据口径在 `docs/49`；缺口：seq128/seq2048 memory on/off、9 片 660M、全局位置编码 —— 仍待跑（等额度）|
| 12 | 提示词工程与教学手册 | 教学文档 | 📄 | 文档本身；无代码要求 |

## 本轮补齐的新模块（2026-12-27 晚）

| 新文件 | 作用 |
|---|---|
| `traceformer/clock.py` | 原子钟 / 时间锚定（`now_str` / `stamp` / `inject_time` / `AtomicClock`）|
| `traceformer/supervisor.py` | 独立督查 Supervisor（L4 红线 + TSC 输出闸）|
| `traceformer/framework.py` | Work 版强制框架推理（强制大纲 + 嵌套子框架 + 越界检测）|
| `traceformer/dlc/transformer_dlc.py` | Transformer DLC 兼容外挂（独立插件层）|
| `traceformer/models/moe_master_lm.py` | MoeMasterLM（零 attention 骨架 + MoE FFN top-k 路由）|
| `tools/train_bpe.py --arch moe` | 新增 MoE 训练通道（60 步 CPU smoke：14.08 → 12.316 bpc ✅）|
| `tools/collapse_check.py` | 自动识别架构（grid / trace / transformer / moe）|

测试：**263 tests OK**（原 253 + 10 `tests/test_alignment_docs.py`）。
