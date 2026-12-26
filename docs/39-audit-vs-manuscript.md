# 手稿逐条核对（2026-12-20 00:10）

> **2026-12-20 18:35 更新**：
> - §1.2 已接 **TinyMLP 意图分流**（`traceformer/intent_model.py`，11 维特征 → 隐藏 48 → 3 类，723 参数，训练 acc 0.946；`IntentRouter(nn_model=...)` 启用）
> - §6 **风眼预算已接 runtime**（`Profile.vision_budget()` / `runtime.vision_budget()`：10FPS / 40W PX / 2.0w tokens；V1.0.1 再加 120S）
> - 核心模块六（上下文接桥 / 对话快照协议）已实现：	raceformer/bridge.py + TraceformerRuntime 方法 + 	ests/test_bridge.py（193 tests OK）


> 对照：`docs/00-manuscript-interpretation.md` 的 §1.1–§6 每一条 ↔ 代码。
> 状态：✅ 做了 / 🟡 部分 / ❌ 缺。

| 手稿 | 条款 | 代码 | 状态 |
|---|---|---|---|
| §1.1 | 语义分词 + 核心/keyword/TAG 实时提取 | `ingest.py: RuleIngestor` → `FeatureSet{ids, words, keywords, keyword_pos, core_span, tags}` | ✅ |
| §1.1 | 提示词去废话（筛选） | `ingest.py: strip_fluff / fluff_ratio`（本轮）| 🟡 规则版 |
| §1.2 | 轻量意图分类（小型神经网络）| `policy.py: IntentRouter`（short/long/complex）| 🟡 **规则版**，未换成小模型 |
| §2.1 | 动态锁容（长度 × 轮数 双阈值）| `CapacityLock` + `len_threshold=256 / turn_threshold=3` | ✅ |
| §2.1 | 分水岭：锁容只写 L2 | `CapacityPlan.write_levels`（本轮）+ `runtime.commit` 限制 L4 | ✅ 读侧+写侧（L4 生效；L2→L3 晋升未门控，见下）|
| §2.2 | 逐级唤醒 L2/L3/L4 | `CapacityPlan.levels` / `memory.read(levels=)` | ✅ |
| §2 | 记忆模式 normal / work | `MemoryMode` + `IntentRouter.classify_mode` | ✅ |
| §3.1 | Trace Infer（去中心化注意力，换 Trace 系统）| `models/lm.py: TinyTraceformerLM` + `sparse_focus.py` | ✅ 6.135 / 5.743 @60k |
| §3.2.1 | 多点并行生成（两端+中部锚点）| `tools/gen_321.py`（命中 50%）| ✅ 小规模 |
| §3.2.2 | 大框架→细框架（贯穿每句）| — | ❌ 未做 |
| §3.2.3 | keyword 起点，两端夹逼 | `gen_321.py`（命中 12.5%）| 🟡 弱 |
| §3.3 | 局部密度聚焦（keyword 上加密）| `SparseFocus(anchor_mask=…)` + `--anchor-topk/--anchor-window` | 🟡 已实现，**实测 6.029 @54k 弱于 5.75** |
| §4.1 | 实时逻辑拦截（检查算子）| `guard.py: GuardPipeline` + `DocumentReviewer` | ✅ |
| §4.1 | 四类校验：自然语言/语义/逻辑/系统 | GuardPipeline 多检查器（DestructiveClaim/Fabrication/KeywordCoverage/Contradiction）| 🟡 近似 |
| §4.2 | 原子锁 | `guard.py: AtomicLock` | ✅ |
| §5.1 | 智能体归档 | `archiver.py` + `ArchiverAgent` | ✅ |
| §5.2 | 分层沉淀 L2/L3/L4 | `archiver.consolidate` + `GridMemory.write` | ✅（L3 靠 L2 满自动晋升）|
| §5 | LOCK ON（把锁定要素补进回答）| `injection.py: MemoryInjector`（文档/图片，可重复注入）| ✅ 本轮 |
| §5 | 记忆压缩 | `GridMemory.compress_state` | ✅ 本轮 |
| §6.1 | 风眼 V1.0 预算（10FPS / 40W PX / 2.0w tokens）| `vision.py: FENGYAN / fengyan_budget()` | 🟡 参数有，**未接进 runtime** |
| §6.2 | V1.0.1 原生适配 / 120S | `runtime.py: Profile(V1.0.1, max_context_seconds=120)` | ✅ profile 开关 |
| §6 | TokenBudget 降级 L4→L3→L2 | `TokenBudget.degrade` | ✅ |

## 漏的（要排上）

| # | 漏项 | 严重度 | 计划 |
|---|---|---|---|
| 1 | §1.2 意图分类是规则版（手稿说"小型神经网络"）| 中 | 可训一个 tiny MLP（输入特征 → intent）|
| 2 | §3.2.2 大框架→细框架生成 | 低 | 暂缺 |
| 3 | §3.3 锚定实验**变差**（6.029 vs 5.75）| 高 | 先关掉 anchor 默认，不写进发布 |
| 4 | §6 风眼视觉预算未接入 runtime | 低 | 让 `Profile`/`TokenBudget` 读 FENGYAN |
| 5 | 分水岭只门控了 L4，L2→L3 晋升没门控 | 中 | `GridMemory.write` 增加 `allow_l3` 开关 |
| 6 | 安全红队/对比图待发布前重跑 | — | 用 `tools/release_check.py` |

## 测试现状

`python -m unittest discover -s tests -t .` → **180 tests OK**
