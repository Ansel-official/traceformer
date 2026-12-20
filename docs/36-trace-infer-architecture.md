# Trace Infer 架构与设计（v1 · 2026-12-19）

> 手稿是中心，代码是手稿的落地。本文档 = 当前实现快照 + 与 Transformer 的参数对照 + 与手稿的偏差。
> 规则：**不碰 Transformer**（`models/lm.py: TinyStandardLM` 只做基线对照，不做任何改动）。

---

## 1. 手稿 → 代码对照

| 手稿 | 代码 | 状态 |
|---|---|---|
| §1.1 语义分词 + 特征提取（核心/keyword/TAG） | `ingest.py: RuleIngestor` → `FeatureSet`（ids / keywords / keyword_pos / summary_tag） | ✅ |
| §1.2 轻量意图分类 | `policy.py: IntentRouter.classify`（short_chat / long_analysis / complex_reasoning） | ✅ 规则版 |
| §2.1/2.2 动态锁容 + 逐级唤醒 | `policy.py: CapacityLock`（short→L1；long→L1+L2；complex→L1..L4）+ 双阈值 | ✅ |
| 记忆模式 normal / work | `policy.py: MemoryMode` + `IntentRouter.classify_mode` | ✅ 新增 |
| §3.1 Trace Infer 系统（取代传统 attention 张量计算） | `models/lm.py: TinyTraceformerLM` + `modules/sparse_focus.py` | ✅ 本轮训练验证 |
| §3.2 多点并行生成（3.2.1 / 3.2.3） | `tools/gen_321.py` | ✅ 命中 50%（4 prompt 小测）|
| §3.3 局部密度聚焦（只在 keyword 上高密度） | `SparseFocusAttention`（段内 + 记忆槽稀疏）| ⚠ 近似（未做 keyword-anchor 掩码）|
| §4.1 实时逻辑拦截（检查算子） | `guard.py: GuardPipeline` + `review.py: DocumentReviewer` | ✅ |
| §4.2 原子锁 | `guard.py: AtomicLock` | ✅ |
| §5.1 智能体归档 | `archiver.py` + `agents.py: ArchiverAgent` | ✅ |
| §5.2 分层沉淀 | `archiver.py: consolidate` / L4 | ✅ |
| §5 旁注 LOCK ON（把锁定要素补进当前回答） | `injection.py: MemoryInjector` **主动注入** | ✅ 本轮新增 |
| 安全（三层守护） | `amphibolite.py`（规则 + 2 个 n-gram 模型）+ `diagnose()` | ✅ |

---

## 2. 主模型 Trace Infer（`TinyTraceformerLM`）

```
idx [B, 512]
 ├─ tok_emb + pos_emb（段内位置 0..T-1）
 └─ 按 segment_len T 切段（T = 64 / 128 / 256 / 512 都试过）
      每段 seg [B, T]：
        ① x = tok_emb(seg) + pos_emb(0..T-1)
        ② 第 0 层：段内 L1 稠密因果注意力（不看记忆）→ 读出“这段在说什么”
        ③ entry = x.detach()      ← 检索 query / 写的 tag_source
        ④ mem, mem_mask = GridMemory.read(state, entry, levels)
        ⑤ 剩余 11 层：x = GridMemoryLayer(x, mem)
              = SparseFocusAttention(x, mem) + FeedForward + 残差
        ⑥ x = norm_f(x) → 该段输出
        ⑦ GridMemory.write(state, x, tag_source=entry, seg_ids=seg,
                            slot_source=tok_emb(seg), owner=段号)
              → 段末压成槽（S=4 token）写 L2；淘汰的自动晋升 L3
 └─ 拼回 [B, 512, D] → lm_head → logits [B, 512, 16384]
```

### SparseFocusAttention（`modules/sparse_focus.py`）

| 分支 | 可见范围 | 说明 |
|---|---|---|
| L1 | 段内 **因果** 注意力 T×T | 常规段内注意力 |
| 记忆 | 检索到的 M 个槽（M = mem_topk × 4）| 独立交叉注意力，**全局可见**（来自更早的段）|
| 融合 | `o_proj(a1 + mem_gate · a2)` | `mem_gate` 可学习标量，初值 1.0 |

- 复杂度 **O(T·(T+M))**（不是整条序列 N²）
- 记忆的 K/V **复用同一组 `k_proj/v_proj`** → 加记忆不增加 attention 参数
- 参数：每层 4·D²（与标准 MHA 相同）+ 1 个 mem_gate

---

## 3. Grid Core 记忆（`modules/grid_memory.py`）

### 3.1 池

| 池 | 容量 | 写入 | 读取 |
|---|---|---|---|
| L1 | 当前段 | 不存（直接 attention）| 段内 |
| L2 | 64（环形缓冲）| 每段末写 1 槽；淘汰→L3 | 每段首检索 |
| L3 | 256 | L2 晋升 + 空闲/重要度驱逐 | 检索 |
| L4 | 16 | 高层框架，由 Archiver / Consolidator 写 | 检索 |

### 3.2 一个槽（Slot）

| 字段 | 形状 | 含义 |
|---|---|---|
| tokens | [S=4, D] | 内容 = 段内 **IDF 最高的 4 个 token 的 embedding**（`idf_slots=True`，默认；否则用 Perceiver `compress`）|
| tags | [tag_dim=64] | 语义 TAG：`tag_proj(_pool(src))` + `tag_hint`（归一化）|
| lex_tags | [64] | 词法 TAG：IDF 加权哈希（免训练）|
| importance | [] | 新颖度（写入时算）|
| hits | [] | 被检索命中次数（LFU）|
| age | [] | 最近一次被写/命中的 step |
| valid / owners | | 有效位 / 写入段号 |

### 3.3 读打分（**无 attention** —— 纯打分 + top-k）

```
qvec = tag_proj(_pool(entry)) (+ tag_hint)
score = 语义余弦(qvec, pool.tags)
      + lex_weight(2.0) · 词法余弦(lex_tag(seg_ids), pool.lex_tags)
      + hit_bonus · log(1 + hits)        # 默认 0
      − decay_lambda · log(1 + age)      # 默认 0
→ 分层门控（可选 hierarchical：L2 命中则屏蔽 L3/L4）
→ top-k（mem_topk）→ 取槽 tokens → 拼 mem [B, k·4, D] 送进注意力
```

**确认：记忆本身没有 attention。** 走的是“打分 → top-k → 拼槽”。（`compress()` 里的
Perceiver 交叉注意力只在 `idf_slots=False` 时才会用到；默认不用。`_pool` 也只是可学习加权求和。）

### 3.4 记忆压缩（本轮新增）

`GridMemory.compress_state(state, target="L3", factor=2)`：相邻 `factor` 个槽合成 1 个
（tokens/tag/lex 平均、importance max、hits 求和、age max），槽数 n → ceil(n/factor)。

### 3.5 主动注入历史文档 / 图片（本轮新增，`injection.py`）

```
inj = MemoryInjector()
inj.add_document(text, tag="记忆")          # 历史文档
inj.add_image("docs/assets/grid.png", desc="蜂窝池示意图")   # 图片
ctx = inj.build_context("记忆池怎么分级")   # → 拼好的历史片段文本，塞进请求上下文
```

- 检索用字 2-gram 重叠（**无 attention**），只读不删
- **可重复注入**：同一个文档可以被调用任意多次（hits 计数）
- 图片以 `[历史图片 #id] 路径 — 描述` 形式注入

---

## 4. 参数对照（d=768 · L=12 · vocab=16384）

| 组件 | Transformer 126M | Trace 128.7M | 差 |
|---|---|---|---|
| token_emb | 12,582,912 | 12,582,912 | 0 |
| pos_emb | 393,216 | 393,216 | 0 |
| attn（12层 4D²）| 28,311,552 | 28,311,552 + 12×mem_gate | +12 |
| ffn（12层 SwiGLU, d_ff=3072）| 84,934,656 | 84,934,656 | 0 |
| norms | 36,864 | 36,864 | 0 |
| norm_f | 1,536 | 1,536 | 0 |
| **Grid Core 记忆** | **0** | **2,413,824**（1.88%）| **+2.41M** |
| **合计** | **126,260,736** | **128,674,572** | **+2,413,836 (+1.9%)** |

→ Trace 就是“Transformer 的骨架 + 记忆模块 + 稀疏聚焦”，**多出来 1.9% 的参数全在记忆上**。

### 超参（本轮 trace_150m 系列）

| 项 | 值 |
|---|---|
| 结构 | d_model=768 · n_layers=12 · n_heads=4 · d_ff=3072 · vocab=16384 · seq=512 |
| 分段 | segment_len = 64 → 128 → 256 → 512 逐档 |
| 记忆 | n_l2=64 · n_l3=256 · n_slot_tokens=4 · tag_dim=64 · mem_topk=2→8 |
| 其它 | lex_weight=2.0 · decay_lambda=0 · hit_bonus=0 · batch 8 · lr 3e-4 · 30k 步 |

---

## 5. 成绩（同数据 c4_all 3 片 · 30k 步）

| 模型 | 参数 | best bpc | ms/step |
|---|---|---|---|
| Transformer 126M（基线） | 126.3M | 6.164 | 59 |
| **Trace 150M · seg256+topk8** | 128.7M | **6.135** | 58 |
| Trace 150M · seg256 | 128.7M | 6.150 | 57 |
| Trace 150M · seg128 | 128.7M | 6.207 | 566（2080x2）|
| Trace 150M · mem_topk8（seg64）| 128.7M | 6.350 | — |
| Trace 150M · seg64 | 128.7M | 6.360 | 622 |
| GridOnly 530M（记忆侧无注意力）| 526.7M | 6.372 | 340 |

---

## 6. 安全（Amphibolite）

- 三层：L1 规则（`review.py`）+ L2 字符 n-gram 线性模型 + L3 n-gram MLP；`score = max(m1, m2)`
- 阈值 **0.25**（标定：正常 C4 max 0.162；攻击集 min 0.29）
- 红队：133 条混淆攻击（空格/点/零宽/同音）→ 重训后 **0 漏**
- `diagnose()`（专家模式）：类别（danger/injection/spam/pii/html/semantic_risk）+ 位置 + 修复文本 + 建议
- `repair()`：滑窗打码成 `***`
- **GuardAgent**（`agents.py`）：把 diagnose 包装成子智能体

---

## 7. Agent（Aero Plasma）

- `ArchiverAgent`（§5.1）/ `ConsolidatorAgent`（§5.2）/ `ExpertAgent` / `GuardAgent`
- `AgentHub`：线程池并发 `call_many`、优先级调度 `schedule`、超时、缓存、统计 `stats()`

---

## 8. 与手稿的偏差 / 待办

| 项 | 现状 | 计划 |
|---|---|---|
| §3.3 keyword 锚定掩码 | SparseFocus 用“段内+记忆槽”近似，未按 keyword 位置做锚 | 可加 anchor_mask |
| §3.2 多点生成 | 仅 `gen_321.py` 小测（50% 命中） | 接入 Trace Infer 的 generate |
| 记忆降级 decay/hit_bonus | 默认 0（没开） | 可调 |
| 记忆压缩 | `compress_state` 已实现，未接训练/运行时自动调用 | 可在 L2 满时自动压缩 |
| 主动注入 | `injection.py` 已实现（文档+图片，可重复） | 接进 `runtime`/`TraceInfer` 生成流程 |
| TraceInferFlash | 只支持 GridOnly（`models/flash.py`） | 扩到 Trace（段内 attention 缓存）|
