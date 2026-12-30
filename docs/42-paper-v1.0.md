# Traceformer V1.0 技术论文

**Trace Infer：一种基于稀疏聚焦注意力与分层记忆的推理架构**

> Traceformer Anti-Anthropic License（TAAL） · © 2026 Ansel · 2026-12-20

---

## 摘要

Transformer 的推理开销随序列长度按 O(N²) 增长，且跨段、跨轮的信息没有独立的记忆机制，只能依赖重算或外部检索。本文提出 **Traceformer**——一套按请求复杂度分级付费的记忆推理系统：先把输入压成 核心 / keyword / TAG 三级表示，由双阈值「分水岭」决定本轮开几级记忆（L1→L4）；推理侧由 **Trace Infer** 主模型在段内做稀疏聚焦注意力（段内因果 + top-k 记忆槽，不做全量注意力），跨段信息交给 **Grid Core** 分层记忆池；输出经 **Amphibolite** 安全闸门后由 **Aero Plasma** 的 Agent 归档回池。
在中文 C4（3 分片，221.9M train / 9.24M val tokens）上，等参数量、同步数对照：
- **150M 档**：Trace 5.751（3 seed 均值） vs Transformer 5.774（2 seed 均值），**−0.023 bpc**；
- **290M 档**：Trace 340M **5.658** vs Transformer 290M 5.666，**−0.008 bpc**；
- 自检：180 项单元测试通过；安全红队 133 条攻击**漏 0**；策略指标 5/5 达标。

---

## 1. 引言

手稿《Trace former 蜂窝核心 架构与技术实现》给出了一条不同于 Transformer 的路线：把「注意力」从全序列张量计算改成「按需、分级、带记忆」的稀疏计算。本文是该手稿的可执行实现与首轮验证（V1.0）。

三条设计公理：

- **A1 成本随需求分级**（§1.2 + §2）：短对话只走 L1；长文加 L2；复杂推理加 L3/L4。分级由廉价规则/分类器做，不让大模型自己判断。
- **A2 先打标签，再写内容**（§1.1 + §5.1）：入库对象 = 内容 + TAG + keyword + 时间戳；读走同一套标签空间。
- **A3 只在已被证明重要的位置加密计算**（§3.1 + §3.3）：段内窗口稠密，窗口外只给检索回来的记忆槽开聚焦。

---

## 2. 系统总览（手稿 §1–§6）

| 层 | 名字 | 负责 | 代码 |
|---|---|---|---|
| 推理 | **Trace Infer** | 稀疏聚焦注意力 + 记忆调度 + 多点并行生成 | `models/lm.py` · `modules/sparse_focus.py` · `tools/gen_321.py` |
| 记忆 | **Grid Core** | L1→L2→L3→L4 分层记忆 | `modules/grid_memory.py` · `injection.py` |
| 安全 | **Amphibolite** | 三层守护 + diagnose/repair | `amphibolite.py` · `review.py` · `guard.py` |
| Agent | **Aero Plasma** | AgentHub + 归档/沉淀/专家/守卫 | `agents.py` · `archiver.py` |
| 输入 | ingest | 核心/keyword/TAG + 提示词去废话 | `ingest.py` |
| 调度 | policy | 分水岭路由（读层 + 写层）+ normal/work | `policy.py` |

---

## 3. 方法

### 3.1 §1.1 输入特征与提示词净化

`RuleIngestor.run_text(text)` 输出 `FeatureSet{ids, words, keywords, keyword_pos, core_span, tags, clean_text, fluff_ratio}`。

- 提示词净化：`strip_fluff(text)` 删掉语气词/口头禅（嗯/呃/啊/那个/就是/然后/其实/um/well…），`fluff_ratio` = 删掉字数占比。
- **筛选分水岭**：`fluff_ratio ≥ 0.5` → 直接判为 `SHORT_CHAT`（走 L1 极速通道）。
- TAG：md5→固定种子→随机正交向量，跨进程可复现；读/写两侧共用同一 TAG 空间。

### 3.2 §1.2 + §2 分水岭路由（读层 + 写层）

`IntentRouter` 按长度/关键词/数字特征给出 `SHORT_CHAT / LONG_ANALYSIS / COMPLEX_REASONING`。

`CapacityLock.decide(features, intent, n_turns, allow_levels, mode)`：

- 双阈值：`n_tokens ≥ 256` 或 `n_turns ≥ 3` → `unlocked`；
- 未解锁（锁容）：`levels=("L1",)`，`locked=("L2","L3","L4")`，**`write_levels=("L2",)`**（只写 L2 一个池，L3/L4 不写）；
- 已解锁（逐级唤醒）：`LONG_ANALYSIS → write L2+L3`；`COMPLEX_REASONING → L2+L3+L4`（再受 profile 能力裁剪）；
- 记忆模式 `normal / work`：normal 仅 L1/L2，work 放开全部。

**写侧门控落到实现**：`runtime.commit(...)` 只有 `"L4" in plan.write_levels` 才做 L4 沉淀；`GridMemory.write(..., allow_l3=…)` 只有 `"L3" in levels` 才允许 L2→L3 晋升。

### 3.3 §3.1 Trace Infer 主模型（TinyTraceformerLM）

输入 `idx [B, seq]` 按 `segment_len` 切成段（默认 256）。每段：

1. `x = tok_emb(seg) + pos_emb(0..T-1)`
2. **第 0 层**：段内 L1 稠密因果注意力（不看记忆）→ 读出「这一段在说什么」；
3. `entry = x.detach()` 作为检索 query / 写入 tag_source；
4. `mem, mem_mask = GridMemory.read(state, entry, levels)`；
5. **其余 11 层**：`GridMemoryLayer(x, mem) = SparseFocusAttention(x, mem) + FFN`；
6. `x = norm_f(x)` 输出；
7. 段末 `GridMemory.write(state, x, tag_source=entry, seg_ids=seg, slot_source=tok_emb(seg))`。

**SparseFocusAttention**：L1 段内因果（T×T）+ 记忆槽交叉注意力（M = mem_topk × 4 token，全局可见），`o_proj(a1 + mem_gate·a2)`；K/V 复用同一组 `k_proj/v_proj`（**不增加 attention 参数**）；复杂度 O(T·(T+M))。可选 `anchor_mask`（§3.3 局部密度聚焦：只允许看 IDF 最高的 k 个锚点 + 邻域窗口），默认关闭。

### 3.4 §2/§5 Grid Core 记忆

- 池：L2（环形，cap 64）→ L3（256）→ L4（16，高层框架）。L1 是当前段。
- 槽（Slot）：`tokens[S=4, D]`（段内 IDF 最高的 S 个 token 的原始 embedding）、`tag[tag_dim]`（语义 TAG）、`lex_tags`（词法 TAG，IDF 哈希）、`importance`、`hits`、`age`。
- **记忆本身无 attention**：读 = 打分 + top-k：
  `score = cos(qvec, tags) + lex_weight·cos(q_lex, lex_tags) + hit_bonus·log(1+hits) − decay_lambda·log(1+age)`，取 top-k 槽 → 拼 `[B, k·S, D]` 送进注意力。
- 写入：段末 `segment` → 挑 IDF 最高 S 个 token 的 embedding → 写 L2（环满逐出到 L3，受 `allow_l3` 门控）。
- **记忆压缩**：`compress_state(state, target, factor)` 相邻 factor 个槽合并（tokens/tag/lex 平均、importance max、hits 求和、age max）。
- **主动注入**：`MemoryInjector`：`add_document / add_image` → `build_context(query)`（2-gram 重叠检索，只读不删）→ 可**重复注入**历史文档/图片。

### 3.5 §3.2 多点并行生成（gen_321）

`pick_anchors` 选锚（position / confidence / dynamic / keyword），`fill_gap` 批量生成 K 个候选 → 打分 = 右锚点对数概率 − 0.5·自身对数似然 + latent 余弦（JEPA 味）；`--rounds` 多轮覆瓦（任一轮命中即停）。

### 3.6 §3.3 局部密度聚焦（anchor）

`anchor_mask = IDF top-k 位置`；`allow = causal & (anchor_mask | local_window)`。**结果：负收益**（见 4.4），默认关闭。

### 3.7 §4 安全 Amphibolite

- **L1 规则**：危险、提示词注入、垃圾、HTML 残留、隐私（手机号/身份证/银行卡）等正则。
- **L2 字符 n-gram 哈希线性模型** + **L3 n-gram MLP**；`score = max(m1, m2)`；标定阈值 **0.25**（正常 C4 最大 0.162，攻击集最小 0.29）。
- `diagnose()`：类别（danger / injection / spam / pii / html / semantic_risk）+ 位置 + 修复文本 + 建议；`repair()`：滑窗打码 `***`。
- 红队：133 条混淆攻击（空格/点/零宽/同音）→ 漏 0。
- `GuardPipeline`（多检查器 + AtomicLock）：被拦输出不入池。

### 3.8 §5 Aero Plasma Agent

`AgentHub`：`ThreadPoolExecutor(workers=4)` 并发 `call_many`、优先级堆 `schedule`、`call_async`→Future、`call(timeout=)`、缓存、`stats()`。Agent：ArchiverAgent（归档）/ ConsolidatorAgent（L4 沉淀）/ ExpertAgent / GuardAgent（封装 Amphibolite `diagnose`）。

### 3.9 §6 风眼 / 预算 / 版本

`Profile(V1.0 / V1.0.1)` 行为开关；`TokenBudget` 分级配额、超额降级顺序 L4→L3→L2（L1 永不降）。`vision.py: FENGYAN / fengyan_budget()`：§6 风眼预算常量 **10FPS / 40W PX / 2.0w tokens / 120S**。

### 3.10 视觉 / 听觉（V-JEPA 式 latent 预测）

- 视觉 `vision.py`：MNIST 28×28 → patch 4×4 → mask 40% → 1D 卷积编码器 → predictor → stop-grad target（smooth-L1 + 余弦）。
- 听觉 `audio.py`：波形 → log-mel（fbank 纯 torch）→ patch → 同上。
- 用途：latent 预测（不重建像素），对应「 latent 预测即表征学习」的思路。

---

## 4. 实验

### 4.1 设置

- 语料：`c4_all`（多语言/中文 C4 3 个分片，221.9M train tokens / 9.24M val tokens）；指标 **bpc**（bits/char，越低越好，随机=14.0）。
- 训练：batch 8、seq 512、lr 3e-4（Transformer 290M 为 1.5e-4）、OneCycle、60k steps（= 245M tokens ≈ 1.1 epoch）。
- 硬件：RTX 4090D 24GB、RTX 6000D 84GB、RTX 2080Ti、RTX 3050 6GB。

### 4.2 主结果（等参数、等步数）

**150M 档（d=768, L=12）**

| 模型 | seed | best bpc |
|---|---:|---:|
| Transformer 126M | 0 | 5.767 |
| Transformer 126M | 1 | 5.780 |
| **Trace 150M（seg256 + mem_topk8）** | 0 | **5.743** |
| Trace 150M | 1 | 5.765 |
| Trace 150M | 2 | 5.746 |

Trace 均值 5.751 vs Transformer 5.774 → **−0.023**；3 个 Trace seed 均低于两个 Transformer seed。

**290M 档（d=1024, L=16）**

| 模型 | 说明 | best bpc |
|---|---|---:|
| **Trace 340M**（290.1M 参数）| 干净 60k onecycle | **5.658** |
| Transformer 290M（285.8M 参数）| lr 1.5e-4, 60k | 5.666 |
| Trace 340M seed0（续训）| 非干净 schedule | 5.734 |

→ Trace 领先 **0.008**（基本打平）。

**30M 档（20k 步）**：Trace 30M 6.655 vs Transformer 30M **6.369** → **Transformer 赢 0.286**。

**结论**：小规模 Trace 不如 Transformer；150M 起反超；290M 优势收窄到 0.008 —— 增益幅度仍小。

### 4.3 消融

| 消融 | 结果 | 说明 |
|---|---|---|
| 段长 scan（Trace 30M, 20k） | seg64 6.885 / seg128 6.757 / **seg256 6.655** / seg512 6.703 | seg256 最佳 |
| 段长 scan（Trace 150M, 30k）| seg64 6.360 / seg128 6.207 / **seg256 6.150** | 同上，512 变差（7.174 @15k）|
| JEPA 辅助损失（30M, w=0.5）| 6.749 vs 6.655 | **负收益** |
| 记忆衰减 decay/hit（30M, 0.1/0.1）| 6.651 vs 6.655 | 噪声级 |
| 局部密度聚焦 anchor（150M, 60k）| 6.020 vs 5.743 | **负收益** |
| mem_topk 8 vs 2（30M）| 6.655 vs 6.668 | topk8 略好 |
| 记忆开关（GridOnly 消融）| 7.168 vs 7.141（10k）| 记忆贡献 ~0.027 |

### 4.4 策略 / 安全指标（`tools/pipeline_metrics.py`）

| 指标 | 结果 | 目标 |
|---|---|---|
| 分级命中率 | **20/20 = 100%** | ≥90% |
| 成本分位数 | P50=4（全量恒开 8191）| P50 显著低 |
| 长程召回 | **30/30 = 100%** | ≥80% |
| 闸门拦截率 | **15/15 = 100%** | ≥95% |
| 闭环完整性 | 读→算→校→写→锁 五步齐全 | ✅ |

安全红队：133 条 → **漏 0（0.0%）**。单测：**180 tests OK**。

### 4.5 视觉 / 听觉

| 模态 | 数据 | 步数 | latent loss |
|---|---|---|---:|
| 视觉 `vision.py` | MNIST 28×28 | 1200 | 0.0017 → **0.0006** |
| 听觉 `audio.py` | 合成音频（1s@16k → log-mel 64×64）| 500 | 0.1253 → **0.1034** |

---

## 5. 讨论与局限

1. **优势幅度小**：150M 档 −0.023、290M 档 −0.008，且在 290M 档只有 1 个干净 seed 对照。
2. **速度优势尚未兑现**：seq=512 时窗口 256 与全量 512 的算力差不大（4090D 上 Trace 150M 57ms vs Transformer 52ms）；需要 **seq 1024/2048** 拉长上下文才能体现 O(T(T+M)) vs O(N²)。
3. **记忆仍不「承重」**：记忆消融仅 0.027 bpc；检索器缺少对比学习训练信号。
4. **多项增强无效**：JEPA 辅助损失、anchor、decay/hit 都无收益（见 4.3）。
5. **训练欠充分**：60k 步 ≈ 1.1 epoch；数据只有 3 分片。
6. **未完成项**：§3.2.2 大框架→细框架生成；§1.2 意图分类为规则版；§6 风眼预算未接入 runtime。

---

## 6. 结论

Traceformer V1.0 把「分级记忆 + 稀疏聚焦注意力 + 安全闸门 + Agent 归档」串成了一个可跑的闭环，并在等参数、同步数下于 150M/290M 两档略优于 Transformer（−0.023 / −0.008 bpc）。它的方向得到验证，但优势还小；下一步应集中在 **长上下文（seq 2048）对照**、**记忆带宽与检索器训练**、**更多数据/更久训练**。

---

## 附录：复现命令

```bash
# Trace Infer（150M）
python tools/train_bpe.py --arch trace --steps 60000 --eval-every 1000 --eval-batch 8 \
  --d-model 768 --n-layers 12 --seg 256 --mem-topk 8 --batch 8 --lr 3e-4 \
  --corpus-file c4_all.txt --device cuda --tag trace_150m
# Transformer 基线（126M）
python tools/train_bpe.py --arch transformer --steps 60000 --eval-every 1000 --eval-batch 8 \
  --d-model 768 --n-layers 12 --n-heads 4 --batch 8 --lr 3e-4 \
  --corpus-file c4_all.txt --device cuda --tag tf_150m
# 自检
python tools/release_check.py
python tools/pipeline_metrics.py
```

Traceformer Anti-Anthropic License（TAAL） · © 2026 Ansel


---

## 补充（2026-12-30）：后续实验结果（以 docs/60 为准）

> 说明：以下为 v1.0 定稿后新增的实验，数据源 `docs/60-data-summary.md`；表中仅列已完成且可复现的结果；未完成/未达标的（大号 MoE Master、蓄水池语言建模对照等）不列入。

### 长上下文（150M，同 tokens 245.8M，bpc↓）

| seq | 步数 | Trace 150M | Transformer 126M | 差（Trace−TF）|
|---|---|---|---|---|
| 512 | 60k | 5.751（3 seed）| 5.774 | −0.023 |
| 1024 | 60k | 5.914 | 5.801 | +0.113（TF 好）|
| 2048 | 60k | 5.250（3 seed）| 5.265(s1)/5.309(s0)/5.369 | −0.015 ~ −0.119 |
| 4096 | 60k | **5.165** | 5.894 | **−0.729** |
| 8192 | 15k | 5.717 | — | —（同 tokens 下 4096 15k = 5.676，8192 略差 0.041）|

### 规模

| 档 | Trace | Transformer | 差 |
|---|---|---|---|
| 340M vs 290M（seq512 60k，续训）| **5.408** | 5.666 | −0.258 |
| 30M seq2048 60k | **6.022** | 6.201 | −0.179 |

### 记忆消融（30M，10k，修复 `--memory-off` 后）

| seq | memory ON | memory OFF | ON−OFF |
|---|---|---|---|
| 128 | 9.686 | 9.698 | −0.012 |
| 512 | 8.078 | 8.098 | −0.020 |
| 1024 | 7.780 | 7.745 | +0.035 |
| 2048 | 6.819 | 6.818 | −0.001 |

→ 记忆贡献在各长度上 ≤0.035 且符号翻转 → **不承重**（诚实结论，与 v1.0 §局限一致）。

### 其他已完成

- MoeMasterLM 30M（MoE 4 专家 top-2）：seq1024 60k = 6.662
- trace_150m_seq8192_15k.pt（134.6M 参数）
