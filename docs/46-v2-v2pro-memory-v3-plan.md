# V2 / V2 PRO / 记忆 V3 规划（基于 Logic Trace 2026-12-24 文档）

> 输入：`docs/manuscript/logic-trace-2026-12-24/`（12 个 docx）
> 对照：仓库当前 main（V1.0 已实现 + V1.1 论文修订版）

## 0. 这次新读到的

| 文档 | 内容 | 对实现的影响 |
|---|---|---|
| `42-paper-v1.1.docx` | 论文修订版：口径降级「初步持平/微弱趋势」；局限 9 条；§6 结论重写 | **只改文字，数据未变**；V1.2 要按它的局限逐条补证据 |
| `心模块七：Transforme(1).docx` | **核心模块七：Transformer DLC 兼容外挂**（独立插件层；API 挂载；微调轻量化；不加载 DLC 时主脑纯净）| **未实现** → 新代码 |
| `Traceformer-Wor(1).docx` | **Work 版强制框架推理**（大框架套小框架、受限生成、L2 存大纲+Agent 接口、MoE 稀疏）| **未实现** → V2 PRO 核心 |
| `Traceformer-数据整合包-v1.0.docx` | 全部实验 runs 总表 + **冲突清单 6 条** + **缺口 5 条** | V1.2 论文要改的 6 处 + 要补的 5 个实验 |
| `提示词工程与教学手册.docx` | 教学手册（八讲）| 文档资产，与代码无关 |
| 核心模块一~六、八 | 与已归档手稿**文本完全一致**（已核对）| 已实现（六 = 上下文接桥，刚做） |

## 1. 不足点清单

### A. 证据 / 评测（论文自己的 9 条局限 + 数据包缺口）

1. **质量优势未达显著**：150M −0.023（3 vs 2 seed，极差 0.013/0.022 同量级），290M −0.008（仅 1 个干净 seed），30M **输 0.286**。无 t 检验 / bootstrap CI；无 lr sweep；seed 数不足。
2. **复杂度/速度卖点未兑现**：seq=512 下 Trace 57ms vs TF 52ms（反慢）；seq=2048 只有 Trace 一条（5.796，491M tokens），Transformer 对照因 2080Ti 太慢没跑完。O(T(T+M)) 缺证据。
3. **记忆不「承重」**：记忆贡献 ~0.027 bpc（旧语料 docs/19 甚至 ≈0；C4 docs/25 为 +0.036~0.052）。缺 passkey / 远距离指代 / 跨段任务探针。
4. **基线不公平 / 不全**：Transformer 290M 用 lr 1.5e-4 vs Trace 3e-4；只有 dense Transformer，缺 滑动窗口 / Memorizing Transformer / Compressive Transformer；缺「无记忆 Trace」消融（分不清架构本体 vs 记忆）。
5. **语料可解释性**：c4_all 3 分片无 breakdown；多语混合 bpc 敏感。
6. **训练欠充分**：60k ≈ 1.1 epoch（3 shards）；c4_9（9 分片 ~660M tokens）有数据但未跑完。
7. **失败分析散落**：JEPA / anchor / decay / recency / topk16 全负 + 归因不明 → 应作专节（docs/43 已有素材）。

### B. 机制 / 实现（V2 要补）

8. **检索器没有训练信号**：`return_routing` 打分没有任何 loss 拉动（tag_proj 拿不到梯度）→ 记忆检索是"随机投影余弦"。这是记忆不承重的最可能根因。
9. **§3.2.2 大框架→细框架 生成** 未实现（V1.1 自己列为未完成）。
10. **Work 版强制框架推理** 未实现（Work 版文档）。
11. **核心模块七 Transformer DLC** 未实现（模块七文档）。
12. **位置编码每段重置**（全局连续位置无对照）。
13. **GridOnly 是独立主线**（docs/20），论文里只当消融 → 叙事要改。
14. **墙钟表缺**（docs/13 有 seg=128 1.11× 数据未进论文）。

### C. 文档口径（数据整合包 D 的 6 条必改）

1. 删「记忆 0.027」混口径 → 区分旧语料 ≈0 / C4 +0.036~0.052
2. 主线改为「**分段 + 记忆**」（分段是已证实加速器，记忆是待训出来的器官）
3. anchor 负收益补归因（已补）
4. GridOnly 设专节
5. 墙钟表（分段配置 vs 开销）
6. 安全/策略口径一致（已一致 ✅）

### D. 工程 / 发布

15. 已实现但 V1.1 说「未完成」的：意图分类 TinyMLP、§6 风眼接入 runtime、上下文接桥（核心模块六）→ V1.2 要更新。
16. 6000D 上的 `trace_150m_convdil` 结果 & 3 个权重（recency2/topk16/convdil）尚未回收上传（机器此前连不上）。
17. arXiv 投稿：未满 18 需家长/监护人同意（或成年 co-author）→ 未投。

## 2. V2 计划（Trace Infer V2 · 证据与长上下文）

**一句话：把「长上下文」这张牌打出来，把「统计」做扎实，把失败归因写成章节。**

| 编号 | 工作 | 验收 |
|---|---|---|
| V2-1 | **seq 1024 / 2048 / 4096**：Trace vs Transformer 的 **bpc + ms/step + 显存** 曲线（同一 6000D、同 tokens 对比；TF 用 batch/accum 调整）| 至少 3 个序列长度、同 tokens，产出一张曲线表 |
| V2-2 | **统计**：150M 档 **≥5 seed**；lr sweep（3e-4 / 2e-4 / 1.5e-4）；t 检验 / bootstrap CI | 论文的 −0.023 变成「显著 / 不显著」二选一 |
| V2-3 | **公平基线**：slide-window Transformer（w=256）、Memorizing Transformer（最简单版）、**无记忆 Trace**（memon off）| 至少 2 条新基线和 1 条消融 |
| V2-4 | **数据**：c4_9（~660M tokens）≥3 epoch；分片 breakdown | 脱离 1.1 epoch 欠拟合区 |
| V2-5 | **机制**：全局连续位置对照；convdil（对齐 GridOnly）结果；记忆检索器对比学习（与 V3 共享）| 每项 A/B ≥2 seed |
| V2-6 | **论文 V1.2**：按 C 的 6 条改；失败分析专节；GridOnly 专节；墙钟表；更新已实现的 3 项 | V1.2 docx/md |

**止损线**：单个机制 2 个 seed 无增益即回退（这一轮已经用这条线否掉了 7 个机制）。

## 3. V2 PRO 计划（Work 版 + Transformer DLC）

**V2 PRO = V2 + 强制框架推理（Work）+ Transformer DLC 兼容外挂 + MoE 稀疏。**

### 3.1 强制框架推理（手稿 Work 版 + §3.2.2）
- `traceformer/framework.py`：
  - `build_outline(task)` → **大框架**（顶层大纲，节点 list）
  - `expand_node(node)` → **小框架**（子步骤）
  - `constrained_decode(framework, node)` → 生成被**限制在当前子节点边界**（stop/校验/越界拒绝）
- L2 池改存 **大纲框架**（而不是流水账）：`GridMemory` L2 slot 内容 = outline JSON 摘要
- 节点挂 **Agent 接口**（工具调用/桌面指令）→ 走现有 `AgentHub`
- 测：同任务下「自由生成 vs 框架受限生成」的步骤完成率 / 漂移率（自定 rubric）

### 3.2 Transformer DLC（核心模块七）
- `traceformer/dlc/transformer_dlc.py`：**独立插件层**
  - `TransformerDLC(api)`：`load(model_path)` / `route(features)` / `forward(x)` / `finetune(...)`
  - 只接受【分水岭路由】传来的数据；内部用传统 Transformer 模型 + 轻量微调
  - **主脑不加载 DLC 时完全纯净**（import 都不触发）
- 意义：老生态「用我们的外壳，跑他们的引擎」

### 3.3 MoE 稀疏（Work 版提到）
- `MoEFFN`（可选替换 FFN）：top-k gate + 专家数 4~8；测速度/质量

## 4. 记忆 V3（Grid Core V3）

**目标：记忆从「不承重」→ 可测量地承重（消融 ≥0.05 bpc；passkey/长程探针显著提升）。**

| 编号 | 机制 | 说明 |
|---|---|---|
| M3-1 | **检索器对比学习** | 用 `return_routing` 的 score：query=段 entry，正样本=下一段 tag，负样本=同 batch 其他段 → InfoNCE（温度可学）。**最优先**——解决根因 |
| M3-2 | **写入门控 / 重要度** | 写 L2 前按 novelty（新信息）与 IDF 权重筛槽；L3 晋升 allow_l3 已有；增加「段摘要槽」供 L4 汇总 |
| M3-3 | **槽内容升级** | S=4 → 8（更多 token 表示），或每槽带一个 summary vector |
| M3-4 | **读的多样化** | 双 query 头（语义 TAG + 词法 TAG 各读 top-k）；top-k 去冗余（MMR） |
| M3-5 | **显式最近 K 段通道** | 把 GridOnly `_recent`（固定取最近 K 槽、不靠相似度）移植进 GridMemory 作为默认通道（上次 recency_slots 只给分数加成，没走通）|
| M3-6 | **记忆对齐 loss** | 让被读的槽对下一段预测有可归因贡献（信息瓶颈 / attribution）|
| M3-7 | **探针评测** | passkey、远距离指代、跨段召回（合成 + 真实文本），进 `tools/` |

**A/B 纪律**：M3-1 先单做（150M · 30k · 1 seed 快速筛）→ 有增益再 60k + 2 seed → 才进 V3。
**验收**：记忆消融（无记忆 vs 有记忆）差 ≥0.05 bpc，且 passkey ≥ 90%。

## 5. 优先级（接下来可执行顺序）

1. **P0** 长上下文曲线（V2-1）——6000D 空着就能跑；这是论文唯一还没兑现的卖点
2. **P0** 5 seed + 显著性（V2-2）——把 −0.023 定性
3. **P0** 检索器对比学习（M3-1）——根因修复，快筛成本低
4. **P1** 无记忆 Trace + slide-window 基线（V2-3）
5. **P1** Work 版框架（3.1）与 DLC（3.2）骨架
6. **P2** c4_9 更久训练（V2-4）；MoE；论文 V1.2 改稿

## 6. 风险

- **机制失败是常态**（7 个增强全负）→ 每个机制设 2-seed 止损线，别恋战
- **卡时成本**：6000D ¥6.46/h，长上下文 + 5 seed 会烧时间 → 先列预算
- **arXiv**：未满 18 需家长同意 → 投稿暂停中
- **V2 PRO 的「框架」是产品级特性**：没有现成评测基准，需自定 rubric（步骤完成率 / 输出越界率）

## V2-1 进展（2026-12-27）

- 已出：seq512/1024/2048/4096 同 tokens 对照 + seq2048 60k 多 seed（详见 docs/49）
- 亮点：seq 越长 Trace 优势越大（512 −0.024 → 2048 −0.089 → 4096 −0.231）；seq2048 60k Trace 5.244 vs TF 5.309/5.369
- 待续：Trace seq2048 60k s1(44k)/s2、TF s1、seq1024 60k 对跑 —— 2026-12-27 07:50 AutoDL 欠费关机中断，需充值开机后续跑
