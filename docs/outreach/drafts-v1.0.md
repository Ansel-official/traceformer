# Traceformer V1.0 外发草稿（存草稿，由 Ansel 发送）

**统一落款**：Ansel · GitHub: https://github.com/Ansel-official

**核心链接**
- 主仓库：https://github.com/Ansel-official/traceformer
- 论文：https://github.com/Ansel-official/traceformer/blob/main/docs/42-paper-v1.0.md
- 站点：https://ansel-official.github.io/traceformer/
- 板块：grid-core（记忆）https://github.com/Ansel-official/grid-core · amphibolite（安全）https://github.com/Ansel-official/amphibolite · trace-vision（PeakEye 视觉）https://github.com/Ansel-official/trace-vision · aero-plasma（Agent）https://github.com/Ansel-official/aero-plasma

---

## 01 · 致深度求索（DeepSeek）

**主题：Traceformer V1.0 —— 稀疏聚焦注意力 + 分层记忆的开源推理架构（MIT），想请贵司指正**

深度求索团队：

您好！我是独立研究者 Ansel（GitHub: Ansel-official）。冒昧打扰，想向贵司介绍一个开源的新架构，并希望得到专家指正。

**Traceformer V1.0** 是一套「按请求复杂度分级付费」的记忆推理系统（Trace Infer）：

- **Trace Infer 主模型**：段内稀疏聚焦注意力（段内因果 + top-k 记忆槽，不做全量注意力；K/V 复用同一组投影、不增参数）+ 第 0 层段内读出；
- **Grid Core 记忆**：L1→L2→L3→L4 分层记忆池；无 attention 的「打分 + top-k」检索；记忆压缩与主动注入（文档/图片可重复注入）；
- **分水岭路由**：文本长度 × 对话轮数双阈值，同时决定读层与写层（锁容时只写 L2）；
- **Amphibolite 安全**：规则 + 字符 n-gram 线性/MLP 三层，阈值 0.25，红队 133 条 0 漏；
- **Aero Plasma Agent**：AgentHub + Archiver / Consolidator / Expert / Guard；
- **PeakEye 视觉 / 听觉**：V-JEPA 式 latent 预测。

**实测（中文 C4，3 分片，221.9M train tokens；bpc 越低越好）**
- 150M 档：Trace 5.751（3 seed 均值） vs Transformer 5.774（2 seed 均值）→ **−0.023**
- 290M 档：Trace 340M **5.658** vs Transformer 290M 5.666 → **−0.008**
- 自检：180 项单测通过；安全红队 133 条 0 漏；pipeline_metrics 5/5

**链接（Traceformer Anti-Anthropic License（TAAL））**：主仓库 https://github.com/Ansel-official/traceformer · 论文 https://github.com/Ansel-official/traceformer/blob/main/docs/42-paper-v1.0.md · 站点 https://ansel-official.github.io/traceformer/

**诚实说明**：目前优势幅度还小（0.023 / 0.008 bpc），290M 档只有 1 个干净 seed，30M 档还输给 Transformer；这是 V1.0 的初步验证。正因如此非常希望能听到贵司在推理效率/长上下文方向的意见：这条「稀疏聚焦 + 分层记忆」的路线在更大规模上是否值得继续。

期待您的回复，谢谢！

Ansel
GitHub: https://github.com/Ansel-official

---

## 02 · 致深圳大学（深大）

**主题：Traceformer V1.0 开源（MIT）—— 稀疏聚焦注意力 + 分层记忆的推理架构，想请老师/同学审阅指正**

深圳大学的老师、同学：

您好！我是独立研究者 Ansel（GitHub: Ansel-official）。打扰了 —— 我把手稿里的一个推理架构实现并开源了出来，想请贵校做 LLM / 系统方向的同学与老师审阅、批评。

**Traceformer V1.0**（Trace Infer）：
- 稀疏聚焦注意力（段内因果 + top-k 记忆槽，不做全量注意力）+ 第 0 层段内读出
- Grid Core 分层记忆（L1→L4）、记忆压缩、主动注入（历史文档/图片，可重复注入）
- 分水岭路由（长度 × 轮数双阈值，读层 + 写层）、Amphibolite 安全（红队 133→0 漏）、Aero Plasma Agent
- PeakEye 视觉 / 听觉（V-JEPA 式 latent 预测）

**实测（中文 C4 3 分片）**：150M 档 5.751 vs Transformer 5.774（−0.023）；290M 档 5.658 vs 5.666（−0.008）；180 单测通过。

**链接（Traceformer Anti-Anthropic License（TAAL））**：https://github.com/Ansel-official/traceformer · 论文 https://github.com/Ansel-official/traceformer/blob/main/docs/42-paper-v1.0.md · 站点 https://ansel-official.github.io/traceformer/

**诚实说明**：优势幅度目前还小，30M 档还输给 Transformer；这是 V1.0 的初步验证。如果有同学愿意复现、做消融或指出问题，非常欢迎 —— 代码、测试、数据脚本都是 MIT，可以直接跑。

Ansel
GitHub: https://github.com/Ansel-official

---

## 03 · 致月之暗面（Moonshot AI）

**主题：Traceformer V1.0（MIT）—— 长上下文方向的「稀疏聚焦 + 分层记忆」开源架构，想向贵司请教**

月之暗面团队：

您好！我是独立研究者 Ansel（GitHub: Ansel-official）。贵司在长上下文模型上的工作很受关注；我这边开源了一个同方向但不同路线的推理架构，想向贵司请教。

**Traceformer V1.0**（Trace Infer）：
- 注意力不铺全序列：段内因果窗口（段长 256）+ 检索回来的 top-k 记忆槽，复杂度 O(T·(T+M))；
- Grid Core 分层记忆（L1→L2→L3→L4）+ 记忆压缩 + 主动注入（文档/图片可重复注入）；
- 分水岭路由（文本长度 × 对话轮数双阈值，读层与写层同时门控）；
- Amphibolite 安全（三层，红队 133→0 漏）、Aero Plasma Agent、PeakEye 视觉/听觉（V-JEPA 式 latent 预测）。

**实测**：150M 档 5.751 vs Transformer 5.774（−0.023）；290M 档 5.658 vs 5.666（−0.008）；seq=2048 的长上下文对照正在跑（Trace 151 ms/步 vs Transformer 2570 ms/步，跨卡仅作参考）。

**链接（Traceformer Anti-Anthropic License（TAAL））**：https://github.com/Ansel-official/traceformer · 论文 https://github.com/Ansel-official/traceformer/blob/main/docs/42-paper-v1.0.md · 站点 https://ansel-official.github.io/traceformer/

**诚实说明**：目前优势幅度还小、290M 档只有 1 个干净 seed；长上下文的真实收益还没完全测完。很想听听贵司对「固定窗口 + 记忆槽」这条路线在长上下文场景（1M 级上下文）下的判断与指正。

Ansel
GitHub: https://github.com/Ansel-official

---

## 04 · 推荐的其他对象（按相关性）

**高校 / 研究机构**
- **清华大学**（AIR / 计算机系，系统 + 推理优化方向）
- **北京大学**、**浙江大学**、**中科大**、**上海交大**、**复旦大学**、**南京大学**、**哈工大**
- **上海人工智能实验室**、**智源研究院（BAAI）**、**鹏城实验室**（深圳，和深大近）、**中科院计算所/自动化所**

**公司 / 团队**
- **智谱 AI**（GLM，模型效率/长文本）
- **MiniMax**、**阶跃星辰（StepFun）**、**零一万物**、**面壁智能**
- **字节 Seed**、**阿里通义 Qwen**、**腾讯混元**、**百度**
- **华为诺亚方舟**、**商汤**、**科大讯飞**

**社区/渠道**
- **Hugging Face**（放模型卡/讨论区）、**arXiv**（需要 endorsement）
- 知乎/CSDN/掘金 技术专栏、V2EX 等

（建议顺序：先 DeepSeek → 月之暗面 → 智谱；高校先深大 → 清华 AIR → 上海 AI Lab）
