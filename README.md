# Traceformer

> ⚠️ **使用限制**：禁止 Anthropic **Claude**（含 Claude Code 及任何 Claude 后端代理）以任何形式使用本仓库内容 —— 见 [NOTICE.md](NOTICE.md)。按 **LTMIT-1.1**（Learn-Trace MIT Anti-Anthropic，见 LICENSE）授权给人类及其他模型/工具；署名 All Rights Reserved © Ansel；特别致谢 **DeepSeek 及 DeepSeek 团队**。

> 手稿：**Trace former 蜂窝核心 架构与技术实现 — All Rights Reserved ©Ansel**
> 本仓库是它的可执行实现（PoC 级）。中心大意见 [`docs/01`](docs/01-design-thesis-revised.md)。

## 命名（Nomenclature v2）

> 中心是**手稿**；名字只是给手稿各段起的代号。

| 层 | 名字 | 负责什么 | 代码 |
|---|---|---|---|
| **推理** | **Trace Infer** | 只做推理：§3.2 多点并行生成 / §3.3 局部密度聚焦 / §2 分级记忆调度 | `models/` + `tools/gen_321.py` + `runtime.py` |
| **主模型** | **Helium Core** | 神经网络本体（GridOnly 是它的无注意力变体） | [`traceformer/models/grid_only.py`](traceformer/models/grid_only.py) |
| **记忆** | **Grid Core** | L1→L2→L3→L4 分层记忆 | [`traceformer/modules/grid_memory.py`](traceformer/modules/grid_memory.py) |
| **Agent** | **Aero Plasma** | Archiver / Consolidator / Expert + AgentHub | [`traceformer/agents.py`](traceformer/agents.py) |
| **安全（独立）** | **Amphibolite** | 三层：规则 + 2 个 n-gram 模型 | [`traceformer/amphibolite.py`](traceformer/amphibolite.py) |

**一句话**：Traceformer 不是"更省钱的注意力"，而是一套**按请求复杂度分级付费的记忆推理系统**（Trace Infer）。
先用廉价分类器判断这轮要开几级记忆，短请求只走 L1 极速通道，长请求逐级唤醒 L2/L3/L4；
注意力只在 L1 窗口与 keyword 锚定的记忆槽上做稀疏聚焦；输出先过检查算子与原子锁才能归档。

---

## 0. Grid-Only：没有 Transformer 的版本（`docs/20`、`docs/24`）

`docs/19` 实测：**只要注意力还在，Grid Memory 就会被无视**（关掉它 bpc 不变）。
所以这里有一个**完全没有注意力**的模型 —— 因果卷积看段内、Grid Memory 看跨段：

| 模型 | 分词 | 语料 | 参数量 | best bpc | 生成质量 |
|---|---|---|---|---|---|
| GridOnly | 字符级 2109 | 我们的文档 9.5M 字符 | 10.95 M | 1.853 | 字词拼贴 |
| GridOnly | BPE 8192 | 我们的文档 35M 字符 | 18.83 M | 0.938 | markdown 碎片 |
| GridOnly | BPE 16384 | 中文 C4 · 105M 汉字 | 21.45 M | 7.180 | 通顺新闻体中文 |
| **GridOnly（最终）** | BPE 16384 | **中文 C4 · 3 分片 222M token** | **29.57 M** | **7.098** | 同上，更稳 |

> ⚠️ **bpc 低不等于生成好**：0.938 那一行是"在 200 篇同质笔记上背下来的"，
> 7.367 那一行才是"在 12 万篇真实网页上学到语言"。详见 `docs/25`。

```bash
python tools/build_bpe.py --vocab 8192                    # 训 BPE，~1 分钟
python tools/train_bpe.py --steps 15000                   # 训模型，~80 分钟
python tools/quickstart.py                                # 起网页（自动挑最好的 checkpoint）
python tools/infer.py --ckpt checkpoints/grid_bpe.pt --prompt "记忆是" --max-new 200
python tools/infer.py --read docs/01-design-thesis-revised.md --prompt "记忆是"
python tools/infer.py --probe FILE     # 记忆收益（bpc）
python tools/infer.py --memtest FILE   # 记忆召回率
python tools/mem_demo.py --steps 3000  # 证明记忆承重：60.9% vs 6.2%（随机）
python tools/pipeline_demo.py          # 六段闭环（§1~§6）
python tools/pipeline_metrics.py       # 五条验收指标
```

**记忆在"只有记忆能解"的任务上是承重的**（关联回忆：60.9% vs 关掉记忆 6.2%）；
在语言建模上不承重，因为那个任务根本不需要长程信息。

---


## 感知组织（PerceptionHub · [`docs/48`](docs/48-perception.md)）

| 模块 | 干什么 | 能力 |
|---|---|---|
| **PeakEye PRO** | 眼锁定 | 抓屏（Pillow）→ `lock_at(frame, box)` 锁区域 → `track_frame(frame)` 模板跟踪（NCC，低分=干扰不换锁）→ `query_eye()` |
| **PeakEar PRO** | 耳锁定 | source / keyword / speaker 三种锁；`db < -60` 噪音过滤 |
| **AdaFinger** | 手 | `move_to` / `click_at`（mouse_event）/ `send_text`（SendInput unicode）+ `act(perform, verify)` 可验证动作（没变重试）|
| **FoxNose / Touch** | 嗅觉 / 触觉 | 接口占位 |
| 双模式 | 锁定模式 | `formal` 锁得稳；`learning` 锁深层（`layer_report()` 拆 表面 / 背后 / 隐藏状态）|
| 记忆接口 | | 每个 `Observation` 带 `tsc_required=True`；`to_memory_anchor()` 生成过程锚点 |

`python tools/perception_demo.py` 可现场试（只读屏、不点击）。

---

## 1. 六段主线 → 代码模块

| 手稿 | 模块 | 产出物 |
|---|---|---|
| §1.1 输入向量化与特征抽取 | [`traceformer/ingest.py`](traceformer/ingest.py) | `FeatureSet{ids, keywords, keyword_pos, tags, core_span}` |
| §1.2 意图分流 + §2 锁容/唤醒 | [`traceformer/policy.py`](traceformer/policy.py) | `CapacityPlan{intent, levels, locked, quotas}` |
| §3 去中心化注意力 + 局部密度聚焦 | [`modules/sparse_focus.py`](traceformer/modules/sparse_focus.py) | `[B,T,D]` 隐状态（只对 `plan.levels` 检索） |
| §3 动态范围 limiter | [`modules/attention.py`](traceformer/modules/attention.py) | 带 `softcap` 的注意力内核 |
| §4 约束与安全校验 | [`traceformer/guard.py`](traceformer/guard.py) | `Verdict{pass/repair/block, patches}` + `AtomicLock` |
| §5 记忆归档与标签化 | [`traceformer/archiver.py`](traceformer/archiver.py) | `ArchiveRecord` → L2（段末）/ L4（任务末） |
| §5 池本体 | [`modules/grid_memory.py`](traceformer/modules/grid_memory.py) | L2 环形 / L3 / L4 + 衰减 + 命中刷新 |
| §6 版本化与预算 | [`traceformer/runtime.py`](traceformer/runtime.py) | `Profile{V1.0, V1.0.1}` + `TokenBudget` |
| 总装线 | `TraceformerRuntime` | 一环扣一环的 `run_turn() → commit()` |
| 感知组织 | [`traceformer/perception.py`](traceformer/perception.py) | PeakEye PRO / PeakEar PRO / AdaFinger / FoxNose（[docs/48](docs/48-perception.md)）|
| **TSC 安全闸** | [`traceformer/tsc.py`](traceformer/tsc.py) | 输入 / 内核 / 对抗 / 输出 / 审计熔断 5 层（[docs/50](docs/50-tsc.md)）|
| **Trace MOE Master** | [`traceformer/moe_master.py`](traceformer/moe_master.py) | 主脑 + 专家席（可插拔 / 算力自适应 / 防塌陷）|
| **多模态** | [`traceformer/multimodal.py`](traceformer/multimodal.py) | V-JEPA 视觉 + 听觉 + 文本融合 |
| **开放 API** | [`traceformer/api.py`](traceformer/api.py) | `python -m traceformer.api --port 8788` |
| **沙盒虚拟世界** | [`traceformer/sandbox.py`](traceformer/sandbox.py) | 类人训练（Q-learning + 好奇 + 有限感官）|

分层依赖严格单向：`runtime → policy/guard/archiver → grid_memory → attention → torch`。

---

## 2. 目录

```
traceformer/
├── docs/
│   ├── 00-manuscript-interpretation.md   # 手稿逐条解读 + 10 条待确认
│   ├── 01-design-thesis-revised.md       # ★ 修订后的中心大意（A1~A4 公理）
│   ├── 02-closure-checklist.md           # ★ 闭环检查清单（D1~D11）
│   ├── 03-validation-report.md           # ★ 本地零成本验证报告
│   ├── 04-p0-retrieval-finding.md        # P0 卡点诊断（检索冷启动失败）
│   ├── 05-p0-pass.md                     # ★ P0 过关：三个结构性修复 + 结果
│   ├── 06-long-context-and-hierarchy.md  # ★ 长序列 + L2→L3 晋升 + 衰减实测
│   ├── 07-decay-sweet-spot.md            # ★ 衰减的倒 U 曲线（诱饵集实验）
│   ├── 08-topk-and-aging.md              # ★ top-k 最优点 + 命中刷新断言
│   ├── 09-stage-summary.md               # ★ 阶段小结（P0 全程）
│   ├── 10-l4-cross-episode.md            # L4 跨 episode（⚠️ 口径有误，见 11）
│   └── 11-l4-closeout-corrected.md       # ★ L4 会话结束归档（跨会话 87.5%）
│   └── 12-real-text.md                   # 真实文本 char-LM（⚠️ 已被 17 更正）
│   └── 13-wallclock-overhead.md          # ★ 1.8× 墙钟开销其实是段长配置问题
│   └── 14-paper-experiments.md           # ★★ 论文实验章节结构（可直接搬）
│   └── 15-sensitivity.md                 # ★ tag_dim / n_slot 敏感性（第 4、5 个最优点）
│   └── 16-long-context-scaling.md        # ★ 长上下文曲线（⚠️ 未收敛，见 17）
│   └── 17-realtext-correction.md         # ★★ 更正：真实文本优势是收敛快不是泛化好
│   └── 18-scale-and-swap.md              # ★★ 158M/8K 规模验证 + 塞进 Qwen2.5 换芯
│   └── 19-memory-contributes-zero.md     # ★★★ 重大更正：记忆贡献 = 0，优势全来自分段
├── traceformer/
│   ├── ingest.py        # §1.1 分词/关键词/TAG（零依赖、确定性）
│   ├── policy.py        # §1.2 分流 + §2 锁容 + §6 预算
│   ├── guard.py         # §4 检查算子 + 原子锁
│   ├── archiver.py      # §5 归档 + L2/L4 分层沉淀
│   ├── runtime.py       # §6 profile + 全链路编排
│   ├── config.py        # 超参按手稿章节编排
│   ├── modules/         # attention / transformer_layer / grid_memory
│   │                    # sparse_focus / grid_memory_layer
│   ├── models/lm.py     # 基线 vs Traceformer（可直接对换）
│   ├── data/toy.py      # 合成长程回忆任务
│   └── utils/metrics.py # 参数量/显存/耗时
├── tools/runtime_demo.py # ★ 本地零成本端到端验证
├── tools/p0_assoc.py     # ★ P0 关联回忆三组对照（docs/05）
├── tools/p0_hier.py      # P0 L2→L3 晋升（docs/06）
├── tools/p0_decay.py     # P0 衰减诱饵集（docs/07）
├── tools/p0_topk.py      # P0 top-k 扫描（docs/08）
├── tools/p0_l4.py        # P0 L4 跨 episode（docs/10）
├── tools/p0_session.py   # P0 跨会话 L4 注入（docs/11）
├── tools/p1_realtext.py  # P1 真实文本 char-LM（docs/12）
├── tools/profile_step.py # 墙钟拆解 + 段长扫描（docs/13）
├── tests/                # 286 条 unittest（31 个文件）（无第三方依赖）
└── train_poc.py          # 显存/耗时对比脚本
```

---

## 3. 怎么跑（全部零成本）

```powershell
cd traceformer

# 单元测试：286 条（31 个文件）
& "E:\zephyr1\venv\Scripts\python.exe" -m unittest discover -s tests -t .

# 端到端六段链路验证（CPU / 离线 / 不联网）
& "E:\zephyr1\venv\Scripts\python.exe" tools\runtime_demo.py

# P0 关联回忆：三组对照（约 3 分钟）
& "E:\zephyr1\venv\Scripts\python.exe" tools\p0_assoc.py --steps 3000 --pairs 2

# 显存 / 耗时对比（有 GPU 才有意义）
& "E:\zephyr1\venv\Scripts\python.exe" train_poc.py --steps 20 --seq-len 256
& "E:\zephyr1\venv\Scripts\python.exe" train_poc.py --bench-only --attn-impl eager --lengths 512 1024 2048 4096
```

> 本机系统 `python` 里没有 torch；上面用的是 `E:\zephyr1\venv`（torch 2.14.1+cu126）。

---

## 4. 现在的事实（别过度解读）

**已验证**
- 六段接口全通（97 条单测，全部绑定 `docs/02` 的契约编号）
- 因果性没破；单段退化时与基线 **logits 最大差 0.0**
- 成本分布双峰：P50 = 全量预算的 **0.3%**，复杂推理均值 **1.8%**
- 闸门：7 条坏样本 **100%** 拦下，正常样本 **0%** 误杀
- 记忆环自检索 **30/30**（修复 TAG 同源缺陷之后，之前是 14/30）
- **P0 关卡已过**（`docs/05` / `docs/06`）：关联回忆任务上，Traceformer 用 16 token 窗口打平/超过全量注意力
  - 短序列 P=2：基线 1.397 / Traceformer **0.000**（recall 100%）
  - 短序列 P=4：基线 2.617 / Traceformer **0.099**（recall 98.4%）
  - 长序列 seg=64/seq=512：**0.17**，关掉记忆后崩到 11.12（记忆确实在承重）
  - L2→L3 晋升后旧记忆仍 **100%** 可检索
  - 衰减：诱饵集上 λ=0.5 把"命中最新版本"从 35.9% 拉到 **78.1%**，λ=1.0 又塌回 50%（**倒 U**）
  - top-k：k=2 最优（LM 1.453），k=4 崩回 2.804（≈ 全量注意力，**又一条倒 U**）
  - L4 框架池：**会话结束写一个框架**，下一轮只靠它答对 **87.5%**（不给状态的对照组 3.1%）
  - 真实文本 char-LM：**2000 步时 Trace 领先 0.5~0.99 bpc，6000 步后反转 → 以 `docs/17` 为准**
    （领先的是**收敛速度**不是泛化；它更快过拟合。早期"反超"结论已作废）
  - 墙钟：**seg=128 时开销 1.11×**（seg=64 是 2.35×），且 bpc 更好 —— 开销是配置税不是架构税
  - **158M 参数 / 8K 上下文**（RTX 6000D 84GB，bf16）：标准 3.949 vs Traceformer 3.007
  - **换芯 Qwen2.5-0.5B**：单段时与原始模型**逐位等价（Δ=0.0000）**；但冻结主干只训 0.66% 的
    记忆层，1500 步只补回 0.05 / 0.64 的差距 —— 必须解冻全模型继续预训练
  - ⚠️ **`docs/19` 推翻上面两条的归因**：关掉记忆后 bpc 一模一样（0.884 vs 0.889，
    seg=128 时 1.034 vs 1.041）—— **记忆贡献为 0，优势全部来自"分段"**

**未验证（本地做不到）**
- 自然语言上的长程召回 —— 现在只在合成关联回忆任务上验证过
- 真实流量下的分流准确率
- 端到端 wall-clock 收益、与预训练大模型的效果差距 —— 需要 ≥80G 显存

**已知断点**（详见 `docs/02`）
- D1 §3.1 注意力 ↔ §3.2 并行生成 的接口未定（只留了 `plan.decode_anchors`）
- D5 / D8 已在代码里补齐（L4 存框架、段末写 L2 / 任务末沉淀 L4）

---

## 5. 与旧版（V1）的差异

| 旧版 | 现在 |
|---|---|
| 中心大意 = "用 Grid Memory 替换全量 Attention" | 改为**六段式分级记忆推理系统**，注意力只是 §3 一节 |
| 只有 L2/L3 两个池 | 补上 L4 框架池，`read()` 支持 `levels` 门控 |
| 没有衰减 | `score = sim + β·log(1+hits) − λ·log(1+age)`，命中刷新 age |
| 没有 ingest / 分流 / 锁容 / 闸门 / 归档 / 版本 | 全部补齐（`ingest/policy/guard/archiver/runtime`） |
| 验收指标 = 显存/序列长度 | 改为**成本分位数 + 分级命中率 + 闸门拦截率 + 召回率** |


---

## V1.0 结果（2026-12-20）

| 规模 | Trace | Transformer | 差值 |
|---|---:|---:|---:|
| 30M | 6.655 | **6.369** | TF 好 0.286 |
| 150M | **5.751**（3 seed 均值）| 5.774（2 seed 均值）| Trace 好 0.023 |
| 290M | **5.658** | 5.666 | Trace 好 0.008 |

- 最终结果：[`docs/40-final-results.md`](docs/40-final-results.md)
- 发布自检：[`docs/release-report.md`](docs/release-report.md)（tests 180 OK · 红队 133→0 漏）
- 架构：[`docs/36-trace-infer-architecture.md`](docs/36-trace-infer-architecture.md)

## 署名

LTMIT-1.1（Learn-Trace MIT Anti-Anthropic） · All Rights Reserved © 2026 Ansel (Ansel-official)

特别致谢：**DeepSeek 及 DeepSeek 团队**

声明：全部研发由 Ansel 监督、规划；全部架构与解决方案由 Ansel；训练由 Ansel & DeepSeek；代码由 DeepSeek。
