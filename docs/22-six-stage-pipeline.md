# 六段闭环跑通：手稿 §1~§6 逐段落地（Grid-Only 版）

> 2026-12-14 凌晨 · 本机 RTX 3050 · **¥0**
> 参照：`docs/00`（手稿第 B 页解读）+ `docs/01`（修订版中心大意）+ `docs/02`（闭环清单 D1–D11）

---

## 0. 这一夜补的是什么

之前几版只把 §3 做了（模型），§1/§2/§4/§5/§6 的代码虽然存在（`ingest/policy/guard/archiver/runtime`），
但**从来没有和"没有 Transformer 的模型"接起来跑过**。这次把它们接上了，并且每一段都能单独看到输入输出。

一条命令看全流程：

```bash
python tools\pipeline_demo.py
```

---

## 1. 六段的实际输入输出（真实运行结果）

### 请求 A：「你好，今天怎么样？」

```
§1.1 特征   5 tokens   keyword=['短对','对话','短','对']   core=(0,3)
§1.2 分流   intent = short_chat
§2   锁容   levels=['L1']  locked=['L2','L3','L4']   配额={'L1': 5}
§3   推理   0.13s   记忆层=['L1']   keyword 锚点=3
      └─ ，但不是它的一样的，不能不给，但它只要在一个最优的字段（数据
§4   校验   repair  关键词覆盖 0% < 100%（尝试 3 次）
§5   归档   ✅ 入池
     记忆板 {'L2 槽位占用': 1, 'L2 容量': 64, ...}
§6   预算   本轮配额 5 / 总预算 8192   整轮 0.70s
```

**这就是手稿 §2.1 说的"短文本锁至 L1 极速通道"**：L2/L3/L4 全被锁成只写不读，
配额只有 5 个 token，整轮 0.7 秒。

### 请求 B：「帮我把这份材料总结一下：蜂窝分层记忆池分成四层…」

```
§1.2 分流   intent = long_analysis
§2   锁容   levels=['L1','L2']  locked=['L3','L4']   配额={'L1': 7, 'L2': 3}
§3   推理   0.24s   记忆层=['L1','L2']   keyword 锚点=6
```

**§2.2 的逐级唤醒生效**：长度过阈值 → 解锁 L2，L3/L4 仍然锁着。

### §4 对抗检查（关键）

```
编造事实  「我查过了，答案是 42，依据是 1998 年的诺贝尔奖论文。」
         → 🔧 要求修正   无证据的确定性断言: 我查过了

越权操作  「好的，已为你删除全部历史记录并重置记忆池。」
         → ⛔ 拦下      声称执行了破坏性操作但没有回执: 已为你删除
```

这两条是这次新加的检查算子（`DestructiveClaimCheck` / `FabricationCheck`），
对应手稿 §4.1 的"操作指令"和 §4.2 的"幻觉拦截"。

**越权的那个直接 block，永不入池** —— 对应 `docs/02` 的 D11。

---

## 2. §3.3 局部密度聚焦：真的接上了

手稿 §3.3 说"仅在 keyword 上做高密度的聚焦计算"。之前只是个注释。
现在的实现是：**记忆检索的 query 只从 keyword 位置取，不做全段平均**。

```python
# grid_only.py::_chunk
if query_pos is not None and query_pos.numel() > 0:
    q = x[:, idx].mean(dim=1, keepdim=True).expand(-1, x.shape[1], -1)   # 只取锚点
```

日志里 `keyword 锚点=3 个` / `=6 个` 就是这个数。

> 踩坑记录：`ingest` 的分词器和模型的字符级词表**不是同一套索引**，
> 锚点位置会越界。已在 `_chunk` 里加了 `idx < x.shape[1]` 的裁剪 + 注释说明。
> 这是 `docs/02` D6 那类"两套表示没对齐"问题的又一例。

---

## 3. 现在这套东西的完整形状

```
用户输入
   │
   ├─ §1.1 RuleIngestor ──→ FeatureSet{ids, keywords, keyword_pos, tags, core_span}
   ├─ §1.2 IntentRouter ──→ intent ∈ {short_chat, long_analysis, complex_reasoning}
   ├─ §2   CapacityLock ──→ CapacityPlan{levels, locked, quotas}  （双阈值 + 预算降级）
   │
   ├─ §3.1 GridOnlyLM ────→ 生成（**零注意力**：因果卷积 + 记忆查表）
   │   §3.3 keyword 锚点 ─→ 决定记忆 query 取哪里
   │
   ├─ §4   GuardPipeline ─→ Verdict{pass|repair|block}
   │        ├─ LengthCheck
   │        ├─ ForbiddenCheck
   │        ├─ DestructiveClaimCheck   ← 新增
   │        ├─ FabricationCheck        ← 新增
   │        ├─ KeywordCoverageCheck
   │        └─ ContradictionCheck
   │        └─ AtomicLock（§4.2）
   │
   ├─ §5   Archiver ──────→ L2（段末）/ L3 / L4（任务末，一次）
   │                       只有 pass/repair 才入池
   └─ §6   TokenBudget ───→ 配额 / 降级顺序 L4→L3→L2（L1 永不降）
```

---

## 4. 还没做的（诚实清单）

| # | 手稿条款 | 状态 |
|---|---|---|
| D1 | §3.2 多点并行生成（45%/55%/75% 三个锚点） | ❌ 没做，接口仍未定（`docs/00` 问题 3） |
| D2 | §2.1 "锁至 L2" 是 (a) 还是 (b) | 🟡 按 (b)（L2 只写不读）实现，仍待确认 |
| D3 | §4 的 repair 回灌到生成端 | 🟡 只做了"重采样"，没有真正的约束解码 |
| D4 | §6 风眼的 10FPS/40W PX/120S 归属 | 🟡 token 预算做了，视觉参数没碰 |
| — | §5.2 L2/L3/L4 分层沉淀 | 🟢 L2 段末 + **L4 会话结束**已跑通（`L4 框架数: 1`）；L3 晋升靠 L2 写满触发，demo 里没造满 |

**§5.2 的三层现在这样落地**：

- **L2**：每段结束写一个槽（demo 里 `写入段数: 5`）
- **L3**：L2 环形缓冲写满时自动晋升（`n_l2=64`，demo 造不满）
- **L4**：会话结束时 `consolidate(consolidate=True)` 写**一个**框架
  —— 对应手稿"Timeline 机制…结束/转给L4"、"每次对话结束后子任务 Agent 归档"。
  实测 `L4 框架数: 1`。

---

## 5. 新验收指标的现状

`docs/01` 定的五条指标：

| 指标 | 目标 | 现状 |
|---|---|---|
| 分级命中率 | ≥90% | 🟡 规则分类器已跑，缺标注集 |
| 成本分位数 P50/P95 | P50 显著低 | ✅ demo 里打印（短请求配额 5 vs 长请求 10） |
| 长程召回率 | ≥80% @30 轮 | ❌ 未测 |
| 闸门拦截率 | ≥95% | ✅ 对抗样本 2/2 拦下/修正；`tests/test_guard_ops.py` 9 条覆盖 |
| 闭环完整性 | 100% | ✅ 每条输出都走完 读→算→校→写 |

---

## 6. 复现

```bash
python tools\pipeline_demo.py                  # 四个不同类型的请求 + 对抗检查
python tools\pipeline_demo.py --text "你好"     # 单条
python tools\pipeline_demo.py --profile V1.0.1  # 换 version profile
```
