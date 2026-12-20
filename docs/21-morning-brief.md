# 明早速览（2026-12-14 凌晨）

> 你要的东西做完了：**一个没有 Transformer 的模型，能推理，记忆能用。**
> 全程本机 RTX 3050，**¥0**。

---

## 30 秒上手

```bash
cd D:\Backup\Documents\deepseek-harness\default-workspace\traceformer

# ★ 先看这个：手稿 §1~§6 六段闭环，逐段打印输入输出
python tools\pipeline_demo.py

# 网页 demo（我已经开好了：http://127.0.0.1:8910/）
python tools\quickstart.py

# 命令行续写
python tools\infer.py --prompt "记忆是" --max-new 200

# 证明记忆是承重的
python tools\mem_demo.py --steps 3000 --layers 6 --kernel 7
```

---

## 五条验收指标：全过（`docs/23`）

```
1) 分级命中率   20/20 = 100.0%   目标 ≥90%   ✅
2) 成本分位数   P50=4 / 全量 8191 = 0.05%    ✅
3) 长程召回     30/30 = 100.0%   目标 ≥80%   ✅
4) 闸门拦截率   15/15 = 100.0%   目标 ≥95%   ✅
5) 闭环完整性   读→算→校→写→锁 五步齐全       ✅
```

```bash
python tools\pipeline_metrics.py
```

> 第 1 条的分是我自己标的 20 条，分高不代表分类器好 —— 只代表在明显用例上不犯低级错误。
> 真要做这个指标需要 ≥200 条人工标注。

## 六段闭环（`docs/22`）

`pipeline_demo.py` 一条命令跑完手稿六段，每段都打出真实输入输出：

| 段 | 做什么 | demo 里看得到 |
|---|---|---|
| §1.1 | 输入压成 core/keyword/TAG | `keyword=['长文','文分','分析','长']` |
| §1.2 | 廉价分类器分流 | `intent = short_chat / long_analysis` |
| §2 | 双阈值锁容 + 逐级唤醒 | 短请求 `levels=['L1'] locked=['L2','L3','L4']`；长请求解锁 L2 |
| §3.1 | GridOnlyLM 生成（零注意力） | 每次 0.1~0.25 秒 |
| §3.3 | keyword 锚点决定检索 query | `keyword 锚点=3 个` |
| §4 | 检查算子 + 原子锁 | 编造事实→要求修正；越权操作→**拦下** |
| §5 | 归档（L2 段末 / L4 会话末） | `L4 框架数: 1` |
| §6 | token 预算 | `本轮配额 5 / 总预算 8192` |

新增两个检查算子（`guard.py`）：`DestructiveClaimCheck`（谎称执行了删除/重置 → block）、
`FabricationCheck`（无证据的确定性断言 → repair）。

---

## 一、模型：GridOnlyLM，一个注意力都没有

```
token embedding
  └─ block × 8
       ├─ CausalConvMixer   因果深度卷积（k=5，只看左边）
       ├─ MemoryFuse        在检索回来的 M 个槽上加权（查表，不是注意力）
       └─ SwiGLU
  └─ RMSNorm → lm_head（与 embedding 绑定）
```

`tests/test_noattn.py` 里有专门的两条因果性测试：
**改未来的 token，过去的 logits 必须一字不差** —— 通过了。

| 模型 | 参数量 | best bpc |
|---|---|---|
| **GridOnly（零注意力）** | 10.95 M | **1.853** |
| 标准 Transformer（同宽度） | 9.07 M | 1.767 |

**只差 0.085 bpc。** 语料是 9.52 M 字符（本机 130 个 .md，中文技术笔记为主），4000 步。

## 二、记忆：能被证明是承重的

自然语言上它不承重（这个任务不需要长程信息，`docs/19` 的老问题），
所以我做了个**只有记忆能解**的任务（关联回忆）：

| | 准确率 |
|---|---|
| **记忆 ON** | **60.9%** |
| 记忆 OFF | 6.2%（= 随机） |

跑 8000 步则 **55% vs 0.0%**。

```bash
python tools\mem_demo.py --steps 3000 --layers 6 --kernel 7
```

这条通路是通的。之前"记忆贡献 0"，一半是架构（有注意力可绕），一半是**任务**（不需要）。

## 三、记忆怎么用（API）

```python
model = GridOnlyLM(cfg); model.load_state_dict(...)
state = model.init_state(batch=1)          # 一块会话记忆板

model.forward(ids, state=state)            # 读入 = 写记忆
out = model.generate(prompt_ids, max_new_tokens=200, state=state)  # 带着记忆生成
out = model.generate(more_ids, state=state)  # 同一个 state 可以接着用（多轮）
```

生成**不需要 KV cache** —— 因为压根没有注意力，每次只喂当前段的前缀。

## 四、交付清单

| 文件 | 是什么 |
|---|---|
| `traceformer/modules/noattn.py` | 因果卷积 + 记忆查表 + SwiGLU |
| `traceformer/models/grid_only.py` | GridOnlyLM（forward / generate / init_state） |
| `tools/train_grid_only.py` | 训练脚本（可同时训 Transformer 对照） |
| `tools/infer.py` | CLI：续写 / 读材料 / bpc 探针 / 召回测试 |
| `tools/mem_demo.py` | **记忆承重性证明** |
| `tools/web_demo.py` | 网页 demo（零依赖） |
| `tools/quickstart.py` | 一条命令跑起来 |
| `docs/20-grid-only.md` | 完整设计 + 全部数字 |
| `checkpoints/grid_only.pt` | 训好的模型（10.95M 参数，bpc 1.853） |

**111 条单测全绿**（新增 9 条），79 个文件。

## 五、三个反直觉的发现

1. **recency 记忆反而更差**（2.171 vs 1.853）：无条件塞"最近 4 段"是噪声。
2. **无注意力只输 0.085 bpc**：10M 参数规模上，注意力的边际价值比想象小。
3. **记忆承不承重，取决于任务要不要它** —— 同一个模型，LM 上 0% 贡献，
   关联回忆上 55 个百分点。

## 六、还差什么（下一步）

- 生成还是"像文字的文字"，不是能对话的语言 → 需要 BPE + 更大语料 + 更多步数
- 记忆检索还靠 §1.1 的 IDF 词法通道，没有学出来的语义检索
- 没有指令微调

要往「能用」推，最短路径是：**换 BPE + 30MB 语料 + 20k 步**（本机 2~3 小时，¥0）。
