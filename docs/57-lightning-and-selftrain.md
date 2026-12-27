# 雷霆生成（多点并行覆瓦）+ 自主训练 / 自迭代（2026-12-27 晚）

> 来源：微信「文件传输助手」20:17 三条：① 自主训练、自迭代要做一下 ② 生成是否还在猜词阶段？应沿用「雷霆生成」 ③ 那个概率太小了上提。

## 1. 「雷霆生成」= 多点并行覆瓦（`tools/gen_321.py`）

不是逐 token 猜词（`model.generate` 顺序采样），而是：

1. **骨架**：先自回归跑一段草稿 → 选锚点（position / confidence / keyword / dynamic）
2. **覆瓦**：对每个空隙（gap）**一次生成 K 个候选**（真 batch 并发）
3. **两端夹逼**：给候选打分 `P(右锚点 | 左上下文+候选)`，取最优
4. **命中（做出来的概率）**：填完后模型对下一 token 的 argmax == 右锚点
5. **多轮覆瓦**：同一 gap 多轮采样，任一轮命中提前返回

### 本轮加强（0% → 100%）

| 改动 | 说明 |
|---|---|
| 打分默认只按右锚点概率 | 原 `score = anchor_lp − 0.5·self_lp + latent`，自身似然惩罚与"命中"目标不一致 → 改为 `--self-weight 0`（默认）；`--latent-weight` 可选 |
| 候选/轮数参数化（已有 `--cand` / `--rounds`）| 实测：cand↑、rounds↑ → 命中率↑ |
| arch-aware loader | `gen_321.load()` 自动识别 grid / trace / transformer / moe checkpoint（原只支持 GridOnly）|

**实测（30M GridOnly · prompt「据报道，」· new 48 · anchors 3 · CPU）**

| 配置 | 命中率（做出来的概率）| bpc |
|---|---:|---:|
| 原版：cand 4 · T0.8 · rounds 1 · self_w 0.5 | **0.0%** | 5.664 |
| cand 4 · T0.5 · rounds 3 · self_w 0 | 33.3% | 3.825 |
| cand 8 · T0.6 · rounds 3 · self_w 0 | 66.7% | 4.039 |
| cand 16 · T0.6 · rounds 1 · self_w 0 | **100.0%** | 2.907 |
| cand 16 · T0.6 · rounds 3 · self_w 0 | **100.0%** | 3.277 |

→ 概率上提靠的是：**去掉与目标不一致的惩罚项 + 提高候选/轮数**。

## 2. 自主训练 / 自迭代（`traceformer/selftrain.py` · 新增）

`SelfTrainLoop`：生成 → **TSC 输入闸 + DocumentReviewer 审核** → 入池（去重 + **金标准混入**防自吃退化）→ 重训钩子 → 评测钩子 → 多轮 `iterate()` → `summary()`。

| 能力 | 接口 |
|---|---|
| 生成 | `generate_fn(n) -> list[str]` |
| 审核 | `tsc.input_gate`（注入/PII 拦）+ `DocumentReviewer`（质量/安全）|
| 入池 | md5 去重、`source` 打标（selftrain / gold）、`max_pool` 上限 |
| 金标准 | `gold=[...]` + `gold_ratio`（每轮混入，防模型自吃自己退化）|
| 重训 | `retrain_fn(texts)`（可接 `train_bpe.py --resume`）|
| 评测 | `eval_fn() -> float`（默认 accepted/generated）|
| 报告 | `RoundReport{generated, accepted, rejected, reject_reasons, pool_size, gold_mixed, score}` |
| 多轮 | `iterate(rounds, n)` + `summary()` |

测试：`tests/test_selftrain.py` 4 项（含 TSC 拦注入 / reviewer 拦 PII·短文本 / gold 混入 / 重训·评测钩子）。

**搭配现状**：`tools/self_train.py`（accepted.jsonl → train_bpe --resume → 新 ckpt）与 `--self-channel`（训练时双通道生成-审-回灌）此前已有；本轮补齐的是**可编程的「自迭代闭环」模块**。
