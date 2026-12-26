# 记忆 V3 · M3-1 检索器对比学习（实现说明）

> 对应 `docs/46-v2-v2pro-memory-v3-plan.md` 的 **M3-1**：给记忆检索器加训练信号。
> 代码：`traceformer/retrieval.py` · 接入：`tools/train_bpe.py --ret-weight` · 测试：`tests/test_retrieval.py`

## 问题（根因）

`GridMemory.read` 的打分（tag 余弦 + lex 余弦 + hit/decay）在训练里**没有任何独立 loss**——
`tag_proj` 拿不到梯度，检索基本是「随机投影余弦」。这解释了记忆消融只有 ~0.027 bpc。

## 做法

`routing_contrastive(routing, temp=0.1)`：

- 输入：`TinyTraceformerLM(..., return_routing=True)` 返回的 `routing["scores"]`
  —— 每个段 i 一条 [B, C] 打分（无效槽 -1e4）
- 对每段 **i ≥ 2**（i=1 只有 1 个有效槽，softmax=1 无梯度）：
  - logits = scores / temp（无效槽屏蔽为 -1e4）
  - 正样本 = **上一段写入的槽 i-1**
  - 损失 = `-log_softmax(logits)[:, i-1]`（同序列内其他早期槽作负样本）
- 各段取均值；训练里 `loss += ret_weight * ret_loss`

## 用法

```bash
python tools/train_bpe.py --arch trace --seq 1024 --seg 256 --ret-weight 0.1 ...
```

注意：`seq=512 seg=256` 只有 2 段 → i=1 → 无有效对比（loss 为 None）→ **必须 seq ≥ 768**（推荐 1024/2048）。

## 状态

- 代码已入 main：`traceformer/retrieval.py` + `tools/train_bpe.py`（`--ret-weight` / `--ret-temp`）
- 单测：`tests/test_retrieval.py` 3 项（无梯度边界 / loss 数值 / 梯度方向）；全量 **196 tests OK**
## A/B 结果（本地 3050 · 30M · seq1024 · 1500 步）

| 配置 | best bpc |
|---|---:|
| baseline（`--ret-weight 0`）| **10.126** |
| `--ret-weight 0.1` | 10.127 |
| `--ret-weight 0.5` | 10.143（略差）|

→ **无明显差异**（0.001，噪声级）。可能原因：1500 步太短（tag_proj 还没学到可检索结构）、30M 太小、或「上一段」这个正样本本身太弱。
→ **本轮否掉**：`--ret-weight 0.1` 与 baseline 持平（10.127 vs 10.126），`0.5` 略差（10.143）。按止损线回退默认 `--ret-weight 0`（代码保留，开关默认关）。
