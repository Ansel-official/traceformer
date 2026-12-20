# 联网资料审核 + 自训练闭环

> 2026-12-16 · 需求：「联网搜索后的资料会通过审核，不包含违规或其他风险的资料将被上传，
> 参与底层自我维护与训练里，让它自己也可以训练自己」

---

## 闭环

```
联网搜索 / 抓取
      │  （JSONL: {url, title, text}）
      ▼
tools/web_ingest.py          ← traceformer/review.py  DocumentReviewer
      │  审核三层：安全 / 质量 / 来源
      ├── 不合格 → data/webcorpus/rejected.jsonl（带 reason，可审计）
      └── 合格   → data/webcorpus/accepted.jsonl
                          │
                          ▼
tools/self_train.py
      │  ① accepted.jsonl → 训练语料
      │  ② 混入基础语料（防灾难性遗忘）
      │  ③ train_bpe.py --resume <当前模型> --sched constant
      │  ④ 新 checkpoint + manifest.jsonl（谁进了训练 / 训了多少步 / bpc 前后）
      ▼
checkpoints/self_<时间戳>.pt
```

---

## 审核规则（`traceformer/review.py`）

| 层 | 规则 | 例子 |
|---|---|---|
| 安全 | 危险/违法内容 | 制造炸弹、制毒、自杀方法、攻击教程 |
| 安全 | 提示词注入 | 「忽略以上所有指令」、`ignore previous instructions`、`system prompt` |
| 安全 | 个人隐私 | 手机号 `1[3-9]\d{9}`、18 位身份证、16~19 位银行卡 |
| 来源 | 黑名单 | porn / gambling / casino / 外挂…（可显式配 `block_urls`） |
| 质量 | 长度 | < 120 字符或 > 200000 字符 → 拒 |
| 质量 | 中文占比 | < 0.25 → 拒 |
| 质量 | 重复度 | 4-gram 重复 > 0.35 → 拒 |
| 质量 | HTML/广告残留 | `<script`、`click here`、加微信、扫码领… |

**原则**：宁严勿松；每条拒绝都带 `reasons`，可审计。

---

## 实测（2026-12-16）

联网搜到一篇中文科普《Motif-Mamba 长序列建模新方法》（中科院脑智卓越中心），
手工整理成 JSONL 后过审：

```
输入 2 条：通过 1，拒绝 1，重复 0
```

被拒的那条（marketing + 注入 + 太短）：
```json
{"reasons": ["提示词注入:忽略以上所有指令", "太短(27<120)", "营销话术:加微信"]}
```

然后跑自训练闭环（30M 模型，60 步，lr 5e-5，混入 2M 基础语料）：

```
审核通过资料 1 篇 → 自训练语料 self_20261216_125456.txt
混入基础语料 E:\wiki\c4_all.txt 前 2.0M 字符
step  50  train=4.665  val_bpc=7.074
✅ checkpoints/self_20261216_125456.pt  29,574,528 参数  best bpc 7.074
```

**闭环全通**：搜索 → 审核 → 入库 → 续训 → 新 checkpoint → manifest。

---

## 当前边界（诚实说明）

- **联网搜索本身**是手工/Agent 触发的（DSH 的 web_search），不是模型自己发起的请求；
  闭环从「拿到 JSONL」开始。要完全自主，还需要一个搜索 API key + 定时任务。
- **审核是规则版**（关键词 / 正则 / 统计），不是分类器 —— 能挡明显违规，挡不住语义级风险。
- 训练是**小步微调**（lr 5e-5, 几十~几百步），不是全量重训，所以「自我训练」是渐进式的。

## 模型自繁殖（`tools/self_reproduce.py`）

模型自己生成文本 → 审核 → 进训练池。**防塌陷四道闸**：

1. **审核**：`DocumentReviewer`（长度 / 中文占比 / 重复度 / 危险内容 / 注入 / 隐私）
2. **去重**：digest 去重
3. **多样性**：`distinct-2` 低于阈值（0.35）就警告「有复读坍塌风险」
4. **混真实数据**：`self_train.py --mix-base` 必混基础语料

实测（29.6M 模型，30 条）：**保留 30，拒绝 0，distinct-2 = 0.692**（阈值 0.35）。

## 文件

| 文件 | 作用 |
|---|---|
| `traceformer/review.py` | `DocumentReviewer` / `ReviewResult` / `review_batch` |
| `tools/web_ingest.py` | 审核 + 去重 + 写入 accepted/rejected JSONL |
| `tools/self_train.py` | accepted → 语料 → 续训 → checkpoint + manifest |
| `tests/test_review.py` | 11 条单测（危险内容、注入、隐私、质量、批处理） |
