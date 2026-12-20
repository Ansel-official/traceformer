# 从字符级换到 BPE：同上下文装 2.9 倍的字

> 2026-12-14 · 本机 RTX 3050 · **¥0**

---

## 为什么换

字符级最大的问题是**上下文被字数吃掉**：seq=512 只能装 512 个字，
而一篇技术笔记随便就两三千字。模型永远只能看到"半段话"。

换成 BPE(8192) 之后：

```
语料：9.8M 字符 md + 25.2M 字符 py = 35M 字符
编码：12.1M tokens
压缩：平均 2.89 字符 / token
```

**同样的 512 上下文，现在能装约 1500 字。**

---

## 训练曲线：4000 步之后开始过拟合

```
step  3000  train=1.994  val_bpc=0.960  best=0.960
step  4000  train=1.960  val_bpc=0.946  best=0.946   ← 最优点
step  5000  train=1.618  val_bpc=0.961  best=0.946
step  6000  train=1.207  val_bpc=0.971  best=0.946   ← train 在降，val 在涨
```

**又是 `docs/17` 那个坑**：train 一路降到 1.207，val 从 0.946 涨回 0.971。

而且这次发现了一个更隐蔽的问题 —— **训练脚本每 500 步无脑覆盖 checkpoint**，
所以 15000 步跑完，磁盘上留下的一定是**过拟合那一版**。已修：

```python
improved = bpc < best
if improved:
    torch.save(...)        # 只在变好时存盘
```

这已经是这个项目第 7 次在评测/存盘环节踩坑了。

---

## 结果对比

| | 字符级 | BPE |
|---|---|---|
| 词表 | 2109 | 8192 |
| 参数量 | 10.9 M | 18.8 M |
| 训练语料 | 9.5M 字符 | 35M 字符 |
| 步数 | 4000 | 5000（best 出现在 3750） |
| val bpc（token 级） | 1.853 | **0.938** |
| **bits / 字符** | **1.853** | **≈0.32** |

> ⚠️ **这个对比不公平，别直接引用**：换 BPE 的同时语料从 9.5MB 涨到 35MB、
> 模型从 10.9M 涨到 18.8M。提升里有分词器的功劳，也有数据和参数量的功劳。
>
> 要单独测分词器的作用，需要固定语料和参数量各跑一遍 —— 这个还没做。

**bpc 为什么低得离谱**：语料高度重复（同一批技术笔记 + Python 标准库），
再加上 2.89 字符/token 的压缩，"每 token 0.96 bit"折算下来就是"每字符 0.33 bit"。
这不是模型强，是语料可预测。

---

## 生成质量的变化

同一句提示，字符级模型（4000 步）：

```
记忆是 JPEG / Redis 不被 169GB）。
| 指标 | 过程 | 建议
```

BPE 模型（5000 步，best 0.938，temperature 0.7）：

```
记忆是
```js
docker compose up -d
```

**一次**发布的状态 |
| 4 | `tools/asi-mime.types` 查限制。

### 3.1 转换
│   ├── V3.3.2.0` 把声明式服务器的编
```

**从"字词的拼贴"变成了"文档的结构"** —— 代码块、表格、标题、目录树、中英混排，
都是语料里真实存在的东西。但还不是能读的句子：它学的是**形状**，不是语义。

> 一句话总结：**BPE 让它更像文档了，但没有让它更懂话。**
> 要跨过这条线，需要的是数据多样性和规模，不是再调分词器。

---

## 工程改动

| 文件 | 改了什么 |
|---|---|
| `tools/build_bpe.py` | 新增：本机语料训 BPE（`tokenizers` 库，8192 词表） |
| `tools/train_bpe.py` | 新增：BPE 版训练脚本（bf16、每 500 步存盘） |
| `traceformer/tokenizer.py` | 新增：`CharTokenizer` / `BpeTokenizer` 统一接口 |
| `tools/infer.py` | 重写：自动识别 checkpoint 的分词器类型 |
| `tools/web_demo.py` | 同步改造 |
| `tools/quickstart.py` | 优先挑 `grid_bpe.pt` |
| `tests/test_tokenizer.py` | 新增 7 条测试（往返、压缩率、加载器） |

checkpoint 里多了两个字段：

```python
{"tokenizer": "bpe", "tokenizer_path": ".../checkpoints/bpe.json", ...}
```

`load_tokenizer(blob)` 自动挑，所以旧的字符级 checkpoint **照样能跑**（向后兼容）。

---

## 复现

```bash
python tools\build_bpe.py --vocab 8192          # 训分词器，约 1 分钟
python tools\train_bpe.py --steps 15000         # 训模型，约 80 分钟
python tools\infer.py --ckpt checkpoints\grid_bpe.pt --prompt "记忆是"
```

**127 条单测全绿**（新增 7 条）。
