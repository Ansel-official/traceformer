# 数据（全部开源）

| 文件 | 大小 | 说明 |
|---|---:|---|
| `data/webcorpus/self_20261216_125448.txt` / `_125456.txt` | 5.4MB×2 | 自采语料（自助训练用）|
| `data/webcorpus/*.tokens.npy` | 5.2MB×2 | 上述语料的 token 缓存（BPE）|
| `data/webcorpus/*.jsonl` | 小 | 自采流程的 accepted / rejected / manifest / synthetic |

## 主数据集 c4_all（3 shard，221.9M train tokens）

- 来源：mC4 中文（CC-100 衍生）切片，3 shard（c4.txt + c4b.txt + c4c.txt 合并）
- 发布为 release asset：`https://github.com/Ansel-official/traceformer/releases/tag/v1.0`
  → `dataset_c4_all_3shard_221.9M_tokens.txt`（905MB）
- sha256：`6aafcbe54afa6c0e86edc0236e728a0efa7e66e9c9ea06a00798ab4a351f99f8`
- 分词：`bpe.json`（仓库根目录），字符级 BPE（词表 ~16384）
