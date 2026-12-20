# 推理速度对比 & TraceInfer Flash

> 2026-12-16 · 3050 Laptop 6GB · 配置 d=384 / L=8 / H=4 / vocab=16384

---

## 1. GridOnlyLM vs 标准 Transformer（同配置）

| 项 | GridOnlyLM | TinyStandardLM | 比值 |
|---|---|---|---|
| 参数量 | 30,950,784 | 26,751,744 | 1.16× |
| 结构 | 因果卷积 k=5 + MemoryFuse + SwiGLU | 全量因果注意力 + FFN | — |

### 前向（batch=1, ms）

| seq | GridOnly | Transformer | 比值 |
|---|---|---|---|
| 128 | 12.50 | 3.70 | 3.38× |
| 256 | 27.80 | 7.50 | 3.71× |
| 512 | 58.72 | 12.24 | 4.80× |
| 1024 | 120.64 | 27.50 | 4.39× |
| 2048 | 235.76 | 61.90 | 3.81× |
| 4096 | 502.24 | 161.78 | 3.10× |

### 显存峰值（batch=1）

| seq | GridOnly | Transformer |
|---|---|---|
| 512 | 205.9 MB | 150.7 MB |
| 2048 | 407.2 MB | 256.1 MB |

**结论：在这个尺寸下 GridOnly 并不比 Transformer 快**（3~5× 慢）。
原因是 `forward` 是**按段的 Python 循环**（每段都要 memory write/read），开销全在调度上。

---

## 2. TraceInfer Flash（增量推理）

`traceformer/models/flash.py`：缓存每层卷积左侧 k-1 个输入 + 段内 entry 累加，
每个新 token 只算 1 个位置（O(1)）而不是把当前段窗口重跑一遍。

**正确性**：与旧 `_chunk` 的 logits 最大差 `5.7e-6`；贪心生成 **逐 token 完全一致**。

**速度**（`grid_c4_xl.pt`，3050）：

| 生成 | 旧 generate | Flash | 加速 |
|---|---|---|---|
| 48 token（prompt 5） | 0.36 s | 0.19 s | **1.9×** |
| 128 token（prompt 64） | 0.88 s | 0.84 s | 1.05× |

**为什么 128 token 只快 5%**：Flash 省掉了窗口重算，但每步仍要
`memory.read(q=[0..r] 整个窗口)`，这个 `_pool` 随 r 增长 —— 新的瓶颈。

Transformer 对比（同配置、朴素无 cache、128 token）：**223 tok/s**；Flash 152 tok/s。
→ **还是慢一点**。要继续提速：缓存 memory query（段内只算一次）/ torch.compile / batch 并发。

---

## 3. 下一步

1. 段内 memory query 只算一次（近似，但快一个量级）
2. `torch.compile` 整个 decode step
3. 优化掉 per-segment Python 循环（向量化段循环）

---

## 4. 优化数据（12-16 19:30）

**profile（20 步 decode，batch=1）**：CPU 187 ms / CUDA 35.5 ms → **84% CPU 调度开销**。

**段级 memory 缓存**（`segment_cache=True`，段首查一次、段内复用）：

| | 128 token 生成 |
|---|---|
| 旧 generate | 146 tok/s |
| Flash | 153 tok/s |
| **Flash + segment_cache** | **172 tok/s** |

**torch.compile**：装了 `triton-windows 3.9.0` 后 compile 能跑，但 dynamo 每步
因为 `self.entries.append(...)` 长度变化而 recompile（60 步 14.6 秒）→
**要先静态化状态（固定 shape 缓冲）才能吃到 inductor 的融合**，这是下一步。
