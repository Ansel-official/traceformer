# 架构对齐（2026-12-27）—— 不许有一点 trans

> 规则：**我们的全部架构必须与 Traceformer 自研架构对齐，不许有一点 Transformer。**
> Transformer 只允许出现在两处：① 对照组基线 ② DLC 兼容外挂（独立插件，不加载时纯血主线）。

## 主线（零 attention）

| 模型 | 块结构 | 说明 |
|---|---|---|
| **GridOnlyLM** | `CausalConvMixer`（段内深度因果卷积）+ `MemoryFuse`（跨段记忆查表 O(T·M)）+ `SwiGLU` | 完全没有 QK^T 全序列注意力 |
| **MoeMasterLM**（新）| 同上，FFN 换成 `MoeFFN`（n_experts × SwiGLU，top-k 线性路由）| 「Trace MOE Master 的模型版」，无 attention |
| **TinyTraceformerLM**（Trace Infer）| block0 段内因果 + 其余层 `SparseFocusAttention ⊕ FFN` | 自研**稀疏聚焦**：只在 keyword 锚点 + M 个记忆槽上算，不是 O(N²) 全量自注意力 |

## 只允许的两处 Transformer

| 用途 | 文件 | 约束 |
|---|---|---|
| 对照基线 | `traceformer/models/lm.py::TinyStandardLM` | 只做 bpc/速度对照，不参与主线推理 |
| DLC 兼容外挂 | `traceformer/dlc/transformer_dlc.py` | 独立包（物理代码解耦）；不加载时不 import；通过 `CallableExpert` 挂到 Trace MOE Master —— 用我们的外壳（TSC/路由/记忆/MoE Master）跑他们的引擎 |

## 检查清单（对齐自检）

- [x] MoeMasterLM：无 `attn.*` 参数（`blocks.*.attn.*` 不存在）—— `tests/test_alignment_docs.py::TestMoeMasterLM`
- [x] `train_bpe.py --arch moe` 可用（CPU smoke 60 步：14.08→12.316 bpc）
- [x] `collapse_check.py` 自动识别 grid/trace/transformer/moe
- [x] Transformer DLC 未加载时零依赖（`TransformerDLC()` → `generate` 返回"未加载"）
- [x] 主线推理（MoE Master / TSC / 感知 / 多模态 / 沙盒）不依赖 Transformer
- [ ] 待做：把 R1 / 开源 Transformer 模型"换架构"（DLC 壳 + 分水岭路由）—— 后续在 GPU 机上试

## 审计（2026-12-28）

`python tools/arch_audit.py` → **PASS**：源码扫描（Transformer 字样只在白名单：基线 `models/lm.py`、`modules/transformer_layer.py`、`dlc/`、共享注意力内核与 re-export）+ 模型实例检查（GridOnlyLM / MoeMasterLM attn_keys=0）+ DLC 默认导入隔离（否）。
