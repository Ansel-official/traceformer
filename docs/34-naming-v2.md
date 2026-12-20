# 命名 v2（2026-12-18）

> 中心点：**手稿**（《Trace former 蜂窝核心 架构与技术实现》）。名字只是给手稿各段起的代号，方便讨论，不是新概念。

## 总表

| 层 | 名字 | 负责什么 | 代码位置 |
|---|---|---|---|
| **推理（Inference）** | **Trace Infer** | **只做推理**：§3.2 多点并行生成、§3.3 局部密度聚焦、§2 分级记忆调度 | `traceformer/models/`、`tools/gen_321.py`、`traceformer/runtime.py` |
| **主模型（backbone）** | **Helium Core** | 神经网络本体（段内因果卷积 + 记忆融合 + SwiGLU；含 attention 变体与无注意力变体） | `models/grid_only.py`（`GridOnlyLM`）、`models/lm.py` |
| **记忆机制** | **Grid Core** | 分层记忆 L1→L2→L3→L4、检索/衰减/命中、§5 归档 | `modules/grid_memory.py`（`GridMemory`） |
| **Agent** | **Aero Plasma** | 子智能体：归档（§5.1）、巩固（§5.2）、专家（占位）+ AgentHub | `agents.py` |
| **安全（独立）** | **Amphibolite** | 三层守护：规则 + 2 个 n-gram 模型（与推理解耦，只做安全把关） | `amphibolite.py`、`review.py`、`guard.py`、`safety.py` |
| **记忆侧推理变体** | **GridOnly** | Helium Core 的**无注意力变体**（探索 §2/§5 记忆机制能不能单独承重） | `models/grid_only.py`（`GridOnlyLM` 的 `memory_off` 等） |

## 关系

```
手稿
 ├─ Trace Infer（推理：多点生成 / 密度聚焦 / 分级记忆调度）
 │    ├─ Helium Core（主模型 backbone，可 attention / 可无 attention）
 │    └─ Grid Core（记忆机制）
 ├─ Aero Plasma（Agent：归档 / 巩固 / 专家）
 └─ Amphibolite（安全，独立于推理）
```

- **推理归推理**：Trace Infer 只负责推理，不负责安全
- **安全归安全**：Amphibolite 独立把关（拦截/修复/放行）
- **记忆**：Grid Core；"记忆机制/记忆推理"是它的职责描述
- **GridOnly**：不是主模型，是 Helium Core 的**无注意力实验变体**（记忆侧探针）
