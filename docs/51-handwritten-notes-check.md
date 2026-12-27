# 手写批注核对（2026-12-27）

照片 = 打印的 `docs/42-paper-v1.0.md` §3.2 / §3.3 上的手写批注（批注内容见微信截图）。

## 逐条 → 代码 / 测试

| 批注 | 落到哪里 | 状态 |
|---|---|---|
| normal 仅 L1/L2、work 放开全部 | `policy.CapacityLock.decide(mode=MemoryMode.WORK/NORMAL)` | ✅ `policy.py` L245-254 |
| `commit(...)` 只有 `"L4" in plan.write_levels` 才做 L4 沉淀 | `runtime.commit` L261 | ✅ |
| `"L3" in levels` 才允许 L2→L3 晋升 | `lm.py:173 allow_l3=(levels is None or "L3" in levels)` → `GridMemory.write(allow_l3=)` | ✅ |
| 切段 256；block0 段内稠密因果；其余层 `SparseFocusAttention(x, mem) ⊕ FFN`；`entry = x.detach()` 作 query / tag_source；段末 `write` | `models/lm.py` Trace Infer per-segment 流程 | ✅ |
| 「**PRO**：可以理解为 normal + work」 | —— | 📝 PRO 是 V2 PRO（Work 版框架推理；「normal + work」= 两者能力合体）—— V2 PRO 尚未实现 |
| 「work: L3 用于 项/某项」；L1=当前近义集、L2=小点、L4=第几层与大点/框架 | docs/41 §三 层语义表（已补）| 📝 |

## 待确认

- **「PRO」**：= V2 PRO，可理解为 normal + work 的合体（Work 版强制框架推理，见 docs/46）。代码里目前只有 `normal` / `work` 两个模式，V2 PRO 尚未实现。
- 「L3 用于 项/某项」：L3 语义目前只是文档标注（L3 = 项目 / 事项层）；如需代码里强制 L3 只收"项目级"记忆，需要再加写侧规则。
