# 分点堆权重（Progressive Weight Stacking）—— 2026-12-29 18:25

> Ansel 18:21：「训练模型的时候还是要堆权重对吧，因为机器原因嘛，咱不能一次性就堆很多权重，
> 所以说给他改成这样子的：在纳入新的权重的时候，把以前的权重先锁掉，然后最后把所有锁解掉，再整体跑一遍就可以了，这样预训练还是后训练都会更好一点点。」

## 实现 `traceformer/progressive.py`

| 函数/类 | 作用 |
|---|---|
| `freeze_params(model)` / `unfreeze_params(model)` | 锁 / 解锁全部权重（返回参数个数）|
| `trainable_count(model)` | 当前可训练参数量 |
| `ProgressiveStacker(model)` | 分点堆权重：构造时全锁；`grow(module, name)` 先锁旧权重再挂新块（只训新块）；`unlock_all()` 全部解锁（收口整体跑一遍）；`summary()` |

## 三段式协议

1. **锁定**：`ProgressiveStacker(model)` 初始全锁；
2. **分点加强**：每 `grow(new_module)` → 旧权重保持 `requires_grad=False`，只训新块（省显存/省步数）；
3. **解冻整体跑**：`unlock_all()` → 全部可训，lr 调低整体跑一遍（预训练/后训练都适用）。

## 验证

- `tests/test_progressive.py` 3 条：freeze/unfreeze 计数；grow 后旧权重 `requires_grad=False` 且只有新块可训；冻结的旧权重在一次 backward+step 后不变、解锁后可训
- `tools/progressive_demo.py` 实跑：阶段1 trainable=72 → 阶段2 72 → 阶段3 unlock 后 288
- 全量测试 300 OK（skipped=1）
