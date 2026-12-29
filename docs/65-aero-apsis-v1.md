# Aero Apsis V1 —— 蓄水池 + 可手把手教 + 自主规划（2026-12-29 12:30）

> Ansel 2026-12-28 21:15：第一个 MoE 模型名字定下来了叫 **Aero Apsis V1**（在 V2PRO 里）；
> 传统预训练把权重和所有参数堆高楼 → 我们造一个**蓄水池**：主参数很小（≈前额叶+海马体），
> 技能参数放在内存/存储池里按需取用；路线：分点预训练-组合测试-分点加强（堆参数+配置存储）后训练-沙箱模拟学习自训练-能力考核
> Ansel 2026-12-29 12:17：自我训练加强一下，从底层开始重构，做一个可以手把手教的，母模型晚一些，
> 先把这个训练出来，让它可以自主规划

## 1. 新增模块 `traceformer/reservoir.py`

| 组件 | 作用 |
|---|---|
| `SkillPack` | 一个技能包：`pack_id / name / domain / tags / params(小参数) / utility / uses` |
| `ParamReservoir` | 蓄水池：`put/get/remove/search/compose/reinforce/stats/save/load`（内存 + JSON 持久化）|
| `TeachSample` + `TeachableCore` | 可手把手教的小核心（≈前额叶+海马体）：`teach(task, answer, steps)`；`think(task)` 出 thinking 链；`plan(goal)` 自主规划；`solve(task)` 先查教过的、再查池、再给专家席 |
| `AeroApsisV1` | 组装体：可教小核心 + 蓄水池 + 专家席（`TraceMoEMaster`，`update_master()` 可整体替换 → 模块化）|

自训练闭环：`AeroApsisV1.solve(task)` 走专家席解出来 → 自动写成一个技能包放进蓄水池（utility 0.6）→ 下次同样任务直接命中（source='taught'）→ 每次命中 `reinforce` 更新 utility。

## 2. 验证

- `tests/test_reservoir.py` 7 条：put/get/search/stats、save/load、compose/reinforce、teach→solve、think/plan、专家席兜底+写回、update_master
- 全量：**293 tests OK（skipped=1）**

## 3. 下一步（待做）

1. 蓄水池从 JSON 升级到真正的**参数池**（LoRA/专家权重分片存盘、按任务检索加载）
2. 把 `AeroApsisV1` 接进 `TraceMoEMaster` 路由（先查池 → 再用专家席）
3. 「手把手教」接 `teach` UI / API（`/teach`、`/plan`、`/think`）
4. 分点预训练/分点加强的脚本化（蓄水池式小步训练）
5. 模块化复核清单（见 docs/66，待写）
