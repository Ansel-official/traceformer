# 子智能体接口（§5.1 智能体归档 / §4 专家介入）

> 2026-12-16 · `traceformer/agents.py` · 已接入 `TraceformerRuntime`

手稿 §5.1：「推理任务结束，**子智能体自动提取本轮结论**，打上时间戳、TAG 标签、
keyword 提取，归档入池」。这里把「子智能体」做成**可插拔接口**，先集成、后加强。

## 模块

| 组件 | 作用 |
|---|---|
| `AgentTask` / `AgentResult` | 调用契约（name / payload / context → ok / output / note） |
| `SubAgent` (Protocol) | 任何一个子智能体只要实现 `name` + `run(task)` |
| `ArchiverAgent` | §5.1 智能体归档：`archiver.archive_segment(...)` |
| `ConsolidatorAgent` | §5.2 分层沉淀：`archiver.consolidate(...)` 写 L4 框架 |
| `ExpertAgent` | 「专家介入」占位（默认为 `needs_expert=True`，不阻断主流程） |
| `AgentHub` | 注册 / 按名调用 / 记录 trace；异常不炸主流程 |
| `default_hub(archiver)` | 注册内置三个子智能体 |

## 接入

`TraceformerRuntime.__init__` 里建 `self.hub = default_hub(self.archiver)`；
`commit()` 的归档与 L4 沉淀都走 `self.hub.call("archiver"/"consolidator", payload)`。

以后换成「真 LLM 子智能体 / 远程 Agent」，只要替换 `ArchiverAgent` 的实现，
runtime 一行不用改。

## 测试

`tests/test_agents.py`：8 条（注册表 / 归档调用 / consolidate / 专家占位 /
未知 agent / trace / 异常捕获 / 自定义 agent）。
全套 **146 条单测全绿**。
