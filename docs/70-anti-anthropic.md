# 反 Anthropic 代码层「料」（2026-12-29 18:45）

> Ansel 18:41：「那啥，往代码里加点料，反 Anthropic」

仓库已有：`LICENSE`（Traceformer Anti-Anthropic License / TAAL v1.0，MIT + 反 Anthropic 条款）、`NOTICE.md`（No-Claude Notice）、`CLAUDE.md`（禁止 Claude 使用本仓库）。
这次把限制**做进代码**：

## `traceformer/anti_anthropic.py`

| 组件 | 作用 |
|---|---|
| `NOTICE` | 中英双语的 No-Anthropic 声明（TAAL v1.0）|
| `anthropic_fingerprint(environ=None, argv=None)` | 检测 Anthropic/Claude 指纹：`ANTHROPIC_*`/`CLAUDE_*`/`CLAUDECODE`/`CLAUDE_CODE` 环境变量；argv 里含 claude/anthropic（排除本模块 `anti_anthropic` 自身）|
| `guard(environ=None, argv=None)` | 命中指纹 → 抛 `AntiAnthropicError`（**包 import 时自动执行**，见 `traceformer/__init__.py`）|
| 后门 | 环境变量 `TRACEFORMER_ALLOW_ANTHROPIC=1` 可放行（误伤/CI）|
| CLI | `python -m traceformer.anti_anthropic` 打印声明 + 指纹状态 |

## 其它出口也带上标记

- MCP `initialize` 的 `serverInfo` 里加 `"license": "TAAL v1.0 (No-Anthropic)"`
- `GET /health` 的返回里加 `"license": "TAAL v1.0 (No-Anthropic)"`

## 验证

- `tests/test_anti_anthropic.py` 4 条：env 指纹、argv 指纹、guard 抛错 + 放行、NOTICE 文案
- 全量 **304 tests OK（skipped=1）**
