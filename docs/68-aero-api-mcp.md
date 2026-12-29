# Aero Apsis V1 · API 全量 + MCP 桥 + 模块化清单（2026-12-29 13:00）

> Ansel 12:52：「把那个 API 接口给我留满啊……看看他能不能接各种应用的 MCP……所有记忆机制和什么机制全部给我做成模块化，发布的时候也是模块的，记得填一下简介和他的参数/数，把这一部分代码也扔上去，让他们随心所欲地用」

## 1. API 接口一览（`python -m traceformer.api --port 8788`）

| 方法 | 路径 | 请求体 | 作用 |
|---|---|---|---|
| GET | `/health` | — | 服务状态 + 模块 |
| GET | `/experts` | — | 专家席列表 |
| GET | `/modules` | — | **可插拔模块清单**（11 个）|
| POST | `/moe` | `{"text","tier"}` | MoE Master 主脑路由 + 专家执行 |
| POST | `/solve` | `{"task"}` | **Aero Apsis V1 求解**（教过的→蓄水池→专家席，写回池）|
| POST | `/teach` | `{"task","answer","steps","domain"}` | **手把手教** 一条 |
| POST | `/plan` | `{"goal"}` | **自主规划** 步骤清单 |
| POST | `/think` | `{"task"}` | **thinking 链** |
| GET | `/reservoir` | — | 蓄水池统计 + 技能包列表 |
| POST | `/reservoir/search` | `{"query","k"}` | 蓄水池检索 |
| POST | `/tsc` | `{"text"}` | TSC 输入安全闸 |
| POST | `/tsc/output` | `{"text"}` | TSC 输出安全闸 |
| POST | `/perception` | `{}` | 抓屏观测（只读）|
| POST | `/sandbox` | `{"episodes","seed"}` | 沙盒虚拟世界训练 |
| POST | `/remember` | `{"fact"}` | 主记忆写入（过 TSC）|
| POST | `/speech/say` | `{"text","wav"}` | TTS |
| POST | `/speech/hear` | `{"wav","lang"}` | ASR |

## 2. MCP 桥（`traceformer/mcp_bridge.py`）

- **服务端**：`python -m traceformer.mcp_bridge` —— stdio JSON-RPC 2.0（换行分隔）
  - 方法：`initialize` / `tools/list` / `tools/call` / `ping`；`notifications/*` 不回包
  - 工具（10 个）：`trace_solve`、`trace_moe`、`trace_teach`、`trace_plan`、`trace_think`、`trace_tsc`、`trace_reservoir`、`trace_sandbox`、`trace_experts`、`trace_modules`
  - 已实测 stdio 往返：initialize → tools/list → tools/call 全通
- **客户端**：`MCPClient(["cmd", ...])` —— start() → list_tools() → call(name, args) → close()，可直接接任何应用的 MCP 服务

### 在任意 MCP 客户端里配置
```json
{"mcpServers": {"traceformer": {"command": "python", "args": ["-m", "traceformer.mcp_bridge"], "cwd": "traceformer/"}}}
```

## 3. 模块化清单（GET /modules 返回）

| 模块 | 类型 | 说明 |
|---|---|---|
| tsc | safety | Trace Safety Check 输入/输出安全闸 |
| moe_master | experts | Trace MoE Master 主脑+专家席（可换）|
| aero_reservoir | memory | 蓄水池 ParamReservoir（技能包集中存储）|
| teach | learning | 手把手教 TeachableCore.teach |
| planner | reasoning | 自主规划 plan / thinking 链 think |
| perception | senses | PeakEye PRO 视觉 / PeakEar PRO 听觉 / 拍摄 |
| speech | senses | 语音 TTS/ASR |
| multimodal | fusion | 文本+视觉+听觉融合 |
| sandbox | world | 沙盒虚拟世界（具身训练）|
| selftrain | learning | 自训练/自迭代 SelfTrainLoop |
| amphibolite | safety | 护栏/红队 |

## 4. 发布简介草稿（给「填简介与参数」用）

> **Traceformer / Aero Apsis V1** —— 零 attention 的 Grid Memory 主线 + 蓄水池式模块化架构：
> 主参数很小（≈前额叶+海马体），技能参数存「蓄水池」按需取用；可手把手教（teach）、自主规划（plan）、
> thinking 链（think）、TSC 安全闸、专家席（数学/代码/情感/逻辑/记忆/感知/安全/通才）、多模态、沙盒具身训练、
> 开放 HTTP API（17 端点）+ MCP 服务（10 工具）+ MCP 客户端，可任意组合、随拆随换。

- 规模：150M/340M 训练档；30M 档 26M 参数；MoeMasterLM 30M = 72.25M 参数（4 专家 top-2）
- 测试：297 tests OK（1 skipped）
- 模块：11 个可插拔模块；MCP 工具 10 个；HTTP 端点 17 个

## 5. 本轮改动
- `traceformer/api.py`：新增 `/modules /teach /plan /think /solve /reservoir /reservoir/search`；`create_app` 里挂 AeroApsisV1
- `traceformer/mcp_bridge.py`：MCP 服务端 + 客户端
- `traceformer/reservoir.py`：search 加子串兜底
- `tests/test_api_mcp.py`（新增）+ `tests/test_reservoir.py`
