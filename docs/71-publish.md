# 公开范围（2026-12-30 21:00）

> Ansel 20:57：「先放出去吧，除了模型以外，模型先不要放（模型还没做完）。其他的先放出去，记得画那种图表出去……最新记忆机制也往上传……没做完的、没达标的不要掺进去，可以埋一个伏笔，但不要直接发。」

## 一、已公开（达标、可放心对外）

| 内容 | 位置 |
|---|---|
| 主线数据对照（seq512/1024/2048/4096/8192、340M、30M）| `docs/60-data-summary.md`、`docs/board.png`、`docs/compare.svg` |
| 结论：seq4096 60k Trace 5.165 vs TF 5.894（−0.729）等 | 同上 |
| TSC 安全闸 / Amphibolite 护栏 / 红队 | `docs/50-tsc.md`、`docs/67-pc-security.md`、`tools/tsc_audit.py`、`tools/redteam_amphibolite.py` |
| 记忆机制（Grid Memory、蓄水池 ParamReservoir、teach/plan/solve、ProgressiveStacker）| `docs/65-aero-apsis-v1.md`、`docs/69-progressive-stacking.md`、`traceformer/reservoir.py`、`traceformer/progressive.py` |
| 多模态 / 语音 / 沙盒 | `docs/62-capability-proof.md`、`traceformer/vision.py`、`audio.py`、`speech.py`、`sandbox.py` |
| 开放接口：API 17 端点 + MCP 10 工具 + 11 模块 | `docs/68-aero-api-mcp.md`、`traceformer/api.py`、`mcp_bridge.py` |
| 论文：`42-paper-v1.0(.md/.pdf/.docx)`、`59-paper-v1.2.docx` | `docs/` |
| 图表：`docs/board.png`（数据看板）、`docs/compare.svg`（对照直方图）| `docs/` |

## 二、不公开 / 不掺进去

- **模型权重（ckpt）**：`.gitignore` 排除 `*.pt`，未放上仓库（模型还没做完）
- **未完成/未达标**：大号 Aero Apsis V1（MoE Master d512）只跑到 10–11k 步（best 7.400，未完成）；3080Ti Aero Apsis V1 15k 步（7.293，未完成）；蓄水池的语言建模对照尚未做 → 只在文档里写「进行中/计划」，不写结论
- 提到「接下来」只埋伏笔（例如：下一版 MoE Master 会把参数堆得更大），不给未验证的数据

## 三、致意

`Attention Is All You Need`（Vaswani et al., 2017）作为 Transformer 基线的出处引用；本项目主线为零 attention 的 Grid Memory 架构，论文对照部分以它作为对照组来源。

## 声明

声明：全部研发由 Ansel 监督、规划；全部架构与解决方案由 Ansel；训练由 Ansel & DeepSeek；代码由 DeepSeek。
