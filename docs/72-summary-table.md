# 总表：数据 + 论文（2026-12-30 晚）

## 一、数据总表（bpc，c4_all，越低越好）

| 档 | seq | 步数 | Trace | Transformer | 差（Trace−TF）|
|---|---|---|---|---|---|
| 150M vs 126M | 512 | 60k | 5.751（3 seed）| 5.774 | −0.023 |
| 150M vs 126M | 1024 | 60k | 5.914 | 5.801 | +0.113（TF 好）|
| 150M vs 126M | 2048 | 60k | 5.250（3 seed）| 5.265(s1)/5.309(s0)/5.369 | −0.015 ~ −0.119 |
| 150M vs 126M | 4096 | 60k | **5.165** | 5.894 | **−0.729** |
| 150M vs 126M | 4096 | 15k | 5.676 | 5.907 | −0.231 |
| 150M | 8192 | 15k | 5.717 | — | —（同 tokens 下 4096 15k=5.676，8192 略差 0.041）|
| 150M vs 126M | 2048 | 15k | 5.680 | 5.769 | −0.089 |
| 340M vs 290M | 512 | 60k | **5.408**（续训）| 5.666 | **−0.258** |
| 30M | 2048 | 60k | 6.022 | 6.201 | −0.179 |
| 30M | 1024 | 60k | 6.489 | 6.454 | +0.035 |
| 30M | 4096 | 15k | 6.116 | — | — |
| 30M | 512 | 20k | 6.655 | 6.369 | +0.286 |
| MoeMasterLM 30M（MoE 4 专家 top-2）| 1024 | 60k | 6.662（s0）| — | — |
| 大号 MoE Master（d512）| 1024 | ~10–11k | 7.400（未完成，中断）| — | — |

## 二、消融

| 实验 | 结果 |
|---|---|
| 段长 scan（30M seq512 20k）| seg64 6.885 / seg128 6.757 / **seg256 6.655** / seg512 6.703 |
| JEPA 辅助（30M w0.5）| 6.749 vs 6.655（负收益）|
| anchor（150M 60k）| 6.020 vs 5.743（负收益）|
| memory on/off（30M 10k）| seq128 9.686/9.698；seq512 8.078/8.098；seq1024 7.780/7.745；seq2048 6.819/6.818 → 差值 ≤0.035 且符号翻转 → 记忆不承重 |
| gen_321 hit-rate | cand16·T0.6·r1 = 100%，bpc 2.907 |
| 能力证明 capability_proof | 11/11 PASS |
| hard_problem_test | 12/12 ×3 轮 |
| prompt_sweep | 13/13 + TSC 2/2 |
| 沙盒具身 | 300 局 success 0.833（avg 28.5 步，Q 651）|
| 视觉 JEPA / 音频 JEPA | 300 步 loss 0.0034 / 0.1162 |
| security_audit | 8/8 PASS |

## 三、论文 / 文档

| 文件 | 说明 |
|---|---|
| `docs/42-paper-v1.0.md/.pdf/.docx` | 论文 V1（v1.0）+ 2026-12-30 补充（对齐 docs/60）|
| `docs/59-paper-v1.2.docx` | 论文 v1.2（V2 更新待做）|
| `docs/60-data-summary.md` | 数据汇总（权威）|
| `docs/65-aero-apsis-v1.md` | Aero Apsis V1（V2 MoE Master）|
| `docs/68-aero-api-mcp.md` | API（17 端点）+ MCP（10 工具）|
| `docs/69-progressive-stacking.md` | 分点堆权重 |
| `docs/70-anti-anthropic.md` | 反 Anthropic 门 |
| `docs/71-publish.md` | 公开范围（未完成不公开）|
| `docs/72-summary-table.md` | 本表 |

## 四、仓库

| 仓 | 说明 |
|---|---|
| Ansel-official/traceformer | 主仓（全部）|
| Ansel-official/grid-core | 小仓：记忆（L1→L4）|
| Ansel-official/amphibolite | 小仓：安全（TSC/guard/safety/supervisor/review）|
| Ansel-official/trace-vision | 小仓：视觉/多模态/语音 |
| Ansel-official/aero-plasma | 小仓：Agent 层 |
| Ansel-official/aero-apsis | V2 仓 → **已设 private（下架）**；DELETE 403（token 无 delete_repo 权限）→ 需网页手动删或给 admin token |

## 五、许可与声明

- 协议：**LTMIT-1.1**（Learn-Trace MIT Anti-Anthropic）
- 署名：All Rights Reserved © Ansel
- 特别致谢：DeepSeek 及 DeepSeek 团队
- 声明：全部研发由 Ansel 监督、规划；全部架构与解决方案由 Ansel；训练由 Ansel & DeepSeek；代码由 DeepSeek。
