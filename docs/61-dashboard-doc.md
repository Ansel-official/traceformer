# 数据看板文档（2026-12-28 00:15 版）

> 这份文档 = 微信每 45 分钟发的看板图（`board/board.png`）的文字版 + 读法。
> 看板图由 `tools/board.py` 生成（1280×860 PNG）。

## 一、看板怎么看

看板分两块：

1. **「① 正在跑 / 最新进度」**：每行 = 一路训练（机器 · GPU · 模型 · 任务），列 = 步数 / best bpc / ms 每步 / 状态
   - **步数**：当前 step；括号里是总步数（60k）
   - **best bpc**：目前验证集最好 bpc（越低越好；红字 = 已完成的最终值）
   - **ms/步**：每步耗时（越快越好）
   - **状态**：`跑着` / `完成` / `已停`
2. **「② 今日关键结果（同 tokens 245.8M，bpc↓）」**：当前主对照摘要
   - seq2048 · 60k：Trace 5.244（/5.258/5.247）· TF 5.309(lr1.5e-4)/5.369(lr3e-4) → −0.065 / −0.125
   - seq4096 · 15k：Trace 5.676 · TF 5.907 → −0.231
   - seq2048 · 15k：Trace 5.680 · TF 5.769 → −0.089
   - seq1024 · 30k：Trace 6.173 · TF 6.139 → +0.034（60k 补跑：Trace 5.914 / TF 5.801 → +0.113）
   - seq512 · 60k：Trace 5.743 · TF 5.767 → −0.024
   - 30M seq1024 · 60k：Trace 6.489 完成（TF 6.454）

## 二、当前看板数据（2026-12-28 00:13 生成）

| 任务 | 步数 | best bpc | ms/步 | 状态 |
|---|---:|---:|---:|---|
| 510 · 4090D · Trace seq4096 60k | 44,000 | 5.208 | 329 | 跑着 |
| 389 · 3090 · TF seq2048 60k s1（clean）| 1 | 14.13 | 683 | 刚起步 |
| 115 · 3080Ti · MoeMasterLM 30M seq1024 60k | 27,000 | 6.872 | 603 | 跑着 |
| 本地 · 3050 · 30M Trace seq2048 60k | 44,000 | 6.080 | 455 | 跑着 |
| A800 · 938机 · 30M 消融（seq2048/seq128 memory on-off）| — | — | — | 等语料上传 |

## 三、怎么重生成

```powershell
cd D:\Backup\Documents\deepseek-harness\default-workspace\traceformer
& "E:\zephyr1\venv\Scripts\python.exe" tools\board.py --out ..\board\board.png
```

`tools/board.py` 里的 `REMOTE_JOBS`（机器 → 日志路径 → 标签）与 `LOCAL_JOBS`（本地日志）就是看板的"数据源"：
- 510：`/root/autodl-tmp/traceformer/chain_510c.log`
- 389：`/root/autodl-tmp/chain_389d.log`（clean TF seq2048 s1）
- 115：`/root/autodl-tmp/chain_115b.log`
- 本地：`..\.work\local_trace30m_seq2048_60k.log`

## 四、看板图（由最后一次生成）

`D:\Backup\Documents\deepseek-harness\default-workspace\board\board.png`（1280×860）
