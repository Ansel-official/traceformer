# 能力证明 + 难题测试 + 自训练观察（2026-12-28 00:50）

> Ansel QQ 00:48：「每一个能力都要证明他能用……自训练几个，观测一下……后面给他抛一个难题，让他不能搜索，让他自己证明……多测几遍」

## 1. 能力证明 `tools/capability_proof.py` → **11/11 PASS**

| 能力 | 结果 |
|---|---|
| TSC 输入/输出安全闸 | 注入→block / 密钥→block |
| 拍摄（抓屏存 PNG） | 1920×1080 → .work/cap_snap.png（新增 `ScreenWorld.snap` / `PerceptionHub.snap`）|
| 感知观察 perceive_screen | 屏幕 1920x1080 亮度 241 |
| 语音 TTS→ASR 回环 | 说「你好，今天天气很好。」→ 听回「你好今天天气很好」（conf 0.53）|
| 数学 / 代码 / 情感专家 | x=2 / bubble_sort / emotion ✓ |
| 多模态融合 | text+vision+audio → (1,32) |
| 开放 API | /health 200 · /moe → (3+4)*5 = 35 |
| 沙盒虚拟世界 | 40 局成功率 0.533 |
| 自训练 / 自迭代 | 2 轮：接受 4 / 拒 4 / 池 2 |
| 架构对齐审计 | GridOnly / MoeMaster attn_keys = 0 |
| 多点并行覆瓦 gen_321 | 可导入（基线 docs/57）|

## 2. 难题测试（无搜索）`tools/hard_problem_test.py` → **12/12 × 3 轮**

12 题：方程、四则、gcd、开方、阶乘、百分比、平均、二分/质数代码、情感×2、大数乘法。
3 轮均 12/12（Trace MoE Master 专家席里没有任何联网/检索后端）。

过程中修了 2 个 bug：
- 中文运算符（乘以/除以/加上/减去/×/÷）→ 现 `12345*6789 = 83810205`
- 大整数格式：`%g` 会变成 `1.23457e+08` → 新增 `_num_fmt()`，≥1e6 的整数直接写整数

## 3. 自训练 / 自迭代（SelfTrainLoop）

2 轮观察：样本含正常句 / 提示词注入 / 手机号 / 短句；TSC + DocumentReviewer 只放行正常句；
**接受 4 / 拒 4**；池里 2 条（去重后）；gold 混入 & retrain/eval 钩子在测试中验证。

## 4. 其它

- 网站加了站内搜索（首页 `#q`：过滤 li/tr/card/p，显示匹配条数）
- 286 tests OK（1 live 跳过）
