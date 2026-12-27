# 感知组织（Perception Hub）

> 代码：`traceformer/perception.py` · 测试：`tests/test_perception.py`（11 项）
> 对应规范「三、感知组织」：眼锁定 / 耳锁定 / 手 / 触觉 / 嗅觉，名字对齐
> **PeakEye PRO · PeakEar PRO · AdaFinger · FoxNose**。

## 模块

| 模块 | 类 | 要点 |
|---|---|---|
| **PeakEye PRO**（眼）| `PeakEyePRO` | `acquire` 锁目标 → `track(candidates)` 持续跟踪（低分 = 背景干扰，不换锁定）→ `state()` 可查「我现在盯的是谁」；`layer_report()` 拆 表面 / 背后 / 隐藏状态（learning 模式）|
| **PeakEar PRO**（耳）| `PeakEarPRO` | 三种锁定：`source` / `keyword` / `speaker`；`observe(events)` 命中锁定片段，`db < -60` 视为噪音过滤 |
| **AdaFinger**（手）| `AdaFinger` | `act(perform, verify)` —— **动作必须可验证**：做完确认变化，没变重试（`max_retry`），失败返回 `{ok: False}`；以后接物理手，接口已留好 |
| **FoxNose**（嗅觉）| `FoxNose` | 接口占位（`available=False`），`train_plan()` 占位 |
| **Touch**（触觉）| `TouchSense` | 接口占位（`available=False`）|

## 两种锁定模式

- `mode="formal"` —— 给用户 / 正式场景：锁得稳（目标 / 声源 / 界面不跑偏）。
- `mode="learning"` —— 学习训练时：锁深层，`depth` 带 params / principle / hidden / trigger，
  `layer_report()` 输出「表面看到啥 / 背后靠啥在跑 / 哪些隐藏状态在变」（对应在跑的 Trace/LogicTrace 分析）。

## 与安全 / 记忆的连接

- 每个 `Observation` 带 `modality / target / confidence / ts` 且 `tsc_required=True` —— **进记忆前须过 TSC 安全闸与脱敏**；
- `PerceptionHub.to_memory_anchor(obs)` → 生成「过程锚点」（`kind=perception_anchor`，`tsc_required=True`），供记忆当过程锚点存档。

## 状态

- 207 tests OK（+11 perception 测试）
- FoxNose / Touch 仅占位（等眼耳手跑稳再接硬件）

## v2 真实后端（2026-12-27）

| 能力 | 实现 |
|---|---|
| 抓屏 | `ScreenWorld.grab()`（Pillow ImageGrab；实测 1920x1080）|
| 区域锁定 | `PeakEyePRO.lock_at(frame, box)` 存模板 |
| 模板跟踪 | `track_frame(frame, radius=24)` 归一化互相关（`_ncc_find`）；score < min_conf → 视为干扰，不动锁定 |
| 鼠标 | `AdaFinger.move_to(x,y)` / `click_at(x,y,button)`（Win32 SetCursorPos + mouse_event）|
| 键盘输入 | `AdaFinger.send_text(text)`（SendInput + KEYEVENTF_UNICODE）|
| 抓屏观测 | `PerceptionHub.perceive_screen()` → Observation |
| 演示 | `python tools/perception_demo.py`（只读屏、不点击）|

测试：15 项（原 11 + 4：合成帧跟踪 / 无关帧拒识 / ScreenWorld / AdaFinger 方法）
实测：`perception_demo.py --frames 3` → 锁 `[840,460,240,160]`，3 帧 `tracked=True score=1.000`
