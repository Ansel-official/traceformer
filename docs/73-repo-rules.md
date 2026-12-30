# 仓库规则（2026-12-30 定，Ansel）

1. **大版本更新**（如 V2、V3）→ **单独开仓库**，不要并入原有的前代仓库。
2. **小更新**（如 V1.1、V1.6）→ 并入原有仓库，当更新用。
3. **版本不同**（如 PRO、Work）→ 新建仓库。
4. **模型**：每个版本、任何更新、任何权重参数 → **全部新开仓库**。
5. **内容**：必须填完简介（中英文的所有资料，确保有代码、不是空壳，以及任何方式连接到主仓库以及论文）。
6. 未达标/未跑通的不公开（模型权重、大号 MoE Master、具身智能等）。

当前仓库：
- 主仓（全部）：`Ansel-official/traceformer`（V1）
- V2 独立仓：`Ansel-official/traceformer-v2`
- 小仓：`grid-core` / `amphibolite` / `trace-vision` / `aero-plasma`
- `aero-apsis`：V2 草稿仓，已设 private（DELETE 403 无权限）
