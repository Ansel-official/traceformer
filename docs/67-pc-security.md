# 计算机安全体检

时间：2026-12-29 12:48

| 检查 | 结果 | 详情 |
|---|---|---|
| Windows Defender 实时防护 | PASS | AntivirusEnabled : True RealTimeProtectionEnabled : True AntivirusSignatureLastUpdated : 2026/12/29 5:32:24 |
| PUA（潜在不受欢迎应用）防护 | PASS | PUAProtection=1（开） |
| 防火墙（域/专用/公用） | PASS | Domain     True; Private    True; Public     True |
| 监听端口 | PASS | listening=10000,11434,135,13508,139,19991,26405,27015,27036,35783,4001,42050,4301,4310,445,4709,49664,49665,49666,49667 / exposed=135,19991,27036,445,49664,4966 |
| 密钥泄漏扫描（代码/文档） | PASS | 未发现 |
| .gitignore 覆盖凭据目录 | PASS | ok |
| git 是否跟踪凭据 | PASS | 无凭据被跟踪 |
| 剪贴板残留 | PASS | 长度 0 |

## 安全系统设计
- 凭据（SSH 口令等）只放 `.work/`（已 gitignore，永不入库）；代码里不写死任何密钥
- 代码/文档改动前跑 `python tools/security_audit.py`：密钥泄漏扫描 + 仓库凭据检查
- 对外只发结果（数据/看板/文档），不发凭据；发消息后清空剪贴板
- 端口监听只保留必要（本机 Edge 调试端口等随时可关）

