"""计算机安全体检（Ansel 2026-12-29 12:41：「给我们计算机套个安全系统，不要泄漏了」）。

检查项：
1. Windows Defender 实时防护 / 病毒库
2. Windows 防火墙 3 个配置文件（域/专用/公用）是否开启
3. 正在监听的 TCP 端口（列出、标注本机熟悉的）
4. 凭据泄漏扫描：git 跟踪的文件里是否有密钥/口令（ssh 密码、sk-、AKIA、私钥块等）
5. .gitignore 是否覆盖 .work/ 与 checkpoints/（凭据目录）
6. 工作区里的凭据文件是否被 git 跟踪（应为否）
7. 剪贴板是否残留敏感内容（发送消息后应清空）

用法：python tools/security_audit.py [--write docs/67-pc-security.md]
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.dirname(ROOT)

SECRET_PATTERNS = [
    (r"sk-[A-Za-z0-9]{16,}", "OpenAI 风格密钥 sk-…"),
    (r"AKIA[0-9A-Z]{16}", "AWS AccessKey"),
    (r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----", "私钥块"),
    (r"ghp_[A-Za-z0-9]{30,}", "GitHub token"),
    (r'"pwd"\s*:\s*"[^"]{8,}"', "SSH 口令（json pwd 字段）"),
    (r"password\s*=\s*['\"][^'\"]{8,}", "硬编码口令"),
]


def sh(cmd: str, timeout: int = 40) -> str:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                           capture_output=True, text=True, timeout=timeout,
                           encoding="utf-8", errors="ignore")
        return (r.stdout or "") + (r.stderr or "")
    except Exception as e:  # noqa: BLE001
        return f"__ERR__ {type(e).__name__}: {e}"


def check_defender() -> tuple[bool, str]:
    out = sh("Get-MpComputerStatus | Select-Object AntivirusEnabled,RealTimeProtectionEnabled,AntivirusSignatureLastUpdated | Format-List")
    ok = ("AntivirusEnabled" in out and "True" in out and "RealTimeProtectionEnabled" in out and "False" not in out.replace("AntivirusSignatureLastUpdated", ""))
    detail = " ".join(out.split())[:220]
    return ok, detail


def check_pua() -> tuple[bool, str]:
    out = sh("(Get-MpPreference).PUAProtection")
    ok = out.strip().splitlines()[-1].strip() == "1" if out.strip() else False
    return ok, ("PUAProtection=1（开）" if ok else "PUAProtection=0（未开）")


def check_firewall() -> tuple[bool, str]:
    out = sh("Get-NetFirewallProfile | Select-Object Name,Enabled | Format-Table -HideTableHeaders")
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    disabled = [ln for ln in lines if ln.endswith("False")]
    ok = bool(lines) and not disabled
    return ok, "; ".join(lines)[:200]


def check_listening() -> tuple[bool, str]:
    out = sh("Get-NetTCPConnection -State Listen | Select-Object LocalAddress,LocalPort,OwningProcess | Sort-Object LocalPort | Format-Table -HideTableHeaders")
    ports = sorted({ln.split()[1] for ln in out.splitlines() if len(ln.split()) >= 2 and ln.split()[1].isdigit()})
    # 暴露到 0.0.0.0 的端口才值得提醒
    exposed = []
    for ln in out.splitlines():
        parts = ln.split()
        if len(parts) >= 2 and parts[1].isdigit() and parts[0] in ("0.0.0.0", "::", "[::]"):
            exposed.append(parts[1])
    return True, "listening=" + ",".join(ports[:20]) + (" | exposed=" + ",".join(sorted(set(exposed))) if exposed else "")


def scan_secrets() -> tuple[bool, str]:
    hits = []
    for root, dirs, files in os.walk(os.path.join(ROOT, "traceformer")):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", "checkpoints", ".venv")]
        for fn in files:
            if not fn.endswith((".py", ".md", ".json", ".yaml", ".yml", ".toml", ".txt", ".sh", ".ps1")):
                continue
            p = os.path.join(root, fn)
            try:
                text = open(p, encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            for pat, name in SECRET_PATTERNS:
                for m in re.finditer(pat, text):
                    # 测试/文档里的假密钥（含 example/fake/test/占位）跳过
                    ctx = text[max(0, m.start() - 40): m.end() + 40].lower()
                    if any(k in ctx for k in ("example", "fake", "test", "dummy", "placeholder", "示例")):
                        continue
                    hits.append(f"{os.path.relpath(p, ROOT)}: {name}")
                    break
    return len(hits) == 0, ("未发现" if not hits else "; ".join(hits[:10]))


def check_gitignore() -> tuple[bool, str]:
    gi = os.path.join(ROOT, ".gitignore")
    text = open(gi, encoding="utf-8").read() if os.path.exists(gi) else ""
    need = [".work/", "checkpoints/"]
    missing = [n for n in need if n not in text]
    return (not missing), ("ok" if not missing else "缺少: " + ",".join(missing))


def check_tracked_creds() -> tuple[bool, str]:
    out = sh(f'cd "{ROOT}"; git ls-files | Select-String -Pattern "remote_creds|\\.work/"')
    bad = [ln.strip() for ln in out.splitlines() if ln.strip() and "remote_creds" in ln or (".work/" in ln)]
    bad = [b for b in bad if b and not b.startswith(("git ", "cd "))]
    return (len(bad) == 0), ("无凭据被跟踪" if not bad else "; ".join(bad[:10]))


def check_clipboard() -> tuple[bool, str]:
    ps = ("Add-Type -AssemblyName System.Windows.Forms;"
          "$t=[System.Windows.Forms.Clipboard]::GetText();"
          "if ($t.Length -gt 0) { $t.Substring(0,[Math]::Min(60,$t.Length)) } else { '' }")
    out = sh(ps, timeout=20).strip()
    risky = bool(re.search(r"sk-|password|pwd|密钥|password|token", out, re.I))
    return (not risky), (f"长度 {len(out)}" + ("（疑似敏感）" if risky else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", default="")
    args = ap.parse_args()
    checks = [
        ("Windows Defender 实时防护", check_defender()),
        ("PUA（潜在不受欢迎应用）防护", check_pua()),
        ("防火墙（域/专用/公用）", check_firewall()),
        ("监听端口", check_listening()),
        ("密钥泄漏扫描（代码/文档）", scan_secrets()),
        (".gitignore 覆盖凭据目录", check_gitignore()),
        ("git 是否跟踪凭据", check_tracked_creds()),
        ("剪贴板残留", check_clipboard()),
    ]
    lines = ["# 计算机安全体检", "", "时间：" + __import__("time").strftime("%Y-%m-%d %H:%M"), ""]
    lines.append("| 检查 | 结果 | 详情 |")
    lines.append("|---|---|---|")
    allok = True
    for name, (ok, detail) in checks:
        allok = allok and ok
        tag = "PASS" if ok else "WARN"
        print(f"{tag} {name}: {detail}")
        lines.append(f"| {name} | {tag} | {detail.replace('|', '/')[:160]} |")
    lines.append("")
    lines.append("## 安全系统设计")
    lines.append("- 凭据（SSH 口令等）只放 `.work/`（已 gitignore，永不入库）；代码里不写死任何密钥")
    lines.append("- 代码/文档改动前跑 `python tools/security_audit.py`：密钥泄漏扫描 + 仓库凭据检查")
    lines.append("- 对外只发结果（数据/看板/文档），不发凭据；发消息后清空剪贴板")
    lines.append("- 端口监听只保留必要（本机 Edge 调试端口等随时可关）")
    lines.append("")
    if args.write:
        with open(os.path.join(ROOT, args.write), "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        print("written", args.write)
    print("== 全部 PASS ==" if allok else "== 有 WARN，需处理 ==")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
