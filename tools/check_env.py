"""环境自检：transformers / 网络 / 磁盘 / GPU。"""
import os
import subprocess
import sys


def sh(cmd):
    try:
        out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20)
        return (out.stdout + out.stderr).strip()
    except Exception as exc:  # noqa: BLE001
        return f"ERR {exc}"


try:
    import transformers

    print("transformers", transformers.__version__)
except Exception as exc:  # noqa: BLE001
    print("transformers MISSING:", exc)

try:
    import accelerate

    print("accelerate", accelerate.__version__)
except Exception:  # noqa: BLE001
    print("accelerate MISSING")

for name, url in [("hf", "https://huggingface.co"),
                  ("mirror", "https://hf-mirror.com")]:
    code = sh(f"curl -s -m 10 -o /dev/null -w '%{{http_code}}' {url}")
    print(f"{name:8s} {code}")

print("cwd", os.getcwd())
print(sh("df -h /root/autodl-tmp | tail -1"))
print(sh("nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader"))
