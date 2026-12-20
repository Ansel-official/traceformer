"""远程执行助手（Paramiko）：连 AutoDL 实例、跑命令、传文件。

凭据放 .work/remote_creds.json（不进仓库）：
    {"host": "...", "port": 12604, "user": "root", "pwd": "..."}

用法（命令行）：
    python tools/remote.py run "nvidia-smi"
    python tools/remote.py put local.tar.gz /root/autodl-tmp/x.tar.gz
"""
from __future__ import annotations

import json
import os
import sys
import time

import paramiko

CREDS = os.environ.get("REMOTE_CREDS") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ".work", "remote_creds.json")


def load():
    with open(CREDS, "r", encoding="utf-8") as f:
        return json.load(f)


def connect(retries: int = 3) -> paramiko.SSHClient:
    c = load()
    last = None
    for i in range(retries):
        try:
            cli = paramiko.SSHClient()
            cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            cli.connect(c["host"], port=c["port"], username=c["user"],
                        password=c["pwd"], timeout=20, banner_timeout=20, auth_timeout=20)
            return cli
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(3)
    raise RuntimeError(f"SSH 连接失败: {last}")


def run(cli, cmd: str, timeout: float = 600.0, echo: bool = True) -> tuple[int, str]:
    chan = cli.get_transport().open_session()
    chan.settimeout(timeout)
    chan.exec_command(cmd)
    out = []
    while True:
        got = False
        # stdout 和 stderr 都要读：paramiko 把它们放在两条独立的流里，
        # 只读 recv() 会把报错信息全丢掉（踩过：python 报 ImportError 时输出为空）
        while chan.recv_ready():
            chunk = chan.recv(65536).decode("utf-8", "ignore")
            out.append(chunk)
            got = True
            if echo:
                sys.stdout.write(chunk)
                sys.stdout.flush()
        while chan.recv_stderr_ready():
            chunk = chan.recv_stderr(65536).decode("utf-8", "ignore")
            out.append(chunk)
            got = True
            if echo:
                sys.stdout.write(chunk)
                sys.stdout.flush()
        if chan.exit_status_ready():
            while chan.recv_ready():
                out.append(chan.recv(65536).decode("utf-8", "ignore"))
            while chan.recv_stderr_ready():
                out.append(chan.recv_stderr(65536).decode("utf-8", "ignore"))
            break
        if not got:
            time.sleep(0.05)
    code = chan.recv_exit_status()
    chan.close()
    return code, "".join(out)


def put(cli, local: str, remote: str) -> None:
    sftp = cli.open_sftp()
    sftp.put(local, remote)
    sftp.close()


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd_type = sys.argv[1]
    cli = connect()
    try:
        if cmd_type == "run":
            code, _ = run(cli, sys.argv[2], timeout=float(os.environ.get("T", "600")))
            sys.exit(code)
        elif cmd_type == "put":
            put(cli, sys.argv[2], sys.argv[3])
            print(f"uploaded {sys.argv[2]} -> {sys.argv[3]}")
        elif cmd_type == "get":
            sftp = cli.open_sftp()
            sftp.get(sys.argv[2], sys.argv[3])
            sftp.close()
            print(f"downloaded {sys.argv[2]} -> {sys.argv[3]}")
        elif cmd_type == "tail":
            run(cli, f"tail -n {sys.argv[3] if len(sys.argv) > 3 else 40} {sys.argv[2]}",
                timeout=60)
    finally:
        cli.close()


if __name__ == "__main__":
    main()
