"""列出 / 下载 ModelScope 数据集的文件。

    python tools/ms_dataset.py list swift/chinese-c4
    python tools/ms_dataset.py get  swift/chinese-c4 <path> E:\\data\\out.txt
"""
import json
import os
import sys
import urllib.parse
import urllib.request

BASE = "https://www.modelscope.cn/api/v1/datasets/{ns}/{name}/repo"
TREE = BASE + "/tree?Revision=master&Root={root}&PageSize=200"
FILE = BASE + "?Revision=master&FilePath={path}"


def _get(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def list_files(ns: str, name: str, root: str = "") -> None:
    data = _get(TREE.format(ns=ns, name=name, root=urllib.parse.quote(root)))
    rows = data.get("Data", {}).get("Files") or data.get("Data") or []
    total = 0
    for f in rows:
        size = f.get("Size") or 0
        total += size
        print(f"  {f.get('Type', '?'):<9} {size / 1e6:>9.1f} MB  {f.get('Path')}")
    print(f"  合计 {total / 1e6:.0f} MB / {len(rows)} 项")


def download(ns: str, name: str, path: str, out: str) -> None:
    url = FILE.format(ns=ns, name=name, path=urllib.parse.quote(path))
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(out, "wb") as fh:
        total = int(r.headers.get("Content-Length", 0))
        got = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            got += len(chunk)
            if got % (20 << 20) < (1 << 20):
                print(f"  {got / 1e6:.0f} / {total / 1e6:.0f} MB", flush=True)
    print(f"✅ {out} {os.path.getsize(out) / 1e6:.0f} MB")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        raise SystemExit(1)
    cmd, target = sys.argv[1], sys.argv[2]
    ns, name = target.split("/", 1)
    if cmd == "list":
        list_files(ns, name, sys.argv[3] if len(sys.argv) > 3 else "")
    elif cmd == "get":
        download(ns, name, sys.argv[3], sys.argv[4])
    else:
        print(__doc__)
