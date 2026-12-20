"""在 ModelScope 上找中文语料数据集。

用法：python tools/find_corpus.py
"""
import json
import urllib.parse
import urllib.request

QUERIES = ["c4", "wiki", "中文语料", "pretrain", "corpus", "新闻", "wikipedia"]
API = "https://www.modelscope.cn/api/v1/datasets?PageSize=8&Query={}"


def q(text: str):
    url = API.format(urllib.parse.quote(text))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"== {text} ==  ERR {exc}")
        return
    rows = data.get("Data") or []
    print(f"== {text} ==  {len(rows)} 条")
    for row in rows:
        print(f"  {row.get('Namespace')}/{row.get('Name'):<40} "
              f"dl={row.get('Downloads', 0):>7}  {row.get('ChineseName', '')}")


if __name__ == "__main__":
    for s in QUERIES:
        q(s)
