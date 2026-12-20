#!/bin/bash
# 在远程拉 3 个 C4 分片并抽成纯文本
set -e
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/traceformer
mkdir -p /root/autodl-tmp/wiki
for i in 0000 0001 0002; do
  echo "=== shard $i ==="
  $PY tools/ms_dataset.py get swift/chinese-c4 data/chinese-c4-$i-of-0096.jsonl.zst /root/autodl-tmp/wiki/c4_$i.jsonl.zst
  $PY tools/c4_extract.py /root/autodl-tmp/wiki/c4_$i.jsonl.zst --out /root/autodl-tmp/wiki/c4_$i.txt --max-mb 300
done
cat /root/autodl-tmp/wiki/c4_0000.txt /root/autodl-tmp/wiki/c4_0001.txt /root/autodl-tmp/wiki/c4_0002.txt > /root/autodl-tmp/wiki/c4_all.txt
ls -lh /root/autodl-tmp/wiki/c4_all.txt
echo PREP_DONE
