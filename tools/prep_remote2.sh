#!/bin/bash
# 拉 3 个新的 C4 分片（0003-0005）并抽成纯文本
set -e
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/traceformer
for i in 0003 0004 0005; do
  echo "=== shard $i ==="
  $PY tools/ms_dataset.py get swift/chinese-c4 data/chinese-c4-$i-of-0096.jsonl.zst /root/autodl-tmp/wiki/c4_$i.jsonl.zst
  $PY tools/c4_extract.py /root/autodl-tmp/wiki/c4_$i.jsonl.zst --out /root/autodl-tmp/wiki/c4_$i.txt --max-mb 300
done
cat /root/autodl-tmp/wiki/c4_0003.txt /root/autodl-tmp/wiki/c4_0004.txt /root/autodl-tmp/wiki/c4_0005.txt > /root/autodl-tmp/wiki/c4_345.txt
ls -lh /root/autodl-tmp/wiki/c4_345.txt
echo PREP2_DONE
