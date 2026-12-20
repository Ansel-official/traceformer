#!/bin/bash
# 拉 3 个新的 C4 分片（0006-0008）并抽成纯文本，合并成 9 片总语料
set -e
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/traceformer
for i in 0006 0007 0008; do
  echo "=== shard $i ==="
  $PY tools/ms_dataset.py get swift/chinese-c4 data/chinese-c4-$i-of-0096.jsonl.zst /root/autodl-tmp/wiki/c4_$i.jsonl.zst
  $PY tools/c4_extract.py /root/autodl-tmp/wiki/c4_$i.jsonl.zst --out /root/autodl-tmp/wiki/c4_$i.txt --max-mb 300
done
cat /root/autodl-tmp/wiki/c4_6.txt /root/autodl-tmp/wiki/c4_0006.txt /root/autodl-tmp/wiki/c4_0007.txt /root/autodl-tmp/wiki/c4_0008.txt > /root/autodl-tmp/wiki/c4_9.txt
ls -lh /root/autodl-tmp/wiki/c4_9.txt
echo PREP9_DONE
