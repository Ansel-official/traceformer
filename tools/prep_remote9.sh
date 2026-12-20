#!/bin/bash
# 在远程拉 9 个 C4 分片并抽成纯文本（c4_9.txt ≈ 693M tokens）
set -e
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/traceformer
mkdir -p /root/autodl-tmp/wiki
for i in 0000 0001 0002 0003 0004 0005 0006 0007 0008; do
  echo "=== shard $i ==="
  $PY tools/ms_dataset.py get swift/chinese-c4 data/chinese-c4-$i-of-0096.jsonl.zst /root/autodl-tmp/wiki/c4_$i.jsonl.zst
  $PY tools/c4_extract.py /root/autodl-tmp/wiki/c4_$i.jsonl.zst --out /root/autodl-tmp/wiki/c4_$i.txt --max-mb 300
done
cat /root/autodl-tmp/wiki/c4_0000.txt /root/autodl-tmp/wiki/c4_0001.txt /root/autodl-tmp/wiki/c4_0002.txt \
    /root/autodl-tmp/wiki/c4_0003.txt /root/autodl-tmp/wiki/c4_0004.txt /root/autodl-tmp/wiki/c4_0005.txt \
    /root/autodl-tmp/wiki/c4_0006.txt /root/autodl-tmp/wiki/c4_0007.txt /root/autodl-tmp/wiki/c4_0008.txt \
    > /root/autodl-tmp/wiki/c4_9.txt
ls -lh /root/autodl-tmp/wiki/c4_9.txt
echo PREP9_DONE
