#!/bin/bash
# 4090 连续作业链：等当前 150M 训练完 → 再下 6 片 C4 → 合并成 9 片 → 续训 15000 步
set -e
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/traceformer

echo "=== chain start $(date) ==="
while pgrep -f "train_bpe.py" > /dev/null 2>&1; do sleep 20; done
echo "=== stage1 (30000 steps) done $(date) ==="

for i in 0003 0004 0005 0006 0007 0008; do
  echo "--- shard $i ---"
  $PY tools/ms_dataset.py get swift/chinese-c4 data/chinese-c4-$i-of-0096.jsonl.zst /root/autodl-tmp/wiki/c4_$i.jsonl.zst
  $PY tools/c4_extract.py /root/autodl-tmp/wiki/c4_$i.jsonl.zst --out /root/autodl-tmp/wiki/c4_$i.txt --max-mb 300
done

cat /root/autodl-tmp/wiki/c4_0003.txt /root/autodl-tmp/wiki/c4_0004.txt \
    /root/autodl-tmp/wiki/c4_0005.txt /root/autodl-tmp/wiki/c4_0006.txt \
    /root/autodl-tmp/wiki/c4_0007.txt /root/autodl-tmp/wiki/c4_0008.txt > /root/autodl-tmp/wiki/c4_345678.txt
cat /root/autodl-tmp/wiki/c4_all.txt /root/autodl-tmp/wiki/c4_345678.txt > /root/autodl-tmp/wiki/c4_9.txt
ls -lh /root/autodl-tmp/wiki/c4_9.txt
echo "=== data ready $(date) ==="

$PY -u tools/train_bpe.py --steps 15000 --eval-every 1000 --d-model 768 --n-layers 12 \
  --batch 16 --lr 1e-4 --sched constant \
  --corpus-file /root/autodl-tmp/wiki/c4_9.txt \
  --resume checkpoints/grid_150m_4090.pt \
  --device cuda --tag grid_150m_4090_b > /root/autodl-tmp/train4090b.log 2>&1
echo "=== stage2 done $(date) ==="
