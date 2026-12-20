#!/bin/bash
# 关键实验：把 L1 窗口压到 128（seq=2048 → 16 段），逼模型必须靠记忆跨段取信息。
# 对比"记忆 ON" vs "记忆 OFF"，看记忆到底有没有用。
set -u
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/traceformer || exit 1

echo "===== 记忆 ON  (seq=2048, seg=128) ====="
$PY -u tools/p2_scaled.py --steps 1200 --eval-every 200 --batch 16 --seq 2048 --seg 128 \
    --d-model 768 --n-layers 16 --n-heads 12 --max-mb 80 --kinds trace 2>&1 \
  | grep -E "step|Trace" || echo FAIL_ON

echo ""
echo "===== 记忆 OFF (seq=2048, seg=128) ====="
$PY -u tools/p2_scaled.py --steps 1200 --eval-every 200 --batch 16 --seq 2048 --seg 128 \
    --d-model 768 --n-layers 16 --n-heads 12 --max-mb 80 --kinds trace --no-memory 2>&1 \
  | grep -E "step|Trace" || echo FAIL_OFF
