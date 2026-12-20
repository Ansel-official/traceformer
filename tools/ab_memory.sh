#!/bin/bash
# 决定性 A/B：都分段（seg=512），一个开着记忆，一个全程关掉记忆。
# 如果两者一样 → 记忆没贡献，之前的"优势"全来自分段本身。
set -u
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/traceformer || exit 1

echo "===== A: 分段 + 记忆 ON ====="
$PY -u tools/p2_scaled.py --steps 1500 --eval-every 250 --batch 16 --seq 2048 --seg 512 \
    --d-model 768 --n-layers 16 --n-heads 12 --max-mb 80 --kinds trace 2>&1 \
  | grep -E "step|Trace" || echo FAIL_A

echo ""
echo "===== B: 分段 + 记忆 OFF（纯滑动窗口） ====="
$PY -u tools/p2_scaled.py --steps 1500 --eval-every 250 --batch 16 --seq 2048 --seg 512 \
    --d-model 768 --n-layers 16 --n-heads 12 --max-mb 80 --kinds trace --no-memory 2>&1 \
  | grep -E "step|Trace" || echo FAIL_B

echo ""
echo "===== C: 标准全注意力（同参数量，同 1500 步） ====="
$PY -u tools/p2_scaled.py --steps 1500 --eval-every 250 --batch 16 --seq 2048 --seg 512 \
    --d-model 768 --n-layers 16 --n-heads 12 --max-mb 80 --kinds std 2>&1 \
  | grep -E "step|标准" || echo FAIL_C
