#!/bin/bash
# 诊断：标准 Transformer 是不是"序列一长就变差"？
# 如果是，说明长序列路径有 bug（位置编码/掩码），而不是 Traceformer 强
set -u
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/traceformer || exit 1

for SEQ in 512 1024 2048; do
  echo ""
  echo "########## seq=$SEQ  (std vs trace, seg=512, 500 steps) ##########"
  $PY -u tools/p2_scaled.py --steps 500 --eval-every 250 --batch 16 --seq $SEQ --seg 512 \
      --d-model 768 --n-layers 16 --n-heads 12 --max-mb 80 --kinds std trace 2>&1 \
    | grep -E "step|标准|Trace|OOM" || echo RUN_FAILED
done
