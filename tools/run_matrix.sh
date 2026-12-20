#!/bin/bash
# 在 RTX 6000D 上跑实验矩阵。断线也不停（nohup 由调用方负责）。
set -u
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/traceformer || exit 1

echo "=== start $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

for SEQ in 2048 4096 8192; do
  case $SEQ in
    2048) B=16 ;;
    4096) B=8 ;;
    8192) B=4 ;;
  esac
  for KIND in std trace; do
    echo ""
    echo "########## seq=$SEQ batch=$B kind=$KIND ##########"
    $PY tools/p2_scaled.py \
        --steps 1200 --eval-every 200 --batch $B --seq $SEQ --seg 512 \
        --d-model 512 --n-layers 12 --n-heads 8 --max-mb 80 --kinds $KIND 2>&1 \
      | grep -E "语料|模型|step|标准|Trace|OOM|Error|error" || echo "RUN FAILED"
  done
done

echo ""
echo "=== done $(date) ==="
