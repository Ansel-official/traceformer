#!/bin/bash
# RTX 6000D 实验矩阵 v2：bf16 + 大模型 + 8K 上下文
set -u
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/traceformer || exit 1

echo "=== start $(date) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

run() {
  local SEQ=$1 B=$2 STEPS=$3 TAG=$4
  echo ""
  echo "########## $TAG  seq=$SEQ batch=$B steps=$STEPS ##########"
  $PY tools/p2_scaled.py \
      --steps $STEPS --eval-every 100 --batch $B --seq $SEQ --seg 512 \
      --d-model 768 --n-layers 16 --n-heads 12 --max-mb 80 --kinds std trace 2>&1 \
    | grep -E "语料|模型|step|标准|Trace|OOM|Error" || echo "RUN FAILED"
}

run 8192 8 600 "A-8K"
run 4096 16 600 "B-4K"

echo ""
echo "=== done $(date) ==="
