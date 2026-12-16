#!/usr/bin/env bash
set -euo pipefail
BASE="${1:-/workspace/avito}"
DEV="${2:-cuda}"
PY="${PY:-python3}"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"

mkdir -p "$BASE/v80/outputs/foundation_v2_512" "$BASE/v80/outputs/behav_metric_256"

echo "=== [POD2 WAVE 2A-1] Pretrain Foundation-584M-v2 (6L d=512 RoPE on ALL 591M train+val+test histories!) ==="
$PY -u "$BASE/tools/v060/pretrain_584m_rope.py" \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --out "$BASE/v80/outputs/foundation_v2_512" \
  --d-model 512 --n-heads 8 --n-layers 6 \
  --epochs 2.0 --batch-size 384 --lr 1.2e-3 --seed 2027 --device "$DEV"

echo "=== [POD2 WAVE 2A-2] Train BehavMetric-256 (d_hid=512, d_out=256, Dual Global + Intra-Cat InfoNCE!) ==="
$PY -u "$BASE/tools/v060/train_collab_item2vec_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --output "$BASE/v80/outputs/behav_metric_256" \
  --d-hid 512 --d-out 256 --steps 10000 --batch-size 8192 --seed 801 --device "$DEV"

echo "=== [POD2 WAVE 2A COMPLETE! Ready for OneTrans-v2 FULL + POPLIGHT across BOTH pods!] ==="
