#!/usr/bin/env bash
set -euo pipefail
BASE="${1:-/workspace/avito}"
DEV="${2:-cuda}"
PY="${PY:-python3}"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"

FOUND_V2="$BASE/v80/outputs/foundation_v2_512/foundation_best.pt"
BEHAV_V2="$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt"
TEACHER="$BASE/v80/outputs/gen11_super_teacher_fp16.npy"

mkdir -p "$BASE/v80/outputs/onetrans_v2_full" "$BASE/v80/outputs/s1_gbdt_1m_full" "$BASE/v80/outputs/s1_gbdt_1m_pop"

echo "=== [POD1 STEP 1] OneTrans-Unified v2 FULL (4.5ep, K_u=48, Foundation-v2 6L-512 + BehavMetric-256 + Gen-11 Super-Teacher!) ==="
$PY -u "$BASE/tools/v080/gpu/train_onetrans_v2_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --g16-dir "$BASE/data_ext/global16" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --b-exam-2d "$BASE/v70/b_exam_2d.npy" \
  --foundation-ckpt "$FOUND_V2" \
  --behav-ckpt "$BEHAV_V2" \
  --teacher "$TEACHER" --teacher-weight 0.55 \
  --output "$BASE/v80/outputs/onetrans_v2_full" \
  --view full_g16 --d-model 384 --n-heads 8 --n-unified 4 --max-hist-uni 48 --tabm-k 12 \
  --max-cand 24576 --max-feeds 384 --eval-every 4000 \
  --epochs 4.5 --lr 1.6e-3 --fm-prob 0.25 --dup-w 0.15 --seed 3101 --storage cpu --device "$DEV"

echo "=== [POD1 STEP 2] Wave-3A Million-Feed GPU GBDT FULL (800k feeds, Gen-11 Super-Teacher KD a=0.25!) ==="
$PY -u "$BASE/tools/v080/gpu/train_s1_gbdt_1m_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" \
  --f32-dir "$BASE/data_ext/f32" \
  --g16-dir "$BASE/data_ext/global16" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --teacher "$TEACHER" \
  --out-dir "$BASE/v80/outputs/s1_gbdt_1m_full" \
  --n-tr-feeds 800000 --n-es-feeds 50000 --alpha-kd 0.25 --temp-kd 1.0 --tag S1_GPU1M_Full

echo "=== [POD1 STEP 3] Wave-3A Million-Feed GPU GBDT POPLIGHT (800k feeds Lag-Proof Private Shield, a=0.25!) ==="
$PY -u "$BASE/tools/v080/gpu/train_s1_gbdt_1m_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" \
  --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --teacher "$TEACHER" \
  --out-dir "$BASE/v80/outputs/s1_gbdt_1m_pop" \
  --n-tr-feeds 800000 --n-es-feeds 50000 --alpha-kd 0.25 --temp-kd 1.0 --poplight --tag S1_GPU1M_Pop

echo "=== [POD1 OVERNIGHT PIPELINE COMPLETE!] ==="
