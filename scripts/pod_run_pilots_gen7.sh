#!/usr/bin/env bash
# Controlled 3-arm Gen-7 NextItemCrossSetRanker ablation pilot (2.5 epochs each, identical seed=1701, d=256 3L full_g16).
set -euo pipefail
cd /workspace/avito
export PYTHONPATH=/workspace/avito
export OPENBLAS_NUM_THREADS=4

COMMON=(
  --view full_g16
  --d-model 256 --n-heads 8 --n-history-layers 2 --n-cross 2 --n-blocks 3 --tabm-k 8
  --st-drop 0.25 --epochs 2.5 --warmup-steps 1000 --cooldown-frac 0.25
  --max-cand 32768 --max-feeds 512 --lr 2e-3 --normuon 1
  --teacher /workspace/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.50
  --eval-every 4000 --seed 1701 --storage gpu
)

echo "=== [PILOT 0] Control (next_w=0.0, fm_prob=0.0) ==="
python3 -u -m avito.nextitem_ranker "${COMMON[@]}" \
  --next-w 0.0 --fm-prob 0.0 \
  --output /workspace/avito/runs/gen7/P0_ctrl

echo "=== [PILOT 1] + 463M-Event Causal Next-New-Item InfoNCE (next_w=0.15, fm_prob=0.0) ==="
python3 -u -m avito.nextitem_ranker "${COMMON[@]}" \
  --next-w 0.15 --fm-prob 0.0 \
  --output /workspace/avito/runs/gen7/P1_next

echo "=== [PILOT 2] + NextItem + Clean Live-Teacher FM-KD (next_w=0.15, fm_prob=0.35) ==="
python3 -u -m avito.nextitem_ranker "${COMMON[@]}" \
  --next-w 0.15 --fm-prob 0.35 --live-teacher-ckpt /workspace/avito/ckpts/MT18_last.pt \
  --output /workspace/avito/runs/gen7/P2_next_fm

echo "=== HEAD-TO-HEAD PILOT SCORECARD ==="
python3 -u -m tools.audit_gen7_pilot --dirs \
  /workspace/avito/runs/gen7/P0_ctrl \
  /workspace/avito/runs/gen7/P1_next \
  /workspace/avito/runs/gen7/P2_next_fm
