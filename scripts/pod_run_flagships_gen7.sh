#!/usr/bin/env bash
# Gen-7 Flagship Training + Classic 5-Fold gk26 (seed42-folds) Fine-Tuning on RTX 6000 Ada 48GB!
# Driven by our controlled 3-arm pilot proof:
#   - P1_next (+463M Causal Next-New-Item InfoNCE): -0.00212 QSM & lowest v049 corr (0.9712)
#   - P2_next_fm (+Clean Live-Teacher FM-KD): +0.00213 late & +0.00087 c40 (ideal for lag-proof poplight!)
set -euo pipefail
cd /workspace/avito
export PYTHONPATH=/workspace/avito
export OPENBLAS_NUM_THREADS=4

TEACHER=/workspace/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy
LIVE_CKPT=/workspace/avito/ckpts/MT18_last.pt
OUT=/workspace/avito/runs/gen7

run_ft() {
  local NAME=$1
  local CKPT=$2
  echo "=== [FT] Classic 5-fold gk26 (seed42-folds) Fine-Tune for ${NAME} ==="
  python3 -u -m tools.finetune_muon_tabr \
    --ckpt "${CKPT}" \
    --output "${OUT}/FT_${NAME}" \
    --seed42-folds \
    --folds 5 --seeds 3 --epochs 4 --lr 5e-5 --extras-mult 10.0 \
    > "${OUT}/FT_${NAME}.log" 2>&1
  tail -n 12 "${OUT}/FT_${NAME}.log"
}

echo "================================================================"
echo "=== [FLAGSHIP 1] NI1_full_g16_next (7.5 ep, d=256 3L TabM-K8, next_w=0.15) ==="
echo "================================================================"
python3 -u -m avito.nextitem_ranker \
  --view full_g16 \
  --d-model 256 --n-heads 8 --n-history-layers 2 --n-cross 2 --n-blocks 3 --tabm-k 8 \
  --st-drop 0.25 --epochs 7.5 --warmup-steps 2000 --cooldown-frac 0.20 \
  --max-cand 32768 --max-feeds 512 --lr 2e-3 --normuon 1 \
  --teacher "${TEACHER}" --teacher-weight 0.50 \
  --next-w 0.15 --fm-prob 0.0 \
  --eval-every 6000 --seed 7001 --storage gpu \
  --output "${OUT}/NI1_full_g16_next" \
  > "${OUT}/NI1_full_g16_next.log" 2>&1
tail -n 10 "${OUT}/NI1_full_g16_next.log"
run_ft "NI1_full_g16_next" "${OUT}/NI1_full_g16_next/last.pt"

echo "================================================================"
echo "=== [FLAGSHIP 2] NI2_poplight_next_fm (100% LAG-PROOF! 7.5 ep, d=256 3L, next_w=0.20, Cross-View FM-KD 0.25) ==="
echo "================================================================"
python3 -u -m avito.nextitem_ranker \
  --view poplight \
  --d-model 256 --n-heads 8 --n-history-layers 2 --n-cross 2 --n-blocks 3 --tabm-k 8 \
  --st-drop 0.30 --epochs 7.5 --warmup-steps 2000 --cooldown-frac 0.20 \
  --max-cand 32768 --max-feeds 512 --lr 2e-3 --normuon 1 \
  --teacher "${TEACHER}" --teacher-weight 0.50 \
  --next-w 0.20 --fm-prob 0.25 --live-teacher-ckpt "${LIVE_CKPT}" \
  --eval-every 6000 --seed 7002 --storage gpu \
  --output "${OUT}/NI2_poplight_next_fm" \
  > "${OUT}/NI2_poplight_next_fm.log" 2>&1
tail -n 10 "${OUT}/NI2_poplight_next_fm.log"
run_ft "NI2_poplight_next_fm" "${OUT}/NI2_poplight_next_fm/last.pt"

echo "================================================================"
echo "=== [FLAGSHIP 3] NI3_full_g16_next_deep (7.0 ep, d=256 3L n_cross=3 TabM-K12, next_w=0.20) ==="
echo "================================================================"
python3 -u -m avito.nextitem_ranker \
  --view full_g16 \
  --d-model 256 --n-heads 8 --n-history-layers 2 --n-cross 3 --n-blocks 3 --tabm-k 12 \
  --dropout 0.12 --st-drop 0.25 --epochs 7.0 --warmup-steps 2000 --cooldown-frac 0.20 \
  --max-cand 32768 --max-feeds 512 --lr 2e-3 --normuon 1 \
  --teacher "${TEACHER}" --teacher-weight 0.50 \
  --next-w 0.20 --fm-prob 0.0 \
  --eval-every 6000 --seed 7003 --storage gpu \
  --output "${OUT}/NI3_full_g16_next_deep" \
  > "${OUT}/NI3_full_g16_next_deep.log" 2>&1
tail -n 10 "${OUT}/NI3_full_g16_next_deep.log"
run_ft "NI3_full_g16_next_deep" "${OUT}/NI3_full_g16_next_deep/last.pt"

echo "=== GEN-7 FLAGSHIP SCORECARD ==="
python3 -u -m tools.audit_gen7_pilot --dirs \
  "${OUT}/NI1_full_g16_next" \
  "${OUT}/NI2_poplight_next_fm" \
  "${OUT}/NI3_full_g16_next_deep"
echo "ALL 3 GEN-7 FLAGSHIPS + 5-FOLD FT COMPLETE!"
