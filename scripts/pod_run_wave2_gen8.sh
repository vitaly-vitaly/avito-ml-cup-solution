#!/usr/bin/env bash
# Gen-8 Wave-2 Super-Scaling on RTX 6000 Ada 48GB (runs AFTER NI1/NI2/NI3 finish!):
#   0. Build Clean Zero-Val-Label Gen-7 Ensemble Teacher: 0.34*MT18 + 0.33*NI1 + 0.33*NI3 (~12m)
#   1. NI4_full_luo_g16_next2_d320: BRAND-NEW full_luo_g16 view + d=320 + 3L causal history + cr=3 + TabM-K12
#      + Multi-Horizon (t+1 & t+2..4) Contrastive InfoNCE + Gen-7 Ensemble Teacher (6.0 ep) + Classic 5-fold gk26 FT!
#   2. NI5_poplight_next2_d320_fm: 100% LAG-PROOF Private Day 3-4 Super-Model (poplight + d=320 + 3L causal history
#      + cr=3 + TabM-K12 + Multi-Horizon InfoNCE + Gen-7 Teacher + Live Cross-View NI1 FM-KD 0.25, 6.0 ep) + 5-fold gk26 FT!
set -euo pipefail
cd /workspace/avito
export PYTHONPATH=/workspace/avito
export OPENBLAS_NUM_THREADS=4

OUT=/workspace/avito/runs/gen7
TEACHER_G7=/workspace/avito/hivaze_feats/train/clean_gen7_mt18_ni1_ni3_fp16.npy
LIVE_NI1=${OUT}/NI1_full_g16_next/last.pt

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
echo "=== [W2.0] Building Zero-Val-Label Gen-7 Teacher (MT18 + NI1 + NI3) ==="
echo "================================================================"
if [ ! -f "${TEACHER_G7}" ]; then
  python3 -u -m tools.score_train_teacher_gpu \
    --ckpts "${OUT}/NI1_full_g16_next/last.pt" "${OUT}/NI3_full_g16_next_deep/last.pt" \
    --base-teacher /workspace/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy \
    --base-weight 0.34 \
    --out "${TEACHER_G7}" \
    > "${OUT}/score_gen7_teacher.log" 2>&1
  tail -n 10 "${OUT}/score_gen7_teacher.log"
fi

echo "================================================================"
echo "=== [W2.1] Ensuring luo5.npy exists for full_luo_g16 view ==="
echo "================================================================"
if [ ! -f "/workspace/avito/hivaze_feats/train/luo5.npy" ]; then
  python3 -u -m tools.build_hivaze_feats --only luo --threads 16 > "${OUT}/build_luo.log" 2>&1
  tail -n 10 "${OUT}/build_luo.log"
fi

echo "================================================================"
echo "=== [FLAGSHIP 4] NI4_full_luo_g16_next2_d320 (full_luo_g16, d=320, hL=3, cr=3, K=12, Multi-Horizon, Gen7 Teacher) ==="
echo "================================================================"
python3 -u -m avito.nextitem_ranker \
  --view full_luo_g16 \
  --d-model 320 --n-heads 8 --n-history-layers 3 --n-cross 3 --n-blocks 3 --tabm-k 12 \
  --dropout 0.12 --st-drop 0.25 --epochs 5.5 --warmup-steps 2000 --cooldown-frac 0.20 \
  --max-cand 24576 --max-feeds 384 --lr 1.8e-3 --normuon 1 \
  --teacher "${TEACHER_G7}" --teacher-weight 0.50 \
  --next-w 0.22 --multi-horizon 1 --fm-prob 0.0 \
  --eval-every 6000 --seed 8004 --storage gpu \
  --output "${OUT}/NI4_full_luo_g16_next2_d320" \
  > "${OUT}/NI4_full_luo_g16_next2_d320.log" 2>&1
tail -n 10 "${OUT}/NI4_full_luo_g16_next2_d320.log"
run_ft "NI4_full_luo_g16_next2_d320" "${OUT}/NI4_full_luo_g16_next2_d320/last.pt"

echo "================================================================"
echo "=== [FLAGSHIP 5] NI5_poplight_next2_d320 (100% LAG-PROOF! d=320, hL=3, cr=3, K=12, Multi-Horizon, Gen7 Teacher, PURE full-feed fm=0.0!) ==="
echo "================================================================"
python3 -u -m avito.nextitem_ranker \
  --view poplight \
  --d-model 320 --n-heads 8 --n-history-layers 3 --n-cross 3 --n-blocks 3 --tabm-k 12 \
  --dropout 0.12 --st-drop 0.30 --epochs 5.5 --warmup-steps 2000 --cooldown-frac 0.20 \
  --max-cand 24576 --max-feeds 384 --lr 1.8e-3 --normuon 1 \
  --teacher "${TEACHER_G7}" --teacher-weight 0.50 \
  --next-w 0.22 --multi-horizon 1 --fm-prob 0.0 \
  --eval-every 6000 --seed 8005 --storage gpu \
  --output "${OUT}/NI5_poplight_next2_d320" \
  > "${OUT}/NI5_poplight_next2_d320.log" 2>&1
tail -n 10 "${OUT}/NI5_poplight_next2_d320.log"
run_ft "NI5_poplight_next2_d320" "${OUT}/NI5_poplight_next2_d320/last.pt"

echo "=== GEN-8 WAVE-2 COMPLETE! ==="
