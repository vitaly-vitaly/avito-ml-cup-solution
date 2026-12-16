#!/usr/bin/env bash
# =============================================================================
# WAVE-2 GPU BREAKTHROUGH CAMPAIGN: EXACT `Scroll-MLE v2` (`0.85 * beta_mle[raw_pos]`)
# Estimated runtime on one L40S 48GB is 9.5 hours.
# =============================================================================
set -euo pipefail
export BASE="${1:-/workspace/avito}"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

SCROLL_NPZ="$BASE/v80/exact_scroll_mle_v2.npz"
TEACHER="$BASE/v80/outputs/gen11_super_teacher_fp16.npy"

# Step 0: Auto-build train/{ctx21,covis3,xp_imp_c50}.npy natively via OpenMP C++ (~3 min)
if [ ! -f "$BASE/data_ext/hfeat/train/ctx21.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/covis3.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/xp_imp_c50.npy" ]; then
  echo "=== [WAVE-2 STEP 0] Building train/{ctx21,covis3,xp_imp_c50}.npy via OpenMP C++ ==="
  date -u
  rm -f "$BASE/tools/lib_hivaze_feats.so"
  python3 -u "$BASE/tools/build_hivaze_feats.py" \
    --nn-dir "$BASE/artifacts/nn" \
    --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" \
    --out-dir "$BASE/data_ext/hfeat" \
    --only ctx,xp,covis --splits train --threads "$(nproc)"
fi

echo "=== [WAVE-2 STEP 1/6] NI2-v512-Full Scroll-MLE v2 WSD Re-Cooldown (+2.0ep -> 5.0 total ep, raw_pos, ALL feeds!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/nextitem_v25_resume_gpu.py" \
  --resume "$BASE/v80/outputs/ni2_v512_full/best_qsm.pt" \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --f32-dir "$BASE/data_ext/f32" \
  --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --b-exam "$SCROLL_NPZ" --exam-key beta_mle --exam-alpha 0.85 --exam-mode all --use-raw-pos \
  --teacher "$TEACHER" --teacher-weight 0.45 \
  --max-cand 28672 --max-feeds 448 --epochs 2.00 --warmup-steps 300 --cooldown-frac 0.30 \
  --lr 1.1e-3 --found-lr-mult 0.25 --eval-every 3500 --seed 4401 --storage cpu \
  --output "$BASE/v80/outputs/ni2_v512_full_scrollmle"

echo "=== [WAVE-2 STEP 2/6] NI2-v512-Pop Scroll-MLE v2 WSD Re-Cooldown (+2.0ep -> 4.5 total ep, raw_pos, ALL feeds!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/nextitem_v25_resume_gpu.py" \
  --resume "$BASE/v80/outputs/ni2_v512_pop/best_qsm.pt" \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --f32-dir "$BASE/data_ext/f32" \
  --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --b-exam "$SCROLL_NPZ" --exam-key beta_mle --exam-alpha 0.85 --exam-mode all --use-raw-pos \
  --teacher "$TEACHER" --teacher-weight 0.45 \
  --max-cand 28672 --max-feeds 448 --epochs 2.00 --warmup-steps 300 --cooldown-frac 0.30 \
  --lr 1.1e-3 --found-lr-mult 0.25 --eval-every 3500 --seed 4402 --storage cpu \
  --output "$BASE/v80/outputs/ni2_v512_pop_scrollmle"

echo "=== [WAVE-2 STEP 3/6] MT24_full_g16_ScrollMLE (MuonTabR-v3 d=256 3L TabM-K8 NorMuon, Split-Branch Scroll-MLE v2, 6.5ep!) ==="
date -u
python3 -u "$BASE/avito/muon_tabr_ranker.py" \
  --output "$BASE/v80/outputs/mt24_full_g16_scrollmle" \
  --view full_g16 --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher-path "$TEACHER" --teacher-weight 0.45 --teacher-temp 1.15 \
  --scroll-table "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 --scroll-mode all \
  --d 256 --heads 8 --blocks 3 --hist-layers 2 --use-knots 1 --tabm-k 8 \
  --edge-bias 1 --rich-feats 1 --cross-edge 1 --swiglu 1 --normuon 1 \
  --epochs 6.5 --lr 1.8e-3 --cooldown-frac 0.25 --explore-prob 0.03 \
  --max-candidates 28672 --max-feeds 448 --eval-every 4500 --storage cpu --use-mmap-split --seed 4411 --predict-test

echo "=== [WAVE-2 STEP 4/6] MT25_poplight_ScrollMLE (Lag-Proof Private Shield, Split-Branch Scroll-MLE v2, 6.5ep!) ==="
date -u
python3 -u "$BASE/avito/muon_tabr_ranker.py" \
  --output "$BASE/v80/outputs/mt25_poplight_scrollmle" \
  --view poplight --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher-path "$TEACHER" --teacher-weight 0.45 --teacher-temp 1.15 \
  --scroll-table "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 --scroll-mode all \
  --d 256 --heads 8 --blocks 3 --hist-layers 2 --use-knots 1 --tabm-k 8 \
  --edge-bias 1 --rich-feats 1 --cross-edge 1 --swiglu 1 --normuon 1 \
  --epochs 6.5 --lr 1.8e-3 --cooldown-frac 0.25 --explore-prob 0.03 \
  --max-candidates 28672 --max-feeds 448 --eval-every 4500 --storage cpu --use-mmap-split --seed 4412 --predict-test

echo "=== [WAVE-2 STEP 5/6] Million-Feed GPU GBDTs w/ Split-Branch Scroll-MLE v2 + Emb Sim (Full + Poplight!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_s1_gbdt_1m_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" --hfeat-dir "$BASE/data_ext/hfeat" --g16-dir "$BASE/data_ext/global16" \
  --teacher "$TEACHER" --scroll-table "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 \
  --out-dir "$BASE/v80/outputs/s1_gbdt_1m_scrollmle_full" --n-tr-feeds 800000 --n-es-feeds 50000 \
  --alpha-kd 0.35 --temp-kd 1.15 --tag S1_GPU1M_ScrollMLE_Full

python3 -u "$BASE/tools/v080/gpu/train_s1_gbdt_1m_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" --hfeat-dir "$BASE/data_ext/hfeat" \
  --teacher "$TEACHER" --scroll-table "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 \
  --out-dir "$BASE/v80/outputs/s1_gbdt_1m_scrollmle_pop" --n-tr-feeds 800000 --n-es-feeds 50000 \
  --alpha-kd 0.35 --temp-kd 1.15 --poplight --tag S1_GPU1M_ScrollMLE_Pop

echo "=== [WAVE-2 STEP 6/6] FT_reg_GOLD7 (--chrono-full-val, 3 seeds!) + LUPI v4 on ALL 4 New Scroll-MLE v2 Flagships! ==="
date -u
COMMON_FT=(
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition"
  --f32-dir "$BASE/data_ext/f32" --g16-old "$BASE/data_ext/global16" --g16-v3 "$BASE/v70/g16_v3_clean"
  --hfeat-dir "$BASE/data_ext/hfeat" --runs-v42 "$BASE/runs/v042"
  --v60-dir "$BASE/v60" --v70-dir "$BASE/v70" --fresh-dir "$BASE/v80/freshpack" --v80-out-dir "$BASE/v80/outputs"
  --kd-teacher "$BASE/v80/zero_val_leak_teacher_val_lupi.npy" --kd-w 0.25
  --epochs 3 --n-seeds 3 --lr 1.5e-5 --max-cand 20480 --max-feeds 224 --chrono-full-val
)
for PAIR in \
  "ni2_v512_full_scrollmle:$BASE/v80/outputs/ni2_v512_full_scrollmle/best_qsm.pt" \
  "ni2_v512_pop_scrollmle:$BASE/v80/outputs/ni2_v512_pop_scrollmle/best_qsm.pt" \
  "mt24_full_g16_scrollmle:$BASE/v80/outputs/mt24_full_g16_scrollmle/best_qsm.pt" \
  "mt25_poplight_scrollmle:$BASE/v80/outputs/mt25_poplight_scrollmle/best_qsm.pt" \
  "mt17:$BASE/ckpts/mt17.pt"
do
  NAME="${PAIR%%:*}"
  CKPT="${PAIR#*:}"
  if [ -f "$CKPT" ]; then
    echo "  [FT_reg_GOLD7] $NAME"
    python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
      --name "$NAME" --ckpt "$CKPT" \
      --out-dir "$BASE/v80/outputs/ftreg_gold6/ftreg_gold6_${NAME}" \
      "${COMMON_FT[@]}"
  fi
done

echo "=== [WAVE-2 STEP 7/7] LUPI v4 on New Scroll-MLE v2 Flagships + Orthogonal Families ==="
date -u
TEACHER_TEST="$BASE/v80/stage2_anchors/test_v080_gen11_final_hyb_solo.npy"
for PAIR in \
  "ni2_v512_full_scrollmle:$BASE/v80/outputs/ni2_v512_full_scrollmle/best_qsm.pt:931" \
  "ni2_v512_pop_scrollmle:$BASE/v80/outputs/ni2_v512_pop_scrollmle/best_qsm.pt:932" \
  "mt24_full_g16_scrollmle:$BASE/v80/outputs/mt24_full_g16_scrollmle/best_qsm.pt:933" \
  "mt25_poplight_scrollmle:$BASE/v80/outputs/mt25_poplight_scrollmle/best_qsm.pt:934" \
  "dcn_e60:$BASE/ckpts/dcn_e60.pt:921" \
  "slate_e52:$BASE/ckpts/slate_e52.pt:922"
do
  IFS=':' read -r NAME CKPT SEED <<< "$PAIR"
  if [ -f "$CKPT" ]; then
    echo "  [LUPI v4] $NAME"
    python3 -u "$BASE/tools/v060/train_lupi_v2_gpu.py" \
      --ckpt "$CKPT" --output "$BASE/v80/outputs/lupi4_${NAME}" --seed "$SEED" \
      --teacher-test "$TEACHER_TEST" --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
      --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
      --phi-npz "$BASE/runs/v042/f5_physics.npz" --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
      --test-epochs 1.8 --lr 2.5e-5 --l2sp-wd 1.0 --priv-boost 2.5 --max-cand 20480 --max-feeds 224
  fi
done

echo "=== [WAVE-2 SCROLL-MLE v2 GPU CAMPAIGN COMPLETE!] ==="
date -u
