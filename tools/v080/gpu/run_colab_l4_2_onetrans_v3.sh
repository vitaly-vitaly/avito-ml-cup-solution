#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

SCROLL_NPZ="$BASE/v80/exact_scroll_mle_v2.npz"

for sp in val test; do
  d="$BASE/data_ext/hfeat/$sp"
  [ -f "$d/ctx21_f32.npy" ] && [ ! -f "$d/ctx21.npy" ] && ln -sf "$d/ctx21_f32.npy" "$d/ctx21.npy"
  [ -f "$d/covis3_f32.npy" ] && [ ! -f "$d/covis3.npy" ] && ln -sf "$d/covis3_f32.npy" "$d/covis3.npy"
done

if [ ! -f "$BASE/data_ext/hfeat/train/ctx21.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/covis3.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/xp_imp_c50.npy" ]; then
  echo "=== [COLAB L4 #2 STEP 0] Building train/{ctx21,covis3,xp_imp_c50}.npy via OpenMP C++ ==="
  date -u
  rm -f "$BASE/tools/lib_hivaze_feats.so"
  python3 -u "$BASE/tools/build_hivaze_feats.py" \
    --nn-dir "$BASE/artifacts/nn" \
    --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" \
    --out-dir "$BASE/data_ext/hfeat" \
    --only ctx,xp,covis --splits train --threads "$(nproc)"
fi

echo "=== [COLAB L4 #2 STEP 1/3] S1_GPU1M 100% Pure Scroll-MLE v2 GBDTs (500k feeds, Full + Pop, CB GPU d=8 + XGB CUDA d=8!) ==="
date -u
python3 -c "import catboost" 2>/dev/null || pip install -q catboost
python3 -u "$BASE/tools/v080/gpu/train_s1_gbdt_1m_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" --g16-dir "$BASE/data_ext/global16" \
  --scroll-table "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 \
  --out-dir "$BASE/v80/outputs/s1_gbdt_1m_purescroll_full" --n-tr-feeds 400000 --n-es-feeds 35000 \
  --alpha-kd 0.0 --tag S1_GPU1M_PureScroll_Full

python3 -u "$BASE/tools/v080/gpu/train_s1_gbdt_1m_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" --g16-dir "$BASE/data_ext/global16" \
  --scroll-table "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 \
  --out-dir "$BASE/v80/outputs/s1_gbdt_1m_purescroll_pop" --n-tr-feeds 400000 --n-es-feeds 35000 \
  --alpha-kd 0.0 --poplight --tag S1_GPU1M_PureScroll_Pop

echo "=== [COLAB L4 #2 STEP 2/3] OneTrans-v3 FULL (100% Pure Scroll-MLE v2, d=256 L_uni=3 3.5ep -> ~4.5h on L4, zero ep5 overfit!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_onetrans_v2_gpu.py" \
  --output "$BASE/v80/outputs/onetrans_v3_full_scrollmle" \
  --view full_g16 \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --f32-dir "$BASE/data_ext/f32" \
  --g16-dir "$BASE/data_ext/global16" \
  --foundation-ckpt "$BASE/v80/outputs/foundation_v2_512/foundation_best.pt" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --scroll-npz "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 \
  --teacher-weight 0.0 --fm-prob 0.15 --dup-w 0.15 --next-w 0.08 \
  --d-model 256 --n-heads 8 --n-cross 2 --n-unified 3 --max-hist-uni 48 --tabm-k 8 \
  --epochs 3.5 --warmup-steps 600 --cooldown-frac 0.28 \
  --max-cand 24576 --max-feeds 384 --lr 1.8e-3 --found-lr-mult 0.25 \
  --eval-every 3500 --seed 7101 --storage cpu

echo "=== [COLAB L4 #2 STEP 3/3] OneTrans-v3 POPLIGHT (100% Pure Scroll-MLE v2 Lag-Proof Private Shield, d=256 L_uni=3 3.5ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_onetrans_v2_gpu.py" \
  --output "$BASE/v80/outputs/onetrans_v3_pop_scrollmle" \
  --view poplight \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --f32-dir "$BASE/data_ext/f32" \
  --foundation-ckpt "$BASE/v80/outputs/foundation_v2_512/foundation_best.pt" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --scroll-npz "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 \
  --teacher-weight 0.0 --fm-prob 0.15 --dup-w 0.15 --next-w 0.08 \
  --d-model 256 --n-heads 8 --n-cross 2 --n-unified 3 --max-hist-uni 48 --tabm-k 8 \
  --epochs 3.5 --warmup-steps 600 --cooldown-frac 0.28 \
  --max-cand 24576 --max-feeds 384 --lr 1.8e-3 --found-lr-mult 0.25 \
  --eval-every 3500 --seed 7102 --storage cpu

echo "=== ALL COLAB L4 #2 S1_GPU1M + ONETRANS-V3 PURE SCROLL-MLE RUNS COMPLETE! ==="
date -u
