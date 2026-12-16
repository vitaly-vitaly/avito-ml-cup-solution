#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

if [ ! -f "$BASE/data_ext/hfeat/train/ctx21.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/covis3.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/xp_imp_c50.npy" ]; then
  echo "=== [TPU FULL STEP 0] Building train/{ctx21,covis3,xp_imp_c50}.npy via OpenMP C++ ==="
  date -u
  rm -f "$BASE/tools/lib_hivaze_feats.so"
  python3 -u "$BASE/tools/build_hivaze_feats.py" \
    --nn-dir "$BASE/artifacts/nn" \
    --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" \
    --out-dir "$BASE/data_ext/hfeat" \
    --only ctx,xp,covis --splits train --threads "$(nproc)"
fi

echo "=== [COLAB TPU V5E1 #1] JAX-SlateFormer-v6 FULL (K=256 + 2x C2H + POS Aux 0.50->0.10 + Pure Scroll-MLE v2, 4.2ep + 246.7M Train Score!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_jax_slateformer_v6_tpu.py" \
  --output "$BASE/v80/outputs/jax_sf_v6_full_posaux" \
  --view full_g16 \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --pos-w-start 0.50 --pos-w-end 0.10 \
  --st-drop-p 0.08 \
  --d 384 --heads 8 --cand-layers 4 --hist-layers 2 \
  --lambda-w 0.10 --epochs 4.2 --lr-muon 1.8e-3 --lr-adam 9e-4 \
  --eval-every 3500 --seed 6701 \
  --predict-train-out "$BASE/v80/outputs/jax_sf_v6_full_posaux/train_pred_fp16.npy"

echo "=== JAX-SLATEFORMER-V6 FULL COMPLETE! ==="
date -u
