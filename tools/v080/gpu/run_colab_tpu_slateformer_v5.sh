#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

# Step 0: Build train/{ctx21,covis3,xp_imp_c50}.npy natively on 24 TPU-VM CPUs (~12 min!)
if [ ! -f "$BASE/data_ext/hfeat/train/ctx21.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/covis3.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/xp_imp_c50.npy" ]; then
  echo "=== [COLAB TPU V5E1 STEP 0] Building train/{ctx21,covis3,xp_imp_c50}.npy via OpenMP C++ (24 CPUs!) ==="
  date -u
  rm -f "$BASE/tools/lib_hivaze_feats.so"
  python3 -u "$BASE/tools/build_hivaze_feats.py" \
    --nn-dir "$BASE/artifacts/nn" \
    --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" \
    --out-dir "$BASE/data_ext/hfeat" \
    --only ctx,xp,covis --splits train --threads "$(nproc)"
fi

echo "=== [COLAB TPU V5E1 1/3] JAX-SlateFormer-v5 FULL (Exact 142-col MT23+hfeat+g16+PLR, Per-Col Std, NorMuon, GA=4, K=128 Hist, 100% Pure Scroll-MLE v2 + 0.15 LambdaNDCG, 5.0ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_jax_slateformer_v5_tpu.py" \
  --output "$BASE/v80/outputs/jax_sf_v5_full_ndcg15" \
  --view full_g16 \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --st-drop-p 0.25 \
  --d 384 --heads 8 --cand-layers 4 --hist-layers 2 \
  --lambda-w 0.15 --epochs 5.0 --lr-muon 1.8e-3 --lr-adam 9e-4 \
  --eval-every 4000 --seed 5701

echo "=== [COLAB TPU V5E1 2/3] JAX-SlateFormer-v5 POPLIGHT (Lag-Proof Private Shield, Exact 121-col MT23+hfeat+PLR, Per-Col Std, NorMuon, K=128 Hist, 100% Pure Scroll-MLE v2, 5.0ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_jax_slateformer_v5_tpu.py" \
  --output "$BASE/v80/outputs/jax_sf_v5_pop_ndcg15" \
  --view poplight \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --st-drop-p 0.25 \
  --d 384 --heads 8 --cand-layers 4 --hist-layers 2 \
  --lambda-w 0.15 --epochs 5.0 --lr-muon 1.8e-3 --lr-adam 9e-4 \
  --eval-every 4000 --seed 5702

echo "=== [COLAB TPU V5E1 3/3] JAX-SlateFormer-v5 FULL PURE-QSM (d=384, 4L, K=128 Hist, lambda-w=0.0, 5.0ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_jax_slateformer_v5_tpu.py" \
  --output "$BASE/v80/outputs/jax_sf_v5_full_qsm" \
  --view full_g16 \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --st-drop-p 0.25 \
  --d 384 --heads 8 --cand-layers 4 --hist-layers 2 \
  --lambda-w 0.0 --epochs 5.0 --lr-muon 1.8e-3 --lr-adam 9e-4 \
  --eval-every 4000 --seed 5703

echo "=== ALL 3 JAX-SLATEFORMER-V5 TPU RUNS COMPLETE! ==="
date -u
