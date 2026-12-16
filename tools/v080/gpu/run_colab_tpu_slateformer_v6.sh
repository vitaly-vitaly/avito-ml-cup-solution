#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

echo "=== [COLAB TPU V5E1 v6 1/2] JAX-SlateFormer-v6 FULL (K=256 Hist + 2x Interleaved C2H/C2C + Prod-Order POS Aux Head 0.50->0.10 + 100% Pure Scroll-MLE v2 + 0.10 LambdaNDCG, 5.0ep + Full 246.7M Train Score!) ==="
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

echo "=== [COLAB TPU V5E1 v6 2/2] JAX-SlateFormer-v6 POPLIGHT (Lag-Proof Private Shield, K=256 Hist + 2x C2H + POS Aux Head 0.50->0.10 + 100% Pure Scroll-MLE v2, 5.0ep + Full 246.7M Train Score!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_jax_slateformer_v6_tpu.py" \
  --output "$BASE/v80/outputs/jax_sf_v6_pop_posaux" \
  --view poplight \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --pos-w-start 0.50 --pos-w-end 0.10 \
  --st-drop-p 0.08 \
  --d 384 --heads 8 --cand-layers 4 --hist-layers 2 \
  --lambda-w 0.10 --epochs 4.2 --lr-muon 1.8e-3 --lr-adam 9e-4 \
  --eval-every 3500 --seed 6702 \
  --predict-train-out "$BASE/v80/outputs/jax_sf_v6_pop_posaux/train_pred_fp16.npy"

echo "=== ALL JAX-SLATEFORMER-V6 ROUND-1 TPU RUNS COMPLETE! ==="
date -u
