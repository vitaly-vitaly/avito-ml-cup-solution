#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

echo "=== [COLAB TPU V5E1 1/3] JAX-SlateFormer-v4 FULL (Exact 100-col MT23+PLR+g16, FIXED NorMuon, GA=4, K=128 Hist, 100% Pure Scroll-MLE v2 + 0.15 LambdaNDCG, 5.0ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_jax_slateformer_v3_tpu.py" \
  --output "$BASE/v80/outputs/jax_sf_v4_full_ndcg15" \
  --view full_g16 \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --st-drop-p 0.25 \
  --d 384 --heads 8 --cand-layers 4 --hist-layers 2 \
  --lambda-w 0.15 --epochs 5.0 --lr-muon 1.6e-3 --lr-adam 8e-4 \
  --eval-every 4000 --seed 5601

echo "=== [COLAB TPU V5E1 2/3] JAX-SlateFormer-v4 POPLIGHT (Lag-Proof Private Shield, Exact 100-col+PLR, FIXED NorMuon, GA=4, K=128 Hist, 100% Pure Scroll-MLE v2, 5.0ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_jax_slateformer_v3_tpu.py" \
  --output "$BASE/v80/outputs/jax_sf_v4_pop_ndcg15" \
  --view poplight \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --d 384 --heads 8 --cand-layers 4 --hist-layers 2 \
  --lambda-w 0.15 --epochs 5.0 --lr-muon 1.6e-3 --lr-adam 8e-4 \
  --eval-every 4000 --seed 5602

echo "=== [COLAB TPU V5E1 3/3] JAX-SlateFormer-v4 FULL PURE-QSM (d=384, 4L, K=128 Hist, lambda-w=0.0, 5.0ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_jax_slateformer_v3_tpu.py" \
  --output "$BASE/v80/outputs/jax_sf_v4_full_qsm" \
  --view full_g16 \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --st-drop-p 0.25 \
  --d 384 --heads 8 --cand-layers 4 --hist-layers 2 \
  --lambda-w 0.0 --epochs 5.0 --lr-muon 1.6e-3 --lr-adam 8e-4 \
  --eval-every 4000 --seed 5603

echo "=== ALL 3 JAX-SLATEFORMER-V4 TPU RUNS COMPLETE! ==="
date -u
