#!/usr/bin/env bash
# =============================================================================
# COLAB TPU V5E1 #1 (`avito_tpu_full`): `JAX-SlateFormer-v7-d512-Omega FULL`
# BREAKTHROUGH PIVOT:
#   - ZERO Scroll-MLE over-debiasing (`--scroll-alpha 0.0`, exact MT20 winning domain-mix!)
#   - 5-Arch Zero-Val-Leak `gen11_super_teacher_fp16.npy` (`0.4025+` vs old `0.3979` teacher!)
#   - `d=512, 6L, K=256, 2xC2H, POS Aux, 5.0ep` (~5h on free TPU V5E1!)
# =============================================================================
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

echo "=== [COLAB TPU V5E1 #1 OMEGA] JAX-SlateFormer-v7-d512-Omega FULL (scroll_alpha=0.0, gen11 0.4025+ teacher!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_jax_slateformer_v6_tpu.py" \
  --output "$BASE/v80/outputs/jax_sf_v7_d512_omega_full" \
  --view full_g16 \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --scroll-alpha 0.0 \
  --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher-path "$BASE/v80/gen11_super_teacher_fp16.npy" \
  --teacher-w 0.60 --teacher-temp 1.02 \
  --pos-w-start 0.50 --pos-w-end 0.10 \
  --st-drop-p 0.22 \
  --d 512 --heads 8 --cand-layers 6 --hist-layers 2 \
  --lambda-w 0.10 --epochs 5.0 --lr-muon 1.5e-3 --lr-adam 7.5e-4 \
  --eval-every 3500 --seed 7901

echo "=== JAX-SF-v7-d512-Omega FULL COMPLETE! ==="
date -u
