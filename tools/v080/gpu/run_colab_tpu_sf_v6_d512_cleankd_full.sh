#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

echo "=== [COLAB TPU V5E1 #1 ROUND-2] JAX-SlateFormer-v6-d512-CleanKD FULL (d=512 6L K=256 + 2xC2H + POS Aux + CleanKD tw=0.40!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_jax_slateformer_v6_tpu.py" \
  --output "$BASE/v80/outputs/jax_sf_v6_d512_cleankd_full" \
  --view full_g16 \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher-path "$BASE/v80/gen12_clean_super_teacher_fp16.npy" \
  --teacher-w 0.55 --teacher-temp 1.05 \
  --pos-w-start 0.50 --pos-w-end 0.10 \
  --st-drop-p 0.22 \
  --d 512 --heads 8 --cand-layers 6 --hist-layers 2 \
  --lambda-w 0.10 --epochs 5.0 --lr-muon 1.5e-3 --lr-adam 7.5e-4 \
  --eval-every 3500 --seed 6801

echo "=== JAX-SF-v6-d512-CleanKD FULL COMPLETE! ==="
date -u
