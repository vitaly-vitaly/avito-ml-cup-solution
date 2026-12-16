#!/usr/bin/env bash
# =============================================================================
# COLAB L4 #2 (`avito_gpu3`) ROUND-2 CLEAN-KD:
#   OneTrans-v4-CleanKD FULL + POPLIGHT (Foundation-584M-v2 + BehavMetric-256 +
#   Unified Multimodal Transformer + Exact Scroll-MLE v2 + CleanKD tw=0.55!)
#   Fixed `--max-cand 12288 --max-feeds 256` + expandable_segments -> ZERO CUDA OOM thrashing!
# =============================================================================
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

SCROLL_NPZ="$BASE/v80/exact_scroll_mle_v2.npz"
CLEAN_KD="$BASE/v80/gen12_clean_super_teacher_fp16.npy"

echo "=== [COLAB L4 #2 ROUND-2 1/2] OneTrans-v4-CleanKD FULL (tw=0.55, st_drop=0.22, max_cand=12288, 4.0ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_onetrans_v2_gpu.py" \
  --output "$BASE/v80/outputs/onetrans_v4_cleankd_full" \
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
  --teacher "$CLEAN_KD" --teacher-weight 0.55 --st-drop 0.22 \
  --fm-prob 0.15 --dup-w 0.15 --next-w 0.08 \
  --d-model 256 --n-heads 8 --n-cross 2 --n-unified 3 --max-hist-uni 48 --tabm-k 8 \
  --epochs 4.0 --warmup-steps 600 --cooldown-frac 0.25 \
  --max-cand 12288 --max-feeds 256 --lr 1.5e-3 --found-lr-mult 0.25 \
  --eval-every 5000 --seed 7201 --storage cpu

echo "=== [COLAB L4 #2 ROUND-2 2/2] OneTrans-v4-CleanKD POPLIGHT (tw=0.55, st_drop=0.22, max_cand=12288, 4.0ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_onetrans_v2_gpu.py" \
  --output "$BASE/v80/outputs/onetrans_v4_cleankd_pop" \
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
  --teacher "$CLEAN_KD" --teacher-weight 0.55 --st-drop 0.22 \
  --fm-prob 0.15 --dup-w 0.15 --next-w 0.08 \
  --d-model 256 --n-heads 8 --n-cross 2 --n-unified 3 --max-hist-uni 48 --tabm-k 8 \
  --epochs 4.0 --warmup-steps 600 --cooldown-frac 0.25 \
  --max-cand 12288 --max-feeds 256 --lr 1.5e-3 --found-lr-mult 0.25 \
  --eval-every 5000 --seed 7202 --storage cpu

echo "=== ALL COLAB L4 #2 ONETRANS-V4 CLEAN-KD RUNS COMPLETE! ==="
date -u
