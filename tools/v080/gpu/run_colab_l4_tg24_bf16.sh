#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$BASE"

echo "=== [COLAB L4-24GB bf16 1/2] TransGraph-Net v2.4 Exact-Null + Scroll-MLE v2 + BehavMetric-256 (3 seeds, bf16!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_transgraph_v23_gpu.py" \
  --tg-dir "$BASE/v70/transgraph_v1" \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --prior-val "$BASE/v80/stage2_anchors/val_v080_gen11_fullval_solo_nocp.npy" \
  --prior-test "$BASE/v80/stage2_anchors/test_v080_gen11_fullval_solo_nocp.npy" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --scroll-pos "$BASE/v80/train_292k_pos.npy" \
  --scroll-alpha 0.85 \
  --out "$BASE/v80/outputs/tgv24_l4_scrollmle_r2" \
  --d-seq 128 --d-model 256 --n-layers 4 --n-heads 8 \
  --epochs 6 --lr 1.0e-3 --fr-reg 0.06 --seeds 901,902,903 \
  --max-cand 16384 --max-feeds 128

echo "=== [COLAB L4-24GB bf16 2/2] TransGraph-Net v2.4 Deeper 5L + Sharp-Prior Standard (2 seeds, bf16!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_transgraph_v23_gpu.py" \
  --tg-dir "$BASE/v70/transgraph_v1" \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --scroll-pos "$BASE/v80/train_292k_pos.npy" \
  --scroll-alpha 0.85 \
  --out "$BASE/v80/outputs/tgv24_l4_scrollmle_std" \
  --d-seq 128 --d-model 256 --n-layers 5 --n-heads 8 \
  --epochs 6 --lr 9.0e-4 --fr-reg 0.08 --seeds 911,912 \
  --max-cand 16384 --max-feeds 128

echo "=== ALL COLAB L4-24GB TRANSGRAPH V2.4 BF16 RUNS COMPLETE! ==="
date -u
