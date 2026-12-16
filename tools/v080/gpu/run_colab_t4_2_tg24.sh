#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$BASE"

echo "=== [COLAB T4-HM #2 1/2] TransGraph-Net v2.4 Exact-Null + Scroll-MLE v2 + BehavMetric-256 (3 seeds!) ==="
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
  --out "$BASE/v80/outputs/tgv24_scrollmle_r2" \
  --d-seq 128 --d-model 256 --n-layers 4 --n-heads 8 \
  --epochs 6 --lr 1.0e-3 --fr-reg 0.06 --seeds 901,902,903 \
  --max-cand 8192 --max-feeds 64

echo "=== [COLAB T4-HM #2 2/2] TransGraph-Net v2.4 Scroll-MLE (Deeper 5L + Sharp-Prior Standard, 2 seeds!) ==="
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
  --out "$BASE/v80/outputs/tgv24_scrollmle_std" \
  --d-seq 128 --d-model 256 --n-layers 5 --n-heads 8 \
  --epochs 6 --lr 9.0e-4 --fr-reg 0.08 --seeds 911,912 \
  --max-cand 8192 --max-feeds 64

echo "=== ALL COLAB T4-HM #2 TRANSGRAPH V2.4 SCROLL-MLE RUNS COMPLETE! ==="
date -u
