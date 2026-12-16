#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONUNBUFFERED=1
export PYTHONPATH=/content/avito:/content/avito/gpu_v060

BASE_ARGS="--base-val /content/avito/clean_anchors/val_gen10_final_solo.npy \
  --base-test /content/avito/clean_anchors/test_gen10_final_solo.npy \
  --extra-val /content/avito/clean_anchors/val_gen10_final_panel.npy /content/avito/v060_feats_fp16/val_gold_ft23.npy \
  --extra-test /content/avito/clean_anchors/test_gen10_final_panel.npy /content/avito/v060_feats_fp16/test_gold_ft23.npy \
  --feed-ctx-val /content/avito/clean_anchors/val_gen10_final_fctx.npy \
  --feed-ctx-test /content/avito/clean_anchors/test_gen10_final_fctx.npy \
  --behav-encoder /content/avito/runs/v060/behav_metric/behav_pure_encoder.pt \
  --topk 64 --stop-metric qsm --max-delta 1.5 --epochs 14 --lr 2.5e-4 --wd 0.20 --batch-feeds 96"

echo "[META-v3-n6] === 1/2: Top-64 Pairwise MLP-Mixer (qsm_w=0.40, d=96, 5 seeds) ($(date)) ==="
python3 -u /content/avito/gpu_v060/train_top64_meta_v3_gpu.py \
  --arch pair_mlp --qsm-w 0.40 --d-model 96 --n-layers 3 --n-heads 4 --tabm-k 8 --drop 0.38 --n-seeds 5 \
  --output /content/avito/runs/v060/top64_v3_pair_mlp_q40 ${BASE_ARGS}

echo "[META-v3-n6] === 2/2: Top-64 Pairwise MLP-Mixer QSM-Heavy (qsm_w=0.65, d=128, 4 seeds) ($(date)) ==="
python3 -u /content/avito/gpu_v060/train_top64_meta_v3_gpu.py \
  --arch pair_mlp --qsm-w 0.65 --d-model 128 --n-layers 3 --n-heads 4 --tabm-k 8 --drop 0.40 --n-seeds 4 \
  --output /content/avito/runs/v060/top64_v3_pair_mlp_q65 ${BASE_ARGS}

echo "[META-v3-n6] === ALL gpu_n6 TOP-64 META v3 COMPLETE ($(date)) ==="
