#!/usr/bin/env bash
# =============================================================================
# COLAB L4 #1 (`avito_gpu1`) WAVE-E: `TransGraph-Net v2.5` (3-seed bf16 CUDA)
# Trained on TransGraph-v2 (`lgv4_64` + `seq_active_v2.npz` + 4-day exact test-density shards + Clean Super-Teacher!)
# =============================================================================
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

echo "=== [WAVE-E] TransGraph-Net v2.5 (3-seed bf16 on TransGraph-v2 4-day exact test-density shards!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_transgraph_v23_gpu.py" \
  --tg-dir "$BASE/v70/transgraph_v1" \
  --tg-v2-dir "$BASE/v80/transgraph_v2" \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --scroll-pos "$BASE/v80/train_292k_pos.npy" \
  --scroll-alpha 0.85 \
  --out "$BASE/v80/outputs/tgv25_round2" \
  --d-seq 128 --d-model 256 --n-layers 4 --n-heads 8 \
  --epochs 6 --lr 1.0e-3 --wd 0.02 --fr-reg 0.05 \
  --seeds 901,902,903 --max-cand 24576 --max-feeds 192 --device cuda

echo "=== [WAVE-E TransGraph-Net v2.5 COMPLETE!] ==="
date -u
