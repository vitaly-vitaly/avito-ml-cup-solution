#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

echo "=== [COLAB T4-HM 1/3] High-NDCG Top-128 EdgeSetTx-GPU Meta-v5 SOLO (--chrono-full-val, d=160, lambda-w=0.45, 2 seeds!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_stage3_k256_gpu.py" \
  --s2-dir "$BASE/v80/stage2_anchors" --s2-tag v080_gen11_fullval --mode solo \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" \
  --fresh-dir "$BASE/v80/freshpack" --v70-dir "$BASE/v70" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --out-dir "$BASE/v80/outputs/meta_v5_k128_ndcg_solo" \
  --K 128 --d 160 --lambda-w 0.45 --n-seeds 2 --epochs 8 --chrono-full-val

echo "=== [COLAB T4-HM 2/3] Full-Slate Top-256 EdgeSetTx-GPU Meta-v5 SOLO (--chrono-full-val, d=128, lambda-w=0.25, 2 seeds!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_stage3_k256_gpu.py" \
  --s2-dir "$BASE/v80/stage2_anchors" --s2-tag v080_gen11_fullval --mode solo \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" \
  --fresh-dir "$BASE/v80/freshpack" --v70-dir "$BASE/v70" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --out-dir "$BASE/v80/outputs/meta_v5_k256_solo" \
  --K 256 --d 128 --lambda-w 0.25 --n-seeds 2 --epochs 8 --chrono-full-val

echo "=== [COLAB T4-HM 3/3] Full-Slate Top-256 EdgeSetTx-GPU Meta-v5 PRIV (--chrono-full-val, d=128, lambda-w=0.25, 2 seeds!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_stage3_k256_gpu.py" \
  --s2-dir "$BASE/v80/stage2_anchors" --s2-tag v080_gen11_fullval --mode priv \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" \
  --fresh-dir "$BASE/v80/freshpack" --v70-dir "$BASE/v70" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --out-dir "$BASE/v80/outputs/meta_v5_k256_priv" \
  --K 256 --d 128 --lambda-w 0.25 --n-seeds 2 --epochs 8 --chrono-full-val

echo "=== ALL 3 COLAB T4-HM META-V5 RUNS COMPLETE! ==="
date -u
