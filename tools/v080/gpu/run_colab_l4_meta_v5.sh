#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

python3 -c "import catboost" 2>/dev/null || pip install -q catboost

echo "=== [COLAB L4-24GB 1/3] Full-Slate Top-256 EdgeSetTx-GPU Meta-v5 SOLO (--chrono-full-val, d=160, lambda-w=0.35, 3 seeds!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_stage3_k256_gpu.py" \
  --s2-dir "$BASE/v80/stage2_anchors" --s2-tag v080_gen11_fullval --mode solo \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" \
  --fresh-dir "$BASE/v80/freshpack" --v70-dir "$BASE/v70" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --out-dir "$BASE/v80/outputs/meta_v5_l4_k256_solo" \
  --K 256 --d 160 --lambda-w 0.35 --n-seeds 3 --epochs 8 --chrono-full-val

echo "=== [COLAB L4-24GB 2/3] Full-Slate Top-256 EdgeSetTx-GPU Meta-v5 PRIV (--chrono-full-val, d=160, lambda-w=0.35, 3 seeds!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_stage3_k256_gpu.py" \
  --s2-dir "$BASE/v80/stage2_anchors" --s2-tag v080_gen11_fullval --mode priv \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" \
  --fresh-dir "$BASE/v80/freshpack" --v70-dir "$BASE/v70" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --out-dir "$BASE/v80/outputs/meta_v5_l4_k256_priv" \
  --K 256 --d 160 --lambda-w 0.35 --n-seeds 3 --epochs 8 --chrono-full-val

echo "=== [COLAB L4-24GB 3/3] Gen-11.5 Full-Slate Top-256 EdgeSetTx-GPU Meta-v5 SOLO (--chrono-full-val, d=160, lambda-w=0.35, 3 seeds!) ==="
date -u
if [ -f "$BASE/v80/stage2_anchors/val_v080_gen115_solo.npy" ]; then
  python3 -u "$BASE/tools/v080/gpu/train_stage3_k256_gpu.py" \
    --s2-dir "$BASE/v80/stage2_anchors" --s2-tag v080_gen115 --mode solo \
    --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" \
    --fresh-dir "$BASE/v80/freshpack" --v70-dir "$BASE/v70" \
    --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
    --out-dir "$BASE/v80/outputs/meta_v5_l4_gen115_k256_solo" \
    --K 256 --d 160 --lambda-w 0.35 --n-seeds 3 --epochs 8 --chrono-full-val
fi

echo "=== ALL COLAB L4-24GB META-V5 RUNS COMPLETE! ==="
date -u
