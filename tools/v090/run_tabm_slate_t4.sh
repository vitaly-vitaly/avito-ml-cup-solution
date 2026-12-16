#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

DATA="$BASE/v90/tabm_slate_data"

echo "=== [v090 TabM-Slate-400-Omega-Full] Constant tw=0.60 ==="
date -u
python3 -u "$BASE/tools/v090/train_tabm_slate400_omega_gpu.py" \
  --data-npz-dir "$DATA" \
  --output "$BASE/v90/outputs/tabm_slate400_omega_full" \
  --view full \
  --d 320 --dcn-layers 3 --attn-layers 2 --tabm-k 12 \
  --tw-start 0.60 --tw-end 0.60 --ndcg-w 0.03 \
  --epochs 5.0 --lr 1.5e-3 --max-cand 12288 --max-feeds 256 --seed 9501

echo "=== [v090 TabM-Slate-400-Omega-Pop] Lag-Proof Constant tw=0.60 ==="
date -u
python3 -u "$BASE/tools/v090/train_tabm_slate400_omega_gpu.py" \
  --data-npz-dir "$DATA" \
  --output "$BASE/v90/outputs/tabm_slate400_omega_pop" \
  --view pop --pop-mask "$DATA/pop_mask.npy" \
  --d 320 --dcn-layers 3 --attn-layers 2 --tabm-k 12 \
  --tw-start 0.60 --tw-end 0.60 --ndcg-w 0.03 \
  --epochs 5.0 --lr 1.5e-3 --max-cand 12288 --max-feeds 256 --seed 9502

echo "=== [v090 TabM-Slate-400 Suite DONE!] ==="
date -u
