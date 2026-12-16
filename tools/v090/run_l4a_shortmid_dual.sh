#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTHONUNBUFFERED=1

PACK=/content/avito/v90/rawhist_shortmid_150k_pack
OUT_SM=/content/avito/v90/outputs/rawhist_shortmid_150k
BEH=/content/avito/v90/ckpts/behav_pure_encoder.pt
VAL_LIVE=/content/avito/v90/meta_v5_pack/val_live.npy

echo "=== [1/2] RawHist-ShortMid-150K-Dual s2026 (d=160 3L, Exact Test Proportions + Equal Per-Feed Weight + 2D Deconf + Episode-Return CatPrior!) ==="
python3 -u tools/v090/train_rawhist_shortmid_dual_gpu.py \
  --pack-dir "$PACK" --behav-encoder "$BEH" --val-live "$VAL_LIVE" \
  --output "$OUT_SM/rh_sm_150k_d160_s2026" \
  --epochs 3 --ref-bs 16 --lr 6.5e-4 --wd 2.2e-2 --drop 0.18 \
  --d-model 160 --n-cand-layers 3 --hn-w 0.25 --cat-w 0.40 --return-boost 1.5 \
  --seed 2026 --eval-every-steps 2500

echo "ALL_L4A_SHORTMID_DUAL_DONE"
