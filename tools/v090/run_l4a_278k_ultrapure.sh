#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTHONUNBUFFERED=1

PACK=/content/avito/v90/rawhist_278k_ultrapure_pack
OUT=/content/avito/v90/outputs/rawhist_278k_ultrapure
BEH=/content/avito/v90/ckpts/behav_pure_encoder.pt
VAL_LIVE=/content/avito/v90/meta_v5_pack/val_live.npy

echo "=== [1/2] RawHist-278K-UltraPure-SD-DCNv3-Dual s303 (NON-TRANSFORMER SD-DCNv3 + Multi-Temp SoftAttn + ALL 278,653 p_rand>=0.70 Feeds!) ==="
python3 -u tools/v090/train_rawhist_shortmid_sddcn_dual_gpu.py \
  --pack-dir "$PACK" --behav-encoder "$BEH" --val-live "$VAL_LIVE" \
  --output "$OUT/rh_278k_sddcn_d192_s303" \
  --epochs 2 --ref-bs 16 --lr 6.0e-4 --wd 2.2e-2 --drop 0.18 \
  --d-model 192 --n-dcn-layers 4 --hn-w 0.25 --cat-w 0.40 --return-boost 1.5 \
  --seed 303 --eval-every-steps 3500

echo "=== [2/2] RawHist-278K-UltraPure-Transformer-Dual s404 (4L Transformer + ALL 278,653 p_rand>=0.70 Feeds!) ==="
python3 -u tools/v090/train_rawhist_shortmid_dual_gpu.py \
  --pack-dir "$PACK" --behav-encoder "$BEH" --val-live "$VAL_LIVE" \
  --output "$OUT/rh_278k_tx_d192_s404" \
  --epochs 2 --ref-bs 16 --lr 5.5e-4 --wd 2.5e-2 --drop 0.20 \
  --d-model 192 --n-cand-layers 4 --hn-w 0.25 --cat-w 0.40 --return-boost 1.5 \
  --seed 404 --eval-every-steps 3500

echo "ALL_L4A_278K_ULTRAPURE_DONE"
