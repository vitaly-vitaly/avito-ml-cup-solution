#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTHONUNBUFFERED=1

PACK=/content/avito/v90/rawhist_496k_pack
OUT=/content/avito/v90/outputs/rawhist_496k_mega
BEH=/content/avito/v90/ckpts/behav_pure_encoder.pt
VAL_LIVE=/content/avito/v90/meta_v5_pack/val_live.npy
mkdir -p "$OUT"

echo "=== [1/2] RawHist-496K-SD-DCNv3-Dual-MEGA d256 L5 s808 (496,444 Random Feeds, 50M Cand, 86.7M Hist!) ==="
python3 -u tools/v090/train_rawhist_shortmid_sddcn_dual_gpu.py \
  --pack-dir "$PACK" --behav-encoder "$BEH" --val-live "$VAL_LIVE" \
  --output "$OUT/rh_496k_sddcn_d256_L5_s808" \
  --epochs 2 --ref-bs 16 --lr 5.0e-4 --wd 2.2e-2 --drop 0.18 \
  --d-model 256 --n-dcn-layers 5 --hn-w 0.25 --cat-w 0.40 --return-boost 1.5 \
  --seed 808 --eval-every-steps 5000

echo "=== [2/3] FT_Dual_ALLM on RawHist-496K-SD-DCNv3-Dual-MEGA (ALL 14,423 feeds M>=2, CP0!) ==="
python3 -u tools/v090/finetune_rawhist_dual_allm_on_live_gpu.py \
  --ckpt "$OUT/rh_496k_sddcn_d256_L5_s808/best_ckpt.pt" \
  --pack-dir "$PACK" \
  --arch sddcn --d-model 256 --n-layers 5 --wc-m-min 100 \
  --epochs 3 --batch-feeds 16 --lr 4.5e-5 --l2sp 3e-3 --n-seeds 2 \
  --output "$OUT/ft_dual_allm_496k_sddcn_d256"

echo "=== [3/3] FT_Dual_ALLM on RawHist-278K-Transformer-Dual (Orthogonal Tx Backbone, ALL 14,423 feeds!) ==="
python3 -u tools/v090/finetune_rawhist_dual_allm_on_live_gpu.py \
  --ckpt /content/avito/v90/outputs/rawhist_278k_ultrapure/rh_278k_tx_d192_s404/best_ckpt.pt \
  --pack-dir /content/avito/v90/rawhist_278k_ultrapure_pack \
  --arch tx --d-model 192 --n-layers 4 --wc-m-min 100 \
  --epochs 3 --batch-feeds 16 --lr 5.0e-5 --l2sp 3e-3 --n-seeds 2 \
  --output "$OUT/ft_dual_allm_278k_tx"

echo "ALL_L4A_496K_MEGA_DONE"
