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

echo "=== [1/2] RawHist-496K-Transformer-Dual-MEGA d224 L4 s909 (1 Full Cosine Epoch over 496,444 Random Feeds, 50M Cand!) ==="
python3 -u tools/v090/train_rawhist_shortmid_dual_gpu.py \
  --pack-dir "$PACK" --behav-encoder "$BEH" --val-live "$VAL_LIVE" \
  --output "$OUT/rh_496k_tx_d224_L4_s909" \
  --epochs 1 --ref-bs 16 --lr 5.2e-4 --wd 2.5e-2 --drop 0.20 \
  --d-model 224 --n-cand-layers 4 --hn-w 0.25 --cat-w 0.40 --return-boost 1.5 \
  --seed 909 --eval-every-steps 4000

echo "=== [2/2] FT_Dual_ALLM on RawHist-496K-Transformer-Dual-MEGA (Orthogonal 496K Tx Backbone!) ==="
python3 -u tools/v090/finetune_rawhist_dual_allm_on_live_gpu.py \
  --arch tx --ckpt "$OUT/rh_496k_tx_d224_L4_s909/best_ckpt.pt" \
  --d-model 224 --n-cand-layers 4 --behav-encoder "$BEH" \
  --base-val /content/avito/v90/meta_v5_pack/val_live.npy \
  --base-fwd /content/avito/v90/meta_v5_pack/val_live_fwd.npy \
  --base-test /content/avito/v90/meta_v5_pack/test_live.npy \
  --cp-val /content/avito/v90/meta_v5_pack/val_ls2_cp.npy \
  --cp-test /content/avito/v90/meta_v5_pack/test_ls2_cp.npy \
  --output "$OUT/ft_dual_allm_496k_tx_d224" \
  --wc-m-min 100 --epochs 2 --n-seeds 1 --lr 5.0e-5 --l2sp 3e-3 --drop 0.25 --batch-feeds 8 --fullval-test

echo "ALL_L4A_496K_TX_MEGA_DONE"
