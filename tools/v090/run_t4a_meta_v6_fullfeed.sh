#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTHONUNBUFFERED=1

PACK=/content/avito/v90/meta_v5_pack
OUT=/content/avito/v90/outputs/meta_v6_fullfeed
BEH=/content/avito/v90/ckpts/behav_pure_encoder.pt

COMMON="--base-val $PACK/val_live.npy --base-fwd $PACK/val_live_fwd.npy --base-test $PACK/test_live.npy \
  --cp-val $PACK/val_ls2_cp.npy --cp-test $PACK/test_ls2_cp.npy \
  --extra-val $PACK/val_pure_content_v2_122.npy $PACK/val_zvl_wave4_omega.npy $PACK/val_weighted_cos8.npy \
  --extra-test $PACK/test_pure_content_v2_122.npy $PACK/test_zvl_wave4_omega.npy $PACK/test_weighted_cos8.npy \
  --feed-ctx-val $PACK/val_fctx10.npy --feed-ctx-test $PACK/test_fctx10.npy \
  --behav-encoder $BEH --cp-shield --pure-content-inputs --fullval-test --epochs 6 --n-seeds 2 --stop-metric qsm"

echo "=== [1/3] m5e_allm_wcat_tx_subcell_omega (FIRST Meta-v5e on ALL 14,423 feeds M>=0, wcat_fw_subcell!) ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py $COMMON \
  --arch wcat_tx --zero-mode wcat_fw_subcell --topk 128 --m-min 0 \
  --qsm-w 0.80 --within-cat-w 0.20 --lr 9.0e-5 --wd 0.40 --drop 0.44 \
  --max-delta 0.26 --delta-l2 0.015 --batch-feeds 48 \
  --output "$OUT/m5e_allm_wcat_tx_subcell_omega"

echo "=== [2/3] m6_fullfeed_wcat_tx_fwcp0_omega (UNRESTRICTED Full-Feed Cross-Cat+Within-Cat fresh_warm_cp0!) ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py $COMMON \
  --arch wcat_tx --zero-mode fresh_warm_cp0 --topk 128 --m-min 0 \
  --qsm-w 0.85 --within-cat-w 0.15 --lr 8.5e-5 --wd 0.42 --drop 0.45 \
  --max-delta 0.24 --delta-l2 0.018 --batch-feeds 48 \
  --output "$OUT/m6_fullfeed_wcat_tx_fwcp0_omega"

echo "=== [3/3] m6_fullfeed_pair_tx_fwcp0_omega (Pair-Tx Twin Full-Feed fresh_warm_cp0!) ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py $COMMON \
  --arch pair_tx --zero-mode fresh_warm_cp0 --topk 128 --m-min 0 \
  --qsm-w 0.85 --within-cat-w 0.15 --lr 8.5e-5 --wd 0.42 --drop 0.45 \
  --max-delta 0.24 --delta-l2 0.018 --batch-feeds 48 \
  --output "$OUT/m6_fullfeed_pair_tx_fwcp0_omega"

echo "ALL_T4A_META_V6_FULLFEED_DONE"
