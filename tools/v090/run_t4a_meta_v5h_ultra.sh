#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTHONUNBUFFERED=1

PACK=/content/avito/v90/meta_v5_pack
OUT=/content/avito/v90/outputs/meta_v5h_ultra
BEH=/content/avito/v90/ckpts/behav_pure_encoder.pt
mkdir -p "$OUT"

COMMON="--base-val $PACK/val_live.npy --base-fwd $PACK/val_live_fwd.npy --base-test $PACK/test_live.npy \
  --cp-val $PACK/val_ls2_cp.npy --cp-test $PACK/test_ls2_cp.npy \
  --extra-val $PACK/val_pure_content_v2_122.npy $PACK/val_zvl_v5h_ultra.npy $PACK/val_weighted_cos8.npy \
  --extra-test $PACK/test_pure_content_v2_122.npy $PACK/test_zvl_v5h_ultra.npy $PACK/test_weighted_cos8.npy \
  --feed-ctx-val $PACK/val_fctx10.npy --feed-ctx-test $PACK/test_fctx10.npy \
  --behav-encoder $BEH --cp-shield --pure-content-inputs --fullval-test --epochs 6 --n-seeds 2 --stop-metric qsm"

echo "=== [1/1] m5h_k160_wcat_tx_subcell_ultra_m100 (Compact High-SNR ZVL + Raw128 v3/v4 + Behav256 CCA + Joint384 + SlateDiff!) ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py $COMMON \
  --arch wcat_tx --zero-mode wcat_fw_subcell --topk 160 --m-min 100 \
  --qsm-w 0.78 --within-cat-w 0.22 --lr 1.0e-4 --wd 0.42 --drop 0.45 \
  --max-delta 0.28 --delta-l2 0.015 --batch-feeds 32 \
  --output "$OUT/m5h_k160_wcat_tx_subcell_ultra_m100"

echo "ALL_T4A_META_V5H_ULTRA_DONE"
