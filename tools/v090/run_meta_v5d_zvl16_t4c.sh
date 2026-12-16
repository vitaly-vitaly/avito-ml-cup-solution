#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTHONUNBUFFERED=1

PK=/content/avito/v90/meta_v5_pack
OUT=/content/avito/v90/outputs/meta_v5d_zvl16
BEH=/content/avito/v90/ckpts/behav_pure_encoder.pt
mkdir -p "$OUT"

COMMON=(
  --base-val "$PK/val_live.npy"
  --base-fwd "$PK/val_live_fwd.npy"
  --base-test "$PK/test_live.npy"
  --cp-val "$PK/val_ls2_cp.npy"
  --cp-test "$PK/test_ls2_cp.npy"
  --extra-val "$PK/val_pure_content_v2_122.npy" "$PK/val_zvl16_stack.npy"
  --extra-test "$PK/test_pure_content_v2_122.npy" "$PK/test_zvl16_stack.npy"
  --feed-ctx-val "$PK/val_fctx10.npy"
  --feed-ctx-test "$PK/test_fctx10.npy"
  --behav-encoder "$BEH"
  --cp-shield
  --pure-content-inputs
  --epochs 10
  --n-seeds 4
  --stop-metric qsm
)

echo "=== [1/2] m5d_k160_wcat_tx_subcell_zvl16_m100 (SuperStacking 100K+128K ZVL Titans, M>=100!) ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py \
  "${COMMON[@]}" \
  --arch wcat_tx --zero-mode wcat_fw_subcell --topk 160 --m-min 100 \
  --qsm-w 0.80 --within-cat-w 0.20 --lr 1e-4 --wd 0.35 --drop 0.42 --max-delta 0.30 --delta-l2 0.01 --batch-feeds 48 \
  --output "$OUT/m5d_k160_wcat_tx_subcell_zvl16_m100"

echo "=== [2/2] m5d_k160_wcat_tx_subcell_zvl16_m50 (Unlocks ALL 3,182 M50-99 feeds + M>=100, M<50 untouched!) ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py \
  "${COMMON[@]}" \
  --arch wcat_tx --zero-mode wcat_fw_subcell --topk 160 --m-min 50 \
  --qsm-w 0.80 --within-cat-w 0.20 --lr 1e-4 --wd 0.35 --drop 0.42 --max-delta 0.30 --delta-l2 0.01 --batch-feeds 36 \
  --output "$OUT/m5d_k160_wcat_tx_subcell_zvl16_m50"

echo "ALL_META_V5D_ZVL16_DONE"
