#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTHONUNBUFFERED=1

PK=/content/avito/v90/meta_v5_pack
OUT=/content/avito/v90/outputs/meta_v5c_whitecat
BEH=/content/avito/v90/ckpts/behav_pure_encoder.pt
mkdir -p "$OUT"

COMMON=(
  --base-val "$PK/val_live.npy"
  --base-fwd "$PK/val_live_fwd.npy"
  --base-test "$PK/test_live.npy"
  --cp-val "$PK/val_ls2_cp.npy"
  --cp-test "$PK/test_ls2_cp.npy"
  --extra-val "$PK/val_pure_content_v2_122.npy"
  --extra-test "$PK/test_pure_content_v2_122.npy"
  --feed-ctx-val "$PK/val_fctx10.npy"
  --feed-ctx-test "$PK/test_fctx10.npy"
  --behav-encoder "$BEH"
  --cp-shield
  --pure-content-inputs
  --epochs 10
  --n-seeds 4
  --stop-metric qsm
)

echo "=== [1/4] m5c_k160_wcat_tx_subcell_pc122_m100 ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py \
  "${COMMON[@]}" \
  --arch wcat_tx --zero-mode wcat_fw_subcell --topk 160 --m-min 100 \
  --qsm-w 0.80 --within-cat-w 0.20 --lr 1e-4 --wd 0.35 --drop 0.42 --max-delta 0.30 --delta-l2 0.01 --batch-feeds 48 \
  --output "$OUT/m5c_k160_wcat_tx_subcell_pc122_m100"

echo "=== [2/4] m5c_k160_pair_mlp_subcell_pc122_m100 ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py \
  "${COMMON[@]}" \
  --arch pair_mlp --zero-mode wcat_fw_subcell --topk 160 --m-min 100 \
  --qsm-w 0.80 --within-cat-w 0.20 --lr 1e-4 --wd 0.35 --drop 0.42 --max-delta 0.30 --delta-l2 0.01 --batch-feeds 48 \
  --output "$OUT/m5c_k160_pair_mlp_subcell_pc122_m100"

echo "=== [3/4] m5c_k64_pair_tx_fw_pc122_all ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py \
  "${COMMON[@]}" \
  --arch pair_tx --zero-mode fresh_warm --topk 64 --m-min 0 \
  --qsm-w 0.75 --within-cat-w 0.15 --lr 1e-4 --wd 0.35 --drop 0.42 --max-delta 0.35 --delta-l2 0.01 --batch-feeds 64 \
  --output "$OUT/m5c_k64_pair_tx_fw_pc122_all"

echo "=== [4/4] m5c_k128_wcat_tx_subcell_pc122_all ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py \
  "${COMMON[@]}" \
  --arch wcat_tx --zero-mode wcat_fw_subcell --topk 128 --m-min 0 \
  --qsm-w 0.80 --within-cat-w 0.20 --lr 1e-4 --wd 0.35 --drop 0.42 --max-delta 0.30 --delta-l2 0.01 --batch-feeds 32 \
  --output "$OUT/m5c_k128_wcat_tx_subcell_pc122_all"

echo "ALL_META_V5C_WHITECAT_DONE"
