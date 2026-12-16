#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTHONUNBUFFERED=1

PACK=/content/avito/v90/meta_v5_pack
OUT=/content/avito/v90/outputs/meta_v5f_496k_omega
BEH=/content/avito/v90/ckpts/behav_pure_encoder.pt
mkdir -p "$OUT"

COMMON="--base-val $PACK/val_live.npy --base-fwd $PACK/val_live_fwd.npy --base-test $PACK/test_live.npy \
  --cp-val $PACK/val_ls2_cp.npy --cp-test $PACK/test_ls2_cp.npy \
  --extra-val $PACK/val_pure_content_v2_122.npy $PACK/val_zvl_wave4_omega.npy $PACK/val_weighted_cos8.npy \
  --extra-test $PACK/test_pure_content_v2_122.npy $PACK/test_zvl_wave4_omega.npy $PACK/test_weighted_cos8.npy \
  --feed-ctx-val $PACK/val_fctx10.npy --feed-ctx-test $PACK/test_fctx10.npy \
  --behav-encoder $BEH --cp-shield --pure-content-inputs --fullval-test --epochs 6 --n-seeds 2 --stop-metric qsm"

echo "=== [1/3] m5f_k160_wcat_tx_subcell_496k_m100 (Upgraded #1 C4 champion with 496K MEGA + all 8 278K + EUREKA SC!) ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py $COMMON \
  --arch wcat_tx --zero-mode wcat_fw_subcell --topk 160 --m-min 100 \
  --qsm-w 0.78 --within-cat-w 0.22 --lr 1.0e-4 --wd 0.36 --drop 0.42 \
  --max-delta 0.30 --delta-l2 0.012 --batch-feeds 32 \
  --output "$OUT/m5f_k160_wcat_tx_subcell_496k_m100"

echo "=== [2/3] m5f_k160_pair_tx_subcell_496k_m100 (Orthogonal Pair-Tx Twin on M>=100 with 496K MEGA + all 8 278K!) ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py $COMMON \
  --arch pair_tx --zero-mode wcat_fw_subcell --topk 160 --m-min 100 \
  --qsm-w 0.78 --within-cat-w 0.22 --lr 1.0e-4 --wd 0.36 --drop 0.42 \
  --max-delta 0.30 --delta-l2 0.012 --batch-feeds 32 \
  --output "$OUT/m5f_k160_pair_tx_subcell_496k_m100"

echo "=== [3/3] m5f_k160_wcat_tx_wc_496k_m100 (Within-Cat wcat_zero_sum Twin on M>=100 — clean fresh/warm boundary like probe1!) ==="
python3 -u tools/v090/train_meta_v5c_whitecat_gpu.py $COMMON \
  --arch wcat_tx --zero-mode wcat_zero_sum --topk 160 --m-min 100 \
  --qsm-w 0.78 --within-cat-w 0.22 --lr 1.0e-4 --wd 0.36 --drop 0.42 \
  --max-delta 0.28 --delta-l2 0.014 --batch-feeds 32 \
  --output "$OUT/m5f_k160_wcat_tx_wc_496k_m100"

echo "ALL_T4A_META_V5F_496K_DONE"
