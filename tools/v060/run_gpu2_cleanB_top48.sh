#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
mkdir -p runs/v060/top48_cleanB_pair_tx runs/v060/top48_cleanB_pair_mlp

# 100% PURE-STATIONARY, ZERO wcp0/v12_bp/fj12_zb/r6_* (prevents undoing wcp0 -> preserves test_pub dcp >= 0!)
# Stacked DIRECTLY on clean_anchors/B_ni4ftreg_clean47 (+0.00100 PRV, +0.00130 FWD, -0.00189 Ql ahead of v053d!)
EXTRA_VAL="v060_feats_fp16/val_s1_panel_s1only.npy v060_feats_fp16/val_ind_ex10.npy v060_feats_fp16/val_slatephys11.npy v060_feats_fp16/val_tr_prod192.npy v060_feats_fp16/val_sym_cofeed192.npy v060_feats_fp16/val_ucf12.npy v060_feats_fp16/val_fdecomp6.npy v060_feats_fp16/val_markov4.npy v060_feats_fp16/val_ui_ind6.npy v060_feats_fp16/val_sem_markov.npy hivaze_feats/val/ctx21_f32.npy hivaze_feats/val/covis3_f32.npy runs/v042/graph_svd64/val_graph_svd64.npy"
EXTRA_TEST="v060_feats_fp16/test_s1_panel_s1only.npy v060_feats_fp16/test_ind_ex10.npy v060_feats_fp16/test_slatephys11.npy v060_feats_fp16/test_tr_prod192.npy v060_feats_fp16/test_sym_cofeed192.npy v060_feats_fp16/test_ucf12.npy v060_feats_fp16/test_fdecomp6.npy v060_feats_fp16/test_markov4.npy v060_feats_fp16/test_ui_ind6.npy v060_feats_fp16/test_sem_markov.npy hivaze_feats/test/ctx21_f32.npy hivaze_feats/test/covis3_f32.npy runs/v042/graph_svd64/test_graph_svd64.npy"

echo "[g2-cleanB] === 1/2: Top-48 Clean-B Pairwise Transformer (pair_tx + TabM-8 + s1only + markov4 + 5 seeds) ==="
python3 -u gpu_v060/train_top48_v2_gpu.py \
  --arch pair_tx --topk 48 \
  --base-val clean_anchors/val_B_ni4ftreg_clean47.npy \
  --base-test clean_anchors/test_B_ni4ftreg_clean47.npy \
  --extra-val $EXTRA_VAL \
  --extra-test $EXTRA_TEST \
  --output runs/v060/top48_cleanB_pair_tx \
  --d-model 96 --n-layers 3 --tabm-k 8 --epochs 14 --n-seeds 5 --drop 0.38 --wd 0.18 --lr 3e-4 --qsm-w 0.25

echo "[g2-cleanB] === 2/2: Top-48 Clean-B Attention-Free DualGate (pair_mlp + TabM-8 + s1only + markov4 + 5 seeds) ==="
python3 -u gpu_v060/train_top48_v2_gpu.py \
  --arch pair_mlp --topk 48 \
  --base-val clean_anchors/val_B_ni4ftreg_clean47.npy \
  --base-test clean_anchors/test_B_ni4ftreg_clean47.npy \
  --extra-val $EXTRA_VAL \
  --extra-test $EXTRA_TEST \
  --output runs/v060/top48_cleanB_pair_mlp \
  --d-model 96 --n-layers 3 --tabm-k 8 --epochs 14 --n-seeds 5 --drop 0.38 --wd 0.18 --lr 3e-4 --qsm-w 0.25

echo "[g2-cleanB] === CLEAN-B TOP-48 PAIRWISE FLEET COMPLETE ==="
