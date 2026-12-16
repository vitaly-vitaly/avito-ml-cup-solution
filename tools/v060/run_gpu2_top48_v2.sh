#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
mkdir -p runs/v060/top48_v2_pair_tx runs/v060/top48_v2_pair_mlp

EXTRA_VAL="v060_feats_fp16/val_s1_panel_stat.npy v060_feats_fp16/val_ind_ex10.npy v060_feats_fp16/val_slatephys11.npy v060_feats_fp16/val_tr_prod192.npy v060_feats_fp16/val_sym_cofeed192.npy v060_feats_fp16/val_ucf12.npy v060_feats_fp16/val_fdecomp6.npy hivaze_feats/val/ctx21_f32.npy hivaze_feats/val/covis3_f32.npy runs/v042/graph_svd64/val_graph_svd64.npy"
EXTRA_TEST="v060_feats_fp16/test_s1_panel_stat.npy v060_feats_fp16/test_ind_ex10.npy v060_feats_fp16/test_slatephys11.npy v060_feats_fp16/test_tr_prod192.npy v060_feats_fp16/test_sym_cofeed192.npy v060_feats_fp16/test_ucf12.npy v060_feats_fp16/test_fdecomp6.npy hivaze_feats/test/ctx21_f32.npy hivaze_feats/test/covis3_f32.npy runs/v042/graph_svd64/test_graph_svd64.npy"

echo "[g2-top48] === 1/2: Top-48 Pairwise v2 (pair_tx + TabM-8 + 12-d edges + fdecomp6 + 5 seeds) ==="
python3 -u gpu_v060/train_top48_v2_gpu.py \
  --arch pair_tx --topk 48 \
  --base-val v053d_ref/val_v053d.npy \
  --base-test v053d_ref/test_v053d.npy \
  --extra-val $EXTRA_VAL \
  --extra-test $EXTRA_TEST \
  --output runs/v060/top48_v2_pair_tx \
  --d-model 96 --n-layers 3 --tabm-k 8 --epochs 14 --n-seeds 5 --drop 0.38 --wd 0.18 --lr 3e-4 --qsm-w 0.25

echo "[g2-top48] === 2/2: Top-48 Pairwise v2 (ATTENTION-FREE DualGate pair_mlp + TabM-8 + 12-d edges + fdecomp6 + 5 seeds) ==="
python3 -u gpu_v060/train_top48_v2_gpu.py \
  --arch pair_mlp --topk 48 \
  --base-val v053d_ref/val_v053d.npy \
  --base-test v053d_ref/test_v053d.npy \
  --extra-val $EXTRA_VAL \
  --extra-test $EXTRA_TEST \
  --output runs/v060/top48_v2_pair_mlp \
  --d-model 96 --n-layers 3 --tabm-k 8 --epochs 14 --n-seeds 5 --drop 0.38 --wd 0.18 --lr 3e-4 --qsm-w 0.25

echo "[g2-top48] === ALL TOP-48 V2 PAIRWISE ARCHS COMPLETE ==="
