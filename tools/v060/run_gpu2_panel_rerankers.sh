#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
mkdir -p runs/v060/top32_gold_compact runs/v060/top32_gold_panel

echo "[g2-v2] === 1/2: PURE-STATIONARY Top-32 Pairwise LambdaNDCG + ALL 5 Verified Zero-Leak Feature Packs (ind_ex10 + slatephys11 + tr_prod192 + sym_cofeed192 + ucf12) ==="
python3 -u gpu_v060/train_top32_ndcg_reranker_gpu.py \
  --base-val v053d_ref/val_v053d.npy \
  --base-test v053d_ref/test_v053d.npy \
  --extra-val \
    v060_feats_fp16/val_ind_ex10.npy \
    v060_feats_fp16/val_slatephys11.npy \
    v060_feats_fp16/val_tr_prod192.npy \
    v060_feats_fp16/val_sym_cofeed192.npy \
    v060_feats_fp16/val_ucf12.npy \
    hivaze_feats/val/ctx21_f32.npy \
    hivaze_feats/val/covis3_f32.npy \
    runs/v042/graph_svd64/val_graph_svd64.npy \
  --extra-test \
    v060_feats_fp16/test_ind_ex10.npy \
    v060_feats_fp16/test_slatephys11.npy \
    v060_feats_fp16/test_tr_prod192.npy \
    v060_feats_fp16/test_sym_cofeed192.npy \
    v060_feats_fp16/test_ucf12.npy \
    hivaze_feats/test/ctx21_f32.npy \
    hivaze_feats/test/covis3_f32.npy \
    runs/v042/graph_svd64/test_graph_svd64.npy \
  --output runs/v060/top32_gold_compact \
  --d-model 96 --n-layers 3 --epochs 14 --n-seeds 3 --drop 0.35 --wd 0.15 --lr 3e-4 --qsm-w 0.25

echo "[g2-v2] === 2/2: PURE-STATIONARY Top-32 Pairwise LambdaNDCG + S1 Panel Stat (36c) + ALL 5 Gold Packs ==="
python3 -u gpu_v060/train_top32_ndcg_reranker_gpu.py \
  --base-val v053d_ref/val_v053d.npy \
  --base-test v053d_ref/test_v053d.npy \
  --extra-val \
    v060_feats_fp16/val_s1_panel_stat.npy \
    v060_feats_fp16/val_ind_ex10.npy \
    v060_feats_fp16/val_slatephys11.npy \
    v060_feats_fp16/val_tr_prod192.npy \
    v060_feats_fp16/val_sym_cofeed192.npy \
    v060_feats_fp16/val_ucf12.npy \
    hivaze_feats/val/ctx21_f32.npy \
    hivaze_feats/val/covis3_f32.npy \
    runs/v042/graph_svd64/val_graph_svd64.npy \
  --extra-test \
    v060_feats_fp16/test_s1_panel_stat.npy \
    v060_feats_fp16/test_ind_ex10.npy \
    v060_feats_fp16/test_slatephys11.npy \
    v060_feats_fp16/test_tr_prod192.npy \
    v060_feats_fp16/test_sym_cofeed192.npy \
    v060_feats_fp16/test_ucf12.npy \
    hivaze_feats/test/ctx21_f32.npy \
    hivaze_feats/test/covis3_f32.npy \
    runs/v042/graph_svd64/test_graph_svd64.npy \
  --output runs/v060/top32_gold_panel \
  --d-model 96 --n-layers 2 --epochs 14 --n-seeds 3 --drop 0.38 --wd 0.18 --lr 3e-4 --qsm-w 0.25

echo "[g2-v2] === ALL GPU2 GOLD TOP32 RERANKERS COMPLETE ==="
