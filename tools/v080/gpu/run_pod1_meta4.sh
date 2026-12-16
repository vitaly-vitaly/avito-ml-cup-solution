#!/usr/bin/env bash
set -euo pipefail
export BASE=/workspace/avito
export PYTHONPATH=$BASE:$BASE/tools/v060
export PYTHONUNBUFFERED=1
cd $BASE

ANCHOR_V="$BASE/v80/stage2_anchors/val_v080_gen11_final_solo.npy"
ANCHOR_T="$BASE/v80/stage2_anchors/test_v080_gen11_final_solo.npy"
PANEL_V="$BASE/v80/stage2_anchors/val_v080_gen11_final_panel.npy"
PANEL_T="$BASE/v80/stage2_anchors/test_v080_gen11_final_panel.npy"
FCTX_V="$BASE/v80/stage2_anchors/val_v080_gen11_final_fctx.npy"
FCTX_T="$BASE/v80/stage2_anchors/test_v080_gen11_final_fctx.npy"

COMMON=(
  --base-val "$ANCHOR_V"
  --base-test "$ANCHOR_T"
  --extra-val "$PANEL_V" \
    "$BASE/v80/outputs/foundation_v2_512/val_found12.npy" \
    "$BASE/v80/outputs/behav_metric_256/val_behav12.npy" \
    "$BASE/v80/freshpack/val_live_ctr_v7.npy" \
    "$BASE/v80/freshpack/val_repost_sem20.npy" \
    "$BASE/v80/freshpack/val_hist_taste16.npy" \
    "$BASE/v80/freshpack/val_dup_micro4.npy" \
    "$BASE/v60/v060_feats_fp16/val_pos_coec10.npy"
  --extra-test "$PANEL_T" \
    "$BASE/v80/outputs/foundation_v2_512/test_found12.npy" \
    "$BASE/v80/outputs/behav_metric_256/test_behav12.npy" \
    "$BASE/v80/freshpack/test_live_ctr_v7.npy" \
    "$BASE/v80/freshpack/test_repost_sem20.npy" \
    "$BASE/v80/freshpack/test_hist_taste16.npy" \
    "$BASE/v80/freshpack/test_dup_micro4.npy" \
    "$BASE/v60/v060_feats_fp16/test_pos_coec10.npy"
  --feed-ctx-val "$FCTX_V"
  --feed-ctx-test "$FCTX_T"
  --behav-encoder "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt"
  --nn-dir "$BASE/artifacts/nn"
  --data-dir "$BASE/data/competition"
  --f32-dir "$BASE/data_ext/f32"
  --topk 64
  --d-model 96
  --n-layers 3
  --n-heads 4
  --tabm-k 8
  --drop 0.38
  --max-delta 1.5
  --epochs 14
  --n-seeds 5
  --lr 2.5e-4
  --wd 0.20
  --stop-metric qsm
  --batch-feeds 96
)

for SPEC in "pair_tx:0.40:q40" "pair_tx:0.65:q65" "pair_mlp:0.40:q40" "pair_mlp:0.65:q65"; do
  IFS=':' read -r ARCH QW TAG <<< "$SPEC"
  echo "=== [TOP-64 META v4 GPU] ${ARCH}_${TAG} ==="
  date -u
  python3 $BASE/tools/v060/train_top64_meta_v3_gpu.py \
    --arch "$ARCH" --qsm-w "$QW" \
    --output "$BASE/v80/outputs/top64_v4_${ARCH}_${TAG}" \
    "${COMMON[@]}"
done
echo "=== [TOP-64 META v4 GPU COMPLETE!] ==="
date -u
