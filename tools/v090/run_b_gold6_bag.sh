#!/usr/bin/env bash
# =============================================================================
# v090 Track B (Colab L4 #1 `v090_gpu2`): Independent +3-Seed Bagging of LIVE's
# Highest-Weight FT_reg_GOLD6 Full-Val Components!
#
# Exact Dec-4 Gen-11 GOLD6/7 recipe (--exclude-scrollmle, --kd-w 0.25,
# --kd-teacher zero_val_leak_teacher_val_lupi.npy, --epochs 3, --n-seeds 3,
# --lr 1.5e-5, --chrono-full-val) with --seed-offset 1000 (100% independent seeds!).
# Ordered by LIVE Stage-2 weight; OOM-safe batch sizes for 23 GB L4.
# =============================================================================
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

for sp in val test; do
  d="$BASE/data_ext/hfeat/$sp"
  [ -f "$d/ctx21_f32.npy" ] && [ ! -f "$d/ctx21.npy" ] && ln -sf "$d/ctx21_f32.npy" "$d/ctx21.npy"
  [ -f "$d/covis3_f32.npy" ] && [ ! -f "$d/covis3.npy" ] && ln -sf "$d/covis3_f32.npy" "$d/covis3.npy"
done

SEED_OFFSET="${1:-1000}"
OUT_ROOT="$BASE/v90/outputs/gold6_bag_s${SEED_OFFSET}"
mkdir -p "$OUT_ROOT"

COMMON=(
  --nn-dir "$BASE/artifacts/nn"
  --data-dir "$BASE/data/competition"
  --f32-dir "$BASE/data_ext/f32"
  --g16-old "$BASE/data_ext/global16"
  --g16-v3 "$BASE/v70/g16_v3_clean"
  --hfeat-dir "$BASE/data_ext/hfeat"
  --runs-v42 "$BASE/runs/v042"
  --v60-dir "$BASE/v60"
  --v70-dir "$BASE/v70"
  --fresh-dir "$BASE/v80/freshpack"
  --v80-out-dir "$BASE/v80/outputs"
  --kd-teacher "$BASE/v80/zero_val_leak_teacher_val_lupi.npy"
  --kd-w 0.25
  --epochs 3
  --n-seeds 3
  --lr 1.5e-5
  --seed-offset "$SEED_OFFSET"
  --exclude-scrollmle
  --chrono-full-val
)

# Order: top-5 plan components + ni2_v512_full/pop (ni2_v512_full has 5.7% LIVE S2 weight!)
for ENTRY in \
  "ni2_e60:$BASE/ckpts/ni2_e60.pt:16384:192" \
  "ni2_pop:$BASE/ckpts/ni2_pop.pt:16384:192" \
  "dcn_e60:$BASE/ckpts/dcn_e60.pt:16384:192" \
  "slate_e52:$BASE/ckpts/slate_e52.pt:16384:192" \
  "mt18:$BASE/ckpts/mt18.pt:20480:224" \
  "ni2_v512_full:$BASE/ckpts/ni2_v512_full.pt:12288:128" \
  "ni2_v512_pop:$BASE/ckpts/ni2_v512_pop.pt:12288:128"
do
  IFS=':' read -r NAME CKPT MC MF <<< "$ENTRY"
  if [ -f "$CKPT" ]; then
    OUT_DIR="$OUT_ROOT/ftreg_gold6_${NAME}"
    if [ -f "$OUT_DIR/test_ft_fullval_scores.npy" ]; then
      echo "=== [SKIP DONE] $NAME ($OUT_DIR) ==="
      continue
    fi
    echo "=== [v090 BAG s+${SEED_OFFSET}] $NAME ($CKPT, mc=$MC, mf=$MF) ==="
    date -u
    python3 -u "$BASE/tools/v090/train_ftreg_gold6_bag.py" \
      --name "$NAME" \
      --ckpt "$CKPT" \
      --out-dir "$OUT_DIR" \
      --max-cand "$MC" --max-feeds "$MF" \
      "${COMMON[@]}"
  else
    echo "  [SKIP MISSING] $CKPT"
  fi
done
echo "=== [v090 TRACK B SEED-BAGGING COMPLETE!] ==="
date -u
