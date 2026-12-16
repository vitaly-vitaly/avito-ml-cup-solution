#!/usr/bin/env bash
set -euo pipefail
export BASE=/workspace/avito
export PYTHONPATH=$BASE:$BASE/tools/v060
export PYTHONUNBUFFERED=1
cd $BASE

COMMON=(
  --nn-dir $BASE/artifacts/nn
  --data-dir $BASE/data/competition
  --f32-dir $BASE/data_ext/f32
  --g16-old $BASE/data_ext/global16
  --g16-v3 $BASE/v70/g16_v3_clean
  --hfeat-dir $BASE/data_ext/hfeat
  --runs-v42 $BASE/runs/v042
  --v60-dir $BASE/v60
  --v70-dir $BASE/v70
  --fresh-dir $BASE/v80/freshpack
  --v80-out-dir $BASE/v80/outputs
  --kd-teacher $BASE/v80/zero_val_leak_teacher_val_lupi.npy
  --kd-w 0.25
  --epochs 3
  --n-seeds 3
  --lr 1.5e-5
  --max-cand 20480
  --max-feeds 224
  --chrono-full-val
)

for PAIR in \
  "ni2_v512_full:$BASE/v80/outputs/ni2_v512_full/best_qsm.pt" \
  "ni2_v512_pop:$BASE/v80/outputs/ni2_v512_pop/best_qsm.pt" \
  "ni2_e60:$BASE/ckpts/ni2_e60.pt" \
  "ni2_pop:$BASE/ckpts/ni2_pop.pt" \
  "dcn_e60:$BASE/ckpts/dcn_e60.pt" \
  "slate_e52:$BASE/ckpts/slate_e52.pt"
do
  NAME="${PAIR%%:*}"
  CKPT="${PAIR#*:}"
  if [ -f "$CKPT" ]; then
    echo "=== [GOLD7 GPU] $NAME ($CKPT) ==="
    date -u
    python3 $BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py \
      --name "$NAME" \
      --ckpt "$CKPT" \
      --out-dir "$BASE/v80/outputs/ftreg_gold6/ftreg_gold6_${NAME}" \
      "${COMMON[@]}"
  else
    echo "  [SKIP MISSING] $CKPT"
  fi
done
echo "=== [GOLD7 GPU COMPLETE!] ==="
date -u
