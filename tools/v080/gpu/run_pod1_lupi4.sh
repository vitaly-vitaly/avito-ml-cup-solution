#!/usr/bin/env bash
set -euo pipefail
export BASE=/workspace/avito
export PYTHONPATH=$BASE:$BASE/tools/v060
export PYTHONUNBUFFERED=1
cd $BASE

TEACHER_TEST="$BASE/v80/stage2_anchors/test_v080_gen11_r1_solo.npy"
COMMON=(
  --teacher-test "$TEACHER_TEST"
  --nn-dir $BASE/artifacts/nn
  --data-dir $BASE/data/competition
  --hfeat-dir $BASE/data_ext/hfeat
  --f32-dir $BASE/data_ext/f32
  --g16-dir $BASE/data_ext/global16
  --phi-npz $BASE/runs/v042/f5_physics.npz
  --prand-path $BASE/artifacts/random_feeds/train_adv.npy
  --test-epochs 1.8
  --lr 2.5e-5
  --l2sp-wd 1.0
  --priv-boost 2.5
  --max-cand 20480
  --max-feeds 224
)

for PAIR in \
  "ni2_v512_full:$BASE/v80/outputs/ni2_v512_full/best_qsm.pt:911" \
  "ni2_v512_pop:$BASE/v80/outputs/ni2_v512_pop/best_qsm.pt:912" \
  "ni2_e60:$BASE/ckpts/ni2_e60.pt:913" \
  "ni2_pop:$BASE/ckpts/ni2_pop.pt:914"
do
  IFS=':' read -r NAME CKPT SEED <<< "$PAIR"
  echo "=== [LUPI v4 GPU] $NAME ($CKPT) ==="
  date -u
  python3 $BASE/tools/v060/train_lupi_v2_gpu.py \
    --ckpt "$CKPT" \
    --output "$BASE/v80/outputs/lupi4_${NAME}" \
    --seed "$SEED" \
    "${COMMON[@]}"
done
echo "=== [LUPI v4 GPU COMPLETE!] ==="
date -u
