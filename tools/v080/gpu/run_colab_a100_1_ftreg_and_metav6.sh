#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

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
  --epochs 3 --n-seeds 3 --lr 1.5e-5 --max-cand 24576 --max-feeds 256 --chrono-full-val
)

echo "=== [A100 #1 1/4] LUPI4 + FT_reg_GOLD8 MT24_PureScroll_qsm (kd_w=0.25, 3 seeds, --chrono-full-val!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
  --ckpt "$BASE/v80/ckpts/mt24_best_qsm.pt" \
  --name mt24_purescroll_lupi4 \
  --out-dir "$BASE/v80/outputs/ftreg_gold8_mt24_lupi4" \
  --kd-teacher "$BASE/v80/zero_val_leak_teacher_val_lupi.npy" --kd-w 0.25 \
  "${COMMON[@]}"

echo "=== [A100 #1 2/4] FT_reg_GOLD8 MT24_PureScroll_swa (3 seeds, --chrono-full-val!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
  --ckpt "$BASE/v80/ckpts/mt24_swa.pt" \
  --name mt24_purescroll_swa \
  --out-dir "$BASE/v80/outputs/ftreg_gold8_mt24_swa" \
  "${COMMON[@]}"

echo "=== [A100 #1 3/4] FT_reg_GOLD8 Gen9_NI2_Full (3 seeds, --chrono-full-val!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
  --ckpt "$BASE/v80/ckpts/gen9_ni2_full_qsm.pt" \
  --name gen9_ni2_full \
  --out-dir "$BASE/v80/outputs/ftreg_gold8_gen9_ni2_full" \
  "${COMMON[@]}"

echo "=== [A100 #1 4/4] Meta-v6 K=256 Phase 1 Pretrain (243,792 train_292k feeds w/ MT24_PureScroll!) -> L2-SP Val FT ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_meta_v6_pretrain292k_gpu.py" \
  --base "$BASE" \
  --base-val "$BASE/v80/stage2_anchors/val_v080_gen11_fullval_solo.npy" \
  --base-test "$BASE/v80/stage2_anchors/test_v080_gen11_fullval_solo.npy" \
  --tr292k-prior "$BASE/v80/train_292k_mt24_purescroll.npy" \
  --out-dir "$BASE/v80/outputs/meta_v6_pre292k_mt24_solo" \
  --d 256 --layers 4 --heads 8 --K 256 \
  --pretrain-epochs 3 --pretrain-lr 6e-4 \
  --ft-epochs 3 --ft-lr 1.5e-4 --l2sp-wd 1.5 \
  --n-seeds 3 --chrono-full-val --seed 6101

echo "=== ALL A100 #1 RUNS COMPLETE! ==="
date -u
