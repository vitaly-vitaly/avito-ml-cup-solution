#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

for sp in val test; do
  d="$BASE/data_ext/hfeat/$sp"
  [ -f "$d/ctx21_f32.npy" ] && [ ! -f "$d/ctx21.npy" ] && ln -sf "$d/ctx21_f32.npy" "$d/ctx21.npy"
  [ -f "$d/covis3_f32.npy" ] && [ ! -f "$d/covis3.npy" ] && ln -sf "$d/covis3_f32.npy" "$d/covis3.npy"
done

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

echo "=== [COLAB L4 #1 FT_reg 1/4] FT_reg_GOLD8 MT24_PureScroll_qsm (3 seeds, --chrono-full-val!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
  --ckpt "$BASE/v80/ckpts/mt24_best_qsm.pt" \
  --name mt24_purescroll_qsm \
  --out-dir "$BASE/v80/outputs/ftreg_gold8_mt24_qsm" \
  "${COMMON[@]}"

echo "=== [COLAB L4 #1 FT_reg 2/4] LUPI4 + FT_reg_GOLD8 MT24_PureScroll_qsm (kd_w=0.25, 3 seeds, --chrono-full-val!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
  --ckpt "$BASE/v80/ckpts/mt24_best_qsm.pt" \
  --name mt24_purescroll_lupi4 \
  --out-dir "$BASE/v80/outputs/ftreg_gold8_mt24_lupi4" \
  --kd-teacher "$BASE/v80/zero_val_leak_teacher_val_lupi.npy" --kd-w 0.25 \
  "${COMMON[@]}"

echo "=== [COLAB L4 #1 FT_reg 3/4] FT_reg_GOLD8 MT24_PureScroll_swa (3 seeds, --chrono-full-val!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
  --ckpt "$BASE/v80/ckpts/mt24_swa.pt" \
  --name mt24_purescroll_swa \
  --out-dir "$BASE/v80/outputs/ftreg_gold8_mt24_swa" \
  "${COMMON[@]}"

echo "=== [COLAB L4 #1 FT_reg 4/4] FT_reg_GOLD8 Gen9_NI2_Full (3 seeds, --chrono-full-val!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
  --ckpt "$BASE/v80/ckpts/gen9_ni2_full_qsm.pt" \
  --name gen9_ni2_full \
  --out-dir "$BASE/v80/outputs/ftreg_gold8_gen9_ni2_full" \
  "${COMMON[@]}"

echo "=== ALL 4 COLAB L4 #1 FT_REG_GOLD8 RUNS COMPLETE! ==="
date -u
