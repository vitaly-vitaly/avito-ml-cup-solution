#!/usr/bin/env bash
# =============================================================================
# COLAB L4 #1 (`avito_gpu1`) WAVE-D: ROUND-2 CLEAN-KD SUPER-CHARGE (~1.2h, OOM-PROOF)!
#   1. FT_reg_GOLD8 + Round-2 LUPI4 + scrollmle_itemeb8 on `MT26-d384-6L-CleanKD FULL` (`best_qsm.pt`, 3 seeds)
#   2. FT_reg_GOLD8 + Round-2 LUPI4 + scrollmle_itemeb8 on `MT26-d384-6L-CleanKD FULL` (`swa.pt`, 2 seeds)
#   3. Optional: FT_reg_GOLD8 + Round-2 LUPI4 + scrollmle_itemeb8 on `NI2-v512-CleanKD FULL` if synced!
# =============================================================================
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

echo "=== [WAVE-D 1/3] FT_reg_GOLD8 + Round-2 LUPI4 + scrollmle_itemeb8 on MT26-d384-6L-CleanKD FULL (QSM) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
  --ckpt "$BASE/v80/ckpts/mt26_ckd_full_best_qsm.pt" \
  --name mt26_ckd_full_g12lupi4 \
  --out-dir "$BASE/v80/outputs/ftreg_gold8_mt26_ckd_full" \
  --kd-teacher "$BASE/v80/gen12_zero_val_leak_teacher_lupi.npy" --kd-w 0.25 \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" --g16-old "$BASE/data_ext/global16" --g16-v3 "$BASE/v70/g16_v3_clean" \
  --hfeat-dir "$BASE/data_ext/hfeat" --runs-v42 "$BASE/runs/v042" \
  --v60-dir "$BASE/v60" --v70-dir "$BASE/v70" --fresh-dir "$BASE/v80/freshpack" --v80-out-dir "$BASE/v80/outputs" \
  --epochs 3 --n-seeds 3 --lr 1.5e-5 --max-cand 12288 --max-feeds 128 --chrono-full-val

if [ -f "$BASE/v80/ckpts/mt26_ckd_full_swa.pt" ]; then
  echo "=== [WAVE-D 2/3] FT_reg_GOLD8 + Round-2 LUPI4 on MT26-d384-6L-CleanKD FULL (SWA) ==="
  date -u
  python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
    --ckpt "$BASE/v80/ckpts/mt26_ckd_full_swa.pt" \
    --name mt26_ckd_full_swa_g12lupi4 \
    --out-dir "$BASE/v80/outputs/ftreg_gold8_mt26_ckd_full_swa" \
    --kd-teacher "$BASE/v80/gen12_zero_val_leak_teacher_lupi.npy" --kd-w 0.25 \
    --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" --g16-old "$BASE/data_ext/global16" --g16-v3 "$BASE/v70/g16_v3_clean" \
    --hfeat-dir "$BASE/data_ext/hfeat" --runs-v42 "$BASE/runs/v042" \
    --v60-dir "$BASE/v60" --v70-dir "$BASE/v70" --fresh-dir "$BASE/v80/freshpack" --v80-out-dir "$BASE/v80/outputs" \
    --epochs 3 --n-seeds 2 --lr 1.5e-5 --max-cand 12288 --max-feeds 128 --chrono-full-val
fi

if [ -f "$BASE/v80/ckpts/ni2_v512_ckd_full_best_qsm.pt" ]; then
  echo "=== [WAVE-D 3/3] FT_reg_GOLD8 + Round-2 LUPI4 on NI2-v512-CleanKD FULL (QSM) ==="
  date -u
  python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
    --ckpt "$BASE/v80/ckpts/ni2_v512_ckd_full_best_qsm.pt" \
    --name ni2_v512_ckd_full_g12lupi4 \
    --out-dir "$BASE/v80/outputs/ftreg_gold8_ni2_v512_ckd_full" \
    --kd-teacher "$BASE/v80/gen12_zero_val_leak_teacher_lupi.npy" --kd-w 0.25 \
    --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" --g16-old "$BASE/data_ext/global16" --g16-v3 "$BASE/v70/g16_v3_clean" \
    --hfeat-dir "$BASE/data_ext/hfeat" --runs-v42 "$BASE/runs/v042" \
    --v60-dir "$BASE/v60" --v70-dir "$BASE/v70" --fresh-dir "$BASE/v80/freshpack" --v80-out-dir "$BASE/v80/outputs" \
    --epochs 3 --n-seeds 3 --lr 1.5e-5 --max-cand 12288 --max-feeds 128 --chrono-full-val
fi

echo "=== [COLAB L4 #1 WAVE-D COMPLETE!] ==="
date -u
