#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

BEHAV="$BASE/v90/ckpts/behav_pure_encoder.pt"
[ ! -f "$BEHAV" ] && BEHAV="$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt"

COMMON="--nn-dir $BASE/artifacts/nn --data-dir $BASE/data/competition --f32-dir $BASE/data_ext/f32 --g16-old $BASE/data_ext/global16 --g16-v3 $BASE/v70/g16_v3_clean --hfeat-dir $BASE/data_ext/hfeat --runs-v42 $BASE/runs/v042 --v60-dir $BASE/v60 --v70-dir $BASE/v70 --fresh-dir $BASE/v80/freshpack --v80-out-dir $BASE/v80/outputs --kd-teacher $BASE/v80/zero_val_leak_teacher_val_lupi.npy --kd-w 0.20 --behav-ckpt $BEHAV --epochs 3 --n-seeds 3 --lr 1.5e-5 --extras-mult 25.0 --wide-mult 10.0 --wide-wd 0.50 --ndcg-w 0.02 --m-pow 0.15 --use-wide 1 --max-cand 12288 --max-feeds 192 --exclude-scrollmle --include-dec5 --chrono-full-val"

for pair in \
  "mt_ni_omega_v1_full:$BASE/v90/outputs/mt_ni_omega_v1_full/best_qsm.pt:5100" \
  "mt_ni_omega_v1_pop:$BASE/v90/outputs/mt_ni_omega_v1_pop/best_qsm.pt:5200" \
  "ni2_v512_omega_full_v2:$BASE/v90/outputs/ni2_v512_omega_full_v2/best_qsm.pt:5300" \
  "ni2_v512_omega_pop_v2:$BASE/v90/outputs/ni2_v512_omega_pop_v2/best_qsm.pt:5400" \
  "rankmixer_dcnv3_omega_full:$BASE/v90/outputs/rankmixer_dcnv3_omega_full/best_qsm.pt:5500" \
  "onetrans_v3_omega_full:$BASE/v90/outputs/onetrans_v3_omega_full/best_qsm.pt:5600"
do
  IFS=':' read -r nm ckpt sd <<< "$pair"
  if [ ! -f "$ckpt" ]; then
    echo "[SKIP] $nm: missing $ckpt"
    continue
  fi
  if [ -f "$BASE/v90/outputs/ftreg_v2/${nm}/test_ft_fullval_scores.npy" ]; then
    echo "[SKIP] $nm: already done!"
    continue
  fi
  echo "=== [v090 FT_reg_v2] $nm (seed_offset=$sd) ==="
  date -u
  python3 -u "$BASE/tools/v090/train_ftreg_v2_gpu.py" \
    --ckpt "$ckpt" --name "v090_ftv2_${nm}" --out-dir "$BASE/v90/outputs/ftreg_v2/${nm}" \
    --seed-offset "$sd" $COMMON
done
echo "=== [v090 FT_reg_v2 OMEGA SUITE COMPLETE!] ==="
date -u
