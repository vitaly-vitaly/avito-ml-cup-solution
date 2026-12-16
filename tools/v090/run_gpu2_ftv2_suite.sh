#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

COMMON="--nn-dir $BASE/artifacts/nn --data-dir $BASE/data/competition --f32-dir $BASE/data_ext/f32 --g16-old $BASE/data_ext/global16 --g16-v3 $BASE/v70/g16_v3_clean --hfeat-dir $BASE/data_ext/hfeat --runs-v42 $BASE/runs/v042 --v60-dir $BASE/v60 --v70-dir $BASE/v70 --fresh-dir $BASE/v80/freshpack --v80-out-dir $BASE/v80/outputs --kd-teacher $BASE/v80/zero_val_leak_teacher_val_lupi.npy --kd-w 0.20 --epochs 3 --n-seeds 3 --lr 1.5e-5 --extras-mult 25.0 --wide-mult 40.0 --ndcg-w 0.15 --m-pow 0.20 --use-wide 1 --exclude-scrollmle --include-dec5 --chrono-full-val"

for pair in \
  "ni2_e60:$BASE/ckpts/ni2_e60.pt:2100" \
  "ni2_pop:$BASE/ckpts/ni2_pop.pt:2200" \
  "ni2_v512_full:$BASE/ckpts/ni2_v512_full.pt:2300" \
  "ni2_v512_pop:$BASE/ckpts/ni2_v512_pop.pt:2400" \
  "dcn_e60:$BASE/ckpts/dcn_e60.pt:2500" \
  "slate_e52:$BASE/ckpts/slate_e52.pt:2600" \
  "mt18:$BASE/ckpts/mt18.pt:2700"
do
  IFS=':' read -r nm ckpt sd <<< "$pair"
  echo "=== [FT_reg_v2] $nm (seed_offset=$sd) ==="
  date -u
  python3 -u "$BASE/tools/v090/train_ftreg_v2_gpu.py" \
    --ckpt "$ckpt" --name "v090_ftv2_${nm}" --out-dir "$BASE/v90_out/ftv2_${nm}" \
    --seed-offset "$sd" $COMMON
done
echo "=== [FT_reg_v2 SUITE COMPLETE!] ==="
date -u
