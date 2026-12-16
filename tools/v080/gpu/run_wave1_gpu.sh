#!/usr/bin/env bash
set -euo pipefail
# v080 GPU WAVE-1 ONE-COMMAND RUNNER (runs immediately after Stage-A ~29.8GB sync!)
# Usage: bash tools/v080/gpu/run_wave1_gpu.sh /workspace/avito [cuda]

BASE="${1:-/workspace/avito}"
DEV="${2:-cuda}"
PY="${PY:-python3}"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"

mkdir -p "$BASE/v80/outputs/tgv23_gpu" "$BASE/v80/outputs/cplg_v18_gpu" "$BASE/v80/outputs/ftreg_gold6"

echo "=== [WAVE 1A-1] GPU TransGraph-Net v2.3 (Exact-Null, Active-RMS, Periodic Stem, T_opt, dt<=600s, 3 seeds) ==="
$PY -u "$BASE/tools/v080/gpu/train_transgraph_v23_gpu.py" \
  --tg-dir "$BASE/v70/transgraph_v1" \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --behav-ckpt "$BASE/v60/outputs/behav_metric/behav_pure_encoder.pt" \
  --out "$BASE/v80/outputs/tgv23_gpu" \
  --d-seq 128 --d-model 256 --n-layers 4 --n-heads 8 \
  --epochs 6 --lr 1.0e-3 --seeds 801,802,803 --device "$DEV"

echo "=== [WAVE 1A-2] GPU CP_LG_v18_GBDT (T_opt + Normalized CB-QSM + XGB-QSM + LGB-QSM + dt<=600s Forensic54) ==="
$PY -u "$BASE/tools/v080/gpu/train_cplg_v18_gbdt_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" \
  --f32-dir "$BASE/data_ext/f32" \
  --tg-dir "$BASE/v70/transgraph_v1" \
  --out "$BASE/v80/outputs/cplg_v18_gpu"

echo "=== [WAVE 1B] GPU FT_reg_GOLD6 (262 clean zero-luo11 cols, 1/IDCG, 3 seeds x 5 folds + FWD) across ALL 8 Flagships ==="
TEACHER="$BASE/v80/zero_val_leak_teacher_val_lupi.npy"
# First ablate kd_w=0.0 vs 0.25 on ni2_e60 to verify LUPI KD lift cleanly on strict FWD!
if [ -f "$BASE/ckpts/ni2_e60.pt" ]; then
  $PY -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
    --ckpt "$BASE/ckpts/ni2_e60.pt" --name "ni2_e60_nokd" \
    --out-dir "$BASE/v80/outputs/ftreg_gold6/ftreg_gold6_ni2_e60_nokd" \
    --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" --g16-old "$BASE/data_ext/global16" \
    --g16-v3 "$BASE/v70/g16_v3_clean" --hfeat-dir "$BASE/data_ext/hfeat" \
    --runs-v42 "$BASE/runs/v042" --v60-dir "$BASE/v60" \
    --v70-dir "$BASE/v70" --fresh-dir "$BASE/v80/freshpack" \
    --epochs 3 --n-seeds 3 --kd-w 0.0 --device "$DEV"
fi

for NAME in ni2_e60 ni2_pop dcn_e60 slate_e52 sim_e34 mt18 mt17 dcn_w1; do
  CKPT="$BASE/ckpts/${NAME}.pt"
  if [ ! -f "$CKPT" ]; then
    echo "  [SKIP missing $CKPT]"
    continue
  fi
  KD_ARGS=""
  if [ -f "$TEACHER" ]; then
    KD_ARGS="--kd-teacher $TEACHER --kd-w 0.25"
  fi
  $PY -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
    --ckpt "$CKPT" --name "$NAME" \
    --out-dir "$BASE/v80/outputs/ftreg_gold6/ftreg_gold6_${NAME}" \
    --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" --g16-old "$BASE/data_ext/global16" \
    --g16-v3 "$BASE/v70/g16_v3_clean" --hfeat-dir "$BASE/data_ext/hfeat" \
    --runs-v42 "$BASE/runs/v042" --v60-dir "$BASE/v60" \
    --v70-dir "$BASE/v70" --fresh-dir "$BASE/v80/freshpack" \
    --epochs 3 --n-seeds 3 --chrono-full-val --device "$DEV" $KD_ARGS
done

echo "=== [WAVE 1 COMPLETE! Ready to pull back for LB Pair #1 or launch Wave-2!] ==="
