#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONUNBUFFERED=1
export PYTHONPATH=/content/avito:/content/avito/gpu_v060

COMMON_ARGS="--no-luo11 1 --include-live 0 \
  --found12-dir /content/avito/gpu_v060/outputs/foundation_rope_584m \
  --behav12-dir /content/avito/gpu_v060/outputs/behav_metric \
  --gsvd-dir /content/avito/runs/v042/graph_svd64 \
  --extra-val /content/avito/v060_feats_fp16/val_gold_ft23.npy \
  --extra-test /content/avito/v060_feats_fp16/test_gold_ft23.npy \
  --epochs 3 --n-seeds 4 --lr 1.5e-5 --extras-mult 25.0 --l2sp-wd 1.0 --wd 0.05"

run_one() {
  local NAME="$1"
  local CKPT="$2"
  local OUT="/content/avito/runs/v060/ftreg_gold4_${NAME}"
  if [ -f "${OUT}/test_ft_scores.npy" ]; then
    echo "[GOLD4] SKIP ${NAME} (already done)"
    return
  fi
  if [ ! -f "${CKPT}" ]; then
    echo "[GOLD4] MISSING CKPT ${CKPT}, skipping ${NAME}"
    return
  fi
  echo "[GOLD4] === Running FT_reg_GOLD4 on ${NAME} ($(date)) ==="
  python3 -u /content/avito/gpu_v060/train_ft_reg_live_gpu.py \
    --ckpt "${CKPT}" --output "${OUT}" ${COMMON_ARGS}
}

run_one "ni2_e60"      "/content/avito/ckpts/ni2_full_g4_e60_best_qsm.pt"
run_one "ni2_poplight" "/content/avito/ckpts/gen9_ni2_poplight_best_qsm.pt"
run_one "slate_e52"    "/content/avito/ckpts/slatepair_v2_g4_e52_best_qsm.pt"
run_one "dcn_w1"       "/content/avito/ckpts/dcn_v2_full_g16_best_qsm.pt"
run_one "mt18"         "/content/avito/ckpts/MT18_last.pt"
run_one "mt17"         "/content/avito/ckpts/MT17_last.pt"
run_one "sim_e34"      "/content/avito/ckpts/sim_qsm_g4_e34_best_qsm.pt"
run_one "dcn_e60"      "/content/avito/ckpts/dcn_v2_g4_e60_best_qsm.pt"

echo "[GOLD4] === ALL FT_reg_GOLD4 COMPLETE ($(date)) ==="
