#!/usr/bin/env bash
# Regularized Low-LR L2-SP 5-Fold Fine-Tuning (`FT_reg`) for Gen-7/Gen-8 Flagships!
# Fixes backbone overfitting observed on large d=256/320 NextItemCrossSetRankers (NI3: +0.0073 QSM, NI4: +0.0129 QSM)
# while preserving full learning rate on the 68-feature gk26 finetune_mlp (lr=1.5e-5 * 25 = 3.75e-4)!
set -euo pipefail
cd /workspace/avito
export PYTHONPATH=/workspace/avito
export OPENBLAS_NUM_THREADS=4

OUT=/workspace/avito/runs/gen7

for NAME in NI4_full_luo_g16_next2_d320 NI5_poplight_next2_d320 NI3_full_g16_next_deep NI1_full_g16_next; do
  CKPT="${OUT}/${NAME}/last.pt"
  if [ ! -f "${CKPT}" ]; then
    echo "[SKIP] Missing ${CKPT}"
    continue
  fi
  echo "================================================================"
  echo "=== [FT_reg] L2-SP Low-LR 5-fold gk26 FT for ${NAME} ==="
  echo "================================================================"
  python3 -u -m tools.finetune_muon_tabr \
    --ckpt "${CKPT}" \
    --output "${OUT}/FT_reg_${NAME}" \
    --seed42-folds \
    --folds 5 --seeds 1 --epochs 3 --lr 1.5e-5 --extras-mult 25.0 --wd 0.05 --l2sp-wd 1.0 \
    > "${OUT}/FT_reg_${NAME}.log" 2>&1
  tail -n 12 "${OUT}/FT_reg_${NAME}.log"
done

echo "=== FT_reg COMPLETE! ==="
