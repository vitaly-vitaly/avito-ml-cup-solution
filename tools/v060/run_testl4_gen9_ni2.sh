#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
mkdir -p runs/v060/gen9_ni2_full_g16 runs/v060/gen9_ni2_poplight

echo "[ni2-gen9] === 1/2: GEN-9 FLAGSHIP 1 — NextItem-v2 (full_g16 + 584M RoPE + b_exam + Teacher, 3.5 ep WSD) ==="
if [ ! -f runs/v060/gen9_ni2_full_g16/val_scores.npy ]; then
  python3 -u gpu_v060/nextitem_v2_gpu.py \
    --view full_g16 --storage cpu \
    --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
    --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.45 --exam-mode all \
    --teacher hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.50 \
    --d-model 320 --n-cross 3 --n-blocks 3 --tabm-k 12 --epochs 3.5 \
    --max-cand 24576 --max-feeds 384 --eval-every 4500 --seed 2001 \
    --output runs/v060/gen9_ni2_full_g16
else
  echo "[ni2-gen9] gen9_ni2_full_g16 already done, skipping."
fi

echo "[ni2-gen9] === 2/2: GEN-9 FLAGSHIP 2 — NextItem-v2 (poplight LAG-PROOF PRIVATE FORTRESS, 3.5 ep WSD) ==="
if [ ! -f runs/v060/gen9_ni2_poplight/val_scores.npy ]; then
  python3 -u gpu_v060/nextitem_v2_gpu.py \
    --view poplight --storage cpu \
    --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
    --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.45 --exam-mode all \
    --teacher hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.45 \
    --d-model 320 --n-cross 3 --n-blocks 3 --tabm-k 12 --epochs 3.5 \
    --max-cand 24576 --max-feeds 384 --eval-every 4500 --seed 2002 \
    --output runs/v060/gen9_ni2_poplight
else
  echo "[ni2-gen9] gen9_ni2_poplight already done, skipping."
fi

echo "[ni2-gen9] === BOTH GEN-9 NEXTITEM-V2 FLAGSHIPS COMPLETE ==="
