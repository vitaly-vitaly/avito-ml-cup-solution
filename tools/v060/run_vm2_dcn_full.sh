#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
mkdir -p runs/v060/dcn_v2_full_g16

echo "[vm2-dcn] === 1/3: Build train hivaze_feats (ctx,xp,covis,gap — NO luo!) ==="
python3 -c 'import numpy as np; from pathlib import Path
for sp in ("val","test"):
    d=Path("/content/avito/hivaze_feats")/sp
    for b in ("ctx21","covis3","luo5"):
        p32,p16=d/f"{b}_f32.npy",d/f"{b}.npy"
        if p32.exists() and not p16.exists(): np.save(p16,np.load(p32).astype(np.float16))'
if [ ! -f hivaze_feats/train/ctx21.npy ] || [ ! -f hivaze_feats/train/covis3.npy ] || [ ! -f hivaze_feats/train/xp_imp_c50.npy ] || [ ! -f hivaze_feats/train/gap_share.npy ]; then
  python3 -u tools/build_hivaze_feats.py \
    --nn-dir /content/avito/artifacts/nn \
    --data-dir /content/avito/data/competition \
    --f32-dir /content/avito/f32 \
    --out-dir /content/avito/hivaze_feats \
    --only ctx,xp,covis,gap --splits train --threads 12
else
  echo "[vm2-dcn] train hivaze_feats already built, skipping."
fi

echo "[vm2-dcn] === 2/3: Score clean MT18-only teacher on 3.15M train feeds (~25m, zero luo shift!) ==="
if [ ! -f hivaze_feats/train/clean_mt18_teacher_fp16.npy ]; then
  python3 -u gpu_v060/score_teacher_l4.py \
    --ckpts MT18=/content/avito/ckpts/MT18_last.pt=1.0 \
    --out /content/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy
else
  echo "[vm2-dcn] clean_mt18_teacher_fp16.npy already exists, skipping."
fi

echo "[vm2-dcn] === 3/3: Gen-9 DCNTabM-v2 full_g16 (2.8 ep WSD + 584M RoPE + b_exam + MT18 teacher) ==="
python3 -u gpu_v060/train_dcn_v2_gpu.py \
  --view full_g16 --storage cpu \
  --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.45 \
  --teacher hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.50 \
  --d-model 320 --n-dcn-layers 6 --tabm-k 12 --epochs 2.5 \
  --max-cand 24576 --max-feeds 384 --eval-every 4000 --seed 2101 \
  --output runs/v060/dcn_v2_full_g16

echo "[vm2-dcn] === GEN-9 DCNTABM-V2 FULL_G16 COMPLETE ==="
