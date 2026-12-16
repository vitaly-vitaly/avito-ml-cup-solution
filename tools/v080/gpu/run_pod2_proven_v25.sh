#!/usr/bin/env bash
set -euo pipefail
export BASE=/workspace/avito
export PYTHONPATH=$BASE
export PYTHONUNBUFFERED=1
cd $BASE

echo "=== [POD 2 RESUME 1/2] NextItem-v2.5-RoPE-512 POPLIGHT (2.50 total ep w/ FULL 25% WSD Cooldown!) ==="
date -u
cp -f $BASE/v80/outputs/ni2_v512_pop/best_qsm.pt $BASE/v80/outputs/ni2_v512_pop/step4k_init.pt
python3 $BASE/tools/v080/gpu/nextitem_v25_resume_gpu.py \
  --resume $BASE/v80/outputs/ni2_v512_pop/step4k_init.pt \
  --nn-dir $BASE/artifacts/nn \
  --data-dir $BASE/data/competition \
  --hfeat-dir $BASE/data_ext/hfeat \
  --f32-dir $BASE/data_ext/f32 \
  --g16-dir $BASE/data_ext/global16 \
  --phi-npz $BASE/runs/v042/f5_physics.npz \
  --p-rand $BASE/artifacts/random_feeds/train_adv.npy \
  --b-exam $BASE/v60/b_exam_curve.npy \
  --exam-alpha 0.65 \
  --exam-mode prod_only \
  --teacher $BASE/v80/outputs/gen11_super_teacher_fp16.npy \
  --teacher-weight 0.52 \
  --max-cand 28672 \
  --max-feeds 448 \
  --epochs 2.20 \
  --warmup-steps 400 \
  --cooldown-frac 0.25 \
  --lr 1.5e-3 \
  --found-lr-mult 0.30 \
  --eval-every 4000 \
  --seed 3312 \
  --storage cpu \
  --output $BASE/v80/outputs/ni2_v512_pop

echo "=== [POD 2 RESUME 2/2] Wave-3A 800k-Feed GPU GBDT POPLIGHT (Lag-Proof CB + XGB CUDA w/ Gen-11 KD!) ==="
date -u
python3 $BASE/tools/v080/gpu/train_s1_gbdt_1m_gpu.py \
  --nn-dir $BASE/artifacts/nn \
  --f32-dir $BASE/data_ext/f32 \
  --hfeat-dir $BASE/data_ext/hfeat \
  --teacher $BASE/v80/outputs/gen11_super_teacher_fp16.npy \
  --out-dir $BASE/v80/outputs/s1_gbdt_1m_pop \
  --n-tr-feeds 800000 \
  --n-es-feeds 50000 \
  --alpha-kd 0.25 \
  --temp-kd 1.0 \
  --poplight \
  --tag S1_GPU1M_Pop

echo "=== [POD 2 PROVEN SPRINT COMPLETE!] ==="
date -u
