#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
mkdir -p runs/v060/lupi_mt18 runs/v060/lupi_mt17 runs/v060/top32_pretrain_533k runs/v060/gen9_ni2_full_g16

echo "[stageB] === 1/5: Build train hivaze_feats (ctx21, xp_imp_c50, covis3, luo5, gap_share) on 12 CPUs ==="
python3 -u tools/build_hivaze_feats.py \
  --nn-dir /content/avito/artifacts/nn \
  --data-dir /content/avito/data/competition \
  --f32-dir /content/avito/f32 \
  --out-dir /content/avito/hivaze_feats \
  --only ctx,xp,covis,luo,gap --splits train --threads 12

echo "[stageB] === 2/5: Score Clean L4-Safe Teacher (MT18 + MT17) on ALL 3.15M train feeds ==="
python3 -u gpu_v060/score_teacher_l4.py \
  --ckpts MT18=/content/avito/ckpts/MT18_last.pt=0.60 MT17=/content/avito/ckpts/MT17_last.pt=0.40 \
  --out /content/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy

echo "[stageB] === 3/5: 533K-Random-Feed Pretrained Top-32 Pairwise LambdaNDCG + L2-SP Val Adaptation ==="
python3 -u gpu_v060/pretrain_533k_pairwise_reranker_gpu.py \
  --train-base /content/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy \
  --output /content/avito/runs/v060/top32_pretrain_533k \
  --d-model 128 --n-layers 3 --pre-epochs 3 --ft-epochs 6 --batch-size 256 --n-seeds 3

echo "[stageB] === 4/5: Modern LUPI v2 (Test Priv Teacher v053d + L2-SP) on MT18 & MT17 ==="
python3 -u gpu_v060/train_lupi_v2_gpu.py \
  --ckpt /content/avito/ckpts/MT18_last.pt \
  --teacher-test /content/avito/gpu_v060/priv_teacher_test_v053d.npy \
  --output /content/avito/runs/v060/lupi_mt18 \
  --test-epochs 1.8 --lr 2.5e-5 --l2sp-wd 1.0 --temp 1.0

python3 -u gpu_v060/train_lupi_v2_gpu.py \
  --ckpt /content/avito/ckpts/MT17_last.pt \
  --teacher-test /content/avito/gpu_v060/priv_teacher_test_v053d.npy \
  --output /content/avito/runs/v060/lupi_mt17 \
  --test-epochs 1.8 --lr 2.5e-5 --l2sp-wd 1.0 --temp 1.0

echo "[stageB] === 5/6: GEN-9 FLAGSHIP 1 — NextItem-v2 (full_g16 + 584M RoPE Foundation + b_exam + Teacher) ==="
python3 -u gpu_v060/nextitem_v2_gpu.py \
  --view full_g16 --storage cpu \
  --foundation-ckpt /content/avito/runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam /content/avito/gpu_v060/b_exam_curve.npy --exam-alpha 0.45 \
  --teacher /content/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy \
  --max-cand 24576 --max-feeds 384 \
  --epochs 8.0 --output /content/avito/runs/v060/gen9_ni2_full_g16

echo "[stageB] === 6/6: GEN-9 FLAGSHIP 2 — NextItem-v2 POPLIGHT (Lag-Proof Private Fortress + 584M RoPE + b_exam + Teacher) ==="
python3 -u gpu_v060/nextitem_v2_gpu.py \
  --view poplight --storage cpu \
  --foundation-ckpt /content/avito/runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam /content/avito/gpu_v060/b_exam_curve.npy --exam-alpha 0.45 \
  --teacher /content/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy \
  --max-cand 24576 --max-feeds 384 --seed 2002 \
  --epochs 8.0 --output /content/avito/runs/v060/gen9_ni2_poplight

echo "[stageB] === ALL STAGE-B FLAGSHIP JOBS COMPLETE ==="
