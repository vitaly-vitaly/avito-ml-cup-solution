#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
mkdir -p runs/v060/dcn_v2_full_g16 runs/v060/sim_ndcg_full_g16

# Verify all prerequisites exist (Wave-1+2 + foundation_best.pt synced from test_l4hm)
test -f artifacts/nn/train/item_id.npy
test -f f32/train_f1.npy
test -f global16/train_g16.npy
test -f runs/v060/foundation_rope_584m/foundation_best.pt

echo "[g2-gen9] === 1/5: Build train hivaze_feats (ctx,xp,covis,luo,gap) ==="
if [ ! -f hivaze_feats/train/ctx21.npy ] && [ ! -f hivaze_feats/train/ctx21_f32.npy ]; then
  python3 -u tools/build_hivaze_feats.py \
    --nn-dir /content/avito/artifacts/nn \
    --data-dir /content/avito/data/competition \
    --f32-dir /content/avito/f32 \
    --out-dir /content/avito/hivaze_feats \
    --only ctx,xp,covis,luo,gap --splits train --threads 12
else
  echo "[g2-gen9] train hivaze_feats already built, skipping."
fi

echo "[g2-gen9] === 2/5: Score clean MT18+MT17 teacher on 3.15M train feeds (CPU-safe MmapFastSplit) ==="
if [ ! -f hivaze_feats/train/clean_mt18_teacher_fp16.npy ]; then
  python3 -u gpu_v060/score_teacher_l4.py \
    --ckpts MT18=/content/avito/ckpts/MT18_last.pt=0.60 MT17=/content/avito/ckpts/MT17_last.pt=0.40 \
    --out /content/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy
else
  echo "[g2-gen9] clean_mt18_teacher_fp16.npy already exists, skipping."
fi

echo "[g2-gen9] === 3/5: Gen-9 Family 2: DCNTabM-v2 (3.0 ep WSD + RoPE-584M + Exam-Debias + Distill) ==="
if [ ! -f runs/v060/dcn_v2_full_g16/val_scores_qsm.npy ]; then
  python3 -u gpu_v060/train_dcn_v2_gpu.py \
    --view full_g16 --storage cpu \
    --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
    --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.45 \
    --teacher hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.50 \
    --d-model 320 --n-dcn-layers 6 --tabm-k 12 --epochs 3.0 \
    --max-cand 24576 --max-feeds 384 --eval-every 4000 --seed 2101 \
    --output runs/v060/dcn_v2_full_g16
fi

echo "[g2-gen9] === 4/5: Gen-9 Family 3: SIM-NDCG (3.0 ep WSD + Dual-GSU + ApproxNDCG + RoPE-584M) ==="
if [ ! -f runs/v060/sim_ndcg_full_g16/val_scores_qsm.npy ]; then
  python3 -u gpu_v060/train_sim_ndcg_gpu.py \
    --view full_g16 --storage cpu \
    --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
    --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.45 \
    --teacher hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.40 \
    --d-model 256 --tabm-k 8 --ndcg-w 0.25 --epochs 3.0 \
    --max-cand 24576 --max-feeds 384 --eval-every 4000 --seed 2201 \
    --output runs/v060/sim_ndcg_full_g16
fi

echo "[g2-gen9] === 5/5: Gen-9 Family 5: SlatePair-v2 (2.5 ep WSD, End-to-End 8-Edge Slate Transformer) ==="
if [ ! -f runs/v060/slatepair_v2_full_g16/val_scores_qsm.npy ]; then
  python3 -u gpu_v060/train_slatepair_v2_gpu.py \
    --view full_g16 --storage cpu \
    --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
    --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.45 \
    --teacher hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.45 \
    --d-model 256 --n-slate-layers 2 --n-heads 8 --tabm-k 8 --ndcg-w 0.20 --epochs 2.5 \
    --max-cand 16384 --max-feeds 256 --eval-every 5000 --seed 2301 \
    --output runs/v060/slatepair_v2_full_g16
fi

echo "[g2-gen9] === ALL GEN-9 DCNTabM-v2, SIM-NDCG & SlatePair-v2 STAGE-1 MODELS COMPLETE ==="
