#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/v060/sim_ndcg_full_g16 runs/v060/ftreg_base_sim_ndcg runs/v060/ftreg_live_sim_ndcg runs/v060/lupi3_sim_ndcg

echo "[vm4-sim] === 1/5: Build train hivaze_feats (ctx,xp,covis,gap — NO luo!) ==="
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
fi

if [ ! -f hivaze_feats/train/clean_mt18_teacher_fp16.npy ]; then
  echo "[vm4-sim] Scoring MT18 teacher fallback (~25m)..."
  python3 -u gpu_v060/score_teacher_l4.py \
    --ckpts MT18=/content/avito/ckpts/MT18_last.pt=1.0 \
    --out /content/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy
else
  echo "[vm4-sim] Using locally synced clean_mt18_teacher_fp16.npy (0m!)!"
fi

echo "[vm4-sim] === 2/5: Gen-9 SIM-NDCG full_g16 (Dual-GSU + Direct ApproxNDCG + b_exam=0.25 + 2.4 ep WSD) ==="
python3 -u gpu_v060/train_sim_ndcg_gpu.py \
  --view full_g16 --storage cpu \
  --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.25 \
  --teacher hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.45 \
  --ndcg-w 0.25 --d-model 256 --tabm-k 8 --epochs 2.40 \
  --max-cand 24576 --max-feeds 384 --eval-every 4000 --seed 2201 \
  --output runs/v060/sim_ndcg_full_g16

CKPT="runs/v060/sim_ndcg_full_g16/best_qsm.pt"
[ -f "$CKPT" ] || CKPT="runs/v060/sim_ndcg_full_g16/best.pt"

echo "[vm4-sim] === 3/5: ZERO-luo11 FT_reg_BASE on Gen-9 SIM-NDCG ==="
python3 -u gpu_v060/train_ft_reg_live_gpu.py \
  --ckpt "$CKPT" \
  --gsvd-dir /content/avito/runs/v042/graph_svd64 \
  --found12-dir /content/avito/gpu_v060/outputs/foundation_rope_584m \
  --behav12-dir /content/avito/gpu_v060/outputs/behav_metric \
  --no-luo11 1 --include-live 0 --epochs 3 --n-seeds 2 --lr 1.5e-5 --extras-mult 25.0 --l2sp-wd 1.0 \
  --max-cand 16384 --max-feeds 192 \
  --output runs/v060/ftreg_base_sim_ndcg

echo "[vm4-sim] === 4/5: ZERO-luo11 FT_reg_LIVE on Gen-9 SIM-NDCG ==="
python3 -u gpu_v060/train_ft_reg_live_gpu.py \
  --ckpt "$CKPT" \
  --gsvd-dir /content/avito/runs/v042/graph_svd64 \
  --found12-dir /content/avito/gpu_v060/outputs/foundation_rope_584m \
  --behav12-dir /content/avito/gpu_v060/outputs/behav_metric \
  --live-dir /content/avito/live_feats \
  --no-luo11 1 --include-live 1 --epochs 3 --n-seeds 2 --lr 1.5e-5 --extras-mult 25.0 --l2sp-wd 1.0 \
  --max-cand 16384 --max-feeds 192 \
  --output runs/v060/ftreg_live_sim_ndcg

echo "[vm4-sim] === 5/5: LUPI v3 on Gen-9 SIM-NDCG (gentle L2-SP=2.5) ==="
python3 -u gpu_v060/train_lupi_v2_gpu.py \
  --ckpt "$CKPT" \
  --teacher-test gpu_v060/priv_teacher_test_v060m1.npy \
  --test-epochs 1.5 --lr 1.2e-5 --l2sp-wd 2.5 --pseudo-w 1.5 --priv-boost 2.5 \
  --max-cand 12288 --max-feeds 128 --seed 921 \
  --output runs/v060/lupi3_sim_ndcg

echo "[vm4-sim] === ALL SIM-NDCG PIPELINE COMPLETE ==="
