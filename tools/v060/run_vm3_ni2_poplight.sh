#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/v060/gen9_ni2_poplight runs/v060/ftreg_base_ni2_poplight runs/v060/ftreg_live_ni2_poplight runs/v060/lupi3_ni2_poplight

echo "[vm3-pop] === 1/5: Convert val/test ctx21 & build train ctx,xp ONLY (~10m! ZERO covis/g16/luo!) ==="
python3 -c 'import numpy as np; from pathlib import Path
for sp in ("val","test"):
    d=Path("/content/avito/hivaze_feats")/sp
    for b in ("ctx21","covis3","luo5"):
        p32,p16=d/f"{b}_f32.npy",d/f"{b}.npy"
        if p32.exists():
            a=np.load(p32)
            if b in ("covis3","luo5"): a=np.log1p(np.maximum(a,0.0))
            np.save(p16,a.astype(np.float16))'
if [ ! -f hivaze_feats/train/ctx21.npy ] || [ ! -f hivaze_feats/train/xp_imp_c50.npy ]; then
  python3 -u tools/build_hivaze_feats.py \
    --nn-dir /content/avito/artifacts/nn \
    --data-dir /content/avito/data/competition \
    --f32-dir /content/avito/f32 \
    --out-dir /content/avito/hivaze_feats \
    --only ctx,xp --splits train --threads 12
fi

echo "[vm3-pop] === 2/5: Gen-9 NextItem-v2 POPLIGHT (3.00 ep WSD + 584M RoPE + prod b_exam=0.20 + cached MT18) ==="
TEACH_ARGS=""
if [ -f hivaze_feats/train/clean_mt18_teacher_fp16.npy ]; then
  TEACH_ARGS="--teacher hivaze_feats/train/clean_mt18_teacher_fp16.npy --teacher-weight 0.55"
  echo "[vm3-pop] Using locally synced clean_mt18_teacher_fp16.npy (0m!)!"
fi
python3 -u gpu_v060/nextitem_v2_gpu.py \
  --view poplight --storage cpu \
  --foundation-ckpt runs/v060/foundation_rope_584m/foundation_best.pt \
  --b-exam gpu_v060/b_exam_curve.npy --exam-alpha 0.20 --exam-mode prod_only \
  $TEACH_ARGS \
  --d-model 256 --n-cross 3 --n-blocks 3 --tabm-k 8 --epochs 3.00 \
  --warmup-steps 500 --max-cand 24576 --max-feeds 384 --eval-every 4000 --seed 2101 \
  --output runs/v060/gen9_ni2_poplight

CKPT="runs/v060/gen9_ni2_poplight/best_qsm.pt"
[ -f "$CKPT" ] || CKPT="runs/v060/gen9_ni2_poplight/last.pt"

echo "[vm3-pop] === 3/5: ZERO-luo11 FT_reg_BASE on Gen-9 NextItem-v2 POPLIGHT ==="
python3 -u gpu_v060/train_ft_reg_live_gpu.py \
  --ckpt "$CKPT" \
  --gsvd-dir /content/avito/runs/v042/graph_svd64 \
  --found12-dir /content/avito/gpu_v060/outputs/foundation_rope_584m \
  --behav12-dir /content/avito/gpu_v060/outputs/behav_metric \
  --no-luo11 1 --include-live 0 --epochs 3 --n-seeds 2 --lr 1.5e-5 --extras-mult 25.0 --l2sp-wd 1.0 \
  --max-cand 16384 --max-feeds 192 \
  --output runs/v060/ftreg_base_ni2_poplight

echo "[vm3-pop] === 4/5: ZERO-luo11 FT_reg_LIVE on Gen-9 NextItem-v2 POPLIGHT ==="
python3 -u gpu_v060/train_ft_reg_live_gpu.py \
  --ckpt "$CKPT" \
  --gsvd-dir /content/avito/runs/v042/graph_svd64 \
  --found12-dir /content/avito/gpu_v060/outputs/foundation_rope_584m \
  --behav12-dir /content/avito/gpu_v060/outputs/behav_metric \
  --live-dir /content/avito/live_feats \
  --no-luo11 1 --include-live 1 --epochs 3 --n-seeds 2 --lr 1.5e-5 --extras-mult 25.0 --l2sp-wd 1.0 \
  --max-cand 16384 --max-feeds 192 \
  --output runs/v060/ftreg_live_ni2_poplight

echo "[vm3-pop] === 5/5: LUPI v3 on Gen-9 NextItem-v2 POPLIGHT (gentle L2-SP=2.5) ==="
python3 -u gpu_v060/train_lupi_v2_gpu.py \
  --ckpt "$CKPT" \
  --teacher-test gpu_v060/priv_teacher_test_v060m1.npy \
  --test-epochs 1.5 --lr 1.2e-5 --l2sp-wd 2.5 --pseudo-w 1.5 --priv-boost 2.5 \
  --max-cand 12288 --max-feeds 128 --seed 911 \
  --output runs/v060/lupi3_ni2_poplight

echo "[vm3-pop] === ALL POPLIGHT PIPELINE COMPLETE ==="
