#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CKPT="runs/v060/gen9_ni2_full_g16/best_qsm.pt"
[ -f "$CKPT" ] || CKPT="runs/v060/gen9_ni2_full_g16/last.pt"
echo "[post-vm1] Using checkpoint: $CKPT"

echo "[post-vm1] === 1/3: ZERO-luo11 FT_reg_BASE on Gen-9 NextItem-v2 (gk26+gsvd64+found12+behav12) ==="
python3 -u gpu_v060/train_ft_reg_live_gpu.py \
  --ckpt "$CKPT" \
  --gsvd-dir /content/avito/runs/v042/graph_svd64 \
  --found12-dir /content/avito/gpu_v060/outputs/foundation_rope_584m \
  --behav12-dir /content/avito/gpu_v060/outputs/behav_metric \
  --no-luo11 1 --include-live 0 --epochs 3 --n-seeds 2 --lr 1.5e-5 --extras-mult 25.0 --l2sp-wd 1.0 \
  --max-cand 16384 --max-feeds 192 \
  --output runs/v060/ftreg_base_ni2_full_g16

echo "[post-vm1] === 2/3: ZERO-luo11 FT_reg_LIVE on Gen-9 NextItem-v2 (+LG33+SEM17 inside Set-Attn!) ==="
python3 -u gpu_v060/train_ft_reg_live_gpu.py \
  --ckpt "$CKPT" \
  --gsvd-dir /content/avito/runs/v042/graph_svd64 \
  --found12-dir /content/avito/gpu_v060/outputs/foundation_rope_584m \
  --behav12-dir /content/avito/gpu_v060/outputs/behav_metric \
  --live-dir /content/avito/live_feats \
  --no-luo11 1 --include-live 1 --epochs 3 --n-seeds 2 --lr 1.5e-5 --extras-mult 25.0 --l2sp-wd 1.0 \
  --max-cand 16384 --max-feeds 192 \
  --output runs/v060/ftreg_live_ni2_full_g16

echo "[post-vm1] === 3/3: LUPI v3 on Gen-9 NextItem-v2 (gentle lr=1.2e-5, L2-SP=2.5, max-cand=12288) ==="
python3 -u gpu_v060/train_lupi_v2_gpu.py \
  --ckpt "$CKPT" \
  --teacher-test gpu_v060/priv_teacher_test_v060m1.npy \
  --test-epochs 1.5 --lr 1.2e-5 --l2sp-wd 2.5 --pseudo-w 1.5 --priv-boost 2.5 \
  --max-cand 12288 --max-feeds 128 --seed 931 \
  --output runs/v060/lupi3_ni2_full_g16

echo "[post-vm1] === ALL POST-WAVE1 NI2 JOBS COMPLETE ==="
