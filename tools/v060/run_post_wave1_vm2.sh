#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito

CKPT="runs/v060/dcn_v2_full_g16/best_qsm.pt"
[ -f "$CKPT" ] || CKPT="runs/v060/dcn_v2_full_g16/best.pt"
echo "[post-vm2] Using checkpoint: $CKPT"

echo "[post-vm2] === 1/4: LUPI v3 on Gen-9 DCNTabM-v2 (v060m1 0.40346 LB teacher, L2-SP wd=1.0) ==="
python3 -u gpu_v060/train_lupi_v2_gpu.py \
  --ckpt "$CKPT" \
  --teacher-test gpu_v060/priv_teacher_test_v060m1.npy \
  --test-epochs 1.8 --lr 2.5e-5 --l2sp-wd 1.0 --priv-boost 2.5 --seed 941 \
  --output runs/v060/lupi3_dcn_v2_full_g16

echo "[post-vm2] === 2/4: ZERO-luo11 FT_reg_BASE on Gen-9 DCNTabM-v2 (gk26+gsvd64+found12+behav12) ==="
python3 -u gpu_v060/train_ft_reg_live_gpu.py \
  --ckpt "$CKPT" \
  --gsvd-dir /content/avito/runs/v042/graph_svd64 \
  --found12-dir /content/avito/gpu_v060/outputs/foundation_rope_584m \
  --behav12-dir /content/avito/gpu_v060/outputs/behav_metric \
  --no-luo11 1 --include-live 0 --epochs 3 --n-seeds 2 --lr 1.5e-5 --extras-mult 25.0 --l2sp-wd 1.0 \
  --output runs/v060/ftreg_base_dcn_v2_full_g16

echo "[post-vm2] === 3/4: ZERO-luo11 FT_reg_LIVE on Gen-9 DCNTabM-v2 (+LG33+SEM17!) ==="
python3 -u gpu_v060/train_ft_reg_live_gpu.py \
  --ckpt "$CKPT" \
  --gsvd-dir /content/avito/runs/v042/graph_svd64 \
  --found12-dir /content/avito/gpu_v060/outputs/foundation_rope_584m \
  --behav12-dir /content/avito/gpu_v060/outputs/behav_metric \
  --live-dir /content/avito/live_feats \
  --no-luo11 1 --include-live 1 --epochs 3 --n-seeds 2 --lr 1.5e-5 --extras-mult 25.0 --l2sp-wd 1.0 \
  --output runs/v060/ftreg_live_dcn_v2_full_g16

echo "[post-vm2] === 4/4: ZERO-luo11 FT_reg_LIVE on MT18_last.pt (direct A/B vs old luo11-poisoned FT_MT18!) ==="
python3 -u gpu_v060/train_ft_reg_live_gpu.py \
  --ckpt /content/avito/ckpts/MT18_last.pt \
  --gsvd-dir /content/avito/runs/v042/graph_svd64 \
  --found12-dir /content/avito/gpu_v060/outputs/foundation_rope_584m \
  --behav12-dir /content/avito/gpu_v060/outputs/behav_metric \
  --live-dir /content/avito/live_feats \
  --no-luo11 1 --include-live 1 --epochs 3 --n-seeds 2 --lr 1.5e-5 --extras-mult 25.0 --l2sp-wd 1.0 \
  --output runs/v060/ftreg_live_mt18

echo "[post-vm2] === ALL POST-WAVE1 DCN+MT18 JOBS COMPLETE ==="
