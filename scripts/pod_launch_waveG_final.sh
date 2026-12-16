#!/usr/bin/env bash
# Wave G Final GPU Grandmaster Finale on L40S (~10 min total):
#   G1 (~3m): GPU Nonlinear Stage-2 Residual Reranker Suite (CB QSM d4/d5/d6 + XGB BCE d4/d5 + XGB rank:ndcg d4 + LGB Soft15)
#   G2 (~6m): 4x Parallel Cross-Fitted Privileged Test Pseudo-Labeling (LUPI, soft=False, ZERO val labels in teacher!)
#             on L1, L2, L3, M4!
set -euo pipefail
cd /workspace/avito

nvidia-cuda-mps-control -d 2>/dev/null || true
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [WAVE G1/2] GPU NONLINEAR STAGE-2 RESIDUAL RERANKER SUITE ==="
python3 -u -m tools.train_val_nonlinear_gpu \
  --bundle runs/v042/waveG_assets/v043_nonlinear_bundle.npz \
  --out runs/v042/nonlinear_qsm_gpu \
  --device cuda

echo "=== [WAVE G2/2] 4x PARALLEL CROSS-FITTED LUPI STUDENTS (L1, L2, L3, M4, soft=False!) ==="
mkdir -p runs/v042/lupi_v043
TEACH=runs/v042/waveG_assets/teacher_test_v043.npy

python3 -u -m tools.train_lupi_student_gpu \
  --base-ckpt runs/seq/pod_sync2/L1/best.pt --teacher-test "$TEACH" \
  --output runs/v042/lupi_v043/LUPI_L1 \
  --steps 1400 --lr 1.2e-5 --listwise 0.04 --pseudo-every 4 --pseudo-w 0.70 --ema 0.9985 --workers 2 --seed 701 \
  > runs/v042/lupi_v043/LUPI_L1.log 2>&1 &
P1=$!

python3 -u -m tools.train_lupi_student_gpu \
  --base-ckpt runs/seq/pod_sync2/L2/best.pt --teacher-test "$TEACH" \
  --output runs/v042/lupi_v043/LUPI_L2 \
  --steps 1400 --lr 1.2e-5 --listwise 0.04 --pseudo-every 4 --pseudo-w 0.70 --ema 0.9985 --workers 2 --seed 702 \
  > runs/v042/lupi_v043/LUPI_L2.log 2>&1 &
P2=$!

python3 -u -m tools.train_lupi_student_gpu \
  --base-ckpt runs/seq/pod_sync2/L3/best.pt --teacher-test "$TEACH" \
  --output runs/v042/lupi_v043/LUPI_L3 \
  --steps 1400 --lr 1.2e-5 --listwise 0.04 --pseudo-every 4 --pseudo-w 0.70 --ema 0.9985 --workers 2 --seed 703 \
  > runs/v042/lupi_v043/LUPI_L3.log 2>&1 &
P3=$!

python3 -u -m tools.train_lupi_student_gpu \
  --base-ckpt runs/takeover/2026-11-17/remote4090/M4/best.pt --teacher-test "$TEACH" \
  --output runs/v042/lupi_v043/LUPI_M4 \
  --steps 1400 --lr 1.2e-5 --listwise 0.04 --pseudo-every 4 --pseudo-w 0.70 --ema 0.9985 --workers 2 --seed 704 \
  > runs/v042/lupi_v043/LUPI_M4.log 2>&1 &
P4=$!

wait $P1 $P2 $P3 $P4
tail -n 4 runs/v042/lupi_v043/LUPI_*.log
echo "=== ALL WAVE G COMPLETE! READY TO PULL & TERMINATE POD! ==="
