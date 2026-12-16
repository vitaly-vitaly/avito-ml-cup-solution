#!/usr/bin/env bash
# Wave B v2 on L40S: 3 diverse MegaGraft v2 upgrades (L1 soft, M4 soft+lam, L2 bce+listwise)
# Stage 1: FROZEN BACKBONE warmup of zero-init MegaGraft adapters on ALL 292,794 randomized feeds (sdays>=5, ZERO prod bias!)
#          -> 0.3959 protected at step 0, adapters climb smoothly for 2.5 epochs (~7 min)!
# Stage 2: GENTLE JOINT UNFREEZE (backbone lr=1.5e-5, graft lr=8e-5) for 1.5 epochs on 292k randomized feeds (~5 min)!
set -euo pipefail
cd /workspace/avito

mkdir -p runs/v042
nvidia-cuda-mps-control -d 2>/dev/null || true

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

run_v2() {
  local NAME=$1
  local BASE=$2
  shift 2
  local ARGS=("$@")

  echo "=== [${NAME}] Stage 1: Frozen-Backbone Graft Warmup (292k random feeds, sdays>=5, 2.5 ep) ==="
  python3 -u -m avito.megagraft \
    --f32-dir /workspace/avito/f32 \
    --g16-dir /workspace/avito/global16 \
    --base-ckpt "${BASE}" \
    --output "runs/v042/${NAME}_s1" \
    --freeze-backbone --add-domain 0 \
    --min-adv 0.50 --min-ts 1789074048 \
    --epochs 2.5 --lr 4.0e-5 --graft-lr 4.0e-4 --wd 0.01 --budget 8000 \
    --pos-aux 0.0 --eval-every 1500 --ema 0.998 --workers 3 --threads 2 --predict-test \
    "${ARGS[@]}"

  echo "=== [${NAME}] Stage 2: Gentle Joint Unfreeze (292k random feeds, sdays>=5, 1.5 ep, lr=1.5e-5) ==="
  python3 -u -m avito.megagraft \
    --f32-dir /workspace/avito/f32 \
    --g16-dir /workspace/avito/global16 \
    --base-ckpt "runs/v042/${NAME}_s1/best.pt" \
    --output "runs/v042/${NAME}" \
    --min-adv 0.50 --min-ts 1789074048 \
    --epochs 1.5 --lr 1.5e-5 --graft-lr 8.0e-5 --wd 0.005 --budget 8000 \
    --pos-aux 0.0 --eval-every 1200 --ema 0.999 --workers 3 --threads 2 --predict-test \
    "${ARGS[@]}"
}

run_v2 MG1_L1_soft runs/seq/pod_sync2/L1/best.pt \
  --use-g16 1 --g-drop 0.15 --soft-target 1 --listwise 0.06 --lambda-w 0.03 --seed 101 \
  > runs/v042/MG1_v2.log 2>&1 &
PID1=$!

run_v2 MG2_M4_soft runs/takeover/2026-11-17/remote4090/M4/best.pt \
  --use-g16 1 --g-drop 0.15 --soft-target 1 --listwise 0.08 --lambda-w 0.04 --seed 202 \
  > runs/v042/MG2_v2.log 2>&1 &
PID2=$!

run_v2 MG3_L2_bce runs/seq/pod_sync2/L2/best.pt \
  --use-g16 1 --g-drop 0.10 --soft-target 0 --bce 1.0 --listwise 0.08 --lambda-w 0.04 --seed 303 \
  > runs/v042/MG3_v2.log 2>&1 &
PID3=$!

echo "Launched Wave B v2 MegaGraft PIDs: $PID1 $PID2 $PID3"
wait $PID1 $PID2 $PID3
echo "=== WAVE B v2 MEGAGRAFT (MG1-MG3) COMPLETE! ==="
