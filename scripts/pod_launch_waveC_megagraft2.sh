#!/usr/bin/env bash
# Wave C1 v2 on L40S: 2nd diverse 3-pack of MegaGraft v2 (M5 soft, L3 soft+lam, M6 bce+listwise)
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

run_v2 MG4_M5_soft runs/takeover/2026-11-17/remote4090/M5/best.pt \
  --use-g16 1 --g-drop 0.15 --soft-target 1 --listwise 0.06 --lambda-w 0.03 --seed 404 \
  > runs/v042/MG4_v2.log 2>&1 &
PID1=$!

run_v2 MG5_L3_soft runs/seq/pod_sync2/L3/best.pt \
  --use-g16 1 --g-drop 0.15 --soft-target 1 --listwise 0.08 --lambda-w 0.04 --seed 505 \
  > runs/v042/MG5_v2.log 2>&1 &
PID2=$!

run_v2 MG6_M6_bce runs/takeover/2026-11-17/remote4090/M6/best.pt \
  --use-g16 1 --g-drop 0.10 --soft-target 0 --bce 1.0 --listwise 0.08 --lambda-w 0.04 --seed 606 \
  > runs/v042/MG6_v2.log 2>&1 &
PID3=$!

echo "Launched Wave C1 v2 MegaGraft PIDs: $PID1 $PID2 $PID3"
wait $PID1 $PID2 $PID3
echo "=== WAVE C1 v2 MEGAGRAFT (MG4-MG6) COMPLETE! ==="
