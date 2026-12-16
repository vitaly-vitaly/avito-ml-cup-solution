#!/usr/bin/env bash
# Wave E on L40S (~30 min total):
#   E1 (~10m): 292k-Feed GPU Residual Listwise GBDT Rankers over CAUSAL Graph KNN v4 + ev10 + Global16 + f32 (ZERO val labels!)
#   E2 (~16m): Graph-Injected MegaGraft v3 (MG7_L1_gk, MG8_M4_gk, MG9_L3_gk) with --use-gk26 1!
#   E3 (~4m) : GPU 5-fold user-grouped + forward-verified ftv on MG7..MG9!
set -euo pipefail
cd /workspace/avito

mkdir -p runs/v042
nvidia-cuda-mps-control -d 2>/dev/null || true

export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [WAVE E1/3] 292K-FEED GPU GRAPH-KNN v4 + EV10 + GLOBAL16 LISTWISE RANKERS ==="
python3 -u -m tools.train_292k_graph_rankers_gpu \
  --gk-dir runs/v042/causal_292k_graph_ev \
  --scores-dir runs/v042/random_533k_scores \
  --g16-dir /workspace/avito/global16 \
  --out runs/v042/rankers_292k_graph \
  --device cuda

echo "=== [WAVE E2/3] GRAPH-INJECTED MEGAGRAFT v3 (MG7_L1_gk, MG8_M4_gk, MG9_L3_gk) ==="
run_v3_gk() {
  local NAME=$1
  local BASE=$2
  shift 2
  local ARGS=("$@")

  echo "=== [${NAME}] Stage 1: Frozen-Backbone Graph+Global Graft Warmup (292k random feeds, 2.5 ep) ==="
  python3 -u -m avito.megagraft \
    --f32-dir /workspace/avito/f32 \
    --g16-dir /workspace/avito/global16 \
    --gk26-dir runs/v042/causal_292k_graph_ev \
    --use-gk26 1 \
    --base-ckpt "${BASE}" \
    --output "runs/v042/${NAME}_s1" \
    --freeze-backbone --add-domain 0 \
    --min-adv 0.50 --min-ts 1789074049 \
    --epochs 2.5 --lr 4.0e-5 --graft-lr 4.0e-4 --wd 0.01 --budget 8000 \
    --pos-aux 0.0 --eval-every 1500 --ema 0.998 --workers 3 --threads 2 --predict-test \
    "${ARGS[@]}"

  echo "=== [${NAME}] Stage 2: Gentle Joint Unfreeze (292k random feeds, 1.5 ep, lr=1.5e-5) ==="
  python3 -u -m avito.megagraft \
    --f32-dir /workspace/avito/f32 \
    --g16-dir /workspace/avito/global16 \
    --gk26-dir runs/v042/causal_292k_graph_ev \
    --use-gk26 1 \
    --base-ckpt "runs/v042/${NAME}_s1/best.pt" \
    --output "runs/v042/${NAME}" \
    --min-adv 0.50 --min-ts 1789074049 \
    --epochs 1.5 --lr 1.5e-5 --graft-lr 8.0e-5 --wd 0.005 --budget 8000 \
    --pos-aux 0.0 --eval-every 1200 --ema 0.999 --workers 3 --threads 2 --predict-test \
    "${ARGS[@]}"
}

run_v3_gk MG7_L1_gk runs/seq/pod_sync2/L1/best.pt \
  --use-g16 1 --g-drop 0.15 --soft-target 1 --listwise 0.06 --lambda-w 0.03 --seed 701 \
  > runs/v042/MG7_v3_gk.log 2>&1 &
PID1=$!

run_v3_gk MG8_M4_gk runs/takeover/2026-11-17/remote4090/M4/best.pt \
  --use-g16 1 --g-drop 0.15 --soft-target 1 --listwise 0.08 --lambda-w 0.04 --seed 802 \
  > runs/v042/MG8_v3_gk.log 2>&1 &
PID2=$!

run_v3_gk MG9_L3_gk runs/seq/pod_sync2/L3/best.pt \
  --use-g16 1 --g-drop 0.12 --soft-target 0 --bce 1.0 --listwise 0.08 --lambda-w 0.04 --seed 903 \
  > runs/v042/MG9_v3_gk.log 2>&1 &
PID3=$!

echo "Launched Wave E2 Graph-Injected MegaGraft v3 PIDs: $PID1 $PID2 $PID3"
wait $PID1 $PID2 $PID3

echo "=== [WAVE E3/3] GPU 5-FOLD FTV ON GRAPH-INJECTED MEGAGRAFT v3 (MG7..MG9) ==="
python3 -u -m tools.ftv_gpu_all \
  --gk26-dir runs/v042/causal_292k_graph_ev \
  --ckpts \
    ftv_MG7_gk:runs/v042/MG7_L1_gk/best.pt \
    ftv_MG8_gk:runs/v042/MG8_M4_gk/best.pt \
    ftv_MG9_gk:runs/v042/MG9_L3_gk/best.pt \
  --out runs/v042/ftv_mg_v3_gk --lr 3.0e-5 --epochs 1.5 --train top --device cuda

echo "=== ALL WAVE E (292K GRAPH RANKERS + MEGAGRAFT v3 GRAPH + FTV) COMPLETE! ==="
