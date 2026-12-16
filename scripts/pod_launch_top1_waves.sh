#!/usr/bin/env bash
# Top-1 Master GPU Wave Chain on L40S (~65 min total):
#   Stage 1 (~4m) : Neural F5 Trajectory Transformer (Pure Future Isolation!)
#   Stage 2 (~15m): Wave B v2 MegaGraft (MG1_L1_soft, MG2_M4_soft, MG3_L2_bce)
#   Stage 3 (~15m): Wave C1 v2 MegaGraft (MG4_M5_soft, MG5_L3_soft, MG6_M6_bce)
#   Stage 4 (~8m) : GPU 5-fold user-grouped + forward-verified ftv on ALL 6 MG1..MG6!
#   Stage 5 (~25m): Score ALL 533,841 randomized train feeds (6L+6M) -> Counter-Physics v8 (533k = 4.4x more clicks!)
set -euo pipefail
cd /workspace/avito

echo "=== [STAGE 1/5] NEURAL F5 TRAJECTORY TRANSFORMER ==="
python3 -u -m tools.train_f5_traj_transformer --device cuda --threads 24 --epochs 10 --bs 2048 --lr 1.5e-3

echo "=== [STAGE 2/5] WAVE B v2 MEGAGRAFT (MG1..MG3) ==="
bash scripts/pod_launch_waveB_megagraft.sh

echo "=== [STAGE 3/5] WAVE C1 v2 MEGAGRAFT (MG4..MG6) ==="
bash scripts/pod_launch_waveC_megagraft2.sh

echo "=== [STAGE 4/5] GPU 5-FOLD FTV ON ALL 6 MEGAGRAFT v2 MODELS ==="
python3 -u -m tools.ftv_gpu_all \
  --ckpts \
    ftv_MG1:runs/v042/MG1_L1_soft/best.pt \
    ftv_MG2:runs/v042/MG2_M4_soft/best.pt \
    ftv_MG3:runs/v042/MG3_L2_bce/best.pt \
    ftv_MG4:runs/v042/MG4_M5_soft/best.pt \
    ftv_MG5:runs/v042/MG5_L3_soft/best.pt \
    ftv_MG6:runs/v042/MG6_M6_bce/best.pt \
  --out runs/v042/ftv_mg_v2 --lr 3.0e-5 --epochs 1.5 --train top --device cuda

echo "=== [STAGE 5/5] SCORE 533K RANDOMIZED FEEDS + COUNTER-PHYSICS v8 (533K) ==="
python3 -u -m tools.score_533k_random_gpu --device cuda --budget 24000 --workers 4
python3 -u -m tools.exp_counter_v8_533k_gpu --device cuda --threads 32

echo "=== ALL 5 TOP-1 GPU WAVES COMPLETE! ==="
