#!/usr/bin/env bash
# Gold GPU Wave on L40S (~32 min total):
#   Stage 1 (~5m) : Score ALL 533,841 randomized train feeds (6L + 6M) -> runs/v042/random_533k_scores/
#   Stage 2 (~15m): Counter-Physics v8 on ALL 533,841 randomized feeds (4.4x more clicks!) -> runs/v042/counter_v8_533k/
#   Stage 3 (~12m): 292k-Feed GPU Listwise GBDT Rankers over CAUSAL Graph KNN v4 + ev10 + Global16 + f32 (27.2M rows, ZERO val labels!) -> runs/v042/rankers_292k_graph/
set -euo pipefail
cd /workspace/avito

mkdir -p runs/v042
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [GOLD 1/3] SCORE ALL 533,841 RANDOMIZED FEEDS (6L + 6M) ==="
python3 -u -m tools.score_533k_random_gpu --device cuda --budget 24000 --workers 4

echo "=== [GOLD 2/3] COUNTER-PHYSICS v8 ON ALL 533,841 RANDOMIZED FEEDS ==="
python3 -u -m tools.exp_counter_v8_533k_gpu --device cuda --threads 32

echo "=== [GOLD 3/3] 292K-FEED GPU LISTWISE GRAPH-KNN v4 + EV10 + GLOBAL16 RANKERS ==="
python3 -u -m tools.train_292k_graph_rankers_gpu \
  --gk-dir runs/v042/causal_292k_graph_ev \
  --scores-dir runs/v042/random_533k_scores \
  --g16-dir /workspace/avito/global16 \
  --out runs/v042/rankers_292k_graph \
  --device cuda

echo "=== ALL 3 GOLD GPU STAGES COMPLETE! ==="
