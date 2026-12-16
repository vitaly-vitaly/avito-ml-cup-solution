#!/usr/bin/env bash
# Wave F on L40S (~18 min total):
#   F1 (~2.5m): 533k Randomized Model-Residual EB (Item + GPU Exact Same-Cat Top-16 Semantic-Twin + Cat x f-Knot, ZERO val labels!)
#   F2 (~15m) : 4 Diverse TopSetGraft Residual Set-Transformers on ALL 292,754 Randomized Feeds (27.2M rows, ZERO val labels!)
#               combining frozen L1/M4 contextualized embeddings + 6L+6M ensemble + CAUSAL Graph KNN v4 + ev10 + Global16 + f32!
set -euo pipefail
cd /workspace/avito

mkdir -p runs/v042/topset_graft
nvidia-cuda-mps-control -d 2>/dev/null || true

export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [WAVE F1/2] 533K RESIDUAL EB ALREADY COMPLETE (skipping if present) ==="
if [ ! -f runs/v042/resid_eb_533k/test_resid_eb_533k.npy ]; then
  python3 -u -m tools.build_533k_residual_eb_gpu \
    --scores-dir runs/v042/random_533k_scores \
    --out runs/v042/resid_eb_533k \
    --device cuda
fi

echo "=== [WAVE F2A/2] TSG1 & TSG2 ALREADY RUN (skipping if present) ==="
if [ ! -f runs/v042/topset_graft/TSG1_L1_self/test_scores.npy ]; then
  python3 -u -m tools.train_top_set_graft \
    --base-ckpt runs/seq/pod_sync2/L1/best.pt \
    --output runs/v042/topset_graft/TSG1_L1_self \
    --d 192 --heads 6 --layers 2 --epochs 1.2 --lr 1.5e-4 --wd 0.05 --budget 12000 --listwise 1.0 --eval-every 400 --seed 101 \
    > runs/v042/topset_graft/TSG1.log 2>&1
fi

echo "=== [WAVE F2B/2] TOPSETGRAFT 6L+6M STACKERS (TSG3_L1_6L6M + TSG4_M4_6L6M in parallel) ==="
python3 -u -m tools.train_top_set_graft \
  --base-ckpt runs/seq/pod_sync2/L1/best.pt \
  --scores-dir runs/v042/random_533k_scores \
  --output runs/v042/topset_graft/TSG3_L1_6L6M \
  --d 256 --heads 8 --layers 2 --epochs 2.0 --lr 2.5e-4 --wd 0.03 --budget 12000 --listwise 1.0 --eval-every 600 --seed 303 \
  > runs/v042/topset_graft/TSG3.log 2>&1 &
P3=$!

python3 -u -m tools.train_top_set_graft \
  --base-ckpt runs/takeover/2026-11-17/remote4090/M4/best.pt \
  --scores-dir runs/v042/random_533k_scores \
  --output runs/v042/topset_graft/TSG4_M4_6L6M \
  --d 256 --heads 8 --layers 2 --epochs 2.0 --lr 2.5e-4 --wd 0.03 --budget 12000 --listwise 1.0 --lam-w 0.02 --eval-every 600 --seed 404 \
  > runs/v042/topset_graft/TSG4.log 2>&1 &
P4=$!
wait $P3 $P4
echo "TSG3 & TSG4 DONE!"
tail -n 3 runs/v042/topset_graft/TSG3.log runs/v042/topset_graft/TSG4.log

echo "=== [WAVE F2C/2] EXTRA DIVERSE BACKBONE TOPSETGRAFTS (TSG5_L3_self + TSG6_L2_6L6M + TSG7_M5_6L6M) ==="
python3 -u -m tools.train_top_set_graft \
  --base-ckpt runs/seq/pod_sync2/L3/best.pt \
  --output runs/v042/topset_graft/TSG5_L3_self \
  --d 192 --heads 6 --layers 2 --epochs 2.0 --lr 2.5e-4 --wd 0.03 --budget 12000 --listwise 1.0 --eval-every 600 --seed 505 \
  > runs/v042/topset_graft/TSG5.log 2>&1 &
P5=$!

python3 -u -m tools.train_top_set_graft \
  --base-ckpt runs/seq/pod_sync2/L2/best.pt \
  --scores-dir runs/v042/random_533k_scores \
  --output runs/v042/topset_graft/TSG6_L2_6L6M \
  --d 256 --heads 8 --layers 2 --epochs 2.0 --lr 2.5e-4 --wd 0.03 --budget 12000 --listwise 1.0 --eval-every 600 --seed 606 \
  > runs/v042/topset_graft/TSG6.log 2>&1 &
P6=$!

python3 -u -m tools.train_top_set_graft \
  --base-ckpt runs/takeover/2026-11-17/remote4090/M5/best.pt \
  --scores-dir runs/v042/random_533k_scores \
  --output runs/v042/topset_graft/TSG7_M5_6L6M \
  --d 256 --heads 8 --layers 2 --epochs 2.0 --lr 2.5e-4 --wd 0.03 --budget 12000 --listwise 1.0 --eval-every 600 --seed 707 \
  > runs/v042/topset_graft/TSG7.log 2>&1 &
P7=$!
wait $P5 $P6 $P7
tail -n 3 runs/v042/topset_graft/TSG5.log runs/v042/topset_graft/TSG6.log runs/v042/topset_graft/TSG7.log

echo "=== [WAVE F3/3] GENTLE PURE-RANDOMIZED 533K FINE-TUNING (L1, L3, M4, M5) ==="
mkdir -p runs/v042/ft533_random
python3 -u -m tools.finetune_533k_random_gpu \
  --base-ckpt runs/seq/pod_sync2/L1/best.pt --output runs/v042/ft533_random/FT533_L1 \
  --epochs 0.8 --lr 1.5e-5 --listwise 0.12 --soft-target 1 --eval-every 1200 --seed 501 \
  > runs/v042/ft533_random/FT533_L1.log 2>&1 &
Q1=$!

python3 -u -m tools.finetune_533k_random_gpu \
  --base-ckpt runs/takeover/2026-11-17/remote4090/M4/best.pt --output runs/v042/ft533_random/FT533_M4 \
  --epochs 0.8 --lr 1.5e-5 --listwise 0.12 --soft-target 1 --eval-every 1200 --seed 502 \
  > runs/v042/ft533_random/FT533_M4.log 2>&1 &
Q2=$!

python3 -u -m tools.finetune_533k_random_gpu \
  --base-ckpt runs/seq/pod_sync2/L3/best.pt --output runs/v042/ft533_random/FT533_L3 \
  --epochs 0.8 --lr 1.5e-5 --listwise 0.12 --soft-target 0 --eval-every 1200 --seed 503 \
  > runs/v042/ft533_random/FT533_L3.log 2>&1 &
Q3=$!
wait $Q1 $Q2 $Q3
tail -n 3 runs/v042/ft533_random/FT533_L1.log runs/v042/ft533_random/FT533_M4.log runs/v042/ft533_random/FT533_L3.log

echo "=== [WAVE F4/4] R292 v2 SLATE-COMPETITION GPU RANKERS (rank:ndcg + XGB d7/d8/LG63 + CB QSM d7) ==="
python3 -u -m tools.train_292k_rankers_v2_gpu --device cuda

echo "=== ALL WAVE F (TSG3..7 + FT533 + R292 v2) COMPLETE! ==="
