#!/usr/bin/env bash
# Wave 1 on RTX 5090 (32GB):
#   Phase 1A (~15-18 min): Clean FT533v2 (soft=False, st_drop=0.15, fixed 1600 steps EMA -> ZERO val cherry-picking!)
#                          across ALL 12 base backbones (L1..L6, M4..M9) in 3 waves of 4 parallel MPS jobs!
#   Phase 1B (~25-30 min): Apples-to-apples 2-Epoch Pilot (stop-step=50,000 at budget=9000 ~= 1.85 epochs!) of BOTH
#                          Next-Gen Full-3.15M-Feed Architectures IN PARALLEL under MPS:
#                            - MR2_MegaV2   : MegaRankerV2 (d=320, 4L, f32, RichBias8, RichCross, Hadamard, DCNv2, g16, st_drop=0.25)
#                            - DIR1_DeepInt : DeepInteractRanker (d=320, 4L, f32, Periodic, Conv+BiGRU, 8-Caps, EdgeMLP, SwiGLU, NO g16, st_drop=0.25)
set -euo pipefail
cd /workspace/avito

nvidia-cuda-mps-control -d 2>/dev/null || true
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p runs/v044/ft533_v2 runs/v044/MR2_MegaV2 runs/v044/DIR1_DeepInt

echo "=== [PHASE 1A] CLEAN FT533v2 (soft=False, st_drop=0.15, 1600 steps) ON ALL 12 BACKBONES ==="
run_ft() {
  local name=$1 ckpt=$2 seed=$3
  if [ -f "runs/v044/ft533_v2/${name}/test_scores.npy" ]; then
    echo "  skip $name (already done)"
    return 0
  fi
  python3 -u -m tools.finetune_533k_random_gpu \
    --base-ckpt "$ckpt" \
    --output "runs/v044/ft533_v2/${name}" \
    --steps 1600 --lr 1.5e-5 --listwise 0.10 --soft-target 0 --st-drop 0.15 --ema 0.9985 \
    --eval-every 800 --workers 2 --seed "$seed" \
    > "runs/v044/ft533_v2/${name}.log" 2>&1
}

echo "--- Wave 1/3: L1, L2, L3, L4 ---"
run_ft L1 runs/seq/pod_sync2/L1/best.pt 801 &
run_ft L2 runs/seq/pod_sync2/L2/best.pt 802 &
run_ft L3 runs/seq/pod_sync2/L3/best.pt 803 &
run_ft L4 runs/seq/pod_sync2/L4/best.pt 804 &
wait
tail -n 2 runs/v044/ft533_v2/L{1,2,3,4}.log

echo "--- Wave 2/3: L5, L6, M4, M5 ---"
run_ft L5 runs/seq/pod_sync2/L5/best.pt 805 &
run_ft L6 runs/seq/pod_sync2/L6/best.pt 806 &
run_ft M4 runs/takeover/2026-11-17/remote4090/M4/best.pt 807 &
run_ft M5 runs/takeover/2026-11-17/remote4090/M5/best.pt 808 &
wait
tail -n 2 runs/v044/ft533_v2/L5.log runs/v044/ft533_v2/L6.log runs/v044/ft533_v2/M4.log runs/v044/ft533_v2/M5.log

echo "--- Wave 3/3: M6, M7, M8, M9 ---"
run_ft M6 runs/takeover/2026-11-17/remote4090/M6/best.pt 809 &
run_ft M7 runs/takeover/2026-11-17/remote4090/M7/best.pt 810 &
run_ft M8 runs/takeover/2026-11-17/remote4090/M8/best.pt 811 &
run_ft M9 runs/takeover/2026-11-17/remote4090/M9/best.pt 812 &
wait
tail -n 2 runs/v044/ft533_v2/M{6,7,8,9}.log

echo "=== [PHASE 1B] 2-EPOCH PILOT (50k steps @ budget=9000) OF MR2_MegaV2 & DIR1_DeepInt IN PARALLEL! ==="
python3 -u -m avito.megaranker_v2 \
  --f32-dir /workspace/avito/f32 --g16-dir /workspace/avito/global16 \
  --output runs/v044/MR2_MegaV2 \
  --epochs 12.0 --stop-step 50000 --lr 7e-4 --wd 0.02 --budget 9000 \
  --d 320 --heads 8 --set-layers 4 --hist-layers 1 --use-g16 1 --st-drop 0.25 --g-drop 0.25 \
  --bce 1.0 --listwise 0.04 --pos-aux 1.25 --pos-pair 1.0 --ema 0.9998 \
  --eval-every 10000 --threads 3 --workers 4 --seed 901 --device cuda \
  > runs/v044/MR2_MegaV2.log 2>&1 &
P1=$!

python3 -u -m avito.deep_interact_ranker \
  --f32-dir /workspace/avito/f32 \
  --output runs/v044/DIR1_DeepInt \
  --epochs 12.0 --stop-step 50000 --lr 7e-4 --wd 0.02 --budget 9000 \
  --d 320 --heads 8 --set-layers 4 --n-caps 8 --st-drop 0.25 \
  --bce 1.0 --listwise 0.04 --pos-aux 1.25 --pos-pair 1.0 --ema 0.9998 \
  --eval-every 10000 --threads 3 --workers 4 --seed 902 --device cuda \
  > runs/v044/DIR1_DeepInt.log 2>&1 &
P2=$!

wait $P1 $P2
echo "=== WAVE 1 COMPLETE! ==="
tail -n 10 runs/v044/MR2_MegaV2.log runs/v044/DIR1_DeepInt.log
