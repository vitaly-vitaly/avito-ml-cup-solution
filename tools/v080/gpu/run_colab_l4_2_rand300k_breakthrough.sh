#!/usr/bin/env bash
# =============================================================================
# COLAB L4 #2 (`avito_gpu3`) BREAKTHROUGH SUITE:
#   1. Pure Unconfounded Randomized-Feed Deconfounding (`380k` `p_rand>=0.65` feeds, ZERO val labels!)
#      on `MT26-d384-6L-CleanKD` (~25m -> directly tests +0.002-0.004 zero-shot jump!)
#   2. Pure Unconfounded Randomized-Feed Deconfounding on `NI2-v512-Full` (~25m!)
#   3. MT27-d384-6L-PLR-Omega (`use_plr=1`, `alpha=0.0` pure domain-mix scaling `MT20`'s 0.40318 recipe
#      4x larger, distilled from `gen11_super_teacher_fp16` 0.4025+ — NOT weak 0.3979 teacher!)
# =============================================================================
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

echo "=== [BREAKTHROUGH 1/3] Pure Randomized-380K Deconfounding on MT26-d384-6L ==="
date -u
python3 -u "$BASE/tools/v080/gpu/finetune_rand300k_gpu.py" \
  --resume "$BASE/v80/ckpts/mt26_ckd_full_best_qsm.pt" \
  --output "$BASE/v80/outputs/mt26_rand380k_deconf" \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --prand-min 0.65 --b-exam "$BASE/v80/exact_scroll_mle_v2.npz" --exam-alpha 0.65 \
  --teacher "$BASE/v80/gen11_super_teacher_fp16.npy" --teacher-weight 0.30 --teacher-temp 1.05 \
  --l2sp-wd 0.01 --epochs 1.2 --lr 3.0e-5 --max-cand 16384 --max-feeds 256 --eval-every 500 --seed 7701

echo "=== [BREAKTHROUGH 2/3] Pure Randomized-380K Deconfounding on NI2-v512-Full ==="
date -u
python3 -u "$BASE/tools/v080/gpu/finetune_rand300k_gpu.py" \
  --resume "$BASE/v80/ckpts/ni2_v512_full_best_qsm.pt" \
  --output "$BASE/v80/outputs/ni2_v512_rand380k_deconf" \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --prand-min 0.65 --b-exam "$BASE/v80/exact_scroll_mle_v2.npz" --exam-alpha 0.65 \
  --teacher "$BASE/v80/gen11_super_teacher_fp16.npy" --teacher-weight 0.30 --teacher-temp 1.05 \
  --l2sp-wd 0.01 --epochs 1.2 --lr 3.0e-5 --max-cand 16384 --max-feeds 256 --eval-every 500 --seed 7702

echo "=== [BREAKTHROUGH 3/3] MT27-d384-6L-PLR-Omega (MT20 winning recipe 4x larger: use_plr=1, alpha=0.0, gen11 0.4025+ teacher!) ==="
date -u
python3 -u "$BASE/avito/muon_tabr_ranker.py" \
  --output "$BASE/v80/outputs/mt27_d384_6l_plr_omega_full" \
  --view full_g16 --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher-path "$BASE/v80/gen11_super_teacher_fp16.npy" --teacher-weight 0.62 --teacher-temp 1.02 \
  --pos-weight 0.50 --pos-weight-end 0.10 --st-drop 0.22 \
  --d 384 --heads 8 --blocks 6 --hist-layers 2 --use-knots 1 --use-plr 1 --tabm-k 8 \
  --edge-bias 1 --rich-feats 1 --cross-edge 1 --swiglu 1 --normuon 1 --swa-frac 0.15 \
  --epochs 4.5 --lr 1.6e-3 --cooldown-frac 0.25 --explore-prob 0.02 \
  --max-candidates 16384 --max-feeds 384 --eval-every 4000 --storage cpu --use-mmap-split --seed 7801 --predict-test

echo "=== [COLAB L4 #2 BREAKTHROUGH SUITE COMPLETE!] ==="
date -u
