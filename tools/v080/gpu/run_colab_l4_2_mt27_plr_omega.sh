#!/usr/bin/env bash
# =============================================================================
# COLAB L4 #2 (`avito_gpu3`) OVERNIGHT FLAGSHIP:
#   `MT27-d320-4L-PLR-Omega` (exact MT20 `0.40318` winning recipe scaled up!):
#     - `use_plr=1, use_knots=1, tabm_k=8, edge_bias=1, rich_feats=1, cross_edge=1, swiglu=1, normuon=1`
#     - `d=320, heads=8, blocks=4, hist_layers=2` (~2.4x capacity of MT20 d=256 3L, 2x faster than d=384 6L!)
#     - `scroll-table` OMITTED (pure unconfounded domain-mix, zero prod-feed scroll distortion!)
#     - `gen11_super_teacher_fp16.npy` (0.4025+ clean zero-val-leak 5-arch teacher, tw=0.62, T=1.02)
#     - `4.5 epochs` (~65k steps, 25% WSD cooldown + 15% SWA -> ~5.2h total on L4, 100% cooled-down by morning!)
# =============================================================================
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

echo "=== [COLAB L4 #2] MT27-d320-4L-PLR-Omega FULL (MT20 0.40318 recipe scaled up + gen11 0.4025+ teacher!) ==="
date -u
python3 -u "$BASE/avito/muon_tabr_ranker.py" \
  --output "$BASE/v80/outputs/mt27_d320_4l_plr_omega_full" \
  --view full_g16 \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --f32-dir "$BASE/data_ext/f32" \
  --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher-path "$BASE/v80/gen11_super_teacher_fp16.npy" \
  --teacher-weight 0.62 --teacher-temp 1.02 \
  --pos-weight 0.50 --pos-weight-end 0.10 --st-drop 0.24 \
  --d 320 --heads 8 --blocks 4 --hist-layers 2 \
  --use-knots 1 --use-plr 1 --tabm-k 8 \
  --edge-bias 1 --rich-feats 1 --cross-edge 1 --swiglu 1 --normuon 1 \
  --swa-frac 0.15 --epochs 4.5 --lr 1.7e-3 --wd 0.02 --warmup 500 \
  --cooldown-frac 0.25 --explore-prob 0.02 \
  --max-candidates 16384 --max-feeds 384 --eval-every 4000 \
  --storage cpu --use-mmap-split --seed 7801 --predict-test

echo "=== [MT27-d320-4L-PLR-Omega FULL COMPLETE!] ==="
date -u
