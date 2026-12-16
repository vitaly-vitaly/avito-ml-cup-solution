#!/usr/bin/env bash
# =============================================================================
# WAVE-2B RUNPOD: 100% PURE Scroll-MLE v2 (0% OLD BIASED TEACHER!)
# MT24 (full_g16) + MT25 (poplight) scaled up to d=320, 4L, TabM-K8, NorMuon!
# Estimated runtime on one RTX 6000 Ada is 5.1 hours.
# =============================================================================
set -euo pipefail
export BASE="${1:-/workspace/avito}"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

SCROLL_NPZ="$BASE/v80/exact_scroll_mle_v2.npz"

echo "=== [WAVE-2B 1/2] MT24_d320_4L_full_g16_PureScrollMLE (100% Pure Scroll-MLE v2, tw=0.0, d=320, 4L, 5.5ep!) ==="
date -u
python3 -u "$BASE/avito/muon_tabr_ranker.py" \
  --output "$BASE/v80/outputs/mt24_d320_full_g16_purescroll" \
  --view full_g16 --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher-weight 0.0 \
  --scroll-table "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 --scroll-mode all \
  --d 320 --heads 8 --blocks 4 --hist-layers 2 --use-knots 1 --tabm-k 8 \
  --edge-bias 1 --rich-feats 1 --cross-edge 1 --swiglu 1 --normuon 1 \
  --epochs 5.5 --lr 1.7e-3 --cooldown-frac 0.25 --explore-prob 0.03 \
  --max-candidates 32768 --max-feeds 512 --eval-every 3500 --storage cpu --use-mmap-split --seed 4421 --predict-test

echo "=== [WAVE-2B 2/2] MT25_d320_4L_poplight_PureScrollMLE (100% Pure Scroll-MLE v2, tw=0.0, d=320, 4L, 5.5ep!) ==="
date -u
python3 -u "$BASE/avito/muon_tabr_ranker.py" \
  --output "$BASE/v80/outputs/mt25_d320_poplight_purescroll" \
  --view poplight --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher-weight 0.0 \
  --scroll-table "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 --scroll-mode all \
  --d 320 --heads 8 --blocks 4 --hist-layers 2 --use-knots 1 --tabm-k 8 \
  --edge-bias 1 --rich-feats 1 --cross-edge 1 --swiglu 1 --normuon 1 \
  --epochs 5.5 --lr 1.7e-3 --cooldown-frac 0.25 --explore-prob 0.03 \
  --max-candidates 32768 --max-feeds 512 --eval-every 3500 --storage cpu --use-mmap-split --seed 4422 --predict-test

echo "=== WAVE-2B COMPLETE! ==="
date -u
