#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

SCROLL_NPZ="$BASE/v80/exact_scroll_mle_v2.npz"

if [ ! -f "$BASE/data_ext/hfeat/train/ctx21.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/covis3.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/xp_imp_c50.npy" ]; then
  echo "=== [COLAB GPU #2 STEP 0] Building train/{ctx21,covis3,xp_imp_c50}.npy via OpenMP C++ ==="
  date -u
  rm -f "$BASE/tools/lib_hivaze_feats.so"
  python3 -u "$BASE/tools/build_hivaze_feats.py" \
    --nn-dir "$BASE/artifacts/nn" \
    --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" \
    --out-dir "$BASE/data_ext/hfeat" \
    --only ctx,xp,covis --splits train --threads "$(nproc)"
fi

echo "=== [COLAB GPU #2 STEP 1/4] S1_GPU1M 100% Pure Scroll-MLE v2 GBDTs (400k pos feeds, Full + Pop, CB GPU d=8 + XGB CUDA d=8!) ==="
date -u
python3 -c "import catboost" 2>/dev/null || pip install -q catboost
python3 -u "$BASE/tools/v080/gpu/train_s1_gbdt_1m_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" --g16-dir "$BASE/data_ext/global16" \
  --scroll-table "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 \
  --out-dir "$BASE/v80/outputs/s1_gbdt_1m_purescroll_full" --n-tr-feeds 400000 --n-es-feeds 35000 \
  --alpha-kd 0.0 --tag S1_GPU1M_PureScroll_Full

python3 -u "$BASE/tools/v080/gpu/train_s1_gbdt_1m_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" --g16-dir "$BASE/data_ext/global16" \
  --scroll-table "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 \
  --out-dir "$BASE/v80/outputs/s1_gbdt_1m_purescroll_pop" --n-tr-feeds 400000 --n-es-feeds 35000 \
  --alpha-kd 0.0 --poplight --tag S1_GPU1M_PureScroll_Pop

echo "=== [COLAB GPU #2 STEP 2/4] MT25_d320_4L_poplight_PureScroll (100% Pure Scroll-MLE v2, tw=0.0, 4.2ep, K=256!) ==="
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
  --epochs 4.2 --lr 1.7e-3 --cooldown-frac 0.28 --explore-prob 0.03 \
  --max-candidates 32768 --max-feeds 512 --eval-every 3500 --storage cpu --use-mmap-split --seed 4422 --predict-test

echo "=== [COLAB GPU #2 STEP 2B] Scoring ALL 246.7M train rows w/ MT25_Poplight_PureScroll best_qsm.pt ==="
date -u
python3 -u "$BASE/tools/v080/gpu/score_train_mt_ckpt_gpu.py" \
  --ckpt "$BASE/v80/outputs/mt25_d320_poplight_purescroll/best_qsm.pt" \
  --out "$BASE/v80/outputs/mt25_d320_poplight_purescroll/train_mt25_purescroll_fp16.npy" \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --max-candidates 49152 --max-feeds 768

echo "=== [COLAB GPU #2 STEP 3/4] OneTrans-v3 FULL (100% Pure Scroll-MLE v2, d=256 L_uni=3 3.5ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_onetrans_v2_gpu.py" \
  --output "$BASE/v80/outputs/onetrans_v3_full_scrollmle" \
  --view full_g16 \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --foundation-ckpt "$BASE/v80/outputs/foundation_v2_512/foundation_best.pt" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --scroll-npz "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 \
  --teacher-weight 0.0 --fm-prob 0.15 --dup-w 0.15 --next-w 0.08 \
  --d-model 256 --n-heads 8 --n-cross 2 --n-unified 3 --max-hist-uni 48 --tabm-k 8 \
  --epochs 3.5 --warmup-steps 600 --cooldown-frac 0.28 \
  --max-cand 32768 --max-feeds 512 --lr 1.8e-3 --found-lr-mult 0.25 \
  --eval-every 3500 --seed 7101 --storage cpu

echo "=== [COLAB GPU #2 STEP 4/4] OneTrans-v3 POPLIGHT (100% Pure Scroll-MLE v2, d=256 L_uni=3 3.5ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_onetrans_v2_gpu.py" \
  --output "$BASE/v80/outputs/onetrans_v3_pop_scrollmle" \
  --view poplight \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" \
  --foundation-ckpt "$BASE/v80/outputs/foundation_v2_512/foundation_best.pt" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --scroll-npz "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 \
  --teacher-weight 0.0 --fm-prob 0.15 --dup-w 0.15 --next-w 0.08 \
  --d-model 256 --n-heads 8 --n-cross 2 --n-unified 3 --max-hist-uni 48 --tabm-k 8 \
  --epochs 3.5 --warmup-steps 600 --cooldown-frac 0.28 \
  --max-cand 32768 --max-feeds 512 --lr 1.8e-3 --found-lr-mult 0.25 \
  --eval-every 3500 --seed 7102 --storage cpu

echo "=== ALL COLAB GPU #2 RUNS COMPLETE! ==="
date -u
