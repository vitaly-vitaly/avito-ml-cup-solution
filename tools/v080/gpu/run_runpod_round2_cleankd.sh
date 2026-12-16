#!/usr/bin/env bash
# =============================================================================
# GEN-12 ROUND-2 CLEAN DISTILLATION (Runpod RTX 6000 Ada 48GB, ~6.3h)
# Strictly uses 100% Unbiased `gen12_clean_super_teacher_fp16.npy` (ZERO old teacher, ZERO val labels, ZERO leaked luo5!)
# Order maximizes architectural diversity early:
#   1. MT26-d384-6L-CleanKD FULL     (`--view full_g16`, d=384, 6L, K=256, pos_aux, tw=0.58, st_drop=0.22, 4.0ep, ~1.9h)
#   2. NI2-v512-CleanKD FULL         (`NextItem-v2.5-RoPE-512` warm-start -> 2.3ep CleanKD tw=0.55 + Scroll-MLE v2, ~1.3h)
#   3. MT26-d384-6L-CleanKD POPLIGHT (`--view poplight`, d=384, 6L, K=256, pos_aux, tw=0.58, st_drop=0.22, 4.0ep, ~1.8h)
#   4. NI2-v512-CleanKD POPLIGHT     (`NextItem-v2.5-RoPE-512` warm-start -> 2.3ep CleanKD tw=0.55 + Scroll-MLE v2, ~1.3h)
# =============================================================================
set -euo pipefail
export BASE="${1:-/workspace/avito}"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

SCROLL_NPZ="$BASE/v80/exact_scroll_mle_v2.npz"
CLEAN_KD="$BASE/v80/gen12_clean_super_teacher_fp16.npy"

for sp in val test; do
  d="$BASE/data_ext/hfeat/$sp"
  [ -f "$d/ctx21_f32.npy" ] && [ ! -f "$d/ctx21.npy" ] && ln -sf "$d/ctx21_f32.npy" "$d/ctx21.npy"
  [ -f "$d/covis3_f32.npy" ] && [ ! -f "$d/covis3.npy" ] && ln -sf "$d/covis3_f32.npy" "$d/covis3.npy"
done

if [ ! -f "$BASE/data_ext/hfeat/train/ctx21.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/covis3.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/xp_imp_c50.npy" ]; then
  echo "=== [ROUND-2 0/4] Building train/ctx21 + train/covis3 + train/xp_imp_c50 locally on Runpod ==="
  date -u
  python3 -u "$BASE/tools/build_hivaze_feats.py" \
    --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" \
    --out-dir "$BASE/data_ext/hfeat" --splits train --only ctx,xp,covis --threads "$(nproc)"
fi

echo "=== [ROUND-2 1/4] MT26-d384-6L-CleanKD FULL (full_g16, tw=0.58, st_drop=0.22, 4.0ep!) ==="
date -u
python3 -u "$BASE/avito/muon_tabr_ranker.py" \
  --output "$BASE/v80/outputs/mt26_d384_6l_cleankd_full" \
  --view full_g16 --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher-path "$CLEAN_KD" --teacher-weight 0.58 --teacher-temp 1.05 \
  --scroll-table "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 --scroll-mode all \
  --pos-weight 0.50 --pos-weight-end 0.10 --st-drop 0.22 \
  --d 384 --heads 8 --blocks 6 --hist-layers 2 --use-knots 1 --tabm-k 8 \
  --edge-bias 1 --rich-feats 1 --cross-edge 1 --swiglu 1 --normuon 1 --swa-frac 0.15 \
  --epochs 4.0 --lr 1.6e-3 --cooldown-frac 0.25 --explore-prob 0.02 \
  --max-candidates 24576 --max-feeds 512 --eval-every 3000 --storage cpu --use-mmap-split --seed 6201 --predict-test

echo "=== [ROUND-2 2/4] NI2-v512-CleanKD FULL (NextItem-v2.5-RoPE-512, CleanKD tw=0.55 + Scroll-MLE v2, 2.3ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/nextitem_v25_resume_gpu.py" \
  --resume "$BASE/v80/ckpts/ni2_v512_full_best_qsm.pt" \
  --output "$BASE/v80/outputs/ni2_v512_cleankd_full" \
  --b-exam "$SCROLL_NPZ" --exam-key beta_mle --exam-alpha 0.85 --exam-mode all --use-raw-pos \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher "$CLEAN_KD" --teacher-weight 0.55 --next-w 0.10 \
  --epochs 2.3 --warmup-steps 300 --cooldown-frac 0.25 --lr 1.2e-3 \
  --pos-w-start 0.35 --pos-w-end 0.10 --max-cand 32768 --max-feeds 512 --eval-every 3000 --storage cpu --seed 6301

echo "=== [ROUND-2 3/4] MT26-d384-6L-CleanKD POPLIGHT (poplight, tw=0.58, st_drop=0.22, 4.0ep!) ==="
date -u
python3 -u "$BASE/avito/muon_tabr_ranker.py" \
  --output "$BASE/v80/outputs/mt26_d384_6l_cleankd_pop" \
  --view poplight --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher-path "$CLEAN_KD" --teacher-weight 0.58 --teacher-temp 1.05 \
  --scroll-table "$SCROLL_NPZ" --scroll-key beta_mle --scroll-alpha 0.85 --scroll-mode all \
  --pos-weight 0.50 --pos-weight-end 0.10 --st-drop 0.22 \
  --d 384 --heads 8 --blocks 6 --hist-layers 2 --use-knots 1 --tabm-k 8 \
  --edge-bias 1 --rich-feats 1 --cross-edge 1 --swiglu 1 --normuon 1 --swa-frac 0.15 \
  --epochs 4.0 --lr 1.6e-3 --cooldown-frac 0.25 --explore-prob 0.02 \
  --max-candidates 24576 --max-feeds 512 --eval-every 3000 --storage cpu --use-mmap-split --seed 6202 --predict-test

echo "=== [ROUND-2 4/4] NI2-v512-CleanKD POPLIGHT (NextItem-v2.5-RoPE-512, CleanKD tw=0.55 + Scroll-MLE v2, 2.3ep!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/nextitem_v25_resume_gpu.py" \
  --resume "$BASE/v80/ckpts/ni2_v512_pop_best_qsm.pt" \
  --output "$BASE/v80/outputs/ni2_v512_cleankd_pop" \
  --b-exam "$SCROLL_NPZ" --exam-key beta_mle --exam-alpha 0.85 --exam-mode all --use-raw-pos \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher "$CLEAN_KD" --teacher-weight 0.55 --next-w 0.10 \
  --epochs 2.3 --warmup-steps 300 --cooldown-frac 0.25 --lr 1.2e-3 \
  --pos-w-start 0.35 --pos-w-end 0.10 --max-cand 32768 --max-feeds 512 --eval-every 3000 --storage cpu --seed 6302

echo "=== GEN-12 ROUND-2 RUNPOD CLEAN-KD SUITE (4 FLAGSHIPS!) COMPLETE! ==="
date -u
