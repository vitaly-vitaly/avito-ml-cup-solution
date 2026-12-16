#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

for sp in val test; do
  d="$BASE/data_ext/hfeat/$sp"
  [ -f "$d/ctx21_f32.npy" ] && [ ! -f "$d/ctx21.npy" ] && ln -sf "$d/ctx21_f32.npy" "$d/ctx21.npy"
  [ -f "$d/covis3_f32.npy" ] && [ ! -f "$d/covis3.npy" ] && ln -sf "$d/covis3_f32.npy" "$d/covis3.npy"
done
if [ ! -f "$BASE/data_ext/hfeat/train/ctx21.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/covis3.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/xp_imp_c50.npy" ]; then
  echo "=== [TPU POP ROUND-2 STEP 0] Building train/{ctx21,covis3,xp_imp_c50}.npy ==="
  rm -f "$BASE/tools/lib_hivaze_feats.so"
  python3 -u "$BASE/tools/build_hivaze_feats.py" \
    --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" --f32-dir "$BASE/data_ext/f32" \
    --out-dir "$BASE/data_ext/hfeat" --only ctx,xp,covis --splits train --threads "$(nproc)"
fi

echo "=== [COLAB TPU V5E1 #2 ROUND-2] JAX-SlateFormer-v6-d512-CleanKD POPLIGHT (d=512 6L K=256 + 2xC2H + POS Aux + CleanKD tw=0.55!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_jax_slateformer_v6_tpu.py" \
  --output "$BASE/v80/outputs/jax_sf_v6_d512_cleankd_pop" \
  --view poplight \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --scroll-npz "$BASE/v80/exact_scroll_mle_v2.npz" \
  --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher-path "$BASE/v80/gen12_clean_super_teacher_fp16.npy" \
  --teacher-w 0.55 --teacher-temp 1.05 \
  --pos-w-start 0.50 --pos-w-end 0.10 \
  --st-drop-p 0.22 \
  --d 512 --heads 8 --cand-layers 6 --hist-layers 2 \
  --lambda-w 0.10 --epochs 5.0 --lr-muon 1.5e-3 --lr-adam 7.5e-4 \
  --eval-every 3500 --seed 6802

echo "=== JAX-SF-v6-d512-CleanKD POPLIGHT COMPLETE! ==="
date -u
