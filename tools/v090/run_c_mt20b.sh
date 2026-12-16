#!/usr/bin/env bash
# =============================================================================
# v090 Track C (Colab L4 #2 `v090_gpu3`): Exact MT20 Winning Recipe + Stronger
# Gen-11 Super Teacher (val=0.40201 vs MT20's Gen-6 teacher / Gen-12's 0.39791!)
#
# Exact MT20 args from /data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/log.json:
#   view=full_g16, d=256, heads=4, blocks=3, hist_layers=2, use_knots=1, use_plr=1,
#   tabm_k=1, edge_bias=1, rich_feats=1, cross_edge=1, swiglu=1, normuon=1,
#   st_drop=0.25, epochs=7.5, lr=1.8e-3, wd=0.02, warmup=500, cooldown_frac=0.20,
#   explore_prob=0.02, pos_weight=0.5->0.1, teacher_weight=0.65, teacher_temp=1.0,
#   NO scroll table, new seed=20982!
# Kill check at ~30k steps: val ALL >= 0.3980 and QSM <= 3.722 (MT20 was 0.39914 / 3.7184).
# =============================================================================
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

for sp in val test; do
  d="$BASE/data_ext/hfeat/$sp"
  [ -f "$d/ctx21_f32.npy" ] && [ ! -f "$d/ctx21.npy" ] && ln -sf "$d/ctx21_f32.npy" "$d/ctx21.npy"
  [ -f "$d/covis3_f32.npy" ] && [ ! -f "$d/covis3.npy" ] && ln -sf "$d/covis3_f32.npy" "$d/covis3.npy"
done

if [ ! -f "$BASE/data_ext/hfeat/train/ctx21.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/covis3.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/xp_imp_c50.npy" ]; then
  echo "=== [TRACK C 0/1] Building train/ctx21 + covis3 + xp_imp_c50 on Colab VM ==="
  date -u
  python3 -u "$BASE/tools/build_hivaze_feats.py" \
    --nn-dir "$BASE/artifacts/nn" \
    --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" \
    --out-dir "$BASE/data_ext/hfeat" \
    --splits train --only ctx,xp,covis --threads "$(nproc)"
fi

echo "=== [TRACK C 1/1] MT20b_d256_3L_gen11teacher (7.5ep, tw=0.65, NO scroll, seed=20982) ==="
date -u
python3 -u "$BASE/avito/muon_tabr_ranker.py" \
  --output "$BASE/v90/outputs/mt20b_d256_3l_gen11teacher" \
  --view full_g16 \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --f32-dir "$BASE/data_ext/f32" \
  --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --prand-path "$BASE/artifacts/random_feeds/train_adv.npy" \
  --teacher-path "$BASE/v80/gen11_super_teacher_fp16.npy" \
  --teacher-weight 0.65 --teacher-temp 1.0 \
  --d 256 --heads 4 --blocks 3 --hist-layers 2 \
  --use-knots 1 --use-plr 1 --tabm-k 1 \
  --edge-bias 1 --rich-feats 1 --cross-edge 1 --swiglu 1 --normuon 1 \
  --swa-frac 0.0 --st-drop 0.25 \
  --epochs 7.5 --lr 1.8e-3 --wd 0.02 --warmup 500 \
  --cooldown-frac 0.20 --explore-prob 0.02 \
  --pos-weight 0.5 --pos-weight-end 0.1 --pos-temp 10.0 \
  --max-candidates 24576 --max-feeds 512 --eval-every 6000 \
  --storage cpu --use-mmap-split --seed 20982 --predict-test

echo "=== [v090 TRACK C MT20b COMPLETE!] ==="
date -u
