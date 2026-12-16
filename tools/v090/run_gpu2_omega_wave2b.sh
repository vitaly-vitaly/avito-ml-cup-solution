#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

echo "=== [v090 WAVE-2.2] MT-NI-Omega-v1-Pop (Lag-Proof Poplight Twin — OOM-Proof grad-ckpt + Constant tw=0.60 + Mild Deconf 0.20/0.50!) ==="
date -u
python3 -u "$BASE/tools/v090/train_mt_ni_omega_gpu.py" \
  --output "$BASE/v90/outputs/mt_ni_omega_v1_pop" \
  --view poplight \
  --foundation-ckpt "$BASE/v80/outputs/foundation_v2_512/foundation_best.pt" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --deconf-npz "$BASE/v90/v090_deconf_tables.npz" \
  --p-rand "$BASE/v90/train_p_rand_v2.npy" \
  --hindsight-rows "$BASE/v90/train_hindsight_pos_rows.npy" --hs-weight 0.20 \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --teacher "$BASE/v90/v090_god_teacher_fp16.npy" \
  --tw-start 0.60 --tw-end 0.60 --teacher-temp 1.02 \
  --ndcg-w 0.02 --m-pow 0.10 --end-alpha 0.20 --pos-alpha 0.50 \
  --next-w 0.08 --pos-w-start 0.35 --pos-w-end 0.08 \
  --d 320 --heads 8 --blocks 4 --bidir-hist 2 --tabm-k 8 --st-drop 0.25 --grad-ckpt \
  --epochs 2.5 --lr 1.6e-3 --found-lr-mult 0.25 --warmup-steps 450 --cooldown-frac 0.30 \
  --max-cand 16384 --max-feeds 384 --rand-cd-rate 0.03 --eval-every 3000 --seed 9202

echo "=== [v090 WAVE-2.3] OneTrans-v3-Omega-Full (Unified Single-Stream Co-Attention — L4-Safe + Constant tw=0.60 + Mild Deconf!) ==="
date -u
python3 -u "$BASE/tools/v090/train_onetrans_v3_omega_gpu.py" \
  --output "$BASE/v90/outputs/onetrans_v3_omega_full" \
  --view full_g16 \
  --foundation-ckpt "$BASE/v80/outputs/foundation_v2_512/foundation_best.pt" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --deconf-npz "$BASE/v90/v090_deconf_tables.npz" \
  --p-rand "$BASE/v90/train_p_rand_v2.npy" \
  --hindsight-rows "$BASE/v90/train_hindsight_pos_rows.npy" --hs-weight 0.20 \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --teacher "$BASE/v90/v090_god_teacher_fp16.npy" \
  --tw-start 0.60 --tw-end 0.60 --teacher-temp 1.02 \
  --ndcg-w 0.02 --m-pow 0.10 --end-alpha 0.20 --pos-alpha 0.50 \
  --next-w 0.08 --pos-w-start 0.35 --pos-w-end 0.08 \
  --d-model 256 --n-heads 8 --n-cross 2 --n-unified 3 --max-hist-uni 48 --tabm-k 8 --st-drop 0.25 \
  --epochs 3.0 --lr 1.4e-3 --found-lr-mult 0.25 --warmup-steps 500 --cooldown-frac 0.28 \
  --max-cand 12288 --max-feeds 256 --rand-cd-rate 0.03 --eval-every 4000 --seed 9401

echo "=== [v090 WAVE-2B SUITE COMPLETE!] ==="
date -u
