#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

echo "=== [v090 WAVE-1.3] MT-NI-Omega-v1-Full (Brand-New Flagship: Dedup TabR + 2L Bidir Post-RoPE + BehavMetric-256 + PLR + WCat + grad-ckpt + Constant tw=0.60!) ==="
date -u
python3 -u "$BASE/tools/v090/train_mt_ni_omega_gpu.py" \
  --output "$BASE/v90/outputs/mt_ni_omega_v1_full" \
  --view full_g16 \
  --foundation-ckpt "$BASE/v90/ckpts/foundation_v2_512.pt" \
  --behav-ckpt "$BASE/v90/ckpts/behav_pure_encoder.pt" \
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
  --max-cand 16384 --max-feeds 384 --rand-cd-rate 0.03 --eval-every 3000 --seed 9201

echo "=== [v090 WAVE-1.3 COMPLETE!] ==="
date -u
