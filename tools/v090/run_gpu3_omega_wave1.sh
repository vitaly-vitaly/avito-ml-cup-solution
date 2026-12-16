#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

if [ ! -f "$BASE/data_ext/hfeat/train/covis3.npy" ]; then
  echo "=== [PREP] Building train/covis3.npy in fresh process (12 threads) ==="
  date -u
  python3 -u "$BASE/tools/build_hivaze_feats.py" \
    --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" --out-dir "$BASE/data_ext/hfeat" \
    --splits train --only covis --threads 12
  ls -lh "$BASE/data_ext/hfeat/train/"
fi

echo "=== [v090 WAVE-1.1v2] NI2-v512-Omega-Full-v2 (FIXED: Constant tw=0.62 God-Teacher + Mild Deconf 0.20/0.50 + Exact QSM!) ==="
date -u
python3 -u "$BASE/tools/v090/resume_ni2_v512_omega_gpu.py" \
  --resume "$BASE/v90/ckpts/ni2_v512_full_best_qsm.pt" \
  --output "$BASE/v90/outputs/ni2_v512_omega_full_v2" \
  --deconf-npz "$BASE/v90/v090_deconf_tables.npz" \
  --p-rand "$BASE/v90/train_p_rand_v2.npy" --mask-short-prand \
  --hindsight-rows "$BASE/v90/train_hindsight_pos_rows.npy" --hs-weight 0.20 \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --teacher "$BASE/v90/v090_god_teacher_fp16.npy" \
  --tw-start 0.62 --tw-end 0.62 --teacher-temp 1.02 \
  --ndcg-w 0.02 --m-pow 0.10 --end-alpha 0.20 --pos-alpha 0.50 \
  --next-w 0.08 --pos-w-start 0.25 --pos-w-end 0.08 \
  --epochs 0.90 --warmup-steps 350 --cooldown-frac 0.45 \
  --max-cand 16384 --max-feeds 384 --lr 5.5e-4 --found-lr-mult 0.25 \
  --rand-cd-rate 0.03 --eval-every 1500 --seed 9121

echo "=== [v090 WAVE-1.2v2] NI2-v512-Omega-Pop-v2 (Lag-Proof Poplight FIXED Constant tw=0.62 + Mild Deconf!) ==="
date -u
python3 -u "$BASE/tools/v090/resume_ni2_v512_omega_gpu.py" \
  --resume "$BASE/v90/ckpts/ni2_v512_pop_best_qsm.pt" \
  --output "$BASE/v90/outputs/ni2_v512_omega_pop_v2" \
  --deconf-npz "$BASE/v90/v090_deconf_tables.npz" \
  --p-rand "$BASE/v90/train_p_rand_v2.npy" --mask-short-prand \
  --hindsight-rows "$BASE/v90/train_hindsight_pos_rows.npy" --hs-weight 0.20 \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --hfeat-dir "$BASE/data_ext/hfeat" --f32-dir "$BASE/data_ext/f32" --g16-dir "$BASE/data_ext/global16" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --teacher "$BASE/v90/v090_god_teacher_fp16.npy" \
  --tw-start 0.62 --tw-end 0.62 --teacher-temp 1.02 \
  --ndcg-w 0.02 --m-pow 0.10 --end-alpha 0.20 --pos-alpha 0.50 \
  --next-w 0.08 --pos-w-start 0.25 --pos-w-end 0.08 \
  --epochs 0.90 --warmup-steps 350 --cooldown-frac 0.45 \
  --max-cand 16384 --max-feeds 384 --lr 5.5e-4 --found-lr-mult 0.25 \
  --rand-cd-rate 0.03 --eval-every 1500 --seed 9122

echo "=== [v090 WAVE-1.3] MT-NI-Omega-v1-Full (Brand-New Architecture: Dedup TabR + Bidir Post-RoPE + BehavMetric-256 + PLR + Constant tw=0.60!) ==="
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

echo "=== [v090 WAVE-1 SUITE COMPLETE!] ==="
date -u
