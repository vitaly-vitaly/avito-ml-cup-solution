#!/usr/bin/env bash
set -euo pipefail
# v080 GPU WAVE-2 ONE-COMMAND RUNNER (runs right after Stage-B full 3.15M train sync completes!)
# Launches:
#   2A. Foundation-584M-v2 (6L d=512 RoPE on 591M train+val+test histories) + BehavMetric-256 (d_hid=512, d_out=256)
#   2B. OneTrans-Unified v2 FULL + POPLIGHT (14-ch Micro-Diff Co-Attention, BehavMetric-256, ExactF32, Async Prefetch!)
#   2C. FT_reg_GOLD6 on BOTH new OneTrans-v2 checkpoints!
# Usage: bash tools/v080/gpu/run_wave2_gpu.sh /workspace/avito [cuda] [cpu|gpu]

BASE="${1:-/workspace/avito}"
DEV="${2:-cuda}"
STORAGE="${3:-cpu}"
FAST_STAGEGATE="${4:-0}"
KD_W="${5:-0.25}"
PY="${PY:-python3}"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"

mkdir -p "$BASE/v80/outputs/foundation_v2_512" "$BASE/v80/outputs/behav_metric_256" \
         "$BASE/v80/outputs/onetrans_v2_full" "$BASE/v80/outputs/onetrans_v2_pop" \
         "$BASE/v80/outputs/ftreg_gold6"

if [ ! -f "$BASE/data_ext/hfeat/train/ctx21.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/covis3.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/xp_imp_c50.npy" ]; then
  echo "=== [WAVE 2-PREP] Building train/{ctx21,covis3,xp_imp_c50}.npy natively on GPU host via OpenMP C++ ==="
  rm -f "$BASE/tools/lib_hivaze_feats.so"
  $PY -u "$BASE/tools/build_hivaze_feats.py" \
    --nn-dir "$BASE/artifacts/nn" \
    --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" \
    --out-dir "$BASE/data_ext/hfeat" \
    --only ctx,xp,covis --splits train --threads "$(nproc)"
fi

if [ "$FAST_STAGEGATE" = "1" ]; then
  echo "=== [STAGE-GATE FAST WAVE 2] Reusing existing Foundation-584M + BehavMetric-128 for immediate OneTrans-v2! ==="
  FOUND_V2="$BASE/v60/outputs/foundation_rope_584m/foundation_best.pt"
  BEHAV_V2="$BASE/v60/outputs/behav_metric/behav_pure_encoder.pt"
else
  echo "=== [WAVE 2A-1] Pretrain Foundation-584M-v2 (6L d=512 RoPE on ALL 591M train+val+test histories!) ==="
  $PY -u "$BASE/tools/v060/pretrain_584m_rope.py" \
    --nn-dir "$BASE/artifacts/nn" \
    --data-dir "$BASE/data/competition" \
    --out "$BASE/v80/outputs/foundation_v2_512" \
    --d-model 512 --n-heads 8 --n-layers 6 \
    --epochs 2.0 --batch-size 384 --lr 1.2e-3 --seed 2027 --device "$DEV"

  echo "=== [WAVE 2A-2] Train BehavMetric-256 (d_hid=512, d_out=256, Dual Global + Intra-Cat InfoNCE!) ==="
  $PY -u "$BASE/tools/v060/train_collab_item2vec_gpu.py" \
    --nn-dir "$BASE/artifacts/nn" \
    --data-dir "$BASE/data/competition" \
    --output "$BASE/v80/outputs/behav_metric_256" \
    --d-hid 512 --d-out 256 --steps 10000 --batch-size 8192 --seed 801 --device "$DEV"

  FOUND_V2="$BASE/v80/outputs/foundation_v2_512/foundation_best.pt"
  BEHAV_V2="$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt"
fi

echo "=== [WAVE 2B-1] OneTrans-Unified v2 FULL (3.15M feeds, 14-ch Micro-Diff, Foundation-v2 6L-512, BehavMetric-256!) ==="
$PY -u "$BASE/tools/v080/gpu/train_onetrans_v2_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --g16-dir "$BASE/data_ext/global16" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --b-exam-2d "$BASE/v70/b_exam_2d.npy" \
  --foundation-ckpt "$FOUND_V2" \
  --behav-ckpt "$BEHAV_V2" \
  --teacher "$BASE/v60/outputs/clean_mt18_teacher_fp16.npy" \
  --output "$BASE/v80/outputs/onetrans_v2_full" \
  --view full_g16 --d-model 384 --n-heads 8 --n-unified 4 --tabm-k 12 \
  --epochs 7.0 --lr 1.5e-3 --fm-prob 0.25 --dup-w 0.15 --seed 3101 --storage "$STORAGE" --device "$DEV"

echo "=== [WAVE 2B-2] OneTrans-Unified v2 POPLIGHT (100% Lag-Proof Private Shield!) ==="
$PY -u "$BASE/tools/v080/gpu/train_onetrans_v2_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --phi-npz "$BASE/runs/v042/f5_physics.npz" \
  --p-rand "$BASE/artifacts/random_feeds/train_adv.npy" \
  --b-exam-2d "$BASE/v70/b_exam_2d.npy" \
  --foundation-ckpt "$FOUND_V2" \
  --behav-ckpt "$BEHAV_V2" \
  --teacher "$BASE/v60/outputs/clean_mt18_teacher_fp16.npy" \
  --output "$BASE/v80/outputs/onetrans_v2_pop" \
  --view poplight --d-model 384 --n-heads 8 --n-unified 4 --tabm-k 12 \
  --epochs 6.0 --lr 1.5e-3 --fm-prob 0.25 --dup-w 0.15 --seed 3201 --storage "$STORAGE" --device "$DEV"

echo "=== [WAVE 2C] GPU FT_reg_GOLD6 on OneTrans-v2 FULL & POPLIGHT ==="
TEACHER="$BASE/v80/zero_val_leak_teacher_val_lupi.npy"
for TAG in onetrans_v2_full onetrans_v2_pop; do
  $PY -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
    --ckpt "$BASE/v80/outputs/${TAG}/best_qsm.pt" --name "$TAG" \
    --behav-ckpt "$BEHAV_V2" \
    --out-dir "$BASE/v80/outputs/ftreg_gold6/ftreg_gold6_${TAG}" \
    --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" --g16-old "$BASE/data_ext/global16" \
    --g16-v3 "$BASE/v70/g16_v3_clean" --hfeat-dir "$BASE/data_ext/hfeat" \
    --runs-v42 "$BASE/runs/v042" --v60-dir "$BASE/v60" \
    --v70-dir "$BASE/v70" --fresh-dir "$BASE/v80/freshpack" \
    --v80-out-dir "$BASE/v80/outputs" \
    --kd-teacher "$TEACHER" --kd-w "$KD_W" \
    --epochs 3 --n-seeds 3 --chrono-full-val --device "$DEV"
done

echo "=== [WAVE 2 COMPLETE! Ready for LB Checkpoint #2 & Wave-3!] ==="
