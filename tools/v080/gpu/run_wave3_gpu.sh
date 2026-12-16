#!/usr/bin/env bash
set -euo pipefail
# v080 GPU WAVE-3 ONE-COMMAND RUNNER:
#   3A. Million-Feed GPU GBDT Fleet (800k feeds FULL + 800k feeds POPLIGHT Hybrid-KD: CatBoost GPU + XGBoost CUDA!)
#   3B. Pairwise Near-Duplicate Cross-Encoder (cos > 0.82, 0 val labels -> pure Copeland disambiguation!)
# Usage: bash tools/v080/gpu/run_wave3_gpu.sh /workspace/avito [cuda] [base_val.npy] [base_test.npy]

BASE="${1:-/workspace/avito}"
DEV="${2:-cuda}"
BASE_VAL="${3:-$BASE/v70/transgraph_v1/val_sharp_prior.npy}"
BASE_TEST="${4:-$BASE/v70/transgraph_v1/test_sharp_prior.npy}"
PY="${PY:-python3}"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"

mkdir -p "$BASE/v80/outputs/s1_gbdt_1m_full" "$BASE/v80/outputs/s1_gbdt_1m_pop" "$BASE/v80/outputs/neardup_xenc_gpu"

if [ ! -f "$BASE/data_ext/hfeat/train/ctx21.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/covis3.npy" ] || [ ! -f "$BASE/data_ext/hfeat/train/xp_imp_c50.npy" ]; then
  echo "=== [WAVE 3-PREP] Building train/{ctx21,covis3,xp_imp_c50}.npy natively on GPU host via OpenMP C++ ==="
  rm -f "$BASE/tools/lib_hivaze_feats.so"
  $PY -u "$BASE/tools/build_hivaze_feats.py" \
    --nn-dir "$BASE/artifacts/nn" \
    --data-dir "$BASE/data/competition" \
    --f32-dir "$BASE/data_ext/f32" \
    --out-dir "$BASE/data_ext/hfeat" \
    --only ctx,xp,covis --splits train --threads "$(nproc)"
fi

echo "=== [WAVE 3A-1] Million-Feed GPU GBDT FULL (800k feeds Hybrid-KD!) ==="
$PY -u "$BASE/tools/v080/gpu/train_s1_gbdt_1m_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" \
  --f32-dir "$BASE/data_ext/f32" \
  --g16-dir "$BASE/data_ext/global16" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --teacher "$BASE/v60/outputs/clean_mt18_teacher_fp16.npy" \
  --out-dir "$BASE/v80/outputs/s1_gbdt_1m_full" \
  --n-tr-feeds 800000 --n-es-feeds 50000 --alpha-kd 0.0 --temp-kd 1.0 --tag S1_GPU1M_Full

echo "=== [WAVE 3A-2] Million-Feed GPU GBDT POPLIGHT (800k feeds Lag-Proof Private Shield!) ==="
$PY -u "$BASE/tools/v080/gpu/train_s1_gbdt_1m_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" \
  --f32-dir "$BASE/data_ext/f32" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --teacher "$BASE/v60/outputs/clean_mt18_teacher_fp16.npy" \
  --out-dir "$BASE/v80/outputs/s1_gbdt_1m_pop" \
  --n-tr-feeds 800000 --n-es-feeds 50000 --alpha-kd 0.0 --temp-kd 1.0 --poplight --tag S1_GPU1M_Pop

echo "=== [WAVE 3B] Pairwise Near-Duplicate Cross-Encoder (cos > 0.82, 0 val labels!) ==="
$PY -u "$BASE/tools/v080/gpu/train_neardup_cross_encoder_gpu.py" \
  --tg-dir "$BASE/v70/transgraph_v1" \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --v70-dir "$BASE/v70" \
  --fresh-dir "$BASE/v80/freshpack" \
  --base-val "$BASE_VAL" \
  --base-test "$BASE_TEST" \
  --out-dir "$BASE/v80/outputs/neardup_xenc_gpu" \
  --device "$DEV"

echo "=== [WAVE 3A+3B COMPLETE! Pull back, rebuild Stage-2 anchor, then run Round-2 TransGraph + Stage-3 K=256!] ==="
