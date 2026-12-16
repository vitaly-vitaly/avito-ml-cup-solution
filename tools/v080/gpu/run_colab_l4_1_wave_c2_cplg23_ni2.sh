#!/usr/bin/env bash
# =============================================================================
# COLAB L4 #1 (`avito_gpu1`) WAVE-C2 (~1.8h, OOM-PROOF: max_cand=12288 + expandable_segments!):
#   1. CP_LG_v23_Round2 (CatBoost GPU + XGBoost GPU + LightGBM) on TransGraph-v2 (`lgv4_64` + 4d test-density!) (~22m)
#   2. FT_reg_GOLD8 + Gen-12 LUPI4 + scrollmle_itemeb8 on `NI2_v512_Full` (max_cand=12288, ~40m)
#   3. FT_reg_GOLD8 + Gen-12 LUPI4 + scrollmle_itemeb8 on `NI2_v512_Pop`  (max_cand=12288, ~40m)
# =============================================================================
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$BASE"

echo "=== [WAVE-C2 1/3] CP_LG_v23_Round2 (CB + XGB + LGB on TransGraph-v2 lgv4_64 + 4d test-density!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_cplg_v23_round2_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" \
  --f32-dir "$BASE/data_ext/f32" \
  --tg1-dir "$BASE/v70/transgraph_v1" \
  --tg2-dir "$BASE/v80/transgraph_v2" \
  --pos-292k "$BASE/v80/train_292k_pos.npy" \
  --scroll-table "$BASE/v80/exact_scroll_mle_v2.npz" \
  --scroll-key beta_mle --scroll-alpha 0.85 --unbiased-clone-eval \
  --out "$BASE/v80/outputs/cplg_v23_round2_tgv2" \
  --device cuda --threads 12

echo "=== [WAVE-C2 2/3] FT_reg_GOLD8 + Gen-12 LUPI4 + scrollmle_itemeb8 on NI2_v512_Full (max_cand=12288) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
  --ckpt "$BASE/v80/ckpts/ni2_v512_full_best_qsm.pt" \
  --name ni2_v512_full_g12lupi4 \
  --out-dir "$BASE/v80/outputs/ftreg_gold8_ni2_v512_full_g12" \
  --kd-teacher "$BASE/v80/gen12_zero_val_leak_teacher_lupi.npy" --kd-w 0.25 \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" --g16-old "$BASE/data_ext/global16" --g16-v3 "$BASE/v70/g16_v3_clean" \
  --hfeat-dir "$BASE/data_ext/hfeat" --runs-v42 "$BASE/runs/v042" \
  --v60-dir "$BASE/v60" --v70-dir "$BASE/v70" --fresh-dir "$BASE/v80/freshpack" --v80-out-dir "$BASE/v80/outputs" \
  --epochs 3 --n-seeds 3 --lr 1.5e-5 --max-cand 12288 --max-feeds 128 --chrono-full-val

echo "=== [WAVE-C2 3/3] FT_reg_GOLD8 + Gen-12 LUPI4 + scrollmle_itemeb8 on NI2_v512_Pop (max_cand=12288) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
  --ckpt "$BASE/v80/ckpts/ni2_v512_pop_best_qsm.pt" \
  --name ni2_v512_pop_g12lupi4 \
  --out-dir "$BASE/v80/outputs/ftreg_gold8_ni2_v512_pop_g12" \
  --kd-teacher "$BASE/v80/gen12_zero_val_leak_teacher_lupi.npy" --kd-w 0.25 \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" --g16-old "$BASE/data_ext/global16" --g16-v3 "$BASE/v70/g16_v3_clean" \
  --hfeat-dir "$BASE/data_ext/hfeat" --runs-v42 "$BASE/runs/v042" \
  --v60-dir "$BASE/v60" --v70-dir "$BASE/v70" --fresh-dir "$BASE/v80/freshpack" --v80-out-dir "$BASE/v80/outputs" \
  --epochs 3 --n-seeds 3 --lr 1.5e-5 --max-cand 12288 --max-feeds 128 --chrono-full-val

echo "=== [COLAB L4 #1 WAVE-C2 COMPLETE!] ==="
date -u
