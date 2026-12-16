#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

echo "=== [COLAB L4 #1 WAVE-B 1/2] CP_LG_v22_MT24_PureScroll (3-Paradigm LGB+XGB+CB GPU, Exact Scroll-MLE v2, MT24 Prior!) ==="
date -u
python3 -c "import catboost" 2>/dev/null || pip install -q catboost
SKIP_CB=""
if [ -f "$BASE/v80/outputs/cplg_v22_mt24_purescroll/val_v18_cb_qsm.npy" ]; then
  echo "  [RESUME] val_v18_cb_qsm.npy already saved -> passing --skip-cb to finish XGB + LGB!"
  SKIP_CB="--skip-cb"
fi
python3 -u "$BASE/tools/v080/gpu/train_cplg_v18_gbdt_gpu.py" \
  --nn-dir "$BASE/artifacts/nn" \
  --f32-dir "$BASE/data_ext/f32" \
  --tg-dir "$BASE/v70/transgraph_v1" \
  --out "$BASE/v80/outputs/cplg_v22_mt24_purescroll" \
  --prior-292k "$BASE/v80/train_292k_mt24_purescroll.npy" \
  --prior-val "$BASE/v80/stage2_anchors/val_v080_gen11_fullval_solo_nocp.npy" \
  --prior-test "$BASE/v80/stage2_anchors/test_v080_gen11_fullval_solo_nocp.npy" \
  --pos-292k "$BASE/v80/train_292k_pos.npy" \
  --scroll-table "$BASE/v80/exact_scroll_mle_v2.npz" \
  --scroll-key beta_mle --scroll-alpha 0.85 --unbiased-clone-eval \
  --device cuda --threads "$(nproc)" $SKIP_CB

echo "=== [COLAB L4 #1 WAVE-B 2/2] LUPI4 + FT_reg_GOLD8 Gen9_NI2_Full (kd_w=0.25, 3 seeds, --chrono-full-val!) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py" \
  --ckpt "$BASE/v80/ckpts/gen9_ni2_full_qsm.pt" \
  --name gen9_ni2_full_lupi4 \
  --out-dir "$BASE/v80/outputs/ftreg_gold8_gen9_ni2_lupi4" \
  --kd-teacher "$BASE/v80/zero_val_leak_teacher_val_lupi.npy" --kd-w 0.25 \
  --nn-dir "$BASE/artifacts/nn" \
  --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" \
  --g16-old "$BASE/data_ext/global16" \
  --g16-v3 "$BASE/v70/g16_v3_clean" \
  --hfeat-dir "$BASE/data_ext/hfeat" \
  --runs-v42 "$BASE/runs/v042" \
  --v60-dir "$BASE/v60" \
  --v70-dir "$BASE/v70" \
  --fresh-dir "$BASE/v80/freshpack" \
  --v80-out-dir "$BASE/v80/outputs" \
  --epochs 3 --n-seeds 3 --lr 1.5e-5 --max-cand 24576 --max-feeds 256 --chrono-full-val

echo "=== [COLAB L4 #1 WAVE-B COMPLETE!] ==="
date -u
