#!/usr/bin/env bash
# =============================================================================
# COLAB L4 #1 (`avito_gpu1`) WAVE-C (~2.0h -> finishes right before Runpod MT26!):
#   1. Meta-v6 K=256 L2-SP Val FT on `v080_gen12_r1_withpop` (~6m, zero-val-leak pretrained!)
#   2. Clean `_feed_fresh_z` Meta-v5 K=256 (priv) on `v080_gen12_r1_withpop` (~25m, 3 seeds!)
#   3. FT_reg_GOLD8 + Gen-12 LUPI4 (`0.40571` teacher!) on `NI2_v512_Full` (~45m, 3 seeds!)
#   4. FT_reg_GOLD8 + Gen-12 LUPI4 (`0.40571` teacher!) on `NI2_v512_Pop`  (~45m, 3 seeds!)
# =============================================================================
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

echo "=== [COLAB L4 #1 WAVE-C 1/4] Meta-v6 K=256 L2-SP Val FT on v080_gen12_r1_withpop (~6m) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_meta_v6_pretrain292k_gpu.py" \
  --base "$BASE" \
  --base-val "$BASE/v80/stage2_anchors/val_v080_gen12_r1_withpop_solo.npy" \
  --base-test "$BASE/v80/stage2_anchors/test_v080_gen12_r1_withpop_solo.npy" \
  --load-pretrained "$BASE/v80/outputs/meta_v6_pre292k_mt24_solo/pretrained_meta_v6.pt" \
  --out-dir "$BASE/v80/outputs/meta_v6_gen12_r1_withpop_solo" \
  --d 256 --layers 4 --heads 8 --K 256 --ft-epochs 3 --ft-lr 1.5e-4 --l2sp-wd 1.5 --n-seeds 3 --chrono-full-val

echo "=== [COLAB L4 #1 WAVE-C 2/4] Clean _feed_fresh_z Meta-v5 K=256 (priv) on v080_gen12_r1_withpop (~25m) ==="
date -u
python3 -u "$BASE/tools/v080/gpu/train_stage3_k256_gpu.py" \
  --s2-dir "$BASE/v80/stage2_anchors" --s2-tag v080_gen12_r1_withpop --mode priv \
  --nn-dir "$BASE/artifacts/nn" --data-dir "$BASE/data/competition" \
  --f32-dir "$BASE/data_ext/f32" --fresh-dir "$BASE/v80/freshpack" --v70-dir "$BASE/v70" \
  --behav-ckpt "$BASE/v80/outputs/behav_metric_256/behav_pure_encoder.pt" \
  --out-dir "$BASE/v80/outputs/meta_v5_gen12_r1_k256_priv" \
  --K 256 --d 160 --n-seeds 3 --epochs 10 --chrono-full-val

echo "=== [COLAB L4 #1 WAVE-C 3/4] FT_reg_GOLD8 + Gen-12 LUPI4 (0.40571!) NI2_v512_Full (~45m) ==="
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
  --epochs 3 --n-seeds 3 --lr 1.5e-5 --max-cand 24576 --max-feeds 256 --chrono-full-val

echo "=== [COLAB L4 #1 WAVE-C 4/4] FT_reg_GOLD8 + Gen-12 LUPI4 (0.40571!) NI2_v512_Pop (~45m) ==="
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
  --epochs 3 --n-seeds 3 --lr 1.5e-5 --max-cand 24576 --max-feeds 256 --chrono-full-val

echo "=== [COLAB L4 #1 WAVE-C COMPLETE!] ==="
date -u
