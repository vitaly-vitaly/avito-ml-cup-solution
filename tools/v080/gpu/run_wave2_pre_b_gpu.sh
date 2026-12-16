#!/usr/bin/env bash
# Runs on RTX 6000 Ada DURING Stage-B upload (0 idle GPU minutes!):
#   1. CP_LG_v20b_ExactScrollMLE (CB GPU + XGB GPU + LGB, 0.85*beta_mle, unbiased T_opt & CLONE eval!)
#   2. CP_LG_v20c_Gen11Prior_ScrollMLE (SAME + Gen-11 Super-Teacher train_292k prior!)
#   3. LUPI v4 on 3 orthogonal families (dcn_e60, slate_e52, mt18) using Gen-11 final teacher!
#   4. FT_reg_GOLD7 (--chrono-full-val, 3 seeds) on mt17!
set -euo pipefail
export BASE=/workspace/avito
export PYTHONPATH=$BASE:$BASE/tools/v060
export PYTHONUNBUFFERED=1
cd $BASE

echo "=== [PRE-B 1/4] CP_LG_v20b_ExactScrollMLE (CB GPU + XGB GPU + LGB, 0.85*beta_mle, l6m6 prior) ==="
date -u
python3 -u $BASE/tools/v080/gpu/train_cplg_v18_gbdt_gpu.py \
  --nn-dir $BASE/artifacts/nn --f32-dir $BASE/data_ext/f32 --tg-dir $BASE/v70/transgraph_v1 \
  --prior-val $BASE/v80/stage2_anchors/val_v080_gen11_r1_solo_nocp.npy \
  --prior-test $BASE/v80/stage2_anchors/test_v080_gen11_r1_solo_nocp.npy \
  --pos-292k $BASE/v80/train_292k_pos.npy --scroll-table $BASE/v80/exact_scroll_mle_v2.npz \
  --scroll-key beta_mle --scroll-alpha 0.85 --unbiased-clone-eval \
  --threads 14 --device cuda --out $BASE/v80/outputs/cplg_v20b_scrollmle_gpu

echo "=== [PRE-B 2/4] CP_LG_v20c_Gen11Prior_ScrollMLE (CB GPU + XGB GPU + LGB, 0.85*beta_mle, Gen-11 Super-Teacher prior!) ==="
date -u
python3 -u $BASE/tools/v080/gpu/train_cplg_v18_gbdt_gpu.py \
  --nn-dir $BASE/artifacts/nn --f32-dir $BASE/data_ext/f32 --tg-dir $BASE/v70/transgraph_v1 \
  --prior-292k $BASE/v80/train_292k_gen11_prior.npy \
  --prior-val $BASE/v80/stage2_anchors/val_v080_gen11_r1_solo_nocp.npy \
  --prior-test $BASE/v80/stage2_anchors/test_v080_gen11_r1_solo_nocp.npy \
  --pos-292k $BASE/v80/train_292k_pos.npy --scroll-table $BASE/v80/exact_scroll_mle_v2.npz \
  --scroll-key beta_mle --scroll-alpha 0.85 --unbiased-clone-eval \
  --threads 14 --device cuda --out $BASE/v80/outputs/cplg_v20c_gen11prior_scrollmle_gpu

echo "=== [PRE-B 3/4] Waiting for wave2 + freshpack sync before LUPI v4 & FT_reg_GOLD7 ==="
while [ ! -f "$BASE/v80/stage2_anchors/test_v080_gen11_final_hyb_solo.npy" ] || [ ! -f "$BASE/v80/outputs/behav_metric_256/test_behav12.npy" ] || [ ! -f "$BASE/v80/freshpack/test_live_ctr_v7.npy" ]; do
  sleep 10
done
echo "=== [PRE-B 3/4] LUPI v4 on Orthogonal Families (dcn_e60, slate_e52, mt18) ==="
date -u
TEACHER_TEST="$BASE/v80/stage2_anchors/test_v080_gen11_final_hyb_solo.npy"
for PAIR in \
  "dcn_e60:$BASE/ckpts/dcn_e60.pt:921" \
  "slate_e52:$BASE/ckpts/slate_e52.pt:922" \
  "mt18:$BASE/ckpts/mt18.pt:923"
do
  IFS=':' read -r NAME CKPT SEED <<< "$PAIR"
  echo "  [LUPI v4] $NAME"
  python3 -u $BASE/tools/v060/train_lupi_v2_gpu.py \
    --ckpt "$CKPT" --output "$BASE/v80/outputs/lupi4_${NAME}" --seed "$SEED" \
    --teacher-test "$TEACHER_TEST" --nn-dir $BASE/artifacts/nn --data-dir $BASE/data/competition \
    --hfeat-dir $BASE/data_ext/hfeat --f32-dir $BASE/data_ext/f32 --g16-dir $BASE/data_ext/global16 \
    --phi-npz $BASE/runs/v042/f5_physics.npz --prand-path $BASE/artifacts/random_feeds/train_adv.npy \
    --test-epochs 1.8 --lr 2.5e-5 --l2sp-wd 1.0 --priv-boost 2.5 --max-cand 20480 --max-feeds 224
done

echo "=== [PRE-B 4/4] FT_reg_GOLD7 (--chrono-full-val, 3 seeds) on mt17 ==="
date -u
python3 -u $BASE/tools/v080/gpu/train_ftreg_gold6_gpu.py \
  --name mt17 --ckpt $BASE/ckpts/mt17.pt --out-dir $BASE/v80/outputs/ftreg_gold6/ftreg_gold6_mt17 \
  --nn-dir $BASE/artifacts/nn --data-dir $BASE/data/competition \
  --f32-dir $BASE/data_ext/f32 --g16-old $BASE/data_ext/global16 --g16-v3 $BASE/v70/g16_v3_clean \
  --hfeat-dir $BASE/data_ext/hfeat --runs-v42 $BASE/runs/v042 \
  --v60-dir $BASE/v60 --v70-dir $BASE/v70 --fresh-dir $BASE/v80/freshpack --v80-out-dir $BASE/v80/outputs \
  --kd-teacher $BASE/v80/zero_val_leak_teacher_val_lupi.npy --kd-w 0.25 \
  --epochs 3 --n-seeds 3 --lr 1.5e-5 --max-cand 20480 --max-feeds 224 --chrono-full-val

echo "=== [PRE-B GPU BATCH COMPLETE!] ==="
date -u
