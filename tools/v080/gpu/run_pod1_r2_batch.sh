#!/usr/bin/env bash
set -euo pipefail
export BASE=/workspace/avito
export PYTHONPATH=$BASE:$BASE/tools/v060
export PYTHONUNBUFFERED=1
cd $BASE

echo "=== [1/2] ROUND-2 ITERATIVE BP CP_LG_v19 (--skip-cb, XGB GPU + LGB) ==="
date -u
python3 $BASE/tools/v080/gpu/train_cplg_v18_gbdt_gpu.py \
  --nn-dir $BASE/artifacts/nn \
  --f32-dir $BASE/data_ext/f32 \
  --tg-dir $BASE/v70/transgraph_v1 \
  --prior-val $BASE/v80/stage2_anchors/val_v080_gen11_r1_solo_nocp.npy \
  --prior-test $BASE/v80/stage2_anchors/test_v080_gen11_r1_solo_nocp.npy \
  --out $BASE/v80/outputs/cplg_v19_gpu \
  --threads 24 \
  --skip-cb

echo "=== [2/2] CROSS-FITTED LUPI v4 (4 ARCHS, GEN-11 R1 PRIVILEGED TEACHER) ==="
date -u
bash $BASE/tools/v080/gpu/run_pod1_lupi4.sh

echo "=== [POD #1 R2 BATCH COMPLETE!] ==="
date -u
