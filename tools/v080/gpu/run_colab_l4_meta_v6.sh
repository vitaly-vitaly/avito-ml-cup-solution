#!/usr/bin/env bash
set -euo pipefail
export BASE="/content/avito"
export PYTHONPATH="$BASE:$BASE/tools/v060:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
cd "$BASE"

ANCHOR_VAL="${1:-$BASE/v80/stage2_anchors/val_v080_gen11_fullval_solo.npy}"
ANCHOR_TEST="${2:-$BASE/v80/stage2_anchors/test_v080_gen11_fullval_solo.npy}"
OUT_DIR="${3:-$BASE/v80/outputs/meta_v6_pre292k_mt24_solo}"
PRE_CKPT="${4:-}"

EXTRA_ARGS=()
if [ -n "$PRE_CKPT" ] && [ -f "$PRE_CKPT" ]; then
  EXTRA_ARGS+=(--load-pretrained "$PRE_CKPT")
fi

echo "=== [COLAB L4 #1] Meta-v6 K=256 (d=256, 4L, 243k train_292k Pure-ScrollMLE MT24 Pretrain -> L2-SP Val FT!) ==="
echo "  ANCHOR_VAL : $ANCHOR_VAL"
echo "  ANCHOR_TEST: $ANCHOR_TEST"
echo "  OUT_DIR    : $OUT_DIR"
date -u

python3 -u "$BASE/tools/v080/gpu/train_meta_v6_pretrain292k_gpu.py" \
  --base "$BASE" \
  --base-val "$ANCHOR_VAL" \
  --base-test "$ANCHOR_TEST" \
  --tr292k-prior "$BASE/v80/train_292k_mt24_purescroll.npy" \
  --out-dir "$OUT_DIR" \
  --d 256 --layers 4 --heads 8 --K 256 \
  --pretrain-epochs 3 --pretrain-lr 6e-4 \
  --ft-epochs 3 --ft-lr 1.5e-4 --l2sp-wd 1.5 \
  --n-seeds 3 --chrono-full-val --seed 6101 \
  "${EXTRA_ARGS[@]}"

echo "=== [DONE Meta-v6 K=256] ==="
date -u
