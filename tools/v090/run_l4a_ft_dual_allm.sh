#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTHONUNBUFFERED=1

PACK=/content/avito/v90/rawhist_278k_ultrapure_pack
IN=/content/avito/v90/outputs/rawhist_278k_ultrapure
OUT=/content/avito/v90/outputs/ft_dual_allm_278k
mkdir -p "$OUT"

echo "=== [1/2] FT_Dual_ALLM SD-DCNv3-278K (ALL 14,423 feeds M>=2, Within-Cat M>=100 + Cross-Cat ALL-M, CP0!) ==="
python3 -u tools/v090/finetune_rawhist_dual_allm_on_live_gpu.py \
  --ckpt "$IN/rh_278k_sddcn_d192_s303/best_ckpt.pt" \
  --pack-dir "$PACK" \
  --arch sddcn --d-model 192 --n-layers 4 --wc-m-min 100 \
  --epochs 3 --batch-feeds 16 --lr 5.5e-5 --l2sp 3e-3 --n-seeds 2 \
  --output "$OUT/ft_dual_allm_278k_sddcn"

echo "=== [2/2] FT_Dual_ALLM Transformer-278K (ALL 14,423 feeds M>=2, Within-Cat M>=100 + Cross-Cat ALL-M, CP0!) ==="
python3 -u tools/v090/finetune_rawhist_dual_allm_on_live_gpu.py \
  --ckpt "$IN/rh_278k_tx_d192_s404/best_ckpt.pt" \
  --pack-dir "$PACK" \
  --arch tx --d-model 192 --n-layers 4 --wc-m-min 100 \
  --epochs 3 --batch-feeds 16 --lr 5.0e-5 --l2sp 3e-3 --n-seeds 2 \
  --output "$OUT/ft_dual_allm_278k_tx"

echo "ALL_L4A_FT_DUAL_ALLM_DONE"
