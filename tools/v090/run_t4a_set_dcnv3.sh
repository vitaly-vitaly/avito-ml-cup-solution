#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTHONUNBUFFERED=1

echo "=== [T4a] SetDCNv3-PLR-Click100-292K-Deconf (Listwise Within-Cat Rival Attention + 3L CrossNetV3 + PLR + 2D Deconf!) ==="
python3 -u tools/v090/train_set_dcnv3_plr_292k_gpu.py \
  --data-dir /content/avito/v90/tabm_292k_pack \
  --nn-dir /content/avito/artifacts/nn \
  --output /content/avito/v90/outputs/set_dcnv3_click100_292k \
  --epochs 6 --seeds 303 404 --d-model 224 --n-cross 3 --n-set 2 --tabm-k 8 --lr 1.1e-3

echo "ALL_T4A_SET_DCNV3_DONE"
