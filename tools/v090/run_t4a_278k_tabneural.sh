#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
export PYTHONUNBUFFERED=1

echo "=== [1/2] SetDCNv3-PLR-278K-UltraPure (ALL 334,162 ultra-pure p_rand>=0.70 groups, 9.53M rows!) ==="
python3 -u tools/v090/train_set_dcnv3_plr_292k_gpu.py \
  --data-dir /content/avito/v90/tabm_278k_ultrapure_pack \
  --nn-dir /content/avito/artifacts/nn \
  --output /content/avito/v90/outputs/set_dcnv3_278k_ultrapure \
  --epochs 6 --seeds 505 606 --d-model 256 --n-cross 3 --n-set 2 --tabm-k 8 --lr 1.0e-3

echo "=== [2/2] TabM-PLR-278K-UltraPure (Orthogonal MLP-Ensemble TabM on ALL 334K ultra-pure groups!) ==="
python3 -u tools/v090/train_tabm_click100_292k_gpu.py \
  --data-dir /content/avito/v90/tabm_278k_ultrapure_pack \
  --output /content/avito/v90/outputs/tabm_278k_ultrapure \
  --epochs 6 --seeds 505 606 --d-model 384 --n-blocks 3 --tabm-k 16 --lr 1.2e-3

echo "ALL_T4A_278K_TABNEURAL_DONE"
