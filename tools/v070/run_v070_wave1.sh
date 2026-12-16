#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito:/content/avito/gpu_v060
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [V070 WAVE 1] GPU & RAM CHECK ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -h

python3 -c "import catboost, xgboost" 2>/dev/null || pip install -q catboost xgboost

echo ""
echo "=== [V070 W1 STEP 1] GPU Exact-QSM CP_LG_v15_GBDT (CatBoost QSM + XGBoost ExactQSM on lgv3_48) ==="
python3 -u v070/train_cplg_v15_gbdt_gpu.py \
  --base /content/avito \
  --tg-dir /content/avito/v070/transgraph_v1 \
  --out /content/avito/runs/v070/cplg_v15_gbdt

echo ""
echo "=== [V070 W1 STEP 2] BREAKTHROUGH ENGINE A: TransGraph-Net v1 (3 seeds, 6 ep, Sequence-to-Set Transformer) ==="
python3 -u v070/train_transgraph_net_gpu.py \
  --tg-dir /content/avito/v070/transgraph_v1 \
  --nn-dir /content/avito/artifacts/nn \
  --data-dir /content/avito/data/competition \
  --f32-dir /content/avito/f32 \
  --behav-ckpt /content/avito/runs/v060/behav_metric/behav_pure_encoder.pt \
  --out /content/avito/runs/v070/transgraph_v1 \
  --epochs 6 --lr 1.2e-3 --wd 0.02 --ndcg-w 0.20 --seeds 701,702,703 \
  --max-cand 16384 --max-feeds 192

echo ""
echo "=== [V070 W1 STEP 3] Clean g16_v3 Rescore + FT_reg_GOLD5 (7 Gen-9/10 Checkpoints + Soft-KD Ablation) ==="
python3 -u v070/rescore_g16_v3_and_gold5_gpu.py \
  --base /content/avito \
  --tg-out /content/avito/runs/v070/transgraph_v1 \
  --out /content/avito/runs/v070/wave1_rescore_gold5 \
  --epochs 3 --n-seeds 3

echo ""
echo "=== [V070 W1] PACKING ALL PREDICTIONS FOR DOWNLOAD ==="
tar --exclude="*.pt" -czf /content/avito/v070_wave1_preds.tar.gz -C /content/avito/runs/v070 .
ls -lh /content/avito/v070_wave1_preds.tar.gz
echo "=== [V070 WAVE 1 ALL COMPLETE!] ==="
