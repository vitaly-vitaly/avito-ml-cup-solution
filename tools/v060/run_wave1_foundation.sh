#!/usr/bin/env bash
set -euo pipefail
cd /content/avito
export PYTHONPATH=/content/avito
mkdir -p runs/v060/foundation_rope_584m runs/v060/behav_metric

echo "[wave1] === 1/2: 584M-Event 4L d=384 RoPE-Causal History Foundation (train+val+test unlabeled) ==="
python3 -u gpu_v060/pretrain_584m_rope.py \
  --nn-dir /content/avito/artifacts/nn \
  --data-dir /content/avito/data/competition \
  --out /content/avito/runs/v060/foundation_rope_584m \
  --d-model 384 --n-heads 8 --n-layers 4 \
  --epochs 1.5 --batch-size 256 --lr 1.5e-3 \
  --max-queries 4096 --bank-size 6144 --eval-every 2000

echo "[wave1] === 2/2: Dual-Space Behavioral-Content Metric (Global + Intra-Cat Hard InfoNCE, Strict-Train ID) ==="
python3 -u gpu_v060/train_collab_item2vec_gpu.py \
  --nn-dir /content/avito/artifacts/nn \
  --data-dir /content/avito/data/competition \
  --output /content/avito/runs/v060/behav_metric \
  --steps 6000 --batch-size 4096 --d-hid 384 --d-out 128 --d-id 32 --min-cnt 2

echo "[wave1] === ALL WAVE-1 FOUNDATION JOBS COMPLETE ==="
