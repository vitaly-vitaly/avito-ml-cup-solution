#!/usr/bin/env bash
set -euo pipefail
cd /workspace/avito

echo "=== [WAVE 3] Architecture C: HC1_HierCat_G16 (d=352, 12caps, G16, cat_aux=0.08) + HC2_HierCat_noG16 (ZERO g16, drift-free!) ==="
mkdir -p runs/v044

python3 -u -m avito.hiercat_ranker \
  --f32-dir /workspace/avito/f32 --g16-dir /workspace/avito/global16 \
  --output runs/v044/HC1_HierCat_G16 \
  --epochs 8.5 --stop-step 0 --lr 6e-4 --wd 0.03 --budget 9000 \
  --d 352 --heads 8 --set-layers 4 --n-caps 12 --dropout 0.14 \
  --use-g16 1 --st-drop 0.25 --g-drop 0.25 \
  --bce 1.0 --listwise 0.04 --cat-aux 0.08 --pos-aux 1.25 --pos-pair 1.0 \
  --ema 0.9998 --eval-every 15000 --threads 3 --workers 4 --seed 905 \
  --device cuda --predict-test > runs/v044/HC1_HierCat_G16.log 2>&1 &
PID1=$!

python3 -u -m avito.hiercat_ranker \
  --f32-dir /workspace/avito/f32 --g16-dir /workspace/avito/global16 \
  --output runs/v044/HC2_HierCat_noG16 \
  --epochs 8.5 --stop-step 0 --lr 6e-4 --wd 0.03 --budget 9000 \
  --d 352 --heads 8 --set-layers 4 --n-caps 12 --dropout 0.14 \
  --use-g16 0 --st-drop 0.25 --g-drop 0.0 \
  --bce 1.0 --listwise 0.04 --cat-aux 0.08 --pos-aux 1.25 --pos-pair 1.0 \
  --ema 0.9998 --eval-every 15000 --threads 3 --workers 4 --seed 906 \
  --device cuda --predict-test > runs/v044/HC2_HierCat_noG16.log 2>&1 &
PID2=$!

echo "Launched HC1_HierCat_G16 (PID=$PID1) and HC2_HierCat_noG16 (PID=$PID2)"
wait $PID1
echo "HC1_HierCat_G16 DONE at $(date)"
wait $PID2
echo "HC2_HierCat_noG16 DONE at $(date)"
echo "=== WAVE 3 COMPLETE! ==="
