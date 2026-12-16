#!/usr/bin/env bash
# Bootstrap fresh RunPod GPU pod after pod_sync_gen7.sh finishes.
set -euo pipefail
cd /workspace/avito
export PYTHONPATH=/workspace/avito
export OPENBLAS_NUM_THREADS=4

echo "[boot] 1. Ensure scipy is installed"
python3 -c "import scipy" 2>/dev/null || pip install -q scipy

echo "[boot] 2. Compile C++ OpenMP shared libs natively"
g++ -O3 -fopenmp -march=native -shared -fPIC tools/hivaze_feats.cpp -o tools/lib_hivaze_feats.so
g++ -O3 -fopenmp -march=native -shared -fPIC tools/f5_traj_extract_v11.cpp -o tools/lib_f5_traj_extract_v11.so
g++ -O3 -fopenmp -march=native -shared -fPIC tools/counter_physics_v11.cpp -o tools/lib_counter_physics_v11.so
if [ -f tools/mega_counter_v3.cpp ]; then
  g++ -O3 -fopenmp -march=native -shared -fPIC tools/mega_counter_v3.cpp -o tools/lib_mega_counter_v3.so
fi

echo "[boot] 3. Build hivaze_feats/train/{ctx21,xp_imp_c50,covis3} (val/test already synced!)"
NCPU=24
python3 -u -m tools.build_hivaze_feats --only ctx,xp,covis --splits train --threads "$NCPU"

echo "[boot] 4. Score clean P0.8-fixed MT18 teacher on 3.15M train feeds"
if [ ! -f /workspace/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy ]; then
  python3 -u -m tools.score_clean_gen3_teacher_3m \
    --ckpts MT18=/workspace/avito/ckpts/MT18_last.pt=1.0 \
    --gen1-weight 0.0 \
    --out /workspace/avito/hivaze_feats/train/clean_mt18_teacher_fp16.npy
fi

echo "[boot] 5. Run Zero-Bridge 4-Seed Masked-BiGRU F5Traj v12 (Cavity BP, ZERO val->test bridge!)"
python3 -u -m tools.train_f5_traj_v11_cavity_gpu \
  --scores-dir /workspace/avito/runs/v042/random_533k_scores \
  --prior-val /workspace/avito/priors/prior_s1_val.npy \
  --prior-test /workspace/avito/priors/prior_s1_test.npy \
  --hfeat-dir /workspace/avito/hivaze_feats \
  --bp-val-delta /workspace/avito/counter_v12_clean/val_V12_PASS1_ENS4.npy \
  --bp-test-delta /workspace/avito/counter_v12_clean/test_V12_PASS1_ENS4.npy \
  --no-past-bridge \
  --out-prefix traj_nn_v12_zb \
  --out /workspace/avito/runs/gen7/f5_traj_v12_zb \
  --n-seeds 4 --epochs 7 --threads "$NCPU"

echo "[boot] BOOTSTRAP + F5TRAJ_V12 COMPLETE!"
