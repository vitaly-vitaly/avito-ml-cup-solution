#!/usr/bin/env bash
# Three matched, sequential fine-tuning pilots beside existing GPU training.
set -uo pipefail
cd /workspace/avito
exec 9>/tmp/avito-dual-head-pilot.lock
flock -n 9 || exit 2
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps
export CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=10
export OPENBLAS_NUM_THREADS=1
mkdir -p runs/seq
: > runs/dual_head_pilot_status.tsv
rm -f runs/dual_head_pilot_done.txt
for spec in D0:single D1:dual D2:random-only; do
    IFS=: read -r name mode <<< "$spec"
    if [ -f "runs/seq/$name/test_scores.npy" ]; then
        printf '%s\t%s\t%s\n' "$name" "$mode" already_complete >> runs/dual_head_pilot_status.tsv
        continue
    fi
    timeout --kill-after=30 900 python -m avito.dual_head_pilot \
        --output "runs/seq/$name" --init runs/seq/dual_init/L1.pt --mode "$mode" \
        --steps 1200 --lr 3e-5 --budget 2000 --eval-budget 2000 --max-feeds 32 \
        --cuda-fraction 0.015 --threads 2 --workers 2 --seed 71 --predict-test \
        > "runs/seq/$name.log" 2>&1
    code=$?
    printf '%s\t%s\t%s\n' "$name" "$mode" "$code" >> runs/dual_head_pilot_status.tsv
done
date -u +%FT%TZ > runs/dual_head_pilot_done.txt
