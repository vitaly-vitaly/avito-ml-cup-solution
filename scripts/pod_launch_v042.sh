#!/usr/bin/env bash
# Launch a MegaRanker run on the pod under CUDA MPS.
# Usage: bash scripts/pod_launch_v042.sh <name> <args...>
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
pgrep -x nvidia-cuda-mps-control >/dev/null || nvidia-cuda-mps-control -d
cd /workspace/avito
name=$1; shift
mkdir -p runs/v042/$name
setsid nohup python3 -u -m avito.megaranker --f32-dir /workspace/avito/f32 --g16-dir /workspace/avito/global16 --output runs/v042/$name "$@" > runs/v042/$name.log 2>&1 < /dev/null &
echo "launched $name pid $!"
