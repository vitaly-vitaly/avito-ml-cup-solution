#!/usr/bin/env bash
# Launch SeqRanker runs on the pod under CUDA MPS (kernels of concurrent runs overlap on the GPU).
# usage: pod_launch.sh <name> <args...>   (run from /workspace/avito; one call per run)
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
pgrep -x nvidia-cuda-mps-control >/dev/null || nvidia-cuda-mps-control -d
cd /workspace/avito
name=$1; shift
mkdir -p runs/seq/$name
setsid nohup python -m avito.seqrank --output runs/seq/$name "$@" > runs/seq/$name.log 2>&1 < /dev/null &
echo "launched $name pid $!"
