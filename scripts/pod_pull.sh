#!/usr/bin/env bash
# Pull finished/ongoing run outputs (scores, logs, checkpoints) from the pod into runs/seq/pod_sync2/.
# usage: pod_pull.sh <ip> <port> [run ...]
set -euo pipefail
cd "$(dirname "$0")/.."
IP=$1; PORT=$2; shift 2
mkdir -p runs/seq/pod_sync2
E="ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $PORT -o StrictHostKeyChecking=accept-new"
for r in "$@"; do
  rsync -a -e "$E" --include "*.npy" --include "*.json" --include "best.pt" --include "last.pt" --exclude "*" root@$IP:/workspace/avito/runs/seq/$r/ runs/seq/pod_sync2/$r/ &
  rsync -a -e "$E" root@$IP:/workspace/avito/runs/seq/$r.log runs/seq/pod_sync2/ &
done
wait
ls runs/seq/pod_sync2
