#!/usr/bin/env bash
# Pull all compact v042 GPU predictions, logs, and pos_heads from L40S pod (excluding giant .pt checkpoints until needed)
# Usage: bash scripts/pod_pull_v042.sh <host> <port>
set -euo pipefail
if [[ $# != 2 || ! $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]*$ || ! $2 =~ ^[1-9][0-9]{0,4}$ ]] || (( $2 > 65535 )); then
  echo "Usage: $0 <host> <port>" >&2
  exit 2
fi
HOST=$1
PORT=$2
E="ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $PORT -o StrictHostKeyChecking=accept-new"
mkdir -p runs/v042/pod_pull
rsync -rt --progress --exclude='*.pt' --exclude='MR*' -e "$E" \
  "root@$HOST:/workspace/avito/runs/v042/" \
  runs/v042/pod_pull/
echo "=== PULLED COMPACT PREDICTIONS TO runs/v042/pod_pull/ ==="
ls -lh runs/v042/pod_pull/
