#!/usr/bin/env bash
# Usage: scripts/runpod_sync.sh <ip> <port>  — uploads code and flat arrays (~19 GB) to /workspace/avito on the pod.
set -euo pipefail
SSH="ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $2 -o StrictHostKeyChecking=accept-new"
$SSH root@$1 "mkdir -p /workspace/avito/runs/seq && (command -v rsync || (apt-get update -qq && apt-get install -y -qq rsync))"
rsync -a --info=progress2 --exclude "train/item_id.npy" --exclude "train/history__item_id.npy" --exclude __pycache__ -e "$SSH" --relative avito artifacts/nn runs/seq/full_b/last.pt \
  data/competition/train/item_embeddings data/competition/val/item_embeddings data/competition/test/item_embeddings \
  root@$1:/workspace/avito/
