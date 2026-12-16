#!/usr/bin/env bash
# Fast 8-stream upload of /data/avito_v042/global16/ (train_g16.npy 7.9GB + val/test) to pod!
# Usage: bash scripts/runpod_v042_sync_g16.sh <ip> <port>
set -euo pipefail
IP=$1; PORT=$2
E="ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
SRC=/data/avito_v042/global16/train_g16.npy
DST=/workspace/avito/global16/train_g16.npy

$E root@$IP "mkdir -p /workspace/avito/global16"
rsync -a -e "$E" /data/avito_v042/global16/val_g16.npy /data/avito_v042/global16/test_g16.npy /data/avito_v042/global16/feature_names.json root@$IP:/workspace/avito/global16/ &

SIZE=$(stat -c %s "$SRC"); CH=8; MB=$(( (SIZE / 1048576 + CH) / CH ))
$E root@$IP "truncate -s $SIZE $DST"
for k in $(seq 0 $((CH-1))); do
  dd if="$SRC" bs=1M skip=$((k*MB)) count=$MB status=none | $E root@$IP "dd of=$DST bs=1M seek=$((k*MB)) conv=notrunc status=none" &
done
wait
L=$(md5sum < "$SRC" | cut -c1-12); R=$($E root@$IP "md5sum < $DST | cut -c1-12")
echo "G16 SYNC DONE! md5 local=$L remote=$R"
