#!/usr/bin/env bash
# Parallel upload of everything needed on the v044 RTX 5090 pod:
#   - code (avito/, tools/, scripts/)
#   - artifacts/nn (train, val, test) + data/competition/*/item_embeddings (~23 GB)
#   - /data/avito_v042/f32 (4.7 GB) + /data/avito_v042/global16 (7.5 GB)
#   - all 12 base checkpoints (L1..L6, M4..M9 = 165 MB) + train_adv.npy + f5_physics.npz
set -uo pipefail
cd "$(dirname "$0")/.."
IP=$1; PORT=$2; N=${3:-12}
E="ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $PORT -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20"

$E root@$IP "mkdir -p /workspace/avito/runs/v044 /workspace/avito/f32 /workspace/avito/global16 && (command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync))" 2>/dev/null

# 1. Upload base seqrank data + code + embeddings in parallel
bash scripts/pod_par_sync.sh "$IP" "$PORT" "$N"

# 2. Upload tools/, scripts/, f5_physics.npz, and all 12 L/M checkpoints (small, ~170 MB)
W=$(mktemp -d)
{
  find tools scripts -maxdepth 2 -name "*.py" -o -name "*.sh"
  ls runs/v042/f5_physics.npz
  ls runs/seq/pod_sync2/L*/best.pt runs/takeover/2026-11-17/remote4090/M*/best.pt
} > "$W/meta.txt"
rsync -a --relative --files-from="$W/meta.txt" -e "$E" . root@$IP:/workspace/avito/

# 3. Upload /data/avito_v042/f32 (4.7 GB) in parallel + /data/avito_v042/global16 (7.5 GB) via parallel byte-range dd!
for f in /data/avito_v042/f32/*.npy; do
  rsync -a -e "$E" "$f" root@$IP:/workspace/avito/f32/ &
done
rsync -a -e "$E" /data/avito_v042/global16/val_g16.npy /data/avito_v042/global16/test_g16.npy /data/avito_v042/global16/feature_names.json root@$IP:/workspace/avito/global16/ &

G16=/data/avito_v042/global16/train_g16.npy
SIZE=$(stat -c %s "$G16"); CH=6; MB=$(( (SIZE / 1048576 + CH) / CH ))
$E root@$IP "truncate -s $SIZE /workspace/avito/global16/train_g16.npy" 2>/dev/null
for k in $(seq 0 $((CH-1))); do
  dd if="$G16" bs=1M skip=$((k*MB)) count=$MB status=none | $E root@$IP "dd of=/workspace/avito/global16/train_g16.npy bs=1M seek=$((k*MB)) conv=notrunc status=none" 2>/dev/null &
done
wait
rm -rf "$W"

L=$(md5sum < "$G16" | cut -c1-12)
R=$($E root@$IP "md5sum < /workspace/avito/global16/train_g16.npy | cut -c1-12" 2>/dev/null)
echo "SYNC COMPLETE! train_g16 md5 local=$L remote=$R"
$E root@$IP "df -h /workspace; nproc; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" 2>/dev/null
