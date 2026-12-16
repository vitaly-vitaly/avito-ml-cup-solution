#!/usr/bin/env bash
# Parallel upload of code + artifacts/nn + exact f32 f1..f5 + causal global16 + item_embeddings (~36 GB) to /workspace/avito on pod!
# Usage: bash scripts/runpod_v042_sync.sh <ip> <port> [streams]
set -uo pipefail
cd "$(dirname "$0")/.."
IP=$1; PORT=$2; N=${3:-10}
W=$(mktemp -d)
E="ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
BIG_EMB=data/competition/train/item_embeddings/data.memmap
BIG_G16=/data/avito_v042/global16/train_g16.npy

$E root@$IP "mkdir -p /workspace/avito/runs/v042 /workspace/avito/f32 /workspace/avito/global16 && (command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync))" 2>/dev/null

# 1. Upload code + small metadata + phi_knots + random_feeds
{ find avito -name "*.py"; find tools -name "*.py" -o -name "*.cpp"; ls scripts/pod_launch.sh artifacts/random_feeds/train_adv.npy artifacts/random_feeds/splits.npz runs/v042/f5_physics.npz; } > $W/small.txt
rsync -a --relative --files-from=$W/small.txt -e "$E" . root@$IP:/workspace/avito/

# 2. Upload val & test f32 + g16 + all small/medium artifacts/nn & embeddings in N parallel streams
{ for s in train val test; do
    if [ $s = train ]; then X="! -name item_id.npy ! -name f1.npy ! -name f2.npy ! -name f3.npy ! -name f4.npy ! -name f5.npy"; else X=""; fi
    find artifacts/nn/$s -name "*.npy" ! -name "sc_*" ! -name "cl.npy" ! -name "pp_*" ! -name "history__item_id.npy" $X -printf "%s %p\n"
    find data/competition/$s/item_embeddings -type f ! -path "$BIG_EMB" -printf "%s %p\n"
  done; } | sort -rn > $W/files.txt

python3 - "$N" "$W" <<'PY'
import sys
n, w = int(sys.argv[1]), sys.argv[2]
files = [l.split(" ", 1) for l in open(f"{w}/files.txt").read().splitlines() if l.strip()]
bins = [[0, []] for _ in range(n)]
for size, path in files:
    b = min(bins, key=lambda x: x[0]); b[0] += int(size); b[1].append(path)
for i, (s, p) in enumerate(bins):
    open(f"{w}/p{i}.txt", "w").write("\n".join(p) + "\n")
PY

for i in $(seq 0 $((N-1))); do
  rsync -a --relative --files-from=$W/p$i.txt -e "$E" . root@$IP:/workspace/avito/ &
done

# 3. Upload /data/avito_v042/f32/* (5 GB) and global16/{val,test}_g16.npy in parallel
for f in /data/avito_v042/f32/*.npy; do
  rsync -a -e "$E" "$f" root@$IP:/workspace/avito/f32/ &
done
rsync -a -e "$E" /data/avito_v042/global16/val_g16.npy /data/avito_v042/global16/test_g16.npy /data/avito_v042/global16/feature_names.json root@$IP:/workspace/avito/global16/ &

# 4. Stream the 2 big files (10 GB train item_embeddings + 7.9 GB train_g16.npy) in 6 parallel byte-range chunks each!
stream_big() {
  local SRC=$1 DST=$2 CH=6
  local SIZE=$(stat -c %s "$SRC")
  local MB=$(( (SIZE / 1048576 + CH) / CH ))
  $E root@$IP "mkdir -p $(dirname "$DST") && truncate -s $SIZE $DST" 2>/dev/null
  for k in $(seq 0 $((CH-1))); do
    dd if="$SRC" bs=1M skip=$((k*MB)) count=$MB status=none | $E root@$IP "dd of=$DST bs=1M seek=$((k*MB)) conv=notrunc status=none" 2>/dev/null &
  done
}
stream_big "$BIG_EMB" "/workspace/avito/$BIG_EMB"
stream_big "$BIG_G16" "/workspace/avito/global16/train_g16.npy"
wait

L1=$(md5sum < "$BIG_EMB" | cut -c1-12); R1=$($E root@$IP "md5sum < /workspace/avito/$BIG_EMB | cut -c1-12" 2>/dev/null)
L2=$(md5sum < "$BIG_G16" | cut -c1-12); R2=$($E root@$IP "md5sum < /workspace/avito/global16/train_g16.npy | cut -c1-12" 2>/dev/null)
echo "SYNC DONE! emb md5: $L1==$R1 | g16 md5: $L2==$R2"
$E root@$IP "du -sh /workspace/avito; nproc; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" 2>/dev/null
rm -rf "$W"
