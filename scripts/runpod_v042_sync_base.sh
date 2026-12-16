#!/usr/bin/env bash
# Sync base dataset (~28 GB: code, artifacts/nn, f32 f1..f5, item_embeddings) + install Python packages on pod!
# Run global16 sync separately once build_causal_global16 completes.
set -uo pipefail
cd "$(dirname "$0")/.."
IP=$1; PORT=$2; N=${3:-10}
W=$(mktemp -d)
E="ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"
BIG_EMB=data/competition/train/item_embeddings/data.memmap

# Setup remote dirs + install rsync & packages in background while uploading!
$E root@$IP "mkdir -p /workspace/avito/runs/v042 /workspace/avito/f32 /workspace/avito/global16 /workspace/avito/artifacts/future_counter/v1 && (command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync g++)) && pip install -q polars scipy lightgbm xgboost catboost" &
PID_SETUP=$!

# Wait for rsync to be available (up to 60s)
for _ in $(seq 1 30); do
  $E root@$IP "command -v rsync >/dev/null" 2>/dev/null && break
  sleep 2
done

# 1. Code + metadata + phi_knots + random_feeds
{ find avito -name "*.py"; find tools -name "*.py" -o -name "*.cpp"; ls scripts/pod_launch.sh artifacts/random_feeds/train_adv.npy artifacts/random_feeds/splits.npz runs/v042/f5_physics.npz; } > $W/small.txt
rsync -a --relative --files-from=$W/small.txt -e "$E" . root@$IP:/workspace/avito/

# 2. artifacts/nn + val/test item_embeddings (skip float16 train f1..f5 since we upload exact float32!)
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

# 3. Exact float32 f1..f5 from /data/avito_v042/f32/
for f in /data/avito_v042/f32/*.npy; do
  rsync -a -e "$E" "$f" root@$IP:/workspace/avito/f32/ &
done

# 4. Stream 10 GB train item_embeddings memmap in 6 parallel byte-range streams
SIZE=$(stat -c %s "$BIG_EMB"); CH=6; MB=$(( (SIZE / 1048576 + CH) / CH ))
$E root@$IP "mkdir -p /workspace/avito/$(dirname "$BIG_EMB") && truncate -s $SIZE /workspace/avito/$BIG_EMB" 2>/dev/null
for k in $(seq 0 $((CH-1))); do
  dd if="$BIG_EMB" bs=1M skip=$((k*MB)) count=$MB status=none | $E root@$IP "dd of=/workspace/avito/$BIG_EMB bs=1M seek=$((k*MB)) conv=notrunc status=none" 2>/dev/null &
done

wait $PID_SETUP
wait

L1=$(md5sum < "$BIG_EMB" | cut -c1-12); R1=$($E root@$IP "md5sum < /workspace/avito/$BIG_EMB | cut -c1-12" 2>/dev/null)
echo "BASE SYNC DONE! emb md5: $L1==$R1"
$E root@$IP "cd /workspace/avito && g++ -O3 -march=native -fopenmp -shared -fPIC -o tools/extract_slate_features.so tools/extract_slate_features.cpp && g++ -O3 -march=native -fopenmp -shared -fPIC -o tools/lib_f5_traj_extract.so tools/f5_traj_extract.cpp && du -sh /workspace/avito && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && python3 -c 'import torch, xgboost, catboost, lightgbm, polars; print(\"CUDA:\", torch.cuda.is_available(), torch.cuda.get_device_name(0))'"
rm -rf "$W"
