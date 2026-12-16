#!/usr/bin/env bash
# Verified, MaxStartups-safe (6 streams max!) full v042 sync: checks CUDA FIRST, then syncs ALL 36 GB cleanly!
# Usage: bash scripts/runpod_v042_sync_all.sh <ip> <port>
set -euo pipefail
cd "$(dirname "$0")/.."
IP=$1; PORT=$2
W=$(mktemp -d)
E="ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $PORT -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30"

echo "=== 1. VERIFYING CUDA & SETTING UP POD ==="
$E root@$IP "python3 -c 'import torch; assert torch.cuda.is_available(), \"CUDA NOT AVAILABLE!\"; print(\"CUDA OK:\", torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory//1048576, \"MB\")'"
$E root@$IP "mkdir -p /workspace/avito/runs/v042 /workspace/avito/f32 /workspace/avito/global16 /workspace/avito/scripts && (command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync g++)) && pip install -q polars scipy lightgbm xgboost catboost"

echo "=== 2. SYNCING CODE + METADATA + SMALL FILES ==="
{ find avito -name "*.py"; find tools -name "*.py" -o -name "*.cpp"; ls scripts/pod_launch.sh scripts/pod_launch_v042.sh artifacts/random_feeds/train_adv.npy artifacts/random_feeds/splits.npz runs/v042/f5_physics.npz; } > $W/small.txt
rsync -rt --relative --files-from=$W/small.txt -e "$E" . root@$IP:/workspace/avito/

echo "=== 3. SYNCING ARTIFACTS/NN + VAL/TEST EMBEDDINGS (4 parallel streams) ==="
BIG_EMB=data/competition/train/item_embeddings/data.memmap
{ for s in train val test; do
    if [ $s = train ]; then X="! -name item_id.npy ! -name f1.npy ! -name f2.npy ! -name f3.npy ! -name f4.npy ! -name f5.npy"; else X=""; fi
    find artifacts/nn/$s -name "*.npy" ! -name "sc_*" ! -name "cl.npy" ! -name "pp_*" ! -name "history__item_id.npy" $X -printf "%s %p\n"
    find data/competition/$s/item_embeddings -type f ! -path "$BIG_EMB" -printf "%s %p\n"
  done; } | sort -rn > $W/files.txt

python3 - 4 "$W" <<'PY'
import sys
n, w = int(sys.argv[1]), sys.argv[2]
files = [l.split(" ", 1) for l in open(f"{w}/files.txt").read().splitlines() if l.strip()]
bins = [[0, []] for _ in range(n)]
for size, path in files:
    b = min(bins, key=lambda x: x[0]); b[0] += int(size); b[1].append(path)
for i, (s, p) in enumerate(bins):
    open(f"{w}/p{i}.txt", "w").write("\n".join(p) + "\n")
PY

for i in 0 1 2 3; do
  rsync -rt --relative --files-from=$W/p$i.txt -e "$E" . root@$IP:/workspace/avito/ &
done
# Also sync f32/ (5 GB) and global16 val/test in 2 streams (total 6 concurrent SSH!)
rsync -rt -e "$E" /data/avito_v042/f32/ root@$IP:/workspace/avito/f32/ &
rsync -rt -e "$E" /data/avito_v042/global16/val_g16.npy /data/avito_v042/global16/test_g16.npy /data/avito_v042/global16/feature_names.json root@$IP:/workspace/avito/global16/ &
wait

echo "=== 4. STREAMING BIG FILES (train item_embeddings 10GB + train_g16 7.5GB, 6 streams) ==="
stream_big() {
  local SRC=$1 DST=$2 CH=6
  local SIZE=$(stat -c %s "$SRC")
  local MB=$(( (SIZE / 1048576 + CH) / CH ))
  $E root@$IP "mkdir -p $(dirname "$DST") && truncate -s $SIZE $DST"
  for k in $(seq 0 $((CH-1))); do
    dd if="$SRC" bs=1M skip=$((k*MB)) count=$MB status=none | $E root@$IP "dd of=$DST bs=1M seek=$((k*MB)) conv=notrunc status=none" &
  done
  wait
}
stream_big "$BIG_EMB" "/workspace/avito/$BIG_EMB"
stream_big "/data/avito_v042/global16/train_g16.npy" "/workspace/avito/global16/train_g16.npy"

echo "=== 5. VERIFYING MD5 + COMPILING C++ LIBS + CUDA FINAL CHECK ==="
L1=$(md5sum < "$BIG_EMB" | cut -c1-12); R1=$($E root@$IP "md5sum < /workspace/avito/$BIG_EMB | cut -c1-12")
L2=$(md5sum < /data/avito_v042/global16/train_g16.npy | cut -c1-12); R2=$($E root@$IP "md5sum < /workspace/avito/global16/train_g16.npy | cut -c1-12")
echo "MD5 CHECK: emb $L1==$R1 | g16 $L2==$R2"
[ "$L1" = "$R1" ] && [ "$L2" = "$R2" ] || { echo "MD5 MISMATCH!" >&2; exit 1; }
$E root@$IP "cd /workspace/avito && g++ -O3 -march=native -fopenmp -shared -fPIC -o tools/extract_slate_features.so tools/extract_slate_features.cpp && g++ -O3 -march=native -fopenmp -shared -fPIC -o tools/lib_f5_traj_extract.so tools/f5_traj_extract.cpp && du -sh /workspace/avito /workspace/avito/f32 /workspace/avito/global16 && python3 -c 'import torch, xgboost, catboost, lightgbm, polars; x=torch.randn(1024,1024,device=\"cuda\"); print(\"GPU MATMUL OK:\", (x@x).mean().item(), torch.cuda.get_device_name(0))'"
rm -rf "$W"
