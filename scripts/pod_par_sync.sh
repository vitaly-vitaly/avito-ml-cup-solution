#!/usr/bin/env bash
# Parallel upload of everything SeqRanker training needs (~23 GB) to /workspace/avito on a pod; a single stream tops out at ~2 MB/s.
# usage: pod_par_sync.sh <ip> <port> [streams]
set -uo pipefail
cd "$(dirname "$0")/.."
IP=$1; PORT=$2; N=${3:-10}
W=$(mktemp -d)
E="ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $PORT -o StrictHostKeyChecking=accept-new"
BIG=data/competition/train/item_embeddings/data.memmap
$E root@$IP "mkdir -p /workspace/avito/runs/seq && (command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync))" 2>/dev/null
{ find avito -name "*.py"; ls scripts/pod_launch.sh artifacts/random_feeds/train_adv.npy artifacts/random_feeds/splits.npz; } > $W/small.txt
rsync -a --relative --files-from=$W/small.txt -e "$E" . root@$IP:/workspace/avito/
{ for s in train val test; do
    if [ $s = train ]; then X="! -name item_id.npy"; else X=""; fi
    find artifacts/nn/$s -name "*.npy" ! -name "sc_*" ! -name "cl.npy" ! -name "pp_*" ! -name "history__item_id.npy" $X -printf "%s %p\n"
    find data/competition/$s/item_embeddings -type f ! -path "$BIG" -printf "%s %p\n"
  done; } | sort -rn > $W/files.txt
python3 - "$N" "$W" <<'PY'
import sys
n, w = int(sys.argv[1]), sys.argv[2]
files = [l.split(" ", 1) for l in open(f"{w}/files.txt").read().splitlines()]
bins = [[0, []] for _ in range(n)]
for size, path in files:
    b = min(bins, key=lambda x: x[0]); b[0] += int(size); b[1].append(path)
for i, (s, p) in enumerate(bins):
    open(f"{w}/p{i}.txt", "w").write("\n".join(p) + "\n")
PY
for i in $(seq 0 $((N-1))); do
  rsync -a --relative --files-from=$W/p$i.txt -e "$E" . root@$IP:/workspace/avito/ &
done
# the 10 GB train embedding memmap is one file: send it in byte ranges over parallel ssh streams
SIZE=$(stat -c %s $BIG); CH=6; MB=$(( (SIZE / 1048576 + CH) / CH ))
$E root@$IP "mkdir -p /workspace/avito/$(dirname $BIG) && truncate -s $SIZE /workspace/avito/$BIG" 2>/dev/null
for k in $(seq 0 $((CH-1))); do
  dd if=$BIG bs=1M skip=$((k*MB)) count=$MB status=none | $E root@$IP "dd of=/workspace/avito/$BIG bs=1M seek=$((k*MB)) conv=notrunc status=none" 2>/dev/null &
done
wait
L=$(md5sum < $BIG | cut -c1-12); R=$($E root@$IP "md5sum < /workspace/avito/$BIG | cut -c1-12" 2>/dev/null)
echo "done; big file md5 local $L remote $R"; $E root@$IP "du -sm /workspace/avito; nproc; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" 2>/dev/null
rm -rf "$W"
