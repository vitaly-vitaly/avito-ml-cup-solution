#!/usr/bin/env bash
# Wait until every listed run on a pod has test_scores.npy (or died with a Traceback), then pull them.
# usage: pod_wait_pull.sh <ip> <port> run ...
IP=$1; PORT=$2; shift 2
P="ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $PORT -o ConnectTimeout=30 root@$IP"
L="$*"
until timeout 40 $P "cd /workspace/avito/runs/seq; for r in $L; do test -f \$r/test_scores.npy || grep -q Traceback \$r.log || exit 1; done" 2>/dev/null; do sleep 240; done
date -u +%H:%M
bash "$(dirname "$0")/pod_pull.sh" $IP $PORT "$@" 2>&1 | grep -v setlocale
grep -l Traceback $(printf "%s\n" "$@" | sed "s|^|$(dirname "$0")/../runs/seq/pod_sync2/|; s|$|.log|") 2>/dev/null || true
