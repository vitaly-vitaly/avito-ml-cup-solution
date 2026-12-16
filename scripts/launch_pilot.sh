#!/usr/bin/env bash
# 3-epoch pilots of the L configuration (rank_feats 0, pos-aux 1.0) under MPS; extra flags per run.
# usage: launch_pilot.sh <ip> <port> "<name>|<extra flags>" ...
IP=$1; PORT=$2; shift 2
C="--device cuda --threads 3 --workers 4 --ema 0.9998 --eval-every 10000 --lr 0.0007 --wd 0.02 --budget 6000 --d 256 --heads 8 --set-layers 3 --hist-layers 1 --set-bias 1 --rank-feats 0 --stats 1 --pop 2 --epochs 3 --listwise 0.02 --pos-pair 1.0 --pos-aux 1.0 --seed 81"
CMD="cd /workspace/avito;"
for spec in "$@"; do name=${spec%%|*}; extra=${spec#*|}; CMD="$CMD bash scripts/pod_launch.sh $name $C $extra;"; done
timeout 60 ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -o ConnectTimeout=20 -p $PORT root@$IP "$CMD" 2>&1 | grep -v -e setlocale -e "already running"
