#!/usr/bin/env bash
# Launch L-config SeqRanker runs (rank_feats 0) on a pod under MPS, with a chosen epoch count and per-run extra flags.
# usage: launch_ens.sh <ip> <port> <epochs> <name>:<pos_aux>:<seed>[:<extra flags, comma-separated>] ...
IP=$1; PORT=$2; EP=$3; shift 3
C="--device cuda --threads 3 --workers 4 --ema 0.9998 --eval-every 10000 --lr 0.0007 --wd 0.02 --budget 6000 --d 256 --heads 8 --set-layers 3 --hist-layers 1 --set-bias 1 --rank-feats 0 --stats 1 --pop 2 --listwise 0.02 --pos-pair 1.0 --predict-test --epochs $EP"
CMD="cd /workspace/avito;"
for spec in "$@"; do
  IFS=: read -r name aux seed extra <<< "$spec"
  CMD="$CMD bash scripts/pod_launch.sh $name $C --pos-aux $aux --seed $seed ${extra//,/ };"
done
timeout 60 ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -o ConnectTimeout=20 -p $PORT root@$IP "$CMD" 2>&1 | grep -v -e setlocale -e "already running"
