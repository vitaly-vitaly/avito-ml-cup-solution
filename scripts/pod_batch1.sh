#!/usr/bin/env bash
# Batch 1 on the pod: finish gX/gY (resume at 240k) and two 3-epoch ablations against b_pair (0.38871).
cd /workspace/avito
COMMON="--device cuda --threads 3 --workers 5 --ema 0.9998 --eval-every 5000 --lr 0.0007 --wd 0.02 --budget 6000"
ARCH="--d 256 --heads 8 --set-layers 3 --hist-layers 1 --set-bias 1 --rank-feats 1 --stats 1 --pop 2"
run() { name=$1; shift; mkdir -p runs/seq/$name; nohup python -m avito.seqrank --output runs/seq/$name "$@" > runs/seq/$name.log 2>&1 & }
run gX2 $COMMON --init runs/seq/init/gX_240k.pt --start-step 240000 --epochs 8 --listwise 0.02 --pos-aux 1.0 --pos-pair 1.0 --seed 18 --predict-test
run gY2 $COMMON --init runs/seq/init/gY_240k.pt --start-step 240000 --epochs 8 --listwise 0.02 --pos-aux 1.5 --pos-pair 1.0 --seed 19 --predict-test
run p_pal $COMMON $ARCH --epochs 3 --listwise 0.02 --pos-aux 1.0 --pos-pair 1.0 --pal 1 --seed 2
run p_lw $COMMON $ARCH --epochs 3 --listwise 0.2 --pos-aux 1.0 --pos-pair 1.0 --seed 2
sleep 2; ps aux | grep seqrank | grep -v grep | wc -l
