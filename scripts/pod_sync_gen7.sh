#!/usr/bin/env bash
# Fast parallel sync of ALL Gen-7 training & physics data to a fresh RunPod GPU pod!
# Usage: bash scripts/pod_sync_gen7.sh <IP> <PORT>
set -euo pipefail
cd "$(dirname "$0")/.."
IP=$1
PORT=$2
E="ssh -i $HOME/.runpod/ssh/runpodctl-ssh-key -p $PORT -o StrictHostKeyChecking=accept-new -o BatchMode=yes"

echo "[sync] Preparing remote dirs & rsync on $IP:$PORT ..."
$E root@$IP "mkdir -p /workspace/avito/{runs/v042/random_533k_scores,runs/v042/causal_292k_graph_ev,runs/gen7,artifacts/future_counter/v1,f32,global16,hivaze_feats,ckpts,live_graph,semantic_live,counter_v12_clean,priors} && (command -v rsync >/dev/null || (apt-get update -qq && apt-get install -y -qq rsync))"

echo "[sync] Wave 1: Base NN + 10GB embeddings (parallel streams) ..."
bash scripts/pod_par_sync.sh "$IP" "$PORT" 12 &
PID_BASE=$!

echo "[sync] Wave 2: Gen-7 code, history__item_id, item_id, f32, global16, hivaze_feats, gk26, physics & ckpts (parallel!) ..."
rsync -a -e "$E" tools configs scripts root@$IP:/workspace/avito/ &
rsync -a -e "$E" artifacts/nn/train/history__item_id.npy artifacts/nn/train/item_id.npy root@$IP:/workspace/avito/artifacts/nn/train/ &
rsync -a -e "$E" /data/avito_v042/f32/ root@$IP:/workspace/avito/f32/ &
rsync -a -e "$E" /data/avito_v042/global16/train_g16.npy root@$IP:/workspace/avito/global16/ &
rsync -a -e "$E" /data/avito_v042/global16/val_g16.npy /data/avito_v042/global16/test_g16.npy root@$IP:/workspace/avito/global16/ &
rsync -a -e "$E" /data/avito_v045/hivaze_feats/ root@$IP:/workspace/avito/hivaze_feats/ &
rsync -a -e "$E" runs/v042/causal_292k_graph_ev/ root@$IP:/workspace/avito/runs/v042/causal_292k_graph_ev/ &
rsync -a -e "$E" runs/v042/f5_physics.npz root@$IP:/workspace/avito/runs/v042/ &
rsync -a -e "$E" artifacts/future_counter/v1/val_x.npy artifacts/future_counter/v1/test_x.npy root@$IP:/workspace/avito/artifacts/future_counter/v1/ &
rsync -a -e "$E" /data/avito_v043_archive/random_533k_scores/feeds_533k.npy /data/avito_v043_archive/random_533k_scores/L6_533k.npy /data/avito_v043_archive/random_533k_scores/M6_533k.npy root@$IP:/workspace/avito/runs/v042/random_533k_scores/ &
rsync -a -e "$E" /data/avito_v045/MT18_edge_g16_pfdclean_s972/last.pt root@$IP:/workspace/avito/ckpts/MT18_last.pt &
rsync -a -e "$E" /data/avito_v045/MT17_edge_luo_g16_clean_s971/last.pt root@$IP:/workspace/avito/ckpts/MT17_last.pt &
rsync -a -e "$E" /data/avito_v044/MR3_MegaV2_d384/best_qsm.pt root@$IP:/workspace/avito/ckpts/MR3_best.pt &
rsync -a -e "$E" /data/avito_v044/DIR2_DeepInt_G16/best_qsm.pt root@$IP:/workspace/avito/ckpts/DIR2_best.pt &
rsync -a -e "$E" /data/avito_v049_cpu/live_graph/train_292k_lg36.npy /data/avito_v049_cpu/live_graph/val_lg36.npy /data/avito_v049_cpu/live_graph/test_lg36.npy /data/avito_v049_cpu/live_graph/train_292k_shard_f.npy root@$IP:/workspace/avito/live_graph/ &
rsync -a -e "$E" /data/avito_v049_cpu/semantic_live/val_sem24.npy /data/avito_v049_cpu/semantic_live/test_sem24.npy root@$IP:/workspace/avito/semantic_live/ &
rsync -a -e "$E" /data/avito_v049_cpu/counter_v12_clean/val_V12_PASS1_ENS4.npy /data/avito_v049_cpu/counter_v12_clean/test_V12_PASS1_ENS4.npy root@$IP:/workspace/avito/counter_v12_clean/ &
[ -f runs/plateau_audit/cache/prior_s1_val.npy ] && rsync -a -e "$E" runs/plateau_audit/cache/prior_s1_val.npy runs/plateau_audit/cache/prior_s1_test.npy root@$IP:/workspace/avito/priors/ &

wait "$PID_BASE"
wait
echo "[sync] ALL STREAMS COMPLETE! Checking remote disk, CPU, RAM, GPU:"
$E root@$IP "df -h /workspace; du -sh /workspace/avito/*; nproc; free -g | head -2; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"
