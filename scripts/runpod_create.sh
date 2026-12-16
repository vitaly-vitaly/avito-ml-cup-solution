#!/usr/bin/env bash
# Creates one RTX 4090 community pod for SeqRanker training. Prints the pod id.
set -euo pipefail
KEY=$(grep -i apikey ~/.runpod/config.toml | sed -E "s/.*=\s*[\"']?([^\"']*)[\"']?\s*$/\1/")
PUB=$(cat ~/.runpod/ssh/runpodctl-ssh-key.pub)
Q=$(python3 - "$PUB" <<'PY'
import json, sys
q = '''mutation { podFindAndDeployOnDemand(input: { cloudType: COMMUNITY, gpuCount: 1, volumeInGb: 40,
containerDiskInGb: 20, minVcpuCount: VCPU, minMemoryInGb: MEMGB, gpuTypeId: "GPU_TYPE", name: "seq-train",
imageName: "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04", ports: "22/tcp", volumeMountPath: "/workspace",
env: [{key: "PUBLIC_KEY", value: %s}] }) { id costPerHr desiredStatus } }''' % json.dumps(sys.argv[1])
import os
cfg = open('scripts/runpod_gpu.txt').read().split('\n') if os.path.exists('scripts/runpod_gpu.txt') else []
cfg = [c.strip() for c in cfg if c.strip()] + [None] * 3
gpu, vcpu, mem = os.environ.get('GPU') or cfg[0] or 'NVIDIA GeForce RTX 4090', cfg[1] or '8', cfg[2] or '40'
q = q.replace('VCPU', vcpu).replace('MEMGB', mem)
print(json.dumps({"query": q.replace('GPU_TYPE', gpu)}))
PY
)
curl -s -m 60 "https://api.runpod.io/graphql?api_key=$KEY" -H "Content-Type: application/json" -d "$Q" | tee -a runs/runpod_pods.log
echo; date -u | tee -a runs/runpod_pods.log
