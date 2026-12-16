#!/usr/bin/env bash
# Deploy a fast high-VRAM GPU pod for v044 Stage-1 Next-Gen Neural Architectures (MegaRankerV2 + DeepInteractRanker + FT533v2).
# Priority: RTX 5090 (32GB, ~2x 4090) -> RTX 6000 Ada (48GB) -> L40S (48GB) -> RTX 4090 (24GB).
set -euo pipefail
KEY=$(grep -i apikey ~/.runpod/config.toml | sed -E "s/.*=\s*[\"']?([^\"']*)[\"']?\s*$/\1/")
PUB=$(cat ~/.runpod/ssh/runpodctl-ssh-key.pub)

SPECS=(
  "NVIDIA RTX 6000 Ada Generation|COMMUNITY|12|60|runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
  "NVIDIA L40S|COMMUNITY|12|60|runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
  "NVIDIA GeForce RTX 4090|COMMUNITY|12|60|runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
  "NVIDIA GeForce RTX 4090|COMMUNITY|8|50|runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
  "NVIDIA RTX 6000 Ada Generation|SECURE|12|60|runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
  "NVIDIA L40S|SECURE|12|60|runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
  "NVIDIA GeForce RTX 4090|SECURE|12|50|runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
)

for S in "${SPECS[@]}"; do
  IFS='|' read -r G CLOUD VCPU MEM IMG <<< "$S"
  Q=$(python3 - "$PUB" "$G" "$CLOUD" "$VCPU" "$MEM" "$IMG" <<'PY'
import json, sys
pub, gpu, cloud, vcpu, mem, img = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
q = f'''mutation {{ podFindAndDeployOnDemand(input: {{ cloudType: {cloud}, gpuCount: 1, volumeInGb: 100,
containerDiskInGb: 30, minVcpuCount: {vcpu}, minMemoryInGb: {mem}, supportPublicIp: true, gpuTypeId: "{gpu}", name: "avito-v044",
imageName: "{img}", ports: "22/tcp", volumeMountPath: "/workspace",
env: [{{key: "PUBLIC_KEY", value: {json.dumps(pub)}}}] }}) {{ id costPerHr desiredStatus }} }}'''
print(json.dumps({"query": q}))
PY
)
  RESP=$(curl -s -m 60 "https://api.runpod.io/graphql?api_key=$KEY" -H "Content-Type: application/json" -d "$Q")
  echo "Tried $G ($CLOUD, ${VCPU}c/${MEM}G): $RESP"
  if echo "$RESP" | grep -q '"id":"'; then
    echo "$RESP" >> runs/runpod_pods.log
    date -u >> runs/runpod_pods.log
    exit 0
  fi
done
echo "No requested GPU currently available!" >&2
exit 1
