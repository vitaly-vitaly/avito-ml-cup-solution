#!/usr/bin/env bash
# Deploy a high-reliability, high-VRAM GPU pod for v042 (48GB Ada/L40S or Secure 4090 / A100 80GB).
set -euo pipefail
KEY=$(grep -i apikey ~/.runpod/config.toml | sed -E "s/.*=\s*[\"']?([^\"']*)[\"']?\s*$/\1/")
PUB=$(cat ~/.runpod/ssh/runpodctl-ssh-key.pub)

SPECS=(
  "NVIDIA RTX 6000 Ada Generation|COMMUNITY|12|60"
  "NVIDIA L40S|COMMUNITY|12|60"
  "NVIDIA GeForce RTX 4090|SECURE|12|50"
  "NVIDIA GeForce RTX 4090|SECURE|8|40"
  "NVIDIA A100 80GB PCIe|COMMUNITY|12|60"
  "NVIDIA RTX 6000 Ada Generation|SECURE|12|60"
  "NVIDIA L40S|SECURE|12|60"
)

for S in "${SPECS[@]}"; do
  IFS='|' read -r G CLOUD VCPU MEM <<< "$S"
  Q=$(python3 - "$PUB" "$G" "$CLOUD" "$VCPU" "$MEM" <<'PY'
import json, sys
pub, gpu, cloud, vcpu, mem = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
q = f'''mutation {{ podFindAndDeployOnDemand(input: {{ cloudType: {cloud}, gpuCount: 1, volumeInGb: 95,
containerDiskInGb: 30, minVcpuCount: {vcpu}, minMemoryInGb: {mem}, supportPublicIp: true, gpuTypeId: "{gpu}", name: "avito-v042",
imageName: "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04", ports: "22/tcp", volumeMountPath: "/workspace",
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
