#!/usr/bin/env bash
# Usage: scripts/runpod_terminate.sh <pod_id>  — terminates a pod created by runpod_create.sh (listed in runs/runpod_pods.log).
set -euo pipefail
grep -q "\"id\":\"$1\"" runs/runpod_pods.log || { echo "pod $1 was not created by this project; refusing"; exit 1; }
KEY=$(grep -i apikey ~/.runpod/config.toml | sed -E "s/.*=\s*[\"']?([^\"']*)[\"']?\s*$/\1/")
curl -s -m 60 "https://api.runpod.io/graphql?api_key=$KEY" -H "Content-Type: application/json" \
  -d "{\"query\":\"mutation { podTerminate(input: {podId: \\\"$1\\\"}) }\"}" | tee -a runs/runpod_pods.log
echo " terminated $1 $(date -u)" | tee -a runs/runpod_pods.log
