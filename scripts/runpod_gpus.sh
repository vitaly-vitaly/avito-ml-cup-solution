#!/usr/bin/env bash
# Lists GPU types with current community/secure on-demand prices and stock. Read-only.
set -euo pipefail
KEY=$(grep -i apikey ~/.runpod/config.toml | sed -E "s/.*=\s*[\"']?([^\"']*)[\"']?\s*$/\1/")
Q='{"query":"query { gpuTypes { id memoryInGb communityPrice securePrice lowestPrice(input:{gpuCount:1}) { stockStatus uninterruptablePrice } } }"}'
curl -s -m 60 "https://api.runpod.io/graphql?api_key=$KEY" -H "Content-Type: application/json" -d "$Q" | python3 -c '
import json,sys
for g in sorted(json.load(sys.stdin)["data"]["gpuTypes"], key=lambda g: g["communityPrice"] or g["securePrice"] or 99):
    lp = g.get("lowestPrice") or {}
    if (g["communityPrice"] or g["securePrice"] or 99) < 1.3: print(g["id"], g["memoryInGb"], "community", g["communityPrice"], "secure", g["securePrice"], "stock", lp.get("stockStatus"), lp.get("uninterruptablePrice"))'
