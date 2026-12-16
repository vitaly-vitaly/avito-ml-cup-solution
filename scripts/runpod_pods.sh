#!/usr/bin/env bash
# Lists my pods with status, price, uptime and public SSH endpoint. Read-only.
set -euo pipefail
KEY=$(grep -i apikey ~/.runpod/config.toml | sed -E "s/.*=\s*[\"']?([^\"']*)[\"']?\s*$/\1/")
Q='{"query":"query { myself { clientBalance currentSpendPerHr pods { id name desiredStatus costPerHr machine { podHostId gpuDisplayName } runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } } } } }"}'
curl -s -m 60 "https://api.runpod.io/graphql?api_key=$KEY" -H "Content-Type: application/json" -d "$Q" | python3 -c '
import json,sys
me=json.load(sys.stdin)["data"]["myself"]
print("balance", me["clientBalance"], "spend/h", me["currentSpendPerHr"])
for p in me["pods"]:
    rt=p.get("runtime") or {}
    ssh=[(x["ip"],x["publicPort"]) for x in (rt.get("ports") or []) if x["privatePort"]==22 and x["isIpPublic"]]
    print(p["id"], p["name"], p["desiredStatus"], p["costPerHr"], (p.get("machine") or {}).get("gpuDisplayName"), (p.get("machine") or {}).get("podHostId"), "uptime_s", rt.get("uptimeInSeconds"), "ssh", ssh)'
