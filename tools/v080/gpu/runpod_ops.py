#!/usr/bin/env python3
"""Runpod Pod Manager for Avito v080 GPU Campaign.

Reads API key from ~/.runpod/config.toml (never prints key!) and injects ~/.runpod/ssh/runpodctl-ssh-key.pub.
Usage:
  python tools/v080/gpu/runpod_ops.py deploy [--gpu "NVIDIA A100-SXM4-80GB"] [--cloud COMMUNITY]
  python tools/v080/gpu/runpod_ops.py status [--start-balance <amount>]
  python tools/v080/gpu/runpod_ops.py terminate --pod-id <id>
"""
from __future__ import annotations

import argparse
import json
import time
import tomllib
import urllib.request
from pathlib import Path

CFG_PATH = Path.home() / ".runpod/config.toml"
PUBKEY_PATH = Path.home() / ".runpod/ssh/runpodctl-ssh-key.pub"
IMAGE_DEFAULT = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"


def _api_key() -> str:
    cfg = tomllib.loads(CFG_PATH.read_text())
    key = cfg.get("apikey") or cfg.get("apiKey") or cfg.get("api_key")
    assert key, f"No API key found in {CFG_PATH}"
    return key


def gql(query: str, variables: dict | None = None) -> dict:
    payload = {"query": query}
    if variables is not None:
        payload["variables"] = variables
    req = urllib.request.Request(
        f"https://api.runpod.io/graphql?api_key={_api_key()}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "User-Agent": "avito-v080/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def cmd_status(start_balance: float | None):
    res = gql("""
    { myself {
        clientBalance currentSpendPerHr
        pods {
          id name desiredStatus costPerHr vcpuCount memoryInGb volumeInGb containerDiskInGb
          machine { gpuDisplayName }
          runtime {
            uptimeInSeconds
            gpus { id gpuUtilPercent memoryUtilPercent }
            ports { ip isIpPublic privatePort publicPort type }
          }
        }
    } }
    """)
    m = res["data"]["myself"]
    bal = float(m["clientBalance"])
    summary = f"Balance: ${bal:.2f}"
    if start_balance is not None:
        summary += f" | Spent vs ${start_balance:.2f}: ${start_balance - bal:.2f}"
    print(f"{summary} | Rate: ${float(m['currentSpendPerHr']):.2f}/hr | Pods: {len(m['pods'])}")
    for p in m["pods"]:
        rt = p.get("runtime") or {}
        ssh_str = "pending"
        for pt in (rt.get("ports") or []):
            if pt.get("privatePort") == 22 and pt.get("isIpPublic"):
                ssh_str = f"root@{pt['ip']} -p {pt['publicPort']}"
        print(f"  [{p['id']}] {p['name']} | {p['desiredStatus']} | {(p.get('machine') or {}).get('gpuDisplayName')} | "
              f"${p['costPerHr']}/hr | {p['vcpuCount']}vCPU {p['memoryInGb']}GB RAM {p['volumeInGb']}GB vol | "
              f"up={rt.get('uptimeInSeconds',0)}s | SSH: {ssh_str}")
    return m


def cmd_deploy(gpu: str | None, cloud: str | None, min_ram: int, min_vcpu: int, vol_gb: int, name: str):
    pubkey = PUBKEY_PATH.read_text().strip()
    candidates = [(gpu, cloud or "ALL")] if gpu else [
        ("NVIDIA A100-SXM4-80GB", "COMMUNITY"),
        ("NVIDIA A100 80GB PCIe", "COMMUNITY"),
        ("NVIDIA L40S", "COMMUNITY"),
        ("NVIDIA A100-SXM4-80GB", "SECURE"),
        ("NVIDIA L40S", "SECURE"),
        ("NVIDIA H100 80GB HBM3", "COMMUNITY"),
    ]
    mut = """
    mutation deployPod($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name desiredStatus costPerHr vcpuCount memoryInGb machine { gpuDisplayName }
      }
    }
    """
    for gpu_id, cld in candidates:
        inp = {
            "cloudType": cld,
            "gpuCount": 1,
            "gpuTypeId": gpu_id,
            "minMemoryInGb": min_ram,
            "minVcpuCount": min_vcpu,
            "volumeInGb": vol_gb,
            "containerDiskInGb": 40,
            "volumeMountPath": "/workspace",
            "imageName": IMAGE_DEFAULT,
            "name": name,
            "ports": "22/tcp",
            "startSsh": True,
            "supportPublicIp": True,
            "env": [{"key": "PUBLIC_KEY", "value": pubkey}],
        }
        print(f"[try] {gpu_id} ({cld}, >= {min_ram}GB RAM, >= {min_vcpu} vCPU, {vol_gb}GB vol)...", flush=True)
        res = gql(mut, {"input": inp})
        pod = (res.get("data") or {}).get("podFindAndDeployOnDemand")
        if pod:
            print(f"[DEPLOYED] id={pod['id']} gpu={(pod.get('machine') or {}).get('gpuDisplayName')} "
                  f"cost=${pod['costPerHr']}/hr vcpu={pod['vcpuCount']} ram={pod['memoryInGb']}GB", flush=True)
            # Wait up to 90s for public SSH IP/port!
            for _ in range(30):
                time.sleep(3)
                st = gql(f'{{ pod(input: {{podId: "{pod["id"]}"}}) {{ desiredStatus runtime {{ uptimeInSeconds ports {{ ip isIpPublic privatePort publicPort }} }} }} }}')
                pd = (st.get("data") or {}).get("pod") or {}
                rt = pd.get("runtime") or {}
                for pt in (rt.get("ports") or []):
                    if pt.get("privatePort") == 22 and pt.get("isIpPublic"):
                        print(f"[SSH READY] ssh -i {PUBKEY_PATH.with_suffix('')} -p {pt['publicPort']} root@{pt['ip']}", flush=True)
                        return pod["id"]
            print("[WARN] Pod deployed but SSH port still initializing; check `status`.", flush=True)
            return pod["id"]
        else:
            errs = res.get("errors") or []
            print(f"  [unavailable] {errs[0].get('message') if errs else res}", flush=True)
    raise SystemExit("No matching GPU pod available right now!")


def cmd_terminate(pod_id: str):
    res = gql(f'mutation {{ podTerminate(input: {{podId: "{pod_id}"}}) }}')
    print(f"[TERMINATED] {pod_id} -> {res}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_st = sub.add_parser("status")
    p_st.add_argument("--start-balance", type=float, help="Calculate spending relative to this opening balance")
    p_dp = sub.add_parser("deploy")
    p_dp.add_argument("--gpu", default=None)
    p_dp.add_argument("--cloud", default=None)
    p_dp.add_argument("--min-ram", type=int, default=96)
    p_dp.add_argument("--min-vcpu", type=int, default=16)
    p_dp.add_argument("--vol-gb", type=int, default=200)
    p_dp.add_argument("--name", default="avito-v080-top1")
    p_tm = sub.add_parser("terminate")
    p_tm.add_argument("--pod-id", required=True)
    a = ap.parse_args()
    if a.cmd == "status":
        cmd_status(a.start_balance)
    elif a.cmd == "deploy":
        cmd_deploy(a.gpu, a.cloud, a.min_ram, a.min_vcpu, a.vol_gb, a.name)
    elif a.cmd == "terminate":
        cmd_terminate(a.pod_id)


if __name__ == "__main__":
    main()
