"""Back up one existing training pod and stop it on completion or a cost limit.

This process never creates or deletes pods. Credentials stay on the local host.
The scheduled stop uses the documented GraphQL podStop operation:
https://github.com/runpod/docs/blob/main/sdks/graphql/manage-pods.mdx
"""

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import time
import tomllib
import urllib.request
from pathlib import Path

import numpy as np

from avito.metrics import ndcg_by_group


def api(query, config):
    data = tomllib.loads(config.read_text())
    key = next(v.strip() for k, v in data.items() if k.lower().replace("_", "") == "apikey")
    request = urllib.request.Request(
        "https://api.runpod.io/graphql",
        data=json.dumps({"query": query}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=25) as response:
        result = json.load(response)
    if result.get("errors"):
        raise RuntimeError(str(result["errors"]).replace(key, "[REDACTED]"))
    return result["data"]


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def inspect_remote(args):
    code = """
import json,pathlib,re,subprocess
names = NAMES
root = pathlib.Path('/workspace/avito/runs/seq')
processes = subprocess.check_output(['ps','-eo','args='], text=True).splitlines()
out = {}
for name in names:
    path = root / name
    active = any(re.search(r'python(?:3)? -m avito\\.[A-Za-z0-9_]+ .*--output runs/seq/' + re.escape(name) + r'(?: |$)', p) for p in processes)
    info = dict(active=active, test_exists=(path / 'test_scores.npy').exists())
    if (path / 'log.json').exists():
        try:
            data = json.loads((path / 'log.json').read_text())
            info.update(last=data['log'][-1], best=max(data['log'], key=lambda r: r['ndcg']))
        except (ValueError, KeyError, IndexError):
            info['checkpoint_write_in_progress'] = True
    out[name] = info
print(json.dumps(out))
""".replace("NAMES", repr(args.runs))
    result = subprocess.run(
        [*ssh_args(args), f"root@{args.host}", "python3 -"],
        input=code, text=True, capture_output=True, check=True, timeout=50,
    )
    return json.loads(result.stdout)


def ssh_args(args):
    return [
        "ssh", "-i", str(args.ssh_key), "-p", str(args.port),
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=10",
    ]


def snapshot(args, max_attempts=3):
    # Explicit include list prevents unrelated experiments or caches from being copied.
    includes = [flag for name in args.runs for flag in (f"--include={name}/***", f"--include={name}.log")]
    for attempt in range(max_attempts):
        try:
            subprocess.run(
                [
                    "rsync", "-a", "--partial", "--timeout=60", *includes, "--exclude=*",
                    "-e", shlex.join(ssh_args(args)),
                    f"root@{args.host}:/workspace/avito/runs/seq/", str(args.output / args.snapshot_dir) + "/",
                ],
                check=True, timeout=240, capture_output=True,
            )
            evidence = checkpoint_evidence(args)
            validate_snapshot(args.output / args.snapshot_dir, evidence)
        except (ValueError, subprocess.SubprocessError):
            if attempt == max_attempts - 1:
                raise
            # A training checkpoint can replace best.pt while rsync is copying
            # val_scores.npy. Retry the same live source, never the training job.
            time.sleep(2)
        else:
            write_json(args.output / args.snapshot_dir / "snapshot_manifest.json", {
                "verified_at": time.time(), "runs": evidence,
            })
            return


def checkpoint_evidence(args):
    """Read stable source versions; PyTorch stays on the existing training pod."""
    code = """
import hashlib,json,pathlib
names = NAMES
root = pathlib.Path('/workspace/avito/runs/seq')
out = {}
def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()
for name in names:
    path = root / name
    if not (path / 'best.pt').exists():
        continue
    import torch
    files = ['best.pt', 'val_scores.npy', 'log.json']
    if (path / 'test_scores.npy').exists():
        files.append('test_scores.npy')
    stamp = lambda: {n: ((path/n).stat().st_size, (path/n).stat().st_mtime_ns) for n in files}
    before = stamp()
    checkpoint = torch.load(path / 'best.pt', map_location='cpu', weights_only=True)
    log = json.loads((path / 'log.json').read_text())['log']
    if abs(checkpoint['ndcg'] - max(x['ndcg'] for x in log)) > 1e-10:
        raise RuntimeError('Checkpoint save in progress: ' + name)
    hashes = {n: sha(path/n) for n in files}
    if before != stamp():
        raise RuntimeError('Checkpoint changed during inspection: ' + name)
    out[name] = dict(step=checkpoint['step'], ndcg=checkpoint['ndcg'], sha256=hashes)
print(json.dumps(out))
""".replace("NAMES", repr(args.runs))
    result = subprocess.run(
        [*ssh_args(args), f"root@{args.host}", "python3 -"],
        input=code, text=True, capture_output=True, check=True, timeout=50,
    )
    return json.loads(result.stdout)


def file_sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_snapshot(root, evidence, data_root=Path("artifacts/nn/val")):
    """Bind copied files to one stable source version and its checkpoint metric."""
    if not evidence:
        return
    y = np.load(data_root / "target.npy", mmap_mode="r")
    sizes = np.load(data_root / "m.npy", mmap_mode="r")
    for name, row in evidence.items():
        for filename, digest in row["sha256"].items():
            if file_sha256(root / name / filename) != digest:
                raise ValueError(f"Source changed during backup: {name}/{filename}")
        scores = np.load(root / name / "val_scores.npy", mmap_mode="r")
        value = float(ndcg_by_group(y, scores, sizes, cutoffs=(None,))["ndcg"].mean())
        if abs(value - row["ndcg"]) > 1e-10:
            raise ValueError(f"Checkpoint and predictions disagree: {name}")


def validate_predictions(args):
    count = len(np.load("artifacts/nn/test/item_id.npy", mmap_mode="r"))
    for name in args.runs:
        path = args.output / args.snapshot_dir / name / "test_scores.npy"
        scores = np.load(path, mmap_mode="r")
        if scores.shape != (count,) or not np.isfinite(scores).all():
            raise ValueError(f"Incomplete or invalid predictions: {name}")


def stop_reason(progress, elapsed_hours, rate, cap, balance, startup_grace=0):
    if elapsed_hours * rate >= cap:
        return "gpu_cost_limit"
    if balance < 3.0:
        return "balance_reserve"
    if progress and all(not p["active"] for p in progress.values()):
        if all(p["test_exists"] for p in progress.values()):
            return "completed"
        if elapsed_hours * 3600 >= startup_grace:
            return "training_exited"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pod-id", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-gpu-dollars", type=float, default=9.0)
    parser.add_argument("--rate", type=float, default=0.34)
    parser.add_argument("--poll", type=int, default=300)
    parser.add_argument("--sync-every", type=int, default=3600)
    parser.add_argument("--startup-grace", type=int, default=0, help="Seconds allowed for setup before treating missing jobs as exited")
    parser.add_argument("--snapshot-dir", default="remote4090")
    parser.add_argument("--config", type=Path, default=Path.home() / ".runpod/config.toml")
    parser.add_argument("--ssh-key", type=Path, default=Path.home() / ".runpod/ssh/runpodctl-ssh-key")
    parser.add_argument("--once", action="store_true", help="Read status and copy results once, without stopping a pod")
    args = parser.parse_args()
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in [args.pod_id, args.snapshot_dir, *args.runs]):
        parser.error("Invalid pod ID or experiment name")
    if args.max_gpu_dollars <= 0 or args.rate <= 0 or args.poll < 15:
        parser.error("Positive budget/rate and poll >= 15 seconds required")
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "watch.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    (args.output / "watch.pid").write_text(str(os.getpid()) + "\n")
    state_path = args.output / "watch_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "pod_id": args.pod_id, "started_at": time.time(), "last_sync": 0,
        "max_gpu_dollars": args.max_gpu_dollars, "max_rate": args.rate,
    }
    if state["pod_id"] != args.pod_id:
        raise ValueError("State belongs to another pod")
    # Restarting the monitor must not reset its deadline or increase its budget.
    args.max_gpu_dollars = min(args.max_gpu_dollars, state["max_gpu_dollars"])
    while True:
        now = time.time()
        reason = stop_reason({}, (now - state["started_at"]) / 3600, state["max_rate"], args.max_gpu_dollars, 3.0)
        try:
            account = api("query { myself { clientBalance pods { id name desiredStatus costPerHr } } }", args.config)["myself"]
            pod = next((p for p in account["pods"] if p["id"] == args.pod_id), None)
            if pod is None or pod["desiredStatus"] != "RUNNING":
                state.update(checked_at=now, status="already_stopped", pod=pod)
                write_json(state_path, state)
                print(json.dumps(state), flush=True)
                return
            if pod["name"] != "seq-train":
                raise ValueError("Pod name changed; refusing to control an unrelated workload")
            state["max_rate"] = max(state["max_rate"], pod["costPerHr"])
            elapsed = (now - state["started_at"]) / 3600
            reason = stop_reason({}, elapsed, state["max_rate"], args.max_gpu_dollars, account["clientBalance"])
            progress = inspect_remote(args)
            reason = reason or stop_reason(progress, elapsed, state["max_rate"], args.max_gpu_dollars,
                                            account["clientBalance"], args.startup_grace)
            state.update(checked_at=now, balance=account["clientBalance"], progress=progress,
                         estimated_gpu_dollars=elapsed * state["max_rate"], status="watching")
            state.pop("error", None)
            state["last_success_at"] = now
            if args.once or reason or now - state["last_sync"] >= args.sync_every:
                try:
                    snapshot(args, max_attempts=1 if reason in ("gpu_cost_limit", "balance_reserve") else 3)
                    state["last_sync"] = time.time()
                    state.pop("sync_error", None)
                    if reason == "completed":
                        validate_predictions(args)
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    state["sync_error"] = str(error)[:800]
                    # Stopping preserves /workspace, including files not yet copied.
                    if reason == "completed":
                        reason = "completed_backup_incomplete"
            if reason and not args.once:
                result = api("mutation { podStop(input: {podId: " + json.dumps(args.pod_id) + "}) { id desiredStatus } }", args.config)
                if result["podStop"]["desiredStatus"] != "EXITED":
                    raise RuntimeError("Stop not confirmed by API")
                state.update(status="stopped", stop_reason=reason, stopped_at=time.time())
            write_json(state_path, state)
            print(json.dumps(state), flush=True)
            if args.once or state["status"] == "stopped":
                return
        except Exception as error:
            state.update(checked_at=now, error=f"{type(error).__name__}: {error}"[:1000])
            state["last_error"] = {"at": now, "message": state["error"]}
            # A failed SSH connection must not disable the independent cost guard.
            if reason and not args.once:
                try:
                    result = api("mutation { podStop(input: {podId: " + json.dumps(args.pod_id) + "}) { id desiredStatus } }", args.config)
                    if result["podStop"]["desiredStatus"] == "EXITED":
                        state.update(status="stopped", stop_reason=reason, stopped_at=time.time())
                except Exception as stop_error:
                    state["stop_error"] = type(stop_error).__name__
            write_json(state_path, state)
            print(json.dumps(state), flush=True)
            if args.once:
                raise
            if state.get("status") == "stopped":
                return
        time.sleep(args.poll)


if __name__ == "__main__":
    main()
