#!/usr/bin/env python3
"""Clean, SHA256-verified artifact downloader from Colab sessions via `colab ssh`."""
from __future__ import annotations

import argparse
import base64
import hashlib
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def run_ssh(session: str, cmd: str) -> bytes:
    p = subprocess.run(
        ["colab", "ssh", "-s", session, "-i", str(Path.home() / ".ssh/id_ed25519_colab"), "--", cmd],
        capture_output=True,
        check=True,
    )
    return p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True)
    ap.add_argument("--remote-dir", required=True)
    ap.add_argument("--local-dir", required=True)
    ap.add_argument("--include-pt", action="store_true", help="Also download large .pt checkpoints (default: .npy/.json only)")
    a = ap.parse_args()

    local_dir = Path(a.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    excl = "" if a.include_pt else "--exclude='*.pt'"
    # Create tar.gz remotely, compute sha256, and stream base64 delimited by markers!
    remote_cmd = (
        f"set -e; TMP=$(mktemp /tmp/pull_XXXXXX.tgz); "
        f"tar czf \"$TMP\" {excl} -C '{a.remote_dir}' .; "
        f"SHA=$(sha256sum \"$TMP\" | awk '{{print $1}}'); "
        f"SZ=$(stat -c%s \"$TMP\"); "
        f"echo \"__PULL_META__ $SHA $SZ\"; "
        f"base64 -w0 \"$TMP\"; echo \"\"; echo \"__PULL_END__\"; rm -f \"$TMP\""
    )
    raw = run_ssh(a.session, remote_cmd).decode("ascii", errors="ignore")
    lines = raw.splitlines()
    sha_exp = None
    b64_parts = []
    in_b64 = False
    for ln in lines:
        s = ln.strip()
        if s.startswith("__PULL_META__"):
            _, sha_exp, sz = s.split()
            in_b64 = True
        elif s == "__PULL_END__":
            in_b64 = False
        elif in_b64:
            b64_parts.append(s)
    assert sha_exp is not None and b64_parts, f"Failed to parse transfer stream:\n{raw[:500]}"
    blob = base64.b64decode("".join(b64_parts))
    sha_got = hashlib.sha256(blob).hexdigest()
    assert sha_got == sha_exp, f"SHA256 mismatch: got {sha_got} != exp {sha_exp}"
    with tempfile.NamedTemporaryFile(suffix=".tgz") as tf:
        tf.write(blob)
        tf.flush()
        with tarfile.open(tf.name, "r:gz") as tar:
            tar.extractall(local_dir)
    files = sorted(p.name for p in local_dir.iterdir())
    print(f"[PULLED OK] {a.session}:{a.remote_dir} -> {local_dir} ({len(blob)/1e6:.2f} MB gz, sha256={sha_got[:12]}, files={files})", flush=True)


if __name__ == "__main__":
    main()
