#!/usr/bin/env python3
"""Pull output files/directories from a Colab session via pure ColabHTTP (/api/contents/) + `colab exec` tar+sha256.
Zero `colab ssh` required!

Usage:
  $HOME/.local/share/uv/tools/google-colab-cli/bin/python tools/v080/gpu/pull_from_colab_http.py \
    -s avito_t4_hm --remote /content/avito/v80/outputs/meta_v5_k256 --local /path/to/local_dir
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import subprocess
import tempfile
import time
from pathlib import Path

import requests
from colab_cli.common import state

COLAB_BIN = str(Path.home() / ".local/bin/colab")


def exec_shell(session: str, cmd: str, timeout_s: int = 600) -> str:
    py = f"""
import subprocess, sys
r = subprocess.run({cmd!r}, shell=True, executable="/bin/bash", text=True, capture_output=True)
if r.stdout: print(r.stdout, end="")
if r.stderr: print(r.stderr, file=sys.stderr, end="")
if r.returncode != 0: raise RuntimeError(f"rc={{r.returncode}}")
"""
    r = subprocess.run([COLAB_BIN, "exec", "-s", session, "--timeout", str(timeout_s)], input=py, text=True, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"colab exec failed: {r.stderr[-400:]} {r.stdout[-400:]}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", required=True)
    ap.add_argument("--remote", required=True, help="Remote file or directory under /content/...")
    ap.add_argument("--local", type=Path, required=True, help="Local destination directory")
    ap.add_argument("--chunk-mb", type=int, default=16)
    a = ap.parse_args()

    a.local.mkdir(parents=True, exist_ok=True)
    tag = f"pull_{int(time.time())}"
    stage = f"/content/_{tag}"
    cmd = (
        f"set -e; mkdir -p {stage}; "
        f"if [ -d {a.remote!r} ]; then tar -C {a.remote!r} -cf - . | (pigz -1 2>/dev/null || gzip -1) > {stage}/all.tgz; "
        f"else tar -C \"$(dirname {a.remote!r})\" -cf - \"$(basename {a.remote!r})\" | (pigz -1 2>/dev/null || gzip -1) > {stage}/all.tgz; fi; "
        f"SHA=$(sha256sum {stage}/all.tgz | awk '{{print $1}}'); "
        f"split -b {a.chunk_mb}m -d -a 5 {stage}/all.tgz {stage}/p_; "
        f"rm -f {stage}/all.tgz; "
        f"echo \"SHA=$SHA\"; ls -1 {stage}/p_* | sort"
    )
    out = exec_shell(a.session, cmd)
    want_sha = None
    parts = []
    for line in out.strip().splitlines():
        if line.startswith("SHA="):
            want_sha = line.split("=", 1)[1].strip()
        elif line.startswith(stage + "/p_"):
            parts.append(line.strip())
    if not want_sha or not parts:
        raise RuntimeError(f"Unexpected remote output:\n{out}")

    state._sessions = None
    state.sync_sessions()
    s = state.get_session(a.session)
    url, tok = s.url.rstrip("/"), s.token

    t0 = time.time()
    tmp_tgz = Path(tempfile.mktemp(suffix=".tgz"))
    h = hashlib.sha256()
    tot = 0
    from concurrent.futures import ThreadPoolExecutor

    def _fetch(p: str) -> bytes:
        rel = p.lstrip("/")
        last_err = None
        for att in range(4):
            try:
                r = requests.get(
                    f"{url}/api/contents/{rel}",
                    params={"authuser": "0", "colab-runtime-proxy-token": tok, "content": "1", "format": "base64"},
                    timeout=180,
                )
                r.raise_for_status()
                return base64.b64decode(r.json()["content"])
            except Exception as e:
                last_err = e
                time.sleep(2 * (att + 1))
        raise last_err

    try:
        with open(tmp_tgz, "wb") as f, ThreadPoolExecutor(max_workers=4) as ex:
            for i, raw in enumerate(ex.map(_fetch, parts)):
                f.write(raw)
                h.update(raw)
                tot += len(raw)
                if len(parts) >= 8 and ((i + 1) % 8 == 0 or i + 1 == len(parts)):
                    print(f"  [pull] part {i+1}/{len(parts)} ({tot/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)
        got_sha = h.hexdigest()
        if got_sha != want_sha:
            raise RuntimeError(f"SHA256 mismatch: got={got_sha} want={want_sha}")
        subprocess.run(["tar", "-xzf", str(tmp_tgz), "-C", str(a.local)], check=True)
        dt = time.time() - t0
        print(f"[pull] OK {len(parts)} parts, {tot/1e6:.1f} MB in {dt:.1f}s ({tot/1e6/max(dt,0.1):.1f} MB/s) -> {a.local} (SHA256={got_sha[:12]})", flush=True)
    finally:
        tmp_tgz.unlink(missing_ok=True)
        try:
            exec_shell(a.session, f"rm -rf {stage}")
        except Exception:
            pass


if __name__ == "__main__":
    main()
