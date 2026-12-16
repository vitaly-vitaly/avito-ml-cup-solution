#!/usr/bin/env python3
"""Lightweight Jupyter-kernel keep-alive for active Colab CLI sessions (zero GPU RAM, 1 line every 8m)."""
import subprocess
import sys
import time

sessions = sys.argv[1:] or ["gpu_n1", "gpu_n2"]
print(f"[keepalive] Watching sessions={sessions} every 480s...", flush=True)
while True:
    for s in sessions:
        try:
            r = subprocess.run(
                ["colab", "exec", "-s", s, "--timeout", "30"],
                input="import time; print('ka', int(time.time()))\n",
                text=True, capture_output=True, timeout=45,
            )
            ok = (r.returncode == 0)
            msg = (r.stdout.strip() or r.stderr.strip())[:80]
            print(f"[{time.strftime('%H:%M:%S')}] {s}: ok={ok} | {msg}", flush=True)
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] {s}: err={e}", flush=True)
    time.sleep(480)
