#!/usr/bin/env python3
"""Bulletproof Detached Launcher + Auto-Reconnecting Kernel Keepalive for Google Colab!

Why:
  1. Colab websockets occasionally drop (`Connection was lost.`). Running remote scripts
     detached (`start_new_session=True`) guarantees training survives websocket drops!
  2. Colab's idle-runtime reaper kills sessions whose Jupyter kernel sits idle for ~15-20 min,
     even if a detached background process is using 100% GPU!
  This helper launches the remote script detached with a PID file, then sends a lightweight
  `colab exec` check every 45s (auto-reconnecting on websocket drops) until the remote PID exits!
"""
from __future__ import annotations

import argparse
import base64
import subprocess
import sys
import time
from pathlib import Path

import requests
from colab_cli.common import state


COLAB_BIN = str(Path.home() / ".local/bin/colab")


def colab_exec_code(session: str, code: str, timeout: int = 90) -> tuple[int, str]:
    try:
        p = subprocess.run(
            [COLAB_BIN, "exec", "-s", session, "--timeout", str(timeout)],
            input=code, text=True, capture_output=True, timeout=timeout + 25,
        )
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except subprocess.TimeoutExpired:
        return 124, f"Local subprocess timeout after {timeout + 25}s"


def read_remote_tail(session: str, remote_log: str, n_lines: int = 8) -> str:
    try:
        state._sessions = None
        state.sync_sessions()
        s = state.get_session(session)
        rel = remote_log.lstrip("/")
        r = requests.get(
            f"{s.url.rstrip('/')}/api/contents/{rel}",
            params={"authuser": "0", "colab-runtime-proxy-token": s.token, "content": "1"},
            timeout=15,
        )
        if not r.ok:
            return f"[http {r.status_code}]"
        j = r.json()
        txt = j["content"] if j["format"] == "text" else base64.b64decode(j["content"]).decode("utf-8", "replace")
        return "\n".join(txt.strip().splitlines()[-n_lines:])
    except Exception as e:
        return f"[tail err: {e}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", required=True)
    ap.add_argument("--cmd", required=True, help="Shell command to run detached on Colab")
    ap.add_argument("--log", required=True, help="Remote log path e.g. /content/avito/l4_meta_v5.log")
    ap.add_argument("--pid-file", default=None)
    ap.add_argument("--interval", type=int, default=45, help="Keepalive poll interval seconds")
    ap.add_argument("--attach-only", action="store_true", help="Attach keepalive to an already-running pid-file")
    ap.add_argument("--pull", action="append", default=[], help="Auto-pull REMOTE_DIR:LOCAL_DIR immediately upon rc=0 (repeatable!)")
    ap.add_argument("--pull-every-min", type=float, default=0.0, help="If >0, also periodically pull all --pull dirs every N minutes while running (crash-proof!)")
    ap.add_argument("--backup-dir", default=(Path(__file__).resolve().parents[2] / "/backups/gen12_backup_20261205"[1:]), help="Mirror auto-pulled dirs here too")
    a = ap.parse_args()

    pid_file = a.pid_file or (a.log + ".pid")
    rc_file = a.log + ".rc"

    if not a.attach_only:
        launch_code = f"""
import os, subprocess, time
cmd = {a.cmd!r}
log_p = {a.log!r}
pid_p = {pid_file!r}
rc_p = {rc_file!r}
if os.path.exists(rc_p):
    os.remove(rc_p)
# Double-fork / nohup so the process is reparented to init (NEVER becomes a zombie of Jupyter kernel!)
wrapped = f"({{cmd}}) > {{log_p}} 2>&1; echo $? > {{rc_p}}"
p = subprocess.Popen(["bash", "-c", f"({{wrapped}}) & echo $! > {{pid_p}}"], start_new_session=True)
p.wait()
time.sleep(2)
pid_str = open(pid_p).read().strip() if os.path.exists(pid_p) else "-1"
print(f"DETACHED_OK pid={{pid_str}}")
"""
        for att in range(1, 5):
            rc, out = colab_exec_code(a.session, launch_code, timeout=90)
            print(f"[launch att={att} rc={rc}] {out.strip()}", flush=True)
            if rc == 0 and "DETACHED_OK" in out:
                break
            time.sleep(5)
        else:
            raise RuntimeError(f"Failed to launch on {a.session}")

    t0 = time.time()
    last_pull_t = t0
    last_tail = ""
    consec_fail = 0

    def _do_pulls(tag: str) -> None:
        if not a.pull:
            return
        import shutil
        pull_script = (Path(__file__).resolve().parents[2] / "/tools/v080/gpu/pull_from_colab_http.py"[1:])
        py_bin = sys.executable
        for spec in a.pull:
            rem, loc = spec.split(":", 1)
            print(f"\n[{tag}] {a.session}:{rem} -> {loc}", flush=True)
            p = subprocess.run([py_bin, "-u", pull_script, "-s", a.session, "--remote", rem, "--local", loc], check=False)
            if p.returncode != 0:
                print(f"[{tag} WARN] pull failed rc={p.returncode} for {spec}", flush=True)
            elif a.backup_dir and Path(loc).exists():
                bdir = Path(a.backup_dir) / Path(loc).name
                bdir.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(loc, bdir, dirs_exist_ok=True)
                print(f"[{tag} BACKUP] mirrored {loc} -> {bdir}", flush=True)

    while True:
        time.sleep(a.interval)
        hb_code = f"""
import os, pathlib
pid_p = pathlib.Path({pid_file!r})
rc_p = pathlib.Path({rc_file!r})
pid = int(pid_p.read_text().strip()) if pid_p.exists() else -1
alive = False
if pid > 0 and os.path.exists(f"/proc/{{pid}}/stat"):
    st = open(f"/proc/{{pid}}/stat").read().split()
    alive = (len(st) > 2 and st[2] != "Z")
rc_val = rc_p.read_text().strip() if rc_p.exists() else ""
print(f"HB_STATUS alive={{alive}} pid={{pid}} rc={{rc_val}}")
"""
        rc, out = colab_exec_code(a.session, hb_code, timeout=60)
        if rc != 0 or "HB_STATUS" not in out:
            consec_fail += 1
            print(f"[hb {(time.time()-t0)/60:.1f}m WARN fail={consec_fail}] {out.strip()[-180:]}", flush=True)
            if consec_fail >= 8:
                raise RuntimeError(f"Keepalive lost {a.session} 8 times in a row!")
            continue
        consec_fail = 0
        line = [ln for ln in out.splitlines() if "HB_STATUS" in ln][-1]
        tail = read_remote_tail(a.session, a.log, n_lines=4)
        if tail != last_tail:
            print(f"\n[{(time.time()-t0)/60:.1f}m {line}]\n{tail}", flush=True)
            last_tail = tail
        rc_done = ("rc=" in line) and (line.split("rc=", 1)[1].strip() != "")
        if ("alive=False" in line) or rc_done:
            print(f"\n[DONE {a.session}] {line}", flush=True)
            print(read_remote_tail(a.session, a.log, n_lines=20), flush=True)
            if "rc=0" not in line:
                _do_pulls("CRASH-PULL")
                sys.exit(1)
            _do_pulls("AUTO-PULL")
            return
        if a.pull and a.pull_every_min > 0 and (time.time() - last_pull_t) >= a.pull_every_min * 60.0:
            _do_pulls("PERIODIC-PULL")
            last_pull_t = time.time()


if __name__ == "__main__":
    main()
