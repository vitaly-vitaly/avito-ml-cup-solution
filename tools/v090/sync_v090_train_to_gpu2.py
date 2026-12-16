#!/usr/bin/env python3
"""Syncs ALL 3.15M train data + v090 God-Teacher + physics onto v090_gpu2 (for 2x Full-Train GPU throughput!).
Runs cleanly AFTER Meta-v7 finishes on v090_gpu2 (which has 219 GB free disk).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.v080 import sync_v080_to_colab as _s80
from tools.v080.sync_v080_to_colab import ColabHTTP, _existing, get_bundles, upload_bundle

_orig_exec = _s80.run_colab_exec_shell


def _fast_exec(session: str, shell_cmd: str, timeout_s: int = 120) -> str:
    try:
        return _orig_exec(session, shell_cmd, timeout_s=min(timeout_s, 120))
    except Exception:
        subprocess.run([_s80.COLAB_BIN, "restart-kernel", "-s", session], capture_output=True, timeout=45)
        return _orig_exec(session, shell_cmd, timeout_s=180)


_s80.run_colab_exec_shell = _fast_exec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", default="v090_gpu2")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    http = ColabHTTP(a.session)
    t0 = time.time()

    # 1. Full 3.15M train core + embeddings + f32 + g16 + item_id/history__item_id
    for wave in ("t2_train", "t2_train_id"):
        for bname, comp, pairs in get_bundles(wave):
            upload_bundle(http, a.session, bname, comp, pairs, chunk_mb=16, workers=a.workers, force=a.force)

    # 2. v090 physics + code + Privileged God-Teacher (493 MB)
    extra = [
        ("v090_omega_code_phys_g2", True, _existing([
            (str(ROOT / "tools/v090"), "tools/v090"),
            (str(ROOT / "runs/v090/v090_deconf_tables.npz"), "v90/v090_deconf_tables.npz"),
            (str(ROOT / "runs/v090/train_p_rand_v2.npy"), "v90/train_p_rand_v2.npy"),
            (str(ROOT / "runs/v090/train_hindsight_pos_rows.npy"), "v90/train_hindsight_pos_rows.npy"),
        ])),
        ("v090_god_teacher_g2", False, _existing([
            (str(ROOT / "runs/v090/v090_god_teacher_fp16.npy"), "v90/v090_god_teacher_fp16.npy"),
        ])),
    ]
    for bname, comp, pairs in extra:
        upload_bundle(http, a.session, bname, comp, pairs, chunk_mb=16, workers=a.workers, force=a.force)

    print(f"[sync_v090_train_to_gpu2] COMPLETE on {a.session} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
