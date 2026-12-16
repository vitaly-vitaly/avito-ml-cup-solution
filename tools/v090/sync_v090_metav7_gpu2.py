#!/usr/bin/env python3
"""Fast (~3m) uploader for Meta-v7 K=256 (Phase-1 243k Deconf + God-KD Pretraining + Phase-2 L2-SP) onto v090_gpu2."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import subprocess
from tools.v080 import sync_v080_to_colab as _s80
from tools.v080.sync_v080_to_colab import OUT80, V070, ColabHTTP, _existing, upload_bundle

_orig_exec = _s80.run_colab_exec_shell


def _fast_exec(session: str, shell_cmd: str, timeout_s: int = 120) -> str:
    try:
        return _orig_exec(session, shell_cmd, timeout_s=min(timeout_s, 120))
    except Exception:
        subprocess.run([_s80.COLAB_BIN, "restart-kernel", "-s", session], capture_output=True, timeout=45)
        return _orig_exec(session, shell_cmd, timeout_s=150)


_s80.run_colab_exec_shell = _fast_exec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", default="v090_gpu2")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    http = ColabHTTP(a.session)
    t0 = time.time()
    tg = V070 / "transgraph_v1"
    bundles = [
        ("v090_metav7_code_assets", True, _existing([
            (str(ROOT / "tools/v090"), "tools/v090"),
            (str(ROOT / "runs/v090/meta_v7_assets"), "v90/meta_v7_assets"),
            (str(OUT80 / "train_292k_mt24_purescroll.npy"), "v80/train_292k_mt24_purescroll.npy"),
            (str(OUT80 / "train_292k_gen11_prior.npy"), "v80/train_292k_gen11_prior.npy"),
        ])),
        ("v090_metav7_tr292k_core", True, _existing([
            (str(tg / "train_292k_m.npy"), "v70/transgraph_v1/train_292k_m.npy"),
            (str(tg / "train_292k_y.npy"), "v70/transgraph_v1/train_292k_y.npy"),
            (str(tg / "train_292k_win_shard.npy"), "v70/transgraph_v1/train_292k_win_shard.npy"),
            (str(tg / "train_292k_cat.npy"), "v70/transgraph_v1/train_292k_cat.npy"),
            (str(tg / "train_292k_stic.npy"), "v70/transgraph_v1/train_292k_stic.npy"),
            (str(tg / "train_292k_f1.npy"), "v70/transgraph_v1/train_292k_f1.npy"),
            (str(tg / "train_292k_f2.npy"), "v70/transgraph_v1/train_292k_f2.npy"),
            (str(tg / "train_292k_f3.npy"), "v70/transgraph_v1/train_292k_f3.npy"),
            (str(tg / "train_292k_f4.npy"), "v70/transgraph_v1/train_292k_f4.npy"),
            (str(tg / "train_292k_f5.npy"), "v70/transgraph_v1/train_292k_f5.npy"),
            (str(tg / "train_292k_eidx_compact.npy"), "v70/transgraph_v1/train_292k_eidx_compact.npy"),
            (str(tg / "train_292k_l6m6_prior.npy"), "v70/transgraph_v1/train_292k_l6m6_prior.npy"),
        ])),
        ("v090_metav7_tr292k_emb_h", False, _existing([
            (str(tg / "train_292k_emb_compact.npy"), "v70/transgraph_v1/train_292k_emb_compact.npy"),
        ])),
        ("v090_metav7_tr292k_fp", True, _existing([
            (str(OUT80 / "freshpack/train_292k_hgran20.npy"), "v80/freshpack/train_292k_hgran20.npy"),
            (str(OUT80 / "freshpack/train_292k_hist_taste16.npy"), "v80/freshpack/train_292k_hist_taste16.npy"),
        ])),
    ]
    for bname, comp, pairs in bundles:
        upload_bundle(http, a.session, bname, comp, pairs, chunk_mb=16, workers=a.workers, force=a.force)
    print(f"[v090_metav7_sync] COMPLETE on {a.session} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
