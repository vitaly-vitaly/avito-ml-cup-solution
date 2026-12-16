#!/usr/bin/env python3
"""Fast (~90s) uploader for v090 Omega breakthroughs onto v090_gpu3:
  - v090 code (v090_losses, resume_ni2_v512_omega_gpu, train_mt_ni_omega_gpu)
  - v090 physics & deconfounding tables (v090_deconf_tables.npz, train_p_rand_v2.npy, train_hindsight_pos_rows.npy)
  - v090 Privileged God-Teacher (v090_god_teacher_fp16.npy, 493 MB)
  - Flagship ckpts: ni2_v512_full/best_qsm.pt, foundation_v2_512/foundation_best.pt, behav_metric_256/behav_pure_encoder.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.v080.sync_v080_to_colab import OUT80, ColabHTTP, _existing, upload_bundle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--session", default="v090_gpu3")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    http = ColabHTTP(a.session)
    t0 = time.time()
    bundles = [
        ("v090_omega_code_phys", True, _existing([
            (str(ROOT / "tools/v090"), "tools/v090"),
            (str(ROOT / "runs/v090/v090_deconf_tables.npz"), "v90/v090_deconf_tables.npz"),
            (str(ROOT / "runs/v090/train_p_rand_v2.npy"), "v90/train_p_rand_v2.npy"),
            (str(ROOT / "runs/v090/train_hindsight_pos_rows.npy"), "v90/train_hindsight_pos_rows.npy"),
            (str(OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt"), "v90/ckpts/behav_pure_encoder.pt"),
        ])),
        ("v090_omega_ckpts", False, _existing([
            (str(OUT80 / "gpu_outputs/ni2_v512_full/best_qsm.pt"), "v90/ckpts/ni2_v512_full_best_qsm.pt"),
            (str(OUT80 / "gpu_outputs/ni2_v512_pop/best_qsm.pt"), "v90/ckpts/ni2_v512_pop_best_qsm.pt"),
            (str(OUT80 / "gpu_outputs/foundation_v2_512/foundation_best.pt"), "v90/ckpts/foundation_v2_512.pt"),
        ])),
        ("v090_god_teacher", False, _existing([
            (str(ROOT / "runs/v090/v090_god_teacher_fp16.npy"), "v90/v090_god_teacher_fp16.npy"),
        ])),
    ]
    for bname, comp, pairs in bundles:
        upload_bundle(http, a.session, bname, comp, pairs, chunk_mb=16, workers=a.workers, force=a.force)
    print(f"[v090_omega_sync] COMPLETE on {a.session} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
