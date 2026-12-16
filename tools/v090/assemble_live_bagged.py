#!/usr/bin/env python3
"""v090 Track B Assembler: Averages original Dec-4 FT_reg_GOLD6 scores with new independent
seed-bagged runs, verifies per-component OOF consistency, generates override JSON, and runs
build_live_anchors.py + finalize_live_repro.py to produce v090_live_bagged.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
OUT80 = ROOT / "scratch/v080"
ORIG_G6 = OUT80 / "gpu_outputs/ftreg_gold6"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group

NAME_TO_S1_KEY = {
    "ni2_e60": "G6_NI2_E60",
    "ni2_pop": "G6_NI2_POP",
    "dcn_e60": "G6_DCN_E60",
    "slate_e52": "G6_SLATE_E52",
    "mt18": "G6_MT18",
    "ni2_v512_full": "G6_NI2_512_FULL",
    "ni2_v512_pop": "G6_NI2_512_POP",
}
FILES = ("val_ft_scores.npy", "val_fwd_scores.npy", "test_ft_scores.npy", "test_ft_fullval_scores.npy")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag-dirs", nargs="+", type=Path, required=True, help="Directories containing ftreg_gold6_<name>/ subdirs from new seed runs")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs/v090/bag_merged")
    ap.add_argument("--anchor-dir", type=Path, default=ROOT / "runs/v090/bag_anchors")
    ap.add_argument("--tag", default="v090_bag")
    ap.add_argument("--export-name", default=None, help="If set (e.g. v090_live_bagged), exports validated submission parquet + config")
    ap.add_argument("--notes", default="Exact LIVE (v080_gen11_gpu_fullval) with independent +3-seed bagged FT_reg_GOLD6 fullval components (1-variable variance reduction).")
    a = ap.parse_args()

    a.out_dir.mkdir(parents=True, exist_ok=True)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0

    override = {}
    summary = {}
    print("=== MERGING ORIGINAL + NEW-SEED FT_reg_GOLD6 COMPONENTS ===", flush=True)
    for nm, s1_key in NAME_TO_S1_KEY.items():
        orig_d = ORIG_G6 / f"ftreg_gold6_{nm}"
        bag_ds = [bd / f"ftreg_gold6_{nm}" for bd in a.bag_dirs if (bd / f"ftreg_gold6_{nm}/test_ft_fullval_scores.npy").exists()]
        if not bag_ds:
            continue
        assert orig_d.exists(), f"Missing original GOLD6 dir: {orig_d}"
        all_ds = [orig_d] + bag_ds
        merged_d = a.out_dir / f"ftreg_gold6_{nm}"
        merged_d.mkdir(parents=True, exist_ok=True)

        orig_v = np.load(orig_d / "val_ft_scores.npy").astype(np.float64)
        nd_orig = ndcg_by_group(y_v, orig_v, m_v, (None,))["ndcg"]
        q_orig = float(qsm_loss_np(orig_v, y_v, m_v, all_v))

        # Check each new run individually against original (sanity guard)
        new_stats = []
        for bd in bag_ds:
            bv = np.load(bd / "val_ft_scores.npy").astype(np.float64)
            nd_b = ndcg_by_group(y_v, bv, m_v, (None,))["ndcg"]
            q_b = float(qsm_loss_np(bv, y_v, m_v, all_v))
            corr_v = float(np.corrcoef(orig_v, bv)[0, 1])
            new_stats.append(dict(dir=str(bd), ALL=float(nd_b.mean()), Q=q_b, corr_vs_orig=corr_v))

        # Equal-weight average in raw score space (matching how train_ftreg_gold6_gpu averages seeds!)
        for fn in FILES:
            arrs = [np.load(d / fn).astype(np.float64) for d in all_ds]
            avg = np.mean(arrs, axis=0).astype(np.float32)
            assert np.isfinite(avg).all(), f"Non-finite in {nm}/{fn}"
            np.save(merged_d / fn, avg)

        m_v_sc = np.load(merged_d / "val_ft_scores.npy").astype(np.float64)
        nd_m = ndcg_by_group(y_v, m_v_sc, m_v, (None,))["ndcg"]
        q_m = float(qsm_loss_np(m_v_sc, y_v, m_v, all_v))
        ql_m = float(qsm_loss_np(m_v_sc, y_v, m_v, late_v))
        print(
            f"  {s1_key:16s} ({len(all_ds)}x3={3*len(all_ds)} seeds) | "
            f"orig ALL={nd_orig.mean():.5f} Q={q_orig:.5f} -> "
            f"bag ALL={nd_m.mean():.5f} ({nd_m.mean()-nd_orig.mean():+.5f}) Q={q_m:.5f} ({q_m-q_orig:+.5f}) Ql={ql_m:.5f} | "
            f"new_corr={new_stats[0]['corr_vs_orig']:.5f}",
            flush=True,
        )
        override[s1_key] = {"dir": str(merged_d)}
        summary[s1_key] = dict(n_runs=len(all_ds), orig_ALL=float(nd_orig.mean()), orig_Q=q_orig, bag_ALL=float(nd_m.mean()), bag_Q=q_m, new_runs=new_stats)

    assert override, "No completed bagged components found!"
    ov_path = a.out_dir / "override.json"
    ov_path.write_text(json.dumps(override, indent=2))
    (a.out_dir / "merge_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[SAVED OVERRIDE JSON] {ov_path} ({len(override)} components)", flush=True)

    py = str(ROOT / ".venv/bin/python")
    cmd1 = [
        py, "-u", str(ROOT / "tools/v090/build_live_anchors.py"),
        "--tag", a.tag, "--use-fullval-test", "--solo-only",
        "--out-dir", str(a.anchor_dir),
        "--override-json", str(ov_path),
        "--threads", "12",
    ]
    print("\n[RUN 1/2]", " ".join(cmd1), flush=True)
    subprocess.run(cmd1, check=True)

    cmd2 = [
        py, "-u", str(ROOT / "tools/v090/finalize_live_repro.py"),
        "--anchor-dir", str(a.anchor_dir),
        "--tag", a.tag,
        "--out-dir", str(a.anchor_dir),
        "--notes", a.notes,
    ]
    if a.export_name:
        cmd2.extend(["--export-name", a.export_name])
    print("\n[RUN 2/2]", " ".join(cmd2), flush=True)
    subprocess.run(cmd2, check=True)


if __name__ == "__main__":
    main()
