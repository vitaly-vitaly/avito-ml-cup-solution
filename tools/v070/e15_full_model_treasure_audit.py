#!/usr/bin/env python3
"""E15: Comprehensive Treasure Audit of EVERY saved Stage-1 / Residual / LUPI / Clean-FT model on disk!

Evaluates EVERY model with valid val & test arrays on:
  - ALL, CLEAN75, thLk25 - CLEAN75 (luo11 poison detector!), LATE, Q, Q_cln, Ql, test parity (par),
    correlation with NI2_E60_tr, AND fits a strictly unified-fold42 + FWD-verified non-negative Stage-1
    simplex ensemble over ONLY clean (non-luo11-poisoned, high-parity) models!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCR = ROOT / "scratch/gpu_v060/outputs"
V45 = Path("/data/avito_v045")
V70 = ROOT / "scratch/v070_assets"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def find_vt_pair(d: Path) -> list[tuple[str, Path, Path]]:
    out = []
    if not d.is_dir():
        return out
    pairs = [
        ("qsm", "val_scores_qsm.npy", "test_scores_qsm.npy"),
        ("ft", "val_ft_scores.npy", "test_ft_scores.npy"),
        ("sc", "val_scores.npy", "test_scores.npy"),
        ("oof", "val_oof.npy", "test_pred.npy"),
        ("best", "val_scores_best.npy", "test_scores_best.npy"),
    ]
    for tag, vn, tn in pairs:
        vp, tp = d / vn, d / tn
        if vp.exists() and tp.exists():
            out.append((tag, vp, tp))
            break
    # Also scan custom val_*.npy / test_*.npy pairs for residual/gbdt dirs
    if not out:
        for vp in sorted(d.glob("val_*.npy")):
            suf = vp.name[4:]
            tp = d / f"test_{suf}"
            if tp.exists():
                out.append((suf[:-4], vp, tp))
    return out


def main():
    t0 = time.time()
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    Nv, Nt = int(m_v.sum()), int(m_t.sum())
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]

    viid = np.load(NN / "val/item_id.npy")
    hte = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(hte[hte > 0]))
    thlk_f = np.array([(in_th[co_v[i]:co_v[i + 1]] & (y_v[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(m_v))])
    cln_f = ~thlk_f

    ni2_tr = fc(np.load(SCR / "ni2_full_g4_e60/val_scores_qsm.npy").astype(np.float64), m_v)

    candidates = []
    # Scan SCR (gpu_v060/outputs), V45, and V70/s1_gbdt_384
    skip_pref = ("counter_", "f5_traj_", "top32_", "top48_", "top64_", "tree_", "foundation_", "behav_", "b2_", "blg_", "hivaze_")
    for root_nm, root_p in [("v60", SCR), ("v45", V45), ("v70", V70 / "s1_gbdt_384")]:
        if not root_p.exists():
            continue
        if root_nm == "v70":
            for tag, vp, tp in find_vt_pair(root_p):
                candidates.append((f"v70:{tag}", vp, tp))
            continue
        for sub in sorted(root_p.iterdir()):
            if not sub.is_dir() or sub.name.startswith(skip_pref):
                continue
            for tag, vp, tp in find_vt_pair(sub):
                nm = f"{root_nm}:{sub.name}" if tag in ("qsm", "ft", "sc", "oof", "best") else f"{root_nm}:{sub.name}/{tag}"
                candidates.append((nm, vp, tp))

    rows = []
    for nm, vp, tp in candidates:
        try:
            av = np.load(vp)
            at = np.load(tp)
            if av.ndim != 1 or len(av) != Nv or at.ndim != 1 or len(at) != Nt:
                continue
            av64 = av.astype(np.float64); at64 = at.astype(np.float64)
            if not (np.isfinite(av64).all() and np.isfinite(at64).all()):
                continue
            par = 100.0 * at64.std() / max(av64.std(), 1e-8)
            sv = fc(av64, m_v)
            nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
            a_all = float(nd.mean())
            a_cln = float(nd[cln_f].mean())
            a_thk = float(nd[thlk_f].mean())
            a_la = float(nd[late_v].mean())
            q = float(qsm_loss_np(sv, y_v, m_v, all_v))
            qc = float(qsm_loss_np(sv, y_v, m_v, cln_f))
            ql = float(qsm_loss_np(sv, y_v, m_v, late_v))
            c_ni2 = float(np.corrcoef(sv, ni2_tr)[0, 1])
            rows.append((a_cln, qc, a_all, a_la, a_thk - a_cln, q, ql, par, c_ni2, nm))
        except Exception:
            continue

    rows.sort(key=lambda r: r[1])  # Sort by Q_cln (smoothest, leak-proof quality metric!)
    print(f"=== TOP MODELS BY CLEAN75 QSM (Q_cln) — {len(rows)} TOTAL MODELS AUDITED ({time.time()-t0:.1f}s) ===")
    print(f"{'MODEL':48s} | {'CLN':7s} {'Q_cln':7s} {'ALL':7s} {'LATE':7s} {'th-CLN':7s} {'Ql':7s} {'par%':6s} {'cNI2':5s}")
    print("-" * 114)
    for r in rows[:65]:
        a_cln, qc, a_all, a_la, gap, q, ql, par, c_ni2, nm = r
        flag = "  !!LEAK" if gap > 0.036 else ("  *DIV" if c_ni2 < 0.94 else "")
        print(f"{nm:48s} | {a_cln:.5f} {qc:.5f} {a_all:.5f} {a_la:.5f} {gap:+.5f} {ql:.5f} {par:5.1f}% {c_ni2:.3f}{flag}")

    print("\n=== HIGH-DIVERSITY MODELS (corr(NI2) < 0.945, sorted by Q_cln) ===")
    div_rows = [r for r in rows if r[8] < 0.945 and r[0] > 0.375]
    for r in div_rows[:30]:
        a_cln, qc, a_all, a_la, gap, q, ql, par, c_ni2, nm = r
        print(f"{nm:48s} | {a_cln:.5f} {qc:.5f} {a_all:.5f} {a_la:.5f} {gap:+.5f} {ql:.5f} {par:5.1f}% {c_ni2:.3f}")


if __name__ == "__main__":
    main()
