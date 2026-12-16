#!/usr/bin/env python3
"""v090 Instant Rigorous Drop-In Auditor vs LIVE (v080_gen11_gpu_fullval, 0.40386078 LB).

Evaluates any candidate (val_npy, test_npy) pair on:
  - Standalone ALL, LATE, M<50, M>160, H==256, X-COLD, Q, Ql, val/test parity
  - Held-out LATE optimal blend (weight fit strictly on FIT+TUNE QSM!) above LIVE
  - Full slice deltas & test_pub top-1 flip physics (|dfr|<=3%, dcp>=-0.005)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
OUT80 = ROOT / "scratch/v080"
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--val-npy", type=Path, required=True)
    ap.add_argument("--test-npy", type=Path, required=True)
    ap.add_argument("--is-delta", action="store_true", help="If True, candidate is a delta added directly to LIVE (not z-blended)")
    a = ap.parse_args()

    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vh = np.load(NN / "val/h.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.float64)
    vfr = (np.load(NN / "val/st_ic.npy") == 0)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    tfr = (np.load(NN / "test/st_ic.npy") == 0)
    fit_v, tune_v, late_v = val_splits(str(NN))
    tr_v = fit_v | tune_v
    all_v = vm > 0
    m50_v = vm < 50
    m160_v = vm > 160
    h256_v = vh == 256
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    xcold_v = (np.add.reduceat(vfr.astype(np.float64), co_v[:-1]) / np.maximum(vm, 1)) >= 0.50

    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), vm)
    live_t = fc(np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64), tm)
    cp_t = np.load(SCR60 / "clean_anchors/test_gen10_final_panel.npy")[:, 19].astype(np.float64)
    st_t = np.r_[0, np.cumsum(tm, dtype=np.int64)][:-1]
    t1_L = np.array([st_t[i] + int(np.argmax(live_t[st_t[i]:st_t[i] + tm[i]])) for i in range(len(tm))], dtype=np.int64)

    cv = fc(np.load(a.val_npy).astype(np.float64), vm)
    ct = fc(np.load(a.test_npy).astype(np.float64), tm)
    par = 100.0 * ct.std() / max(cv.std(), 1e-8)
    corr = float(np.corrcoef(live_v, cv)[0, 1])

    nd0 = ndcg_by_group(vy, live_v, vm, (None,))["ndcg"]
    q0 = float(qsm_loss_np(live_v, vy, vm, all_v))
    ql0 = float(qsm_loss_np(live_v, vy, vm, late_v))

    print(f"=== AUDIT [{a.name}] par={par:.1f}% corr_vs_LIVE={corr:.4f} std_v={cv.std():.4f} ===", flush=True)
    if not a.is_delta:
        ndc = ndcg_by_group(vy, cv, vm, (None,))["ndcg"]
        cv_s = cv * (live_v.std() / max(cv.std(), 1e-8))
        ct_s = ct * (live_v.std() / max(cv.std(), 1e-8))
        qc = float(qsm_loss_np(cv_s, vy, vm, all_v))
        qlc = float(qsm_loss_np(cv_s, vy, vm, late_v))
        print(
            f"  [STANDALONE] ALL={ndc.mean():.5f} LA={ndc[late_v].mean():.5f} M<50={ndc[m50_v].mean():.5f} "
            f"M>160={ndc[m160_v].mean():.5f} H256={ndc[h256_v].mean():.5f} XCOLD={ndc[xcold_v].mean():.5f} | Q={qc:.5f} Ql={qlc:.5f}",
            flush=True,
        )
        res = minimize_scalar(lambda w: float(qsm_loss_np((1.0 - w) * live_v + w * cv_s, vy, vm, tr_v)), bounds=(0.0, 0.60), method="bounded")
        w_opt = float(res.x)
        grid = [0.05, 0.10, 0.15, w_opt]
        def _mix(w): return (1.0 - w) * live_v + w * cv_s, (1.0 - w) * live_t + w * ct_s
    else:
        res = minimize_scalar(lambda w: float(qsm_loss_np(live_v + w * cv, vy, vm, tr_v)), bounds=(0.0, 2.0), method="bounded")
        w_opt = float(res.x)
        grid = [0.25, 0.50, 1.00, w_opt]
        def _mix(w): return live_v + w * cv, live_t + w * ct

    print(f"  [BLEND vs LIVE (w_opt_FIT+TUNE={w_opt:.3f})]")
    for w in grid:
        sv, st_sc = _mix(w)
        nd = ndcg_by_group(vy, sv, vm, (None,))["ndcg"]
        dq = float(qsm_loss_np(sv, vy, vm, all_v)) - q0
        dql = float(qsm_loss_np(sv, vy, vm, late_v)) - ql0
        t1 = np.array([st_t[i] + int(np.argmax(st_sc[st_t[i]:st_t[i] + tm[i]])) for i in range(len(tm))], dtype=np.int64)
        fl = (t1 != t1_L)
        dcp = float((cp_t[t1[fl]] - cp_t[t1_L[fl]]).mean()) if fl.any() else 0.0
        dfr = 100.0 * float(tfr[t1[fl]].mean() - tfr[t1_L[fl]].mean()) if fl.any() else 0.0
        tag = "*" if abs(w - w_opt) < 1e-6 else " "
        print(
            f"   {tag}w={w:5.3f} | dALL={nd.mean()-nd0.mean():+.5f} dLA={nd[late_v].mean()-nd0[late_v].mean():+.5f} "
            f"dM160={nd[m160_v].mean()-nd0[m160_v].mean():+.5f} dH256={nd[h256_v].mean()-nd0[h256_v].mean():+.5f} "
            f"dXCOLD={nd[xcold_v].mean()-nd0[xcold_v].mean():+.5f} | dQ={dq:+.5f} dQl={dql:+.5f} | "
            f"flips={100*fl.mean():4.1f}% dcp={dcp:+.4f} dfr={dfr:+5.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
