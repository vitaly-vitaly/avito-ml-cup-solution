#!/usr/bin/env python3
"""E11b: Reg-Matched Audit of `QSM` vs `IDCG-QSM` vs `SUM-SOFTMAX` on Stage-2 (`reg` sweep 10k..160k)!"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
sys.path.insert(0, str(ASSETS))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from e11_idcg_bayes_and_val_audit import fit_listwise_ridge, make_fold42
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, cl = A["y_v"], A["m_v"], B["cl"]
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st_v = co_v[:-1]
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    all_v = m_v > 0
    folds42 = make_fold42(np.load(NN / "val/user_id.npy"), np.load(NN / "val/feed_id.npy"))
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), st_v) > 0
    viid = np.load(NN / "val/item_id.npy")
    h_te = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(h_te[h_te > 0]))
    cln_f = ~np.array([(in_th[co_v[i]:co_v[i + 1]] & (y_v[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(m_v))])

    ni2_v = fc(np.load(SCRATCH / "outputs/ftreg_gold4_ni2_e60/val_ft_scores.npy").astype(np.float64), m_v)
    v16_v = np.load(ASSETS / "cplg_v16_master/val_v16_master_lgb.npy").astype(np.float64)
    b0 = fc(ni2_v + v16_v, m_v)
    XQv = A["XQv"].astype(np.float64)

    oofs = {}
    for mode in ("qsm", "idcg_qsm", "sum_sm"):
        for reg in (20000.0, 40000.0, 75000.0, 120000.0):
            oof = np.zeros(len(y_v), dtype=np.float64)
            for k in range(5):
                w = fit_listwise_ridge(b0, XQv, y_v, m_v, (folds42 != k) & (~hit_feed), mode=mode, reg=reg)
                pk = b0 + XQv @ w
                for f in np.flatnonzero(folds42 == k):
                    oof[co_v[f]:co_v[f + 1]] = pk[co_v[f]:co_v[f + 1]]
            w_fw = fit_listwise_ridge(b0, XQv, y_v, m_v, early_v & (~hit_feed), mode=mode, reg=reg)
            fwd = b0 + XQv @ w_fw
            nd = ndcg_by_group(y_v, oof, m_v, (None,))["ndcg"]
            ndf = ndcg_by_group(y_v, fwd, m_v, (None,))["ndcg"]
            q = qsm_loss_np(oof, y_v, m_v, all_v)
            ql = qsm_loss_np(oof, y_v, m_v, late_v)
            h1 = hit_at_1(y_v, oof, m_v, all_v)
            oofs[(mode, reg)] = oof
            print(
                f"  [{mode:8s} reg={int(reg):6d}] ALL={nd.mean():.5f} CLN={nd[cln_f].mean():.5f} LA={nd[late_v].mean():.5f} "
                f"FWD={ndf[late_v].mean():.5f} | Q={q:.5f} Ql={ql:.5f} H1={h1:.5f}",
                flush=True,
            )

    # Check best QSM vs best SUM_SM paired SE + 50/50 blend!
    nd_q = ndcg_by_group(y_v, oofs[("qsm", 40000.0)], m_v, (None,))["ndcg"]
    for reg in (40000.0, 75000.0, 120000.0):
        nd_s = ndcg_by_group(y_v, oofs[("sum_sm", reg)], m_v, (None,))["ndcg"]
        dm, se = paired(nd_s - nd_q, cluster=cl)
        dc, sec = paired(nd_s[cln_f] - nd_q[cln_f], cluster=cl[cln_f])
        print(f"  [sum_sm({int(reg)}) vs qsm(40k)] dALL={dm:+.5f}±{se:.5f} dCLN={dc:+.5f}±{sec:.5f}")
    b50 = 0.5 * oofs[("qsm", 40000.0)] + 0.5 * oofs[("sum_sm", 75000.0)]
    nd_b = ndcg_by_group(y_v, b50, m_v, (None,))["ndcg"]
    dm, se = paired(nd_b - nd_q, cluster=cl)
    print(f"  [50/50 qsm40+sum75 vs qsm40] ALL={nd_b.mean():.5f} ({dm:+.5f}±{se:.5f}) CLN={nd_b[cln_f].mean():.5f} Q={qsm_loss_np(b50,y_v,m_v,all_v):.5f} H1={hit_at_1(y_v,b50,m_v,all_v):.5f}")
    print(f"[DONE E11b in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
