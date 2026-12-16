#!/usr/bin/env python3
"""Tiny fast (<5s, <500MB RAM) forensic dissection of WHY v060_FINAL loses -0.00470 on 1<=H<=15
and whether (H, M, n_fut, fresh_frac) conditioning reveals a systematic bug in S2/CP/Stage-3!"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group


def main():
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]

    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    ts_t = np.load(NN / "test/timestamp.npy")
    # Public test = first 30% of test feeds chronologically (~8,580 feeds)
    t_ord = np.argsort(ts_t, kind="mergesort")
    n_pub = int(round(0.30 * len(m_t)))
    pub_t = np.zeros(len(m_t), dtype=bool)
    pub_t[t_ord[:n_pub]] = True
    prv_t = ~pub_t

    _, _, late_v = val_splits(str(NN))

    s2_solo = np.load(SCR60 / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    s2_nocp = s2_solo - wcp
    v60_fin = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    s3_delta = v60_fin - s2_solo

    has_v = (np.abs(wcp) > 1e-6)
    nfut_v = np.add.reduceat(has_v.astype(np.int32), co_v[:-1])
    frf_v = np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)

    nd_nocp = ndcg_by_group(y_v, s2_nocp, m_v, (None,))["ndcg"]
    nd_s2   = ndcg_by_group(y_v, s2_solo, m_v, (None,))["ndcg"]
    nd_fin  = ndcg_by_group(y_v, v60_fin, m_v, (None,))["ndcg"]

    print("=== 1. COMPONENT BREAKDOWN BY HISTORY LENGTH H (VAL vs TEST SHARE!) ===")
    h_bins = [
        ("H == 0",       lambda h: h == 0),
        ("1 <= H <= 5",  lambda h: (h >= 1) & (h <= 5)),
        ("6 <= H <= 15", lambda h: (h >= 6) & (h <= 15)),
        ("1<=H<=15 ALL", lambda h: (h >= 1) & (h <= 15)),
        ("16<=H<=60",    lambda h: (h >= 16) & (h <= 60)),
        ("61<=H<=150",   lambda h: (h >= 61) & (h <= 150)),
        ("H > 150",      lambda h: h > 150),
        ("ALL FEEDS",    lambda h: h >= 0),
    ]
    print(f"{'Bucket':14s} | {'Val%':5s} {'Pub%':5s} {'Prv%':5s} | {'nocp':7s} {'s2_cp':7s} {'v60fin':7s} | {'+CP':8s} {'+S3':8s} {'Tot':8s} | {'dQ_cp':8s} {'dQ_S3':8s} | {'nfut%':5s}")
    for nm, fn in h_bins:
        mv = fn(h_v); mtp = fn(h_t[pub_t]); mtr = fn(h_t[prv_t])
        q_nc = qsm_loss_np(s2_nocp, y_v, m_v, mv)
        q_s2 = qsm_loss_np(s2_solo, y_v, m_v, mv)
        q_fn = qsm_loss_np(v60_fin, y_v, m_v, mv)
        nf_p = 100.0 * (nfut_v[mv] > 0).mean()
        print(f"{nm:14s} | {100*mv.mean():5.1f} {100*mtp.mean():5.1f} {100*mtr.mean():5.1f} | "
              f"{nd_nocp[mv].mean():.5f} {nd_s2[mv].mean():.5f} {nd_fin[mv].mean():.5f} | "
              f"{nd_s2[mv].mean()-nd_nocp[mv].mean():+.5f} {nd_fin[mv].mean()-nd_s2[mv].mean():+.5f} {nd_fin[mv].mean()-nd_nocp[mv].mean():+.5f} | "
              f"{q_s2-q_nc:+.5f} {q_fn-q_s2:+.5f} | {nf_p:5.1f}")

    print("\n=== 2. COMPONENT BREAKDOWN BY FEED LENGTH M (VAL vs TEST SHARE!) ===")
    m_bins = [
        ("M <= 40",      lambda m: m <= 40),
        ("41 <= M <= 64",lambda m: (m > 40) & (m <= 64)),
        ("65 <= M <= 80",lambda m: (m > 64) & (m <= 80)),
        ("81 <= M <=120",lambda m: (m > 80) & (m <= 120)),
        ("M > 120",      lambda m: m > 120),
    ]
    print(f"{'Bucket':14s} | {'Val%':5s} {'Pub%':5s} {'Prv%':5s} | {'nocp':7s} {'s2_cp':7s} {'v60fin':7s} | {'+CP':8s} {'+S3':8s} {'Tot':8s} | {'dQ_cp':8s} {'dQ_S3':8s}")
    for nm, fn in m_bins:
        mv = fn(m_v); mtp = fn(m_t[pub_t]); mtr = fn(m_t[prv_t])
        q_nc = qsm_loss_np(s2_nocp, y_v, m_v, mv)
        q_s2 = qsm_loss_np(s2_solo, y_v, m_v, mv)
        q_fn = qsm_loss_np(v60_fin, y_v, m_v, mv)
        print(f"{nm:14s} | {100*mv.mean():5.1f} {100*mtp.mean():5.1f} {100*mtr.mean():5.1f} | "
              f"{nd_nocp[mv].mean():.5f} {nd_s2[mv].mean():.5f} {nd_fin[mv].mean():.5f} | "
              f"{nd_s2[mv].mean()-nd_nocp[mv].mean():+.5f} {nd_fin[mv].mean()-nd_s2[mv].mean():+.5f} {nd_fin[mv].mean()-nd_nocp[mv].mean():+.5f} | "
              f"{q_s2-q_nc:+.5f} {q_fn-q_s2:+.5f}")

    print("\n=== 3. OPTIMAL CP MULTIPLIER & STAGE-3 MULTIPLIER BY H & M BUCKET (SMOOTH QSM!) ===")
    for grp_nm, bins, arr in [("H", h_bins[:7], h_v), ("M", m_bins, m_v)]:
        for nm, fn in bins:
            mv = fn(arr)
            # Grid search best alpha_cp on s2_nocp + alpha * wcp
            best_a, best_q = 1.0, 999.0
            for a in np.linspace(0.0, 2.0, 41):
                q = qsm_loss_np(s2_nocp + a * wcp, y_v, m_v, mv)
                if q < best_q:
                    best_q, best_a = q, a
            q1 = qsm_loss_np(s2_solo, y_v, m_v, mv)
            # Grid search best beta_s3 on s2_solo + beta * s3_delta
            best_b, best_qs3 = 1.0, 999.0
            for b in np.linspace(-0.2, 2.0, 23):
                q = qsm_loss_np(s2_solo + b * s3_delta, y_v, m_v, mv)
                if q < best_qs3:
                    best_qs3, best_b = q, b
            qs1 = qsm_loss_np(v60_fin, y_v, m_v, mv)
            print(f"  [{grp_nm} {nm:13s}] best_a_cp={best_a:4.2f} (dQ={best_q-q1:+.5f}) | best_b_s3={best_b:4.2f} (dQ={best_qs3-qs1:+.5f}) | s3_sd={s3_delta[np.repeat(mv, m_v)].std():.4f}")

    print("\n=== 4. OPTIMAL CP MULTIPLIER BY n_fut COUNT & FRESH_FRAC (QSM + NDCG!) ===")
    for nm, mv in [
        ("nfut == 0", nfut_v == 0),
        ("nfut 1..3", (nfut_v >= 1) & (nfut_v <= 3)),
        ("nfut 4..10", (nfut_v >= 4) & (nfut_v <= 10)),
        ("nfut 11..25", (nfut_v >= 11) & (nfut_v <= 25)),
        ("nfut > 25", nfut_v > 25),
        ("frf < 0.25", frf_v < 0.25),
        ("0.25<=frf<0.5", (frf_v >= 0.25) & (frf_v < 0.50)),
        ("frf >= 0.50", frf_v >= 0.50),
    ]:
        best_a, best_q = 1.0, 999.0
        for a in np.linspace(0.0, 2.0, 41):
            q = qsm_loss_np(s2_nocp + a * wcp, y_v, m_v, mv)
            if q < best_q:
                best_q, best_a = q, a
        q1 = qsm_loss_np(s2_solo, y_v, m_v, mv)
        print(f"  [{nm:14s} n={mv.sum():5d}] best_a_cp={best_a:4.2f} (dQ={best_q-q1:+.5f}) | "
              f"nd_s2={nd_s2[mv].mean():.5f} nd_opt={ndcg_by_group(y_v, s2_nocp + best_a * wcp, m_v, (None,))['ndcg'][mv].mean():.5f}")

    # Check if top-1 / top-5 rank errors in v60_fin correlate with score entropy / feed-level calibration!
    print("\n=== 5. SCORE SPREAD (STD) OF s2_nocp & wcp BY M AND H ===")
    s_std = np.array([s2_nocp[co_v[i]:co_v[i+1]].std() for i in range(len(m_v))])
    f_std = np.array([v60_fin[co_v[i]:co_v[i+1]].std() for i in range(len(m_v))])
    for nm, mv in [("H==0", h_v == 0), ("1<=H<=15", (h_v >= 1) & (h_v <= 15)), ("H>150", h_v > 150), ("M<=40", m_v <= 40), ("M>120", m_v > 120)]:
        # Optimal temperature T for s2_nocp inside bucket
        best_t, best_q = 1.0, 999.0
        for t in np.linspace(0.6, 1.5, 19):
            q = qsm_loss_np(s2_nocp * t, y_v, m_v, mv)
            if q < best_q:
                best_q, best_t = q, t
        print(f"  [{nm:10s}] mean_sd(nocp)={s_std[mv].mean():.4f} mean_sd(fin)={f_std[mv].mean():.4f} | opt_T_nocp={best_t:.2f}")


if __name__ == "__main__":
    main()
