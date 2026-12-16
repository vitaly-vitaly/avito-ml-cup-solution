#!/usr/bin/env python3
"""E11: First-Principles Metric & Error-Anatomy Probe (<3 GB RAM, 4 threads, ~20s):
  1. Distribution of clicks-per-feed K on val & train_292k, and exact Bayes-optimal target
     v_i* = E[y_i / IDCG(K)] vs QSM (E[y_i / K]) vs BCE (E[y_i])!
  2. Within-feed click correlation: do high-cosine / same-cat / high-score items have
     positively correlated clicks (larger E[K | y_i=1] -> lower 1/IDCG)?
  3. Direct unified-fold42 + FWD test of `IDCG-QSM` vs `QSM` vs `Sum-Softmax` vs `Rank-Weighted IDCG-QSM`
     on Stage-2 Ridge (`v060` base + `XQv`)!
  4. Check val row-order position vs click rate & full NDCG loss anatomy of `v060_FINAL`!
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
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired


def idcg_table(max_k: int = 300) -> np.ndarray:
    disc = 1.0 / np.log2(np.arange(2, max_k + 2, dtype=np.float64))
    return np.r_[0.0, np.cumsum(disc)]


def make_fold42(uid, fid):
    cl = np.where(uid > 0, uid, -1 - fid)
    u = np.unique(cl)
    perm = np.random.default_rng(42).permutation(u)
    mp = {int(c): int(i % 5) for i, c in enumerate(perm)}
    return np.array([mp[int(c)] for c in cl], dtype=np.int32)


def fit_listwise_ridge(base, X, y, m, mask_f, mode="qsm", reg=40000.0):
    """Unified listwise ridge for exact objective comparison:
      mode='qsm'      : feed weight = 1,            target = y / K             (converges to E[y/K])
      mode='idcg_qsm' : feed weight = K / IDCG(K),  target = y / IDCG(K)       (EXACT BAYES-OPTIMAL E[y/IDCG(K)]!)
      mode='sum_sm'   : feed weight = K,            target = y                 (converges to E[y])
      mode='idcg_eq'  : feed weight = 1,            target = y / K, scaled by (K/IDCG)^0.5
    """
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    fids = np.flatnonzero(mask_f)
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    mf = m[fids]
    bf = base[rows].astype(np.float64)
    Xf = X[rows].astype(np.float64)
    yf = y[rows].astype(np.float64)
    cof = np.r_[0, np.cumsum(mf, dtype=np.int64)]
    st = cof[:-1]
    K = np.add.reduceat(yf, st)
    ok = K > 0
    idcg = idcg_table(int(K.max()) + 2)[K.astype(np.int64)]

    if mode == "qsm":
        wf = np.where(ok, 1.0, 0.0)
        t_row = np.where(np.repeat(ok, mf), yf / np.maximum(np.repeat(K, mf), 1.0), 0.0)
    elif mode == "idcg_qsm":
        wf = np.where(ok, K / np.maximum(idcg, 1e-12), 0.0)
        t_row = np.where(np.repeat(ok, mf), yf / np.maximum(np.repeat(idcg, mf), 1e-12), 0.0)
    elif mode == "sum_sm":
        wf = np.where(ok, K, 0.0)
        t_row = np.where(np.repeat(ok, mf), yf, 0.0)
    elif mode == "idcg_half":
        # Blend halfway between qsm and idcg_qsm
        wf = np.where(ok, np.sqrt(K / np.maximum(idcg, 1e-12)), 0.0)
        t_row = np.where(np.repeat(ok, mf), yf * np.repeat(wf / np.maximum(K, 1.0), mf), 0.0)
    else:
        raise ValueError(mode)

    wf_row = np.repeat(wf, mf)
    w_sum = float(wf.sum())

    def loss_grad(w):
        s = bf + Xf @ w
        mx = np.repeat(np.maximum.reduceat(s, st), mf)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mf)
        p = ex / np.maximum(sm, 1e-12)
        lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
        loss = (np.sum(wf * lse) - np.sum(t_row * s)) + 0.5 * (reg / max(w_sum, 1.0)) * w_sum * np.dot(w, w)
        # Note: keep exact same reg scaling as fit_qsm_w (reg * 0.5 * ||w||^2 on summed loss? Wait check!)
        # Match fit_qsm_w scaling: normalize data term by 1, reg = reg * (w_sum / ok.sum())
        reg_eff = reg * (w_sum / max(float(ok.sum()), 1.0))
        loss = (np.sum(wf * lse) - np.sum(t_row * s)) + 0.5 * reg_eff * np.dot(w, w)
        g_row = wf_row * p - t_row
        grad = Xf.T @ g_row + reg_eff * w
        return loss, grad

    res = minimize(loss_grad, np.zeros(Xf.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 80})
    return res.x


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

    # 1. K distribution on val
    K_v = np.add.reduceat(y_v.astype(np.int32), st_v)
    print("=== 1. CLICKS-PER-FEED (K) DISTRIBUTION ON VAL ===")
    for k_lo, k_hi, nm in [(0, 0, "K=0"), (1, 1, "K=1"), (2, 2, "K=2"), (3, 3, "K=3"), (4, 5, "K=4-5"), (6, 999, "K>=6")]:
        mk = (K_v >= k_lo) & (K_v <= k_hi)
        print(f"  {nm:6s}: {mk.sum():6d} feeds ({100*mk.mean():5.2f}%), clicks={K_v[mk].sum():6d} ({100*K_v[mk].sum()/K_v.sum():5.2f}% of all clicks)")

    # 2. Check val row-order position vs click rate (also within fixed M in [80, 120] to control for M!)
    pos_in_feed = np.concatenate([np.arange(mi, dtype=np.int32) for mi in m_v])
    rel_pos = pos_in_feed / np.repeat(np.maximum(m_v - 1, 1), m_v)
    m_row = np.repeat(m_v, m_v)
    m_fix = (m_row >= 80) & (m_row <= 120)
    print("\n=== 2. VAL ROW-ORDER POSITION vs CLICK RATE (fixed M in [80,120]) ===")
    for q0, q1 in [(0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 0.9), (0.9, 1.01)]:
        mk = m_fix & (rel_pos >= q0) & (rel_pos < q1)
        print(f"  rel_pos [{q0:.2f}, {q1:.2f}): ctr={100*y_v[mk].mean():.4f}% (n={mk.sum():,})")

    # 3. Within-feed click correlation & E[1/IDCG(K) | y_i=1] variation!
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    idcg_tab = idcg_table(int(K_v.max()) + 2)
    inv_idcg_row = np.repeat(np.where(K_v > 0, 1.0 / np.maximum(idcg_tab[K_v], 1e-9), 0.0), m_v)
    K_row = np.repeat(K_v, m_v)
    cat_v = np.load(NN / "val/category_id.npy")
    h_v = np.load(NN / "val/h.npy")
    pos_m = y_v > 0
    print("\n=== 3. E[K | y_i=1] & E[1/IDCG(K) | y_i=1] BY REGIME ===")
    # Check by score rank, by M, by has_fut, by same-cat count in feed!
    rk_v = np.empty(len(y_v), dtype=np.int32)
    same_cat_cnt = np.empty(len(y_v), dtype=np.int32)
    for f in range(len(m_v)):
        s, e = int(co_v[f]), int(co_v[f + 1])
        ord_f = np.argsort(-v60_v[s:e])
        rk_v[s + ord_f] = np.arange(e - s, dtype=np.int32)
        _, inv, cnt = np.unique(cat_v[s:e], return_inverse=True, return_counts=True)
        same_cat_cnt[s:e] = cnt[inv]

    has_f = np.add.reduceat((A["has_v"] > 0.5).astype(np.int32), st_v) > 0
    for lbl, mk in [
        ("rank=0 (top1)", pos_m & (rk_v == 0)),
        ("rank 1..4",     pos_m & (rk_v >= 1) & (rk_v <= 4)),
        ("rank 5..19",    pos_m & (rk_v >= 5) & (rk_v <= 19)),
        ("rank 20..63",   pos_m & (rk_v >= 20) & (rk_v <= 63)),
        ("rank >= 64",    pos_m & (rk_v >= 64)),
        ("same_cat=1",    pos_m & (same_cat_cnt == 1)),
        ("same_cat 2..5", pos_m & (same_cat_cnt >= 2) & (same_cat_cnt <= 5)),
        ("same_cat >= 20",pos_m & (same_cat_cnt >= 20)),
        ("has_fut=1",     pos_m & (A["has_v"] > 0.5)),
        ("has_fut=0",     pos_m & (A["has_v"] < 0.5)),
    ]:
        print(f"  {lbl:16s}: n_clicks={mk.sum():5d} | E[K|y=1]={K_row[mk].mean():.3f} | E[1/IDCG|y=1]={inv_idcg_row[mk].mean():.4f} | E[1/K|y=1]={(1.0/K_row[mk]).mean():.4f}")

    # 4. v060_FINAL NDCG loss anatomy (where does 1 - NDCG come from?!)
    nd60 = ndcg_by_group(y_v, v60_v, m_v, (None,))["ndcg"]
    loss60 = 1.0 - nd60
    print(f"\n=== 4. v060_FINAL LOSS ANATOMY (ALL NDCG={nd60.mean():.5f}, total loss={loss60.mean():.5f}) ===")
    for lbl, mk in [
        ("K=1 (solo click)", K_v == 1),
        ("K=2",              K_v == 2),
        ("K>=3",             K_v >= 3),
        ("M<=40",            m_v <= 40),
        ("40<M<=80",         (m_v > 40) & (m_v <= 80)),
        ("80<M<=150",        (m_v > 80) & (m_v <= 150)),
        ("M>150",            m_v > 150),
        ("H=0 (cold user)",  h_v == 0),
        ("H 1..15",          (h_v >= 1) & (h_v <= 15)),
        ("H>15",             h_v > 15),
        ("has_fut=1",        has_f),
        ("has_fut=0",        ~has_f),
    ]:
        share = 100.0 * loss60[mk].sum() / loss60.sum()
        print(f"  {lbl:18s}: feeds={mk.sum():5d} ({100*mk.mean():5.1f}%) | NDCG={nd60[mk].mean():.5f} | loss_share={share:5.1f}%")

    # 5. DIRECT UNIFIED-FOLD42 + FWD TEST: QSM vs IDCG-QSM vs SUM-SOFTMAX on Stage-2!
    print("\n=== 5. DIRECT OBJECTIVE ABLATION ON STAGE-2 (QSM vs IDCG-QSM vs SUM-SOFTMAX) ===")
    uid_v = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    folds42 = make_fold42(uid_v, fid_v)
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), st_v) > 0
    viid = np.load(NN / "val/item_id.npy")
    h_te = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(h_te[h_te > 0]))
    cln_f = ~np.array([(in_th[co_v[i]:co_v[i + 1]] & (y_v[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(m_v))])

    # Use clean Stage-1 base (v060 base without Stage-2) + XQv
    base_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    # Actually test starting from clean NI2_E60 + v14_v + v16_v so Stage-2 has full headroom!
    ni2_v = fc(np.load(SCRATCH / "outputs/ftreg_gold4_ni2_e60/val_ft_scores.npy").astype(np.float64), m_v)
    v16_v = np.load(ASSETS / "cplg_v16_master/val_v16_master_lgb.npy").astype(np.float64)
    b0 = fc(ni2_v + v16_v, m_v)
    XQv = A["XQv"].astype(np.float64)

    ref_nd = None
    for mode in ("qsm", "idcg_half", "idcg_qsm", "sum_sm"):
        oof = np.zeros(len(y_v), dtype=np.float64)
        for k in range(5):
            w = fit_listwise_ridge(b0, XQv, y_v, m_v, (folds42 != k) & (~hit_feed), mode=mode, reg=40000.0)
            pk = b0 + XQv @ w
            for f in np.flatnonzero(folds42 == k):
                oof[co_v[f]:co_v[f + 1]] = pk[co_v[f]:co_v[f + 1]]
        w_fw = fit_listwise_ridge(b0, XQv, y_v, m_v, early_v & (~hit_feed), mode=mode, reg=40000.0)
        fwd = b0 + XQv @ w_fw
        nd = ndcg_by_group(y_v, oof, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, fwd, m_v, (None,))["ndcg"]
        q = qsm_loss_np(oof, y_v, m_v, all_v)
        ql = qsm_loss_np(oof, y_v, m_v, late_v)
        h1 = hit_at_1(y_v, oof, m_v, all_v)
        if ref_nd is None:
            ref_nd = nd
        dm, se = paired(nd - ref_nd, cluster=cl)
        dm_k2 = float(nd[K_v >= 2].mean() - ref_nd[K_v >= 2].mean())
        dm_k1 = float(nd[K_v == 1].mean() - ref_nd[K_v == 1].mean())
        print(
            f"  [{mode:10s}] ALL={nd.mean():.5f} ({dm:+.5f}±{se:.5f}) CLN={nd[cln_f].mean():.5f} LA={nd[late_v].mean():.5f} "
            f"FWD={ndf[late_v].mean():.5f} | dK1={dm_k1:+.5f} dK>=2={dm_k2:+.5f} | Q={q:.5f} Ql={ql:.5f} H1={h1:.5f}",
            flush=True,
        )
    print(f"\n[DONE E11 in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
