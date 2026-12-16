#!/usr/bin/env python3
"""R9_v060_POPLIGHT_ET: 27.2M-Row Zero-Val-Label Lag-Proof + Deep-Interaction Exact-QSM GBDT Fleet!

1. R9_POPLIGHT_ExtraTrees_QSM (3 seeds, 275 100%-lag-proof zero-item-ID cols including cat_horizon6 + v060_40c,
   extra_trees=True, num_leaves=95, C++ Listwise Exact-QSM) — Private Day 25-29 cold-item fortress!
2. R9_FULL_ExtraTrees_QSM_L143 (2 seeds, 382 clean cols, deeper num_leaves=143, extra_trees=True,
   feature_fraction=0.40, lambda_l2=90.0, C++ Listwise Exact-QSM) — higher-order interactions!
3. R9_POPLIGHT_CB_QSM (2 seeds, 275 100%-lag-proof zero-item-ID cols, CatBoost QuerySoftMax depth=6,
   150k intact feeds) — oblivious-tree Private Day 25-29 shield!
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch/gpu_v060"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRATCH))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.train_r292_v6_orth_cpu import (
    BASE,
    GK,
    NN,
    load_l6m6_prior_292k,
    load_l6m6_prior_vt,
    malloc_trim,
)
from train_r292_v7_v060_cpu import fit_qsm_temp, load_qsm_lib, make_poplight_col_mask
from train_r292_v8_ndcg_cpu import build_r8_matrix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="pop_et,full_et143,pop_cb")
    ap.add_argument("--out", type=Path, default=SCRATCH / "outputs/r9_v060_poplight_et")
    ap.add_argument("--threads", type=int, default=28)
    ap.add_argument("--cb-feeds", type=int, default=150000)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    want = set(a.models.split(","))
    lib = load_qsm_lib()

    feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_tr = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    m_all = np.load(NN / "train/m.npy").astype(np.int32)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    rows = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds])

    s_tr = load_l6m6_prior_292k(feeds)
    s_va = load_l6m6_prior_vt("val")
    s_te = load_l6m6_prior_vt("test")

    tau = fit_qsm_temp(s_tr, y_tr, m_tr)
    init_tr = (tau * s_tr).astype(np.float64)
    init_va = (tau * s_va).astype(np.float64)

    X_tr, _ = build_r8_matrix("train_292k", s_tr, feeds=feeds, rows=rows, m_tr=m_tr)
    X_va, m_va = build_r8_matrix("val", s_va)
    X_te, m_te = build_r8_matrix("test", s_te)
    y_va = np.load(NN / "val/target.npy").astype(np.float32)
    _, _, late_v = val_splits(str(NN))
    ts_tf = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), m_te)

    # Poplight column mask extended to 382 cols (all 6 cat_horizon6 cols are 100% lag-proof!)
    pop_mask = np.concatenate([make_poplight_col_mask(), np.ones(6, dtype=bool)])
    pop_idx = np.flatnonzero(pop_mask)
    print(f"[R9_v060] X_tr={X_tr.shape} ({X_tr.nbytes/1e9:.2f} GB) n_pop={len(pop_idx)} tau={tau:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # References
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    s1_v = np.load(SCRATCH / "v053d_ref/val_s1.npy").astype(np.float64)
    r8_et = fc(np.load(SCRATCH / "outputs/r8_v060_ndcg/val_R8_LGB_ExtraTrees_QSM.npy").astype(np.float64), m_va)
    nd_m1 = ndcg_by_group(y_va, m1_v, m_va, (None,))["ndcg"]
    q_m1 = float(qsm_loss_np(m1_v, y_va, m_va, m_va > 0))
    ql_m1 = float(qsm_loss_np(m1_v, y_va, m_va, late_v))
    nd_s1 = ndcg_by_group(y_va, s1_v, m_va, (None,))["ndcg"]
    q_s1 = float(qsm_loss_np(s1_v, y_va, m_va, m_va > 0))

    def eval_mod(tag: str, pv: np.ndarray, pt: np.ndarray):
        pv = fc(pv.astype(np.float64), m_va)
        pt = fc(pt.astype(np.float64), m_te)
        c_s1 = float(np.corrcoef(pv, fc(s1_v, m_va))[0, 1])
        c_r8 = float(np.corrcoef(pv, r8_et)[0, 1])
        sd_v, sd_tp, sd_pr = pv.std(), pt[pub_r].std(), pt[~pub_r].std()
        pv_n = pv / max(sd_v, 1e-6)
        nd_on = ndcg_by_group(y_va, s1_v + 0.15 * pv_n, m_va, (None,))["ndcg"]
        q_on = float(qsm_loss_np(s1_v + 0.15 * pv_n, y_va, m_va, m_va > 0))
        print(
            f"\n  [{tag:28s}] on_S1: dALL={nd_on.mean()-nd_s1.mean():+.5f} dQ={q_on-q_s1:+.5f} "
            f"| corr(S1)={c_s1:+.3f} corr(R8_ET)={c_r8:+.3f} | sd v/tp/pr={sd_v:.4f}/{sd_tp:.4f}/{sd_pr:.4f}",
            flush=True,
        )
        for alpha in (0.06, 0.12):
            sc = m1_v + alpha * pv_n
            nd = ndcg_by_group(y_va, sc, m_va, (None,))["ndcg"]
            q = float(qsm_loss_np(sc, y_va, m_va, m_va > 0))
            ql = float(qsm_loss_np(sc, y_va, m_va, late_v))
            print(
                f"    +{alpha:.2f}*unit on v060m1 | ALL={nd.mean():.5f}({nd.mean()-nd_m1.mean():+.5f}) "
                f"LATE={nd[late_v].mean()-nd_m1[late_v].mean():+.5f} | dQ={q-q_m1:+.5f} dQl={ql-ql_m1:+.5f}",
                flush=True,
            )
        np.save(a.out / f"val_{tag}.npy", pv.astype(np.float32))
        np.save(a.out / f"test_{tag}.npy", pt.astype(np.float32))
        return pv, pt

    co_tr = np.ascontiguousarray(np.r_[0, np.cumsum(m_tr, dtype=np.int64)[:-1]], dtype=np.int64)
    m_tr_c = np.ascontiguousarray(m_tr, dtype=np.int32)
    y_tr_c = np.ascontiguousarray(y_tr, dtype=np.float32)
    n_f_tr = int(len(m_tr))
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_dp = ctypes.POINTER(ctypes.c_double)

    def lgb_qsm_obj(preds, dset):
        sc = np.ascontiguousarray(preds.astype(np.float64) + init_tr)
        g = np.empty_like(sc); h = np.empty_like(sc)
        lib.qsm_grad_hess_cpp(n_f_tr, m_tr_c.ctypes.data_as(c_i32p), co_tr.ctypes.data_as(c_i64p),
                              sc.ctypes.data_as(c_dp), y_tr_c.ctypes.data_as(c_fp),
                              g.ctypes.data_as(c_dp), h.ctypes.data_as(c_dp), a.threads)
        return g, h

    def lgb_val_qsm(preds, dset):
        return "val_qsm", float(qsm_loss_np((init_va + preds).astype(np.float32), y_va, m_va, m_va > 0)), False

    # 1. R9_FULL_ExtraTrees_QSM_L143 (while full X_tr is in RAM, before slicing poplight!)
    if "full_et143" in want:
        t1 = time.time()
        print("\n=== [1] R9_FULL_ExtraTrees_QSM_L143 (2 seeds, extra_trees=True leaves=143, ff=0.40, 382 cols) ===", flush=True)
        dtr = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
        dva = lgb.Dataset(X_va, label=y_va, reference=dtr, free_raw_data=False)
        p_et = dict(
            objective=lgb_qsm_obj, extra_trees=True,
            learning_rate=0.045, num_leaves=143, min_data_in_leaf=350,
            feature_fraction=0.40, bagging_fraction=0.75, bagging_freq=1,
            lambda_l2=90.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1,
        )
        pv, pt = np.zeros(len(X_va)), np.zeros(len(X_te))
        for sd in (9101, 9102):
            mod = lgb.train({**p_et, "seed": sd}, dtr, num_boost_round=800, valid_sets=[dva],
                            feval=lgb_val_qsm, callbacks=[lgb.log_evaluation(200)])
            pv += mod.predict(X_va, raw_score=True, num_threads=a.threads) / 2.0
            pt += mod.predict(X_te, raw_score=True, num_threads=a.threads) / 2.0
            del mod
        eval_mod("R9_FULL_ExtraTrees_QSM_L143", pv, pt)
        del dtr, dva; malloc_trim()
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)

    # Slice 275 lag-proof poplight columns and free full X_tr!
    Xp_tr = np.ascontiguousarray(X_tr[:, pop_idx])
    Xp_va = np.ascontiguousarray(X_va[:, pop_idx])
    Xp_te = np.ascontiguousarray(X_te[:, pop_idx])
    del X_tr, X_va, X_te; malloc_trim()

    # 2. R9_POPLIGHT_ExtraTrees_QSM (3 seeds, 100% lag-proof zero-item-ID!)
    if "pop_et" in want:
        t1 = time.time()
        print(f"\n=== [2] R9_POPLIGHT_ExtraTrees_QSM (3 seeds, extra_trees=True leaves=95, {len(pop_idx)} lag-proof cols) ===", flush=True)
        dtr = lgb.Dataset(Xp_tr, label=y_tr, free_raw_data=False)
        dva = lgb.Dataset(Xp_va, label=y_va, reference=dtr, free_raw_data=False)
        p_et = dict(
            objective=lgb_qsm_obj, extra_trees=True,
            learning_rate=0.055, num_leaves=95, min_data_in_leaf=400,
            feature_fraction=0.55, bagging_fraction=0.75, bagging_freq=1,
            lambda_l2=55.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1,
        )
        pv, pt = np.zeros(len(Xp_va)), np.zeros(len(Xp_te))
        for sd in (9201, 9202, 9203):
            mod = lgb.train({**p_et, "seed": sd}, dtr, num_boost_round=800, valid_sets=[dva],
                            feval=lgb_val_qsm, callbacks=[lgb.log_evaluation(200)])
            pv += mod.predict(Xp_va, raw_score=True, num_threads=a.threads) / 3.0
            pt += mod.predict(Xp_te, raw_score=True, num_threads=a.threads) / 3.0
            del mod
        eval_mod("R9_POPLIGHT_ExtraTrees_QSM", pv, pt)
        del dtr, dva; malloc_trim()
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)

    # 3. R9_POPLIGHT_CB_QSM (2 seeds, 100% lag-proof CatBoost QuerySoftMax depth=6!)
    if "pop_cb" in want:
        t1 = time.time()
        print(f"\n=== [3] R9_POPLIGHT_CB_QSM (2 seeds, CatBoost QuerySoftMax d6, {a.cb_feeds:,} feeds, {len(pop_idx)} lag-proof cols) ===", flush=True)
        rng = np.random.default_rng(9301)
        sel_f = np.sort(rng.choice(len(m_tr), size=min(a.cb_feeds, len(m_tr)), replace=False))
        fmask = np.zeros(len(m_tr), dtype=bool); fmask[sel_f] = True
        rmask = np.repeat(fmask, m_tr)
        gid_tr = np.repeat(np.arange(len(m_tr), dtype=np.int32), m_tr)[rmask]
        p_tr = Pool(Xp_tr[rmask], label=y_tr[rmask], group_id=gid_tr, baseline=init_tr[rmask])
        gid_v = np.repeat(np.arange(len(m_va), dtype=np.int32), m_va)
        gid_t = np.repeat(np.arange(len(m_te), dtype=np.int32), m_te)
        p_va = Pool(Xp_va, group_id=gid_v)
        p_te = Pool(Xp_te, group_id=gid_t)
        pv, pt = np.zeros(len(Xp_va)), np.zeros(len(Xp_te))
        for sd in (9301, 9302):
            cb = CatBoostRanker(
                loss_function="QuerySoftMax", iterations=750, learning_rate=0.045, depth=6,
                l2_leaf_reg=60.0, border_count=128, task_type="CPU", thread_count=a.threads, random_seed=sd, verbose=0,
            )
            cb.fit(p_tr)
            pv += cb.predict(p_va) / 2.0
            pt += cb.predict(p_te) / 2.0
            del cb
        eval_mod("R9_POPLIGHT_CB_QSM", pv, pt)
        del p_tr, p_va, p_te; malloc_trim()
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)

    print(f"\n[R9_v060 ALL DONE] {(time.time()-t0)/60:.1f}m -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
