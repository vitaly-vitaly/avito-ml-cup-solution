#!/usr/bin/env python3
"""R8_v060_NDCG: 27.2M-Row Brand-New-Paradigm Residual GBDTs (Direct LambdaRank NDCG + ExtraTrees ExactQSM + XGB LossGuide ExactQSM)!

Zero val labels ever touched! Trains strictly on 27.2M randomized feeds with un-memorized L6+M6 margin
and 382 clean cols (376 clean R7 cols + 6 verified zero-lag cat_horizon6 cols: head15/30/60_share, exp_head_cat, etc.):
  1. R8_LGB_LambdaRank_NDCG (2 seeds, DIRECT NDCG@30 LambdaRank objective on 27.2M rows — BRAND-NEW OBJECTIVE!)
  2. R8_LGB_ExtraTrees_QSM  (2 seeds, extra_trees=True, leaves=95, C++ Listwise Exact-QSM — BRAND-NEW TREE PARADIGM!)
  3. R8_XGB_LossGuide_QSM   (2 seeds, grow_policy=lossguide max_leaves=95, C++ Listwise Exact-QSM — deep asymmetric XGB!)
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb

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
from train_r292_v7_v060_cpu import build_r7_matrix, fit_qsm_temp, load_qsm_lib


def ensure_train292k_cat_horizon6(feeds: np.ndarray, m_tr: np.ndarray, rows: np.ndarray) -> np.ndarray:
    out_p = SCRATCH / "r7_v060_feats/train_292k_cat_horizon6.npy"
    if out_p.exists():
        arr = np.load(out_p)
        if arr.shape == (len(rows), 6):
            print(f"[cat_h6] Loaded cached {out_p} {arr.shape}", flush=True)
            return arr
    t0 = time.time()
    h_all = np.load(NN / "train/h.npy")
    ho_all = np.r_[0, np.cumsum(h_all, dtype=np.int64)]
    cat_tr = np.asarray(np.load(NN / "train/category_id.npy", mmap_mode="r")[rows], dtype=np.int32)
    hcat_mm = np.load(NN / "train/history__category_id.npy", mmap_mode="r")

    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    arr = np.zeros((len(rows), 6), dtype=np.float16)
    w_base = np.exp(-0.08 * np.arange(512, dtype=np.float32))

    # Pre-materialize only needed history slices in chunks for speed!
    n_f = len(feeds)
    for fi in range(n_f):
        f = int(feeds[fi])
        H = int(h_all[f])
        if H == 0:
            continue
        cs, ce = int(co_tr[fi]), int(co_tr[fi + 1])
        hs, he = int(ho_all[f]), int(ho_all[f + 1])
        cf = cat_tr[cs:ce]
        hcf = np.asarray(hcat_mm[hs:he], dtype=np.int32)
        wh = w_base[:H] if H <= 512 else np.exp(-0.08 * np.arange(H, dtype=np.float32))
        wh_s = float(wh.sum()) + 1e-6
        k15 = min(15, H); k30 = min(30, H); k60 = min(60, H)
        for c_u in np.unique(cf):
            eq = (hcf == c_u)
            if not eq.any():
                continue
            idx = cs + np.flatnonzero(cf == c_u)
            h15 = float(eq[:k15].mean())
            arr[idx, 0] = h15
            arr[idx, 1] = float(eq[:k30].mean())
            arr[idx, 2] = float(eq[:k60].mean())
            arr[idx, 3] = float(wh[eq].sum()) / wh_s
            arr[idx, 4] = np.log1p(float(eq[:k15].sum()))
            arr[idx, 5] = float(eq[-k15:].mean()) - h15
        if (fi + 1) % 60000 == 0:
            print(f"  [cat_h6] {fi+1:,}/{n_f:,} feeds ({time.time()-t0:.1f}s)", flush=True)
    np.save(out_p, arr)
    print(f"[cat_h6] Built & saved {out_p} {arr.shape} std={arr.astype(np.float32).std(0).round(3)} in {time.time()-t0:.1f}s", flush=True)
    return arr


def build_r8_matrix(split: str, s_prior: np.ndarray, feeds=None, rows=None, m_tr=None) -> tuple[np.ndarray, np.ndarray]:
    X376, m = build_r7_matrix(split, s_prior, feeds, rows)
    if split == "train_292k":
        ch6 = ensure_train292k_cat_horizon6(feeds, m_tr, rows)
    else:
        ch6 = np.load(SCRATCH / f"v060_feats_fp16/{split}_cat_horizon6.npy")
    N = X376.shape[0]
    assert ch6.shape == (N, 6), f"ch6 shape mismatch: {ch6.shape} vs ({N}, 6)"
    X = np.empty((N, 382), dtype=np.float32)
    for s in range(0, N, 2_000_000):
        e = min(N, s + 2_000_000)
        X[s:e, :376] = X376[s:e]
        X[s:e, 376:] = np.nan_to_num(np.asarray(ch6[s:e], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    del X376, ch6
    malloc_trim()
    return X, m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lgb_ndcg,lgb_et_qsm,xgb_lg_qsm")
    ap.add_argument("--out", type=Path, default=SCRATCH / "outputs/r8_v060_ndcg")
    ap.add_argument("--threads", type=int, default=28)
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
    init_tr_f32 = init_tr.astype(np.float32)
    init_va = (tau * s_va).astype(np.float64)

    X_tr, _ = build_r8_matrix("train_292k", s_tr, feeds=feeds, rows=rows, m_tr=m_tr)
    X_va, m_va = build_r8_matrix("val", s_va)
    X_te, m_te = build_r8_matrix("test", s_te)
    y_va = np.load(NN / "val/target.npy").astype(np.float32)
    _, _, late_v = val_splits(str(NN))
    ts_tf = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), m_te)
    print(f"[R8_v060] X_tr={X_tr.shape} ({X_tr.nbytes/1e9:.2f} GB) tau={tau:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # Reference anchors
    v053 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    s1_v = np.load(SCRATCH / "v053d_ref/val_s1.npy").astype(np.float64)
    r7_lgb = fc(np.load(SCRATCH / "outputs/r7_v060_orth/val_R7_LGB_ExactQSM.npy").astype(np.float64), m_va)
    nd_ref = ndcg_by_group(y_va, v053, m_va, (None,))["ndcg"]
    q_ref = float(qsm_loss_np(v053, y_va, m_va, m_va > 0))
    ql_ref = float(qsm_loss_np(v053, y_va, m_va, late_v))
    nd_s1 = ndcg_by_group(y_va, s1_v, m_va, (None,))["ndcg"]
    q_s1 = float(qsm_loss_np(s1_v, y_va, m_va, m_va > 0))

    def eval_mod(tag: str, pv: np.ndarray, pt: np.ndarray):
        pv = fc(pv.astype(np.float64), m_va)
        pt = fc(pt.astype(np.float64), m_te)
        c_s1 = float(np.corrcoef(pv, fc(s1_v, m_va))[0, 1])
        c_r7 = float(np.corrcoef(pv, r7_lgb)[0, 1])
        sd_v, sd_tp, sd_pr = pv.std(), pt[pub_r].std(), pt[~pub_r].std()
        pv_n = pv / max(sd_v, 1e-6)
        nd_on = ndcg_by_group(y_va, s1_v + 0.15 * pv_n, m_va, (None,))["ndcg"]
        q_on = float(qsm_loss_np(s1_v + 0.15 * pv_n, y_va, m_va, m_va > 0))
        print(
            f"\n  [{tag:22s}] on_S1: dALL={nd_on.mean()-nd_s1.mean():+.5f} dQ={q_on-q_s1:+.5f} "
            f"| corr(S1)={c_s1:+.3f} corr(R7_LGB)={c_r7:+.3f} | sd v/tp/pr={sd_v:.4f}/{sd_tp:.4f}/{sd_pr:.4f}",
            flush=True,
        )
        for alpha in (0.12, 0.20):
            sc = v053 + alpha * pv_n
            nd = ndcg_by_group(y_va, sc, m_va, (None,))["ndcg"]
            q = float(qsm_loss_np(sc, y_va, m_va, m_va > 0))
            ql = float(qsm_loss_np(sc, y_va, m_va, late_v))
            print(
                f"    +{alpha:.2f}*unit on v053d | ALL={nd.mean():.5f}({nd.mean()-nd_ref.mean():+.5f}) "
                f"LATE={nd[late_v].mean()-nd_ref[late_v].mean():+.5f} | dQ={q-q_ref:+.5f} dQl={ql-ql_ref:+.5f}",
                flush=True,
            )
        np.save(a.out / f"val_{tag}.npy", pv.astype(np.float32))
        np.save(a.out / f"test_{tag}.npy", pt.astype(np.float32))
        return pv, pt

    # Precompute C++ QSM offsets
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

    # 1. R8_LGB_LambdaRank_NDCG (DIRECT NDCG@30 OBJECTIVE ON 27.2M ROWS!!)
    if "lgb_ndcg" in want:
        t1 = time.time()
        print("\n=== [1] R8_LGB_LambdaRank_NDCG (2 seeds, DIRECT NDCG@30 LambdaRank, 382 cols) ===", flush=True)
        dtr_rk = lgb.Dataset(X_tr, label=y_tr.astype(np.int32), group=m_tr, init_score=init_tr, free_raw_data=False)
        dva_rk = lgb.Dataset(X_va, label=y_va.astype(np.int32), group=m_va, init_score=init_va, reference=dtr_rk, free_raw_data=False)
        p_rk = dict(
            objective="lambdarank", metric="ndcg", ndcg_eval_at=[10, 30],
            lambdarank_truncation_level=30, lambdarank_norm=True,
            learning_rate=0.04, num_leaves=63, min_data_in_leaf=500,
            feature_fraction=0.60, bagging_fraction=0.75, bagging_freq=1,
            lambda_l2=60.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1,
        )
        pv, pt = np.zeros(len(X_va)), np.zeros(len(X_te))
        for sd in (8101, 8102):
            mod = lgb.train({**p_rk, "seed": sd}, dtr_rk, num_boost_round=650, valid_sets=[dva_rk],
                            callbacks=[lgb.log_evaluation(150)])
            pv += mod.predict(X_va, raw_score=True, num_threads=a.threads) / 2.0
            pt += mod.predict(X_te, raw_score=True, num_threads=a.threads) / 2.0
        eval_mod("R8_LGB_LambdaRank_NDCG", pv, pt)
        del dtr_rk, dva_rk; malloc_trim()
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)

    # 2. R8_LGB_ExtraTrees_QSM (Randomized Extra-Trees + C++ Listwise Exact-QSM, 382 cols!)
    if "lgb_et_qsm" in want:
        t1 = time.time()
        print("\n=== [2] R8_LGB_ExtraTrees_QSM (2 seeds, extra_trees=True leaves=95, Exact-QSM, 382 cols) ===", flush=True)
        dtr_et = lgb.Dataset(X_tr, label=y_tr, free_raw_data=False)
        dva_et = lgb.Dataset(X_va, label=y_va, reference=dtr_et, free_raw_data=False)
        p_et = dict(
            objective=lgb_qsm_obj, extra_trees=True,
            learning_rate=0.055, num_leaves=95, min_data_in_leaf=400,
            feature_fraction=0.55, bagging_fraction=0.75, bagging_freq=1,
            lambda_l2=50.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1,
        )
        pv, pt = np.zeros(len(X_va)), np.zeros(len(X_te))
        for sd in (8201, 8202):
            mod = lgb.train({**p_et, "seed": sd}, dtr_et, num_boost_round=750, valid_sets=[dva_et],
                            feval=lgb_val_qsm, callbacks=[lgb.log_evaluation(150)])
            pv += mod.predict(X_va, raw_score=True, num_threads=a.threads) / 2.0
            pt += mod.predict(X_te, raw_score=True, num_threads=a.threads) / 2.0
        eval_mod("R8_LGB_ExtraTrees_QSM", pv, pt)
        del dtr_et, dva_et; malloc_trim()
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)

    # 3. R8_XGB_LossGuide_QSM (Deep Asymmetric Leaf-Wise XGBoost max_leaves=95 + C++ Exact-QSM!)
    if "xgb_lg_qsm" in want:
        t1 = time.time()
        print("\n=== [3] R8_XGB_LossGuide_QSM (2 seeds, lossguide max_leaves=95, Exact-QSM, 382 cols) ===", flush=True)
        def xgb_qsm_obj(preds, dmat):
            sc = np.ascontiguousarray(preds.astype(np.float32) + init_tr_f32)
            g = np.empty_like(sc); h = np.empty_like(sc)
            lib.qsm_grad_hess_f32_cpp(n_f_tr, m_tr_c.ctypes.data_as(c_i32p), co_tr.ctypes.data_as(c_i64p),
                                      sc.ctypes.data_as(c_fp), y_tr_c.ctypes.data_as(c_fp),
                                      g.ctypes.data_as(c_fp), h.ctypes.data_as(c_fp), a.threads)
            return g, h

        dtr_x = xgb.QuantileDMatrix(X_tr, label=y_tr, max_bin=256)
        dva_x = xgb.DMatrix(X_va)
        dte_x = xgb.DMatrix(X_te)
        p_x = dict(
            tree_method="hist", device="cpu", nthread=a.threads,
            grow_policy="lossguide", max_leaves=95, max_depth=0,
            learning_rate=0.045, min_child_weight=100.0, subsample=0.75,
            colsample_bytree=0.55, reg_lambda=60.0, max_bin=256,
        )
        pv, pt = np.zeros(len(X_va)), np.zeros(len(X_te))
        for sd in (8301, 8302):
            bst = xgb.train({**p_x, "seed": sd}, dtr_x, num_boost_round=650, obj=xgb_qsm_obj)
            pv += bst.predict(dva_x, output_margin=True) / 2.0
            pt += bst.predict(dte_x, output_margin=True) / 2.0
        eval_mod("R8_XGB_LossGuide_QSM", pv, pt)
        del dtr_x, dva_x, dte_x; malloc_trim()
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)

    print(f"\n[R8_v060_NDCG ALL DONE] {(time.time()-t0)/60:.1f}m -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
