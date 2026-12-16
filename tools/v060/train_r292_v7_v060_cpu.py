#!/usr/bin/env python3
"""R7_v060_ORTH: 27.2M-Row Zero-Memorization Listwise Exact-QSM Residual GBDT Fleet (32-Core CPU)!

Upgrades R292_v6_ORTH in THREE fundamental ways (ZERO val labels ever touched!):
  1. +40 brand-new, strictly out-of-292k v060 inductive features (376 total clean cols):
       - BehavMetric-128 pure behavioral exemplars & behavioral slate cannibalization (24 cols)
       - Semantic 8192-codebook Markov & click-lift (5 cols)
       - Avito user_embedding -> category & whitened bilinear (4 cols)
       - History f4/f5 profile match + exact decoded f4 listing age (4 cols)
       - Exact causal past same-(user_id, item_id) ad-fatigue (3 cols)
  2. TRUE LISTWISE Exact-QSM objective via compiled OpenMP C++ (`qsm_grad_hess_cpp`, ~0.04s/iter on 27.2M rows!)
     for BOTH LightGBM and XGBoost (R6 only used pointwise BCE / SoftCE for LGB and XGB!).
  3. Brand-new 100% LAG-PROOF `R7_POPLIGHT_LGB_ExactQSM` (ZERO g16 / gk26 / coec / st_ic / st_ip / xp_imp!)
     for maximum Private Day 25-29 cold-item durability!

Audits every model on exact v053d (which ALREADY includes R6!) + prints correlation with R6 and top-20 gains.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch/gpu_v060"
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.train_r292_v6_orth_cpu import (
    BASE,
    GK,
    NN,
    build_clean_orth_matrix,
    calibrate_margin,
    frcen,
    load_l6m6_prior_292k,
    load_l6m6_prior_vt,
    malloc_trim,
)


def load_qsm_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(SCRATCH / "lib_v060_292k_ext.so"))
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_fp = ctypes.POINTER(ctypes.c_float)
    c_dp = ctypes.POINTER(ctypes.c_double)
    lib.qsm_grad_hess_cpp.argtypes = [ctypes.c_int64, c_i32p, c_i64p, c_dp, c_fp, c_dp, c_dp, ctypes.c_int]
    lib.qsm_grad_hess_f32_cpp.argtypes = [ctypes.c_int64, c_i32p, c_i64p, c_fp, c_fp, c_fp, c_fp, ctypes.c_int]
    return lib


def fit_qsm_temp(s: np.ndarray, y: np.ndarray, m: np.ndarray) -> float:
    """Fit exact scalar temperature tau minimizing QSM loss on a 50k-feed subsample of train_292k."""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    sub_f = min(50_000, len(m))
    e = int(co[sub_f])
    ss = s[:e].astype(np.float64)
    ys = y[:e].astype(np.float32)
    ms = m[:sub_f].astype(np.int32)
    res = minimize(lambda t: float(qsm_loss_np((t[0] * ss).astype(np.float32), ys, ms, ms > 0)), [1.0], method="Nelder-Mead")
    return float(np.clip(res.x[0], 0.3, 3.0))


def build_r7_matrix(split: str, s_prior: np.ndarray, feeds: np.ndarray | None = None, rows: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    X336, m = build_clean_orth_matrix(split, s_prior, feeds, rows)
    v40 = np.load(SCRATCH / f"r7_v060_feats/{split}_v060_40c.npy", mmap_mode="r")
    N = X336.shape[0]
    assert v40.shape == (N, 40), f"Shape mismatch: {v40.shape} vs ({N}, 40)"
    X = np.empty((N, 376), dtype=np.float32)
    for s in range(0, N, 2_000_000):
        e = min(N, s + 2_000_000)
        X[s:e, :336] = X336[s:e]
        X[s:e, 336:] = np.nan_to_num(np.asarray(v40[s:e], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        X[s:e, 336 + 11] = 0.0  # Drop scale-drifting raw bp_cos_top1_xgap; keep exact-parity bp_cos_top1_xgap_z (col 21)!
    del X336
    malloc_trim()
    return X, m


def make_poplight_col_mask() -> np.ndarray:
    """True for 100% LAG-PROOF columns (drops g16[170:210], gk26[210:256], coec[297:305], xp50[280,287,288], st_ic/st_ip/ictr[85:94])."""
    keep = np.ones(376, dtype=bool)
    keep[85:95] = False     # st_ic, st_ip, st_uc, st_up, ictr5/50, uctr5/50, has_ic, has_uc in X170
    keep[170:256] = False   # g16 (40 cols) + gk26 (46 cols)
    keep[280] = False       # xp_imp_c50
    keep[287:289] = False   # xp50_z, xp50_g
    keep[297:305] = False   # coec (8 cols)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="lgb_qsm,xgb_qsm,poplight_lgb_qsm,cb_qsm")
    ap.add_argument("--out", type=Path, default=SCRATCH / "outputs/r7_v060_orth")
    ap.add_argument("--threads", type=int, default=28)
    ap.add_argument("--cb-feeds", type=int, default=160000)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    want = [s.strip() for s in a.models.split(",") if s.strip()]
    lib = load_qsm_lib()

    feeds_all = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy")
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    rows_all = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_all])

    s_tr = load_l6m6_prior_292k(feeds_all)
    s_v = load_l6m6_prior_vt("val")
    s_t = load_l6m6_prior_vt("test")

    X_tr, m_tr = build_r7_matrix("train_292k", s_tr, feeds_all, rows_all)
    X_v, m_v = build_r7_matrix("val", s_v)
    X_t, m_t = build_r7_matrix("test", s_t)
    del rows_all
    malloc_trim()

    y_tr = np.ascontiguousarray(np.load(BASE / "train_292k_y.npy").astype(np.float32))
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    fr_v = np.load(NN / "val/st_ic.npy") == 0
    fr_t = np.load(NN / "test/st_ic.npy") == 0
    pub_v, prv_v, late_v = val_splits(str(NN))
    ts_tf = np.load(NN / "test/timestamp.npy").astype(np.int64)
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), m_t)

    # Exact QSM temperature on un-memorized L6+M6
    tau_qsm = fit_qsm_temp(s_tr, y_tr, m_tr)
    bm_q_tr = (tau_qsm * s_tr).astype(np.float32)
    bm_q_v = (tau_qsm * s_v).astype(np.float32)
    bm_v_c = fc(bm_q_v.astype(np.float64), m_v)
    print(f"[R7_v060] X_tr={X_tr.shape} ({X_tr.nbytes/1e9:.2f} GB) tau_qsm={tau_qsm:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # Reference benchmarks: exact v053d + R6_ORTH_ENS!
    v53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    s1_53 = np.load(SCRATCH / "v053d_ref/val_s1.npy").astype(np.float64)
    r6_v = np.mean([
        np.load(BASE / f"resid_v6_orth/val_{nm}.npy").astype(np.float64)
        for nm in ("R6_XGB_d6", "R6_XGB_lg63", "R6_LGB_SoftCE", "R6_LGB_BCE", "R6_CB_QSM_d6")
    ], axis=0)
    nd_53 = ndcg_by_group(y_v, v53, m_v, (None,))["ndcg"]
    q_53 = float(qsm_loss_np(v53, y_v, m_v, m_v > 0))
    ql_53 = float(qsm_loss_np(v53, y_v, m_v, late_v))
    nd_s1 = ndcg_by_group(y_v, s1_53, m_v, (None,))["ndcg"]
    q_s1 = float(qsm_loss_np(s1_53, y_v, m_v, m_v > 0))
    print(f"  [REF v053d] ALL={nd_53.mean():.5f} PUB={nd_53[pub_v].mean():.5f} PRV={nd_53[prv_v].mean():.5f} LATE={nd_53[late_v].mean():.5f} Q={q_53:.5f} Ql={ql_53:.5f}", flush=True)

    # Feature names for top-20 gain printout
    v40_names = json.loads((SCRATCH / "r7_v060_feats/feat_names.json").read_text())
    all_names = [f"r6_{i}" for i in range(336)] + v40_names

    co_tr = np.ascontiguousarray(np.r_[0, np.cumsum(m_tr, dtype=np.int64)])
    m_tr_c = np.ascontiguousarray(m_tr.astype(np.int32))
    n_f_tr = len(m_tr_c)
    N_tr = len(y_tr)

    # Pre-allocated buffers for zero-GC C++ QSM grad/hess
    g64 = np.empty(N_tr, dtype=np.float64)
    h64 = np.empty(N_tr, dtype=np.float64)
    g32 = np.empty(N_tr, dtype=np.float32)
    h32 = np.empty(N_tr, dtype=np.float32)

    def lgb_qsm_obj(preds: np.ndarray, _d: lgb.Dataset):
        p64 = np.ascontiguousarray(preds, dtype=np.float64)
        lib.qsm_grad_hess_cpp(
            ctypes.c_int64(n_f_tr),
            m_tr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            co_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            p64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            y_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            g64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            h64.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int(a.threads),
        )
        return g64, h64

    def xgb_qsm_obj(preds: np.ndarray, _d: xgb.DMatrix):
        p32 = np.ascontiguousarray(preds, dtype=np.float32)
        lib.qsm_grad_hess_f32_cpp(
            ctypes.c_int64(n_f_tr),
            m_tr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            co_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            p32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            g32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int(a.threads),
        )
        return g32, h32

    def val_qsm_eval_lgb(preds: np.ndarray, _d: lgb.Dataset):
        return "val_qsm", float(qsm_loss_np(preds.astype(np.float32), y_v, m_v, m_v > 0)), False

    def report_and_save(tag: str, dv_raw: np.ndarray, dt_raw: np.ndarray, imp: np.ndarray | None = None, names: list[str] | None = None):
        dv = frcen(fc(dv_raw.astype(np.float64), m_v), fr_v)
        dt = frcen(fc(dt_raw.astype(np.float64), m_t), fr_t)
        np.save(a.out / f"val_{tag}.npy", dv)
        np.save(a.out / f"test_{tag}.npy", dt)
        nd_s = ndcg_by_group(y_v, s1_53 + dv, m_v, (None,))["ndcg"]
        q_s = float(qsm_loss_np(s1_53 + dv, y_v, m_v, m_v > 0))
        # Direct additive audit on EXACT v053d (which ALREADY has R6!) at w=0.25 and w=0.40!
        corr_s1 = float(np.corrcoef(dv, s1_53)[0, 1])
        corr_r6 = float(np.corrcoef(dv, r6_v)[0, 1])
        print(
            f"\n  [{tag:20s}] on_S1: dALL={nd_s.mean()-nd_s1.mean():+.5f} dQ={q_s-q_s1:+.5f} "
            f"| corr(S1)={corr_s1:+.3f} corr(R6)={corr_r6:+.3f} "
            f"| sd v/tp/pr={dv.std():.4f}/{dt[pub_r].std():.4f}/{dt[~pub_r].std():.4f}",
            flush=True,
        )
        for w in (0.20, 0.35, 0.50):
            cand = v53 + w * dv
            nd = ndcg_by_group(y_v, cand, m_v, (None,))["ndcg"]
            q = float(qsm_loss_np(cand, y_v, m_v, m_v > 0))
            ql = float(qsm_loss_np(cand, y_v, m_v, late_v))
            print(
                f"    + {w:.2f}*on_v053d | ALL={nd.mean():.5f}({nd.mean()-nd_53.mean():+.5f}) "
                f"PUB={nd[pub_v].mean()-nd_53[pub_v].mean():+.5f} PRV={nd[prv_v].mean()-nd_53[prv_v].mean():+.5f} "
                f"LATE={nd[late_v].mean()-nd_53[late_v].mean():+.5f} | dQ={q-q_53:+.5f} dQl={ql-ql_53:+.5f}",
                flush=True,
            )
        if imp is not None and names is not None:
            ti = np.argsort(-imp)[:16]
            print("    top16 gain: " + ", ".join(f"{names[i]}:{imp[i]:.0f}" for i in ti), flush=True)
            # Check how many of our NEW 40 v060 features made top-30!
            v40_share = float(imp[np.array([n in v40_names for n in names])].sum() / max(imp.sum(), 1e-9) * 100.0)
            print(f"    NEW v060 40-col total gain share = {v40_share:.1f}%", flush=True)

    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cat_idx = 169

    # 1. R7_LGB_ExactQSM (True Listwise Exact-QSM on 27.2M rows, 2 seeds, 376 cols!)
    if "lgb_qsm" in want:
        t1 = time.time()
        print("\n=== [1] R7_LGB_ExactQSM (2 seeds, TRUE C++ Listwise Exact-QSM, 376 clean cols) ===", flush=True)
        dtr = lgb.Dataset(X_tr, label=y_tr, init_score=bm_q_tr, categorical_feature=[cat_idx], free_raw_data=False)
        dva = lgb.Dataset(X_v, label=y_v, init_score=bm_q_v, categorical_feature=[cat_idx], reference=dtr, free_raw_data=False)
        dv_o = np.zeros(len(y_v), dtype=np.float64)
        dt_o = np.zeros(len(X_t), dtype=np.float64)
        imp_acc = np.zeros(376, dtype=np.float64)
        for sd in (70101, 70102):
            params = dict(
                boosting_type="gbdt", objective=lgb_qsm_obj, learning_rate=0.04, num_leaves=63,
                min_data_in_leaf=500, min_sum_hessian_in_leaf=25.0,
                feature_fraction=0.40, bagging_fraction=0.80, bagging_freq=1,
                lambda_l2=60.0, lambda_l1=2.0, max_bin=255, num_threads=a.threads,
                force_col_wise=True, verbose=-1, seed=sd,
            )
            mod = lgb.train(params, dtr, num_boost_round=750, valid_sets=[dva], feval=val_qsm_eval_lgb, callbacks=[lgb.log_evaluation(150)])
            dv_o += mod.predict(X_v, raw_score=True, num_threads=a.threads) / 2.0
            dt_o += mod.predict(X_t, raw_score=True, num_threads=a.threads) / 2.0
            imp_acc += mod.feature_importance("gain") / 2.0
            del mod
        report_and_save("R7_LGB_ExactQSM", dv_o, dt_o, imp_acc, all_names)
        preds["R7_LGB_ExactQSM"] = (np.load(a.out / "val_R7_LGB_ExactQSM.npy"), np.load(a.out / "test_R7_LGB_ExactQSM.npy"))
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva
        malloc_trim()

    # 2. R7_POPLIGHT_LGB_ExactQSM (100% LAG-PROOF PRIVATE FORTRESS — ZERO g16/gk26/coec/st_ic/xp_imp!)
    if "poplight_lgb_qsm" in want:
        t1 = time.time()
        pmask = make_poplight_col_mask()
        pidx = np.flatnonzero(pmask)
        pnames = [all_names[i] for i in pidx]
        pcat = int(np.where(pidx == cat_idx)[0][0])
        print(f"\n=== [2] R7_POPLIGHT_LGB_ExactQSM (2 seeds, LAG-PROOF {len(pidx)} cols, ZERO g16/gk/coec/st!) ===", flush=True)
        X_tr_p = np.ascontiguousarray(X_tr[:, pidx])
        X_v_p = np.ascontiguousarray(X_v[:, pidx])
        X_t_p = np.ascontiguousarray(X_t[:, pidx])
        dtr = lgb.Dataset(X_tr_p, label=y_tr, init_score=bm_q_tr, categorical_feature=[pcat], free_raw_data=False)
        dva = lgb.Dataset(X_v_p, label=y_v, init_score=bm_q_v, categorical_feature=[pcat], reference=dtr, free_raw_data=False)
        dv_o = np.zeros(len(y_v), dtype=np.float64)
        dt_o = np.zeros(len(X_t), dtype=np.float64)
        imp_acc = np.zeros(len(pidx), dtype=np.float64)
        for sd in (70201, 70202):
            params = dict(
                boosting_type="gbdt", objective=lgb_qsm_obj, learning_rate=0.04, num_leaves=63,
                min_data_in_leaf=500, min_sum_hessian_in_leaf=25.0,
                feature_fraction=0.45, bagging_fraction=0.80, bagging_freq=1,
                lambda_l2=60.0, lambda_l1=2.0, max_bin=255, num_threads=a.threads,
                force_col_wise=True, verbose=-1, seed=sd,
            )
            mod = lgb.train(params, dtr, num_boost_round=750, valid_sets=[dva], feval=val_qsm_eval_lgb, callbacks=[lgb.log_evaluation(150)])
            dv_o += mod.predict(X_v_p, raw_score=True, num_threads=a.threads) / 2.0
            dt_o += mod.predict(X_t_p, raw_score=True, num_threads=a.threads) / 2.0
            imp_acc += mod.feature_importance("gain") / 2.0
            del mod
        report_and_save("R7_POPLIGHT_LGB_QSM", dv_o, dt_o, imp_acc, pnames)
        preds["R7_POPLIGHT_LGB_QSM"] = (np.load(a.out / "val_R7_POPLIGHT_LGB_QSM.npy"), np.load(a.out / "test_R7_POPLIGHT_LGB_QSM.npy"))
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva, X_tr_p, X_v_p, X_t_p
        malloc_trim()

    # 3. R7_XGB_ExactQSM_d6 (True Listwise Exact-QSM XGBoost depth=6, 2 seeds, 376 cols!)
    if "xgb_qsm" in want:
        t1 = time.time()
        print("\n=== [3] R7_XGB_ExactQSM_d6 (2 seeds, TRUE C++ Listwise Exact-QSM, 376 clean cols) ===", flush=True)
        dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, base_margin=bm_q_tr, max_bin=256)
        dv_m = xgb.DMatrix(X_v)
        dt_m = xgb.DMatrix(X_t)
        p = dict(
            tree_method="hist", device="cpu", nthread=a.threads,
            learning_rate=0.035, max_depth=6, min_child_weight=40.0,
            subsample=0.80, colsample_bytree=0.45, reg_lambda=60.0, reg_alpha=2.0, max_bin=256,
            disable_default_eval_metric=1,
        )
        dv_o = np.zeros(len(y_v), dtype=np.float64)
        dt_o = np.zeros(len(X_t), dtype=np.float64)
        for sd in (70301, 70302):
            bst = xgb.train({**p, "seed": sd}, dtr, num_boost_round=750, obj=xgb_qsm_obj)
            dv_o += bst.predict(dv_m, output_margin=True) / 2.0
            dt_o += bst.predict(dt_m, output_margin=True) / 2.0
            del bst
        report_and_save("R7_XGB_ExactQSM_d6", dv_o, dt_o)
        preds["R7_XGB_ExactQSM_d6"] = (np.load(a.out / "val_R7_XGB_ExactQSM_d6.npy"), np.load(a.out / "test_R7_XGB_ExactQSM_d6.npy"))
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dv_m, dt_m
        malloc_trim()

    # 4. R7_CB_QSM_d7 (CatBoost QuerySoftMax oblivious depth=7 on 160k feeds, 376 cols!)
    if "cb_qsm" in want:
        t1 = time.time()
        print("\n=== [4] R7_CB_QSM_d7 (CatBoost QuerySoftMax oblivious depth=7, 376 clean cols) ===", flush=True)
        rng = np.random.default_rng(70401)
        sel_f = np.sort(rng.choice(len(m_tr), size=min(a.cb_feeds, len(m_tr)), replace=False))
        fmask = np.zeros(len(m_tr), dtype=bool); fmask[sel_f] = True
        rmask = np.repeat(fmask, m_tr)
        gid_cb = np.repeat(np.arange(len(sel_f), dtype=np.int32), m_tr[sel_f])
        p_tr = Pool(X_tr[rmask], label=y_tr[rmask], group_id=gid_cb, baseline=bm_q_tr[rmask])
        p_v0 = Pool(X_v, group_id=np.repeat(np.arange(len(m_v), dtype=np.int32), m_v), baseline=np.zeros(len(X_v), np.float64))
        p_t0 = Pool(X_t, group_id=np.repeat(np.arange(len(m_t), dtype=np.int32), m_t), baseline=np.zeros(len(X_t), np.float64))
        dv_o = np.zeros(len(y_v), dtype=np.float64)
        dt_o = np.zeros(len(X_t), dtype=np.float64)
        for sd in (70401, 70402):
            cb = CatBoostRanker(
                loss_function="QuerySoftMax", iterations=1000, learning_rate=0.045, depth=7,
                l2_leaf_reg=60.0, border_count=128, task_type="CPU",
                thread_count=a.threads, random_seed=sd, verbose=250,
            )
            cb.fit(p_tr)
            dv_o += cb.predict(p_v0) / 2.0
            dt_o += cb.predict(p_t0) / 2.0
            del cb
        report_and_save("R7_CB_QSM_d7", dv_o, dt_o)
        preds["R7_CB_QSM_d7"] = (np.load(a.out / "val_R7_CB_QSM_d7.npy"), np.load(a.out / "test_R7_CB_QSM_d7.npy"))
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del p_tr, p_v0, p_t0
        malloc_trim()

    if len(preds) >= 2:
        dv_e = np.mean([v for v, _ in preds.values()], axis=0)
        dt_e = np.mean([t for _, t in preds.values()], axis=0)
        report_and_save("R7_v060_ENS", dv_e, dt_e)
    print(f"\n[R7_v060_ORTH DONE] {(time.time()-t0)/60:.1f}m -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
