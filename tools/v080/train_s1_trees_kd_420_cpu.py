#!/usr/bin/env python3
"""v080 ENGINE 2B: Hybrid Hard-Click + 3.15M-Feed Teacher KD 3-Paradigm Tree Stage-1 Fleet (420 zero-lag cols)!

Trains 100% ZERO-VAL-LABEL Standalone Stage-1 Tree Rankers across ALL THREE GBDT paradigms:
  1. `S1_LGB_KD420_Full` (Leaf-Wise LightGBM Exact Hybrid-KD QSM, nl=127 + nl=63)
  2. `S1_XGB_KD420_Full` (Depth-Wise XGBoost Exact Hybrid-KD QSM, max_depth=7)
  3. `S1_CB_KD420_Full`  (Oblivious-Tree CatBoost Native Hybrid-KD QuerySoftMax, depth=7 — NEVER trained before!)
  4. `S1_LGB_KD310_Pop` + `S1_CB_KD310_Pop` (100% Lag-Proof Private-Shield Poplight trees, 310 cols!)
  5. Optional `--mode r14`: Upgraded `R14_LGB_XGB_CB` Residual on un-memorized `L6+M6` (`422` cols w/ `sz,sg`)!

Mathematical Breakthrough:
  Instead of training Stage-1 trees on sparse 1.3%-positive hard clicks alone (where 98.5% of rows carry
  no gradient contrast), we construct exact per-feed listwise hybrid targets:
    `q_mix = (1 - alpha) * (y / sum(y)) + alpha * softmax(clean_mt18_teacher / T)`
  and compute exact C++/OpenMP listwise softmax gradients & Hessians (`g = p - q_mix`, `h = p*(1-p)`).
  For CatBoost, native C++ `QuerySoftMax` takes `label = q_mix` directly!
  Early stopping & model selection use STRICTLY held-out `CLONE-48K` hard-click QSM (ZERO val labels!).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "24")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")
os.environ.setdefault("MKL_NUM_THREADS", "24")

import argparse
import ctypes
import gc
import subprocess
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
BASE = Path("/data/avito_v049_cpu")
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
OUT = OUT80 / "s1_trees_kd_420"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.v070.train_s1_gbdt_384_cpu import make_poplight_mask
from tools.v080.train_s1_tabm_dcn_kd_cpu import build_420_matrix, malloc_trim

CPP_KD_QSM = r"""
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <omp.h>

extern "C" void kd_qsm_gh_f64(
    int64_t n_feeds,
    const int64_t* co,
    const double* preds,
    const float* q_mix,
    const float* w_feed,
    double scale,
    double* grad,
    double* hess,
    int n_threads
) {
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t f = 0; f < n_feeds; ++f) {
        int64_t s = co[f], e = co[f + 1];
        double wf = (double)w_feed[f] * scale;
        if (wf <= 0.0 || e <= s) {
            for (int64_t i = s; i < e; ++i) { grad[i] = 0.0; hess[i] = 1e-6; }
            continue;
        }
        double mx = preds[s];
        for (int64_t i = s + 1; i < e; ++i) if (preds[i] > mx) mx = preds[i];
        double sm = 0.0;
        for (int64_t i = s; i < e; ++i) {
            double ex = std::exp(std::max(preds[i] - mx, -40.0));
            grad[i] = ex;
            sm += ex;
        }
        double inv = 1.0 / std::max(sm, 1e-12);
        for (int64_t i = s; i < e; ++i) {
            double p = grad[i] * inv;
            grad[i] = (p - (double)q_mix[i]) * wf;
            hess[i] = std::max(p * (1.0 - p), 1e-6) * wf;
        }
    }
}

extern "C" void kd_qsm_gh_f32(
    int64_t n_feeds,
    const int64_t* co,
    const float* preds,
    const float* q_mix,
    const float* w_feed,
    float scale,
    float* grad,
    float* hess,
    int n_threads
) {
    #pragma omp parallel for schedule(static) num_threads(n_threads)
    for (int64_t f = 0; f < n_feeds; ++f) {
        int64_t s = co[f], e = co[f + 1];
        double wf = (double)w_feed[f] * (double)scale;
        if (wf <= 0.0 || e <= s) {
            for (int64_t i = s; i < e; ++i) { grad[i] = 0.0f; hess[i] = 1e-6f; }
            continue;
        }
        double mx = (double)preds[s];
        for (int64_t i = s + 1; i < e; ++i) if ((double)preds[i] > mx) mx = (double)preds[i];
        double sm = 0.0;
        for (int64_t i = s; i < e; ++i) {
            double ex = std::exp(std::max((double)preds[i] - mx, -40.0));
            grad[i] = (float)ex;
            sm += ex;
        }
        double inv = 1.0 / std::max(sm, 1e-12);
        for (int64_t i = s; i < e; ++i) {
            double p = (double)grad[i] * inv;
            grad[i] = (float)((p - (double)q_mix[i]) * wf);
            hess[i] = (float)(std::max(p * (1.0 - p), 1e-6) * wf);
        }
    }
}
"""


def compile_kd_lib() -> ctypes.CDLL:
    so_p = OUT / "lib_kd_qsm_v080.so"
    cpp_p = OUT / "kd_qsm_v080.cpp"
    cpp_p.write_text(CPP_KD_QSM)
    subprocess.check_call(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp_p), "-o", str(so_p)])
    lib = ctypes.CDLL(str(so_p))
    c64 = ctypes.POINTER(ctypes.c_int64)
    cf = ctypes.POINTER(ctypes.c_float)
    cd = ctypes.POINTER(ctypes.c_double)
    lib.kd_qsm_gh_f64.argtypes = [ctypes.c_int64, c64, cd, cf, cf, ctypes.c_double, cd, cd, ctypes.c_int]
    lib.kd_qsm_gh_f32.argtypes = [ctypes.c_int64, c64, cf, cf, cf, ctypes.c_float, cf, cf, ctypes.c_int]
    return lib


def build_hybrid_q_mix(m: np.ndarray, y: np.ndarray, teacher: np.ndarray,
                       alpha_kd: float, temp_kd: float, zero_pos_w: float = 0.35) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact per-feed hybrid target distribution q_mix and feed weight w_feed."""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    y64 = y.astype(np.float64)
    pos_cnt = np.add.reduceat(y64, st)
    has_pos = pos_cnt > 0
    q_hard = np.where(np.repeat(has_pos, m), y64 / np.maximum(np.repeat(pos_cnt, m), 1.0), 0.0)

    t64 = teacher.astype(np.float64) / temp_kd
    mx = np.repeat(np.maximum.reduceat(t64, st), m)
    ex = np.exp(np.clip(t64 - mx, -40.0, 0.0))
    q_soft = ex / np.maximum(np.repeat(np.add.reduceat(ex, st), m), 1e-12)

    q_mix = np.where(np.repeat(has_pos, m), (1.0 - alpha_kd) * q_hard + alpha_kd * q_soft, q_soft).astype(np.float32)
    w_feed = np.where(has_pos, 1.0, zero_pos_w if alpha_kd > 0 else 0.0).astype(np.float32)
    return np.ascontiguousarray(q_mix), np.ascontiguousarray(w_feed)


def log_scores(tag: str, p_ho, ho_y, ho_m, p_v, vy, vm, late_v, v60_v, dt_s: float):
    ho_nd = float(ndcg_by_group(ho_y, p_ho, ho_m, (None,))["ndcg"].mean())
    ho_q = float(qsm_loss_np(p_ho, ho_y, ho_m, ho_m > 0))
    nda = ndcg_by_group(vy, p_v, vm, (None,))["ndcg"]
    va_q = float(qsm_loss_np(p_v, vy, vm, vm > 0))
    va_ql = float(qsm_loss_np(p_v, vy, vm, late_v))
    pv_s = p_v * (v60_v.std() / max(p_v.std(), 1e-6))
    v60_nd = float(ndcg_by_group(vy, v60_v, vm, (None,))["ndcg"].mean())
    b_nd = float(ndcg_by_group(vy, v60_v + 0.06 * pv_s, vm, (None,))["ndcg"].mean())
    print(f"  [{tag:20s} {dt_s:5.0f}s] CLONE: ND={ho_nd:.5f} Q={ho_q:.5f} | "
          f"VAL: ALL={nda.mean():.5f} LA={nda[late_v].mean():.5f} Q={va_q:.5f} Ql={va_ql:.5f} | +6%@v60={b_nd-v60_nd:+.5f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--max-tr-feeds", type=int, default=170000)
    ap.add_argument("--alpha-kd", type=float, default=0.50)
    ap.add_argument("--temp-kd", type=float, default=1.35)
    a = ap.parse_args()
    t0 = time.time()
    lib = compile_kd_lib()

    _, _, late_v = val_splits(str(NN))
    v60_v = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy").astype(np.int64)
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    tr_rows_292k = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_292k])

    m292 = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    ws = np.load(SCR70 / "transgraph_v1/train_292k_win_shard.npy")
    tr_all = np.flatnonzero((ws >= 0) & ((ws % 6) != 0))
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    rng = np.random.default_rng(2080)
    tr_f = np.sort(rng.choice(tr_all, size=min(a.max_tr_feeds, len(tr_all)), replace=False))
    print(f"=== v080 Engine 2B: KD 3-Paradigm Stage-1 Tree Fleet (420 cols) | tr={len(tr_f):,} ho={len(ho_f):,} a={a.alpha_kd} T={a.temp_kd} th={a.threads} ===", flush=True)

    # Extract teacher aligned to tr_f
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    tr_loc_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    tr_glob_rows = tr_rows_292k[tr_loc_rows]
    t_mm = np.load(SCR60 / "outputs/clean_mt18_teacher_fp16.npy", mmap_mode="r")
    tr_t = np.asarray(t_mm[tr_glob_rows], dtype=np.float32)
    del tr_loc_rows, tr_glob_rows

    Xv, vm, vy, _ = build_420_matrix("val")
    Xt, tm, _, _ = build_420_matrix("test")
    X_ho, ho_m, ho_y, _ = build_420_matrix("train_292k", ho_f, feeds_292k, tr_rows_292k)
    X_tr, tr_m, tr_y, _ = build_420_matrix("train_292k", tr_f, feeds_292k, tr_rows_292k)

    q_mix, w_feed = build_hybrid_q_mix(tr_m, tr_y, tr_t, a.alpha_kd, a.temp_kd)
    del tr_t
    co_tr = np.ascontiguousarray(np.r_[0, np.cumsum(tr_m, dtype=np.int64)], dtype=np.int64)
    nf_tr = len(tr_m)
    scale_tr = 1e5 / max(float(w_feed.sum()), 1.0)
    c64 = ctypes.POINTER(ctypes.c_int64)
    cf = ctypes.POINTER(ctypes.c_float)
    cd = ctypes.POINTER(ctypes.c_double)

    g64 = np.empty(len(tr_y), dtype=np.float64)
    h64 = np.empty(len(tr_y), dtype=np.float64)
    def obj_lgb(preds, _ds):
        p64 = np.ascontiguousarray(preds, dtype=np.float64)
        lib.kd_qsm_gh_f64(
            ctypes.c_int64(nf_tr), co_tr.ctypes.data_as(c64), p64.ctypes.data_as(cd),
            q_mix.ctypes.data_as(cf), w_feed.ctypes.data_as(cf), ctypes.c_double(scale_tr),
            g64.ctypes.data_as(cd), h64.ctypes.data_as(cd), ctypes.c_int(a.threads),
        )
        return g64, h64

    def eval_ho_lgb(preds, _ds):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0)), False

    # =========================================================================
    # 1. LightGBM Exact Hybrid-KD QSM (Full 420 cols, nl=127 + nl=63)
    # =========================================================================
    if (OUT / "val_S1_LGB_KD420_Full.npy").exists() and (OUT / "test_S1_LGB_KD420_Full.npy").exists():
        print("\n=== [1/5] SKIPPING S1_LGB_KD420_Full (already saved on disk — loading for final ENS3!) ===", flush=True)
        lgb_ho = np.load(OUT / "clone48k_S1_LGB_KD420_Full.npy").astype(np.float64)
        lgb_v = np.load(OUT / "val_S1_LGB_KD420_Full.npy").astype(np.float64)
        lgb_t = np.load(OUT / "test_S1_LGB_KD420_Full.npy").astype(np.float64)
    else:
        print("\n=== [1/5] S1_LGB_KD420_Full (nl=127 + nl=63) ===", flush=True)
        dtr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), params={"feature_pre_filter": False}, free_raw_data=False)
        dho = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), reference=dtr, params={"feature_pre_filter": False}, free_raw_data=False)
        lgb_ho = np.zeros(len(ho_y), dtype=np.float64)
        lgb_v = np.zeros(len(vy), dtype=np.float64)
        lgb_t = np.zeros(int(tm.sum()), dtype=np.float64)
        for nl, md, mc, lr, sd in [(127, 10, 250, 0.055, 901), (63, 8, 250, 0.06, 902)]:
            ts = time.time()
            bst = lgb.train(
                dict(objective=obj_lgb, boosting_type="gbdt", feature_pre_filter=False,
                     num_leaves=nl, max_depth=md, min_data_in_leaf=mc, learning_rate=lr,
                     feature_fraction=0.58, bagging_fraction=0.80, bagging_freq=1,
                     lambda_l2=35.0, max_bin=127, num_threads=a.threads, seed=sd, verbose=-1),
                dtr, num_boost_round=1600, valid_sets=[dho], valid_names=["clone"],
                feval=eval_ho_lgb, callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(200)],
            )
            bi = bst.best_iteration
            ph = fc(bst.predict(X_ho, num_iteration=bi), ho_m)
            pv = fc(bst.predict(Xv, num_iteration=bi), vm)
            pt = fc(bst.predict(Xt, num_iteration=bi), tm)
            np.save(OUT / f"clone48k_S1_LGB_KD420_nl{nl}.npy", ph.astype(np.float32))
            np.save(OUT / f"val_S1_LGB_KD420_nl{nl}.npy", pv.astype(np.float32))
            np.save(OUT / f"test_S1_LGB_KD420_nl{nl}.npy", pt.astype(np.float32))
            lgb_ho += 0.5 * ph; lgb_v += 0.5 * pv; lgb_t += 0.5 * pt
            log_scores(f"LGB_KD420_nl{nl}(bi={bi})", ph, ho_y, ho_m, pv, vy, vm, late_v, v60_v, time.time() - ts)
        np.save(OUT / "clone48k_S1_LGB_KD420_Full.npy", lgb_ho.astype(np.float32))
        np.save(OUT / "val_S1_LGB_KD420_Full.npy", lgb_v.astype(np.float32))
        np.save(OUT / "test_S1_LGB_KD420_Full.npy", lgb_t.astype(np.float32))
        del dtr, dho; malloc_trim()

    # =========================================================================
    # 2. XGBoost Depth-Wise Exact Hybrid-KD QSM (Full cols, max_depth=7)
    # =========================================================================
    if (OUT / "val_S1_XGB_KD420_Full.npy").exists() and (OUT / "test_S1_XGB_KD420_Full.npy").exists() and (OUT / "clone48k_S1_XGB_KD420_Full.npy").exists():
        print("\n=== [2/5] SKIPPING S1_XGB_KD420_Full (already saved on disk — loading for final ENS3!) ===", flush=True)
        xh = np.load(OUT / "clone48k_S1_XGB_KD420_Full.npy").astype(np.float64)
        xv = np.load(OUT / "val_S1_XGB_KD420_Full.npy").astype(np.float64)
        xt = np.load(OUT / "test_S1_XGB_KD420_Full.npy").astype(np.float64)
    else:
        print("\n=== [2/5] S1_XGB_KD420_Full (depth=7) ===", flush=True)
        ts = time.time()
        g32 = np.empty(len(tr_y), dtype=np.float32)
        h32 = np.empty(len(tr_y), dtype=np.float32)
        def obj_xgb(preds, _d):
            p32 = np.ascontiguousarray(preds, dtype=np.float32)
            lib.kd_qsm_gh_f32(
                ctypes.c_int64(nf_tr), co_tr.ctypes.data_as(c64), p32.ctypes.data_as(cf),
                q_mix.ctypes.data_as(cf), w_feed.ctypes.data_as(cf), ctypes.c_float(scale_tr),
                g32.ctypes.data_as(cf), h32.ctypes.data_as(cf), ctypes.c_int(a.threads),
            )
            return g32, h32
        # Use QuantileDMatrix (avoids 24GB float32 duplicate CSR copy that caused OOM!)
        dtr_x = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), max_bin=128)
        dho_x = xgb.QuantileDMatrix(X_ho, label=ho_y.astype(np.float32), ref=dtr_x, max_bin=128)
        bst_x = xgb.train(
            dict(tree_method="hist", max_depth=7, min_child_weight=150.0, eta=0.055,
                 subsample=0.80, colsample_bytree=0.55, reg_lambda=40.0, max_bin=128,
                 nthread=a.threads, seed=921, disable_default_eval_metric=1),
            dtr_x, num_boost_round=1500, obj=obj_xgb,
            custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_m > 0))),
            evals=[(dho_x, "clone")], early_stopping_rounds=60, verbose_eval=200,
        )
        bix = bst_x.best_iteration + 1
        xh = fc(bst_x.predict(dho_x, iteration_range=(0, bix)), ho_m)
        xv = fc(bst_x.predict(xgb.DMatrix(Xv), iteration_range=(0, bix)), vm)
        xt = fc(bst_x.predict(xgb.DMatrix(Xt), iteration_range=(0, bix)), tm)
        np.save(OUT / "clone48k_S1_XGB_KD420_Full.npy", xh.astype(np.float32))
        np.save(OUT / "val_S1_XGB_KD420_Full.npy", xv.astype(np.float32))
        np.save(OUT / "test_S1_XGB_KD420_Full.npy", xt.astype(np.float32))
        log_scores(f"XGB_KD420_d7(bi={bix})", xh, ho_y, ho_m, xv, vy, vm, late_v, v60_v, time.time() - ts)
        del dtr_x, dho_x, bst_x, g32, h32; malloc_trim()

    # =========================================================================
    # 3. CatBoost Oblivious-Tree Native Hybrid-KD QuerySoftMax (Full cols!)
    # =========================================================================
    cb_nf = min(120000, nf_tr)
    cb_rows = int(co_tr[cb_nf])
    cb_gid_tr = np.repeat(np.arange(cb_nf, dtype=np.int32), tr_m[:cb_nf])
    cb_gid_ho = np.repeat(np.arange(len(ho_m), dtype=np.int32), ho_m)
    cb_w_tr = np.repeat(w_feed[:cb_nf], tr_m[:cb_nf])
    ho_pos = np.add.reduceat(ho_y.astype(np.float64), np.r_[0, np.cumsum(ho_m[:-1], dtype=np.int64)])
    ho_lbl = np.where(np.repeat(ho_pos > 0, ho_m), ho_y.astype(np.float32) / np.maximum(np.repeat(ho_pos, ho_m), 1.0).astype(np.float32), 0.0)
    ho_w = np.repeat((ho_pos > 0).astype(np.float32), ho_m)

    if (OUT / "val_S1_CB_KD420_Full.npy").exists() and (OUT / "test_S1_CB_KD420_Full.npy").exists() and (OUT / "clone48k_S1_CB_KD420_Full.npy").exists():
        print("\n=== [3/5] SKIPPING S1_CB_KD420_Full (already saved on disk — loading for final ENS3!) ===", flush=True)
        ch = np.load(OUT / "clone48k_S1_CB_KD420_Full.npy").astype(np.float64)
        cv = np.load(OUT / "val_S1_CB_KD420_Full.npy").astype(np.float64)
        ct = np.load(OUT / "test_S1_CB_KD420_Full.npy").astype(np.float64)
    else:
        print("\n=== [3/5] S1_CB_KD420_Full (Oblivious Trees depth=7, Native QuerySoftMax!) ===", flush=True)
        ts = time.time()
        p_tr_cb = Pool(data=X_tr[:cb_rows], label=q_mix[:cb_rows], group_id=cb_gid_tr, weight=cb_w_tr)
        p_ho_cb = Pool(data=X_ho, label=ho_lbl, group_id=cb_gid_ho, weight=ho_w)
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
            iterations=1800, learning_rate=0.065, depth=7, l2_leaf_reg=18.0,
            random_strength=1.0, border_count=128, rsm=0.55,
            thread_count=a.threads, random_seed=931, verbose=200,
        )
        cb.fit(p_tr_cb, eval_set=p_ho_cb, early_stopping_rounds=80, use_best_model=True)
        ch = fc(cb.predict(X_ho), ho_m)
        cv = fc(cb.predict(Xv), vm)
        ct = fc(cb.predict(Xt), tm)
        np.save(OUT / "clone48k_S1_CB_KD420_Full.npy", ch.astype(np.float32))
        np.save(OUT / "val_S1_CB_KD420_Full.npy", cv.astype(np.float32))
        np.save(OUT / "test_S1_CB_KD420_Full.npy", ct.astype(np.float32))
        log_scores(f"CB_KD420_d7(bi={cb.get_best_iteration()})", ch, ho_y, ho_m, cv, vy, vm, late_v, v60_v, time.time() - ts)
        del p_tr_cb, p_ho_cb, cb; malloc_trim()

    # =========================================================================
    # 4 & 5. 100% LAG-PROOF PRIVATE-SHIELD POPLIGHT (LGB + CatBoost!)
    # =========================================================================
    pop_mask = make_poplight_mask(X_tr.shape[1])
    print(f"\n=== [4/5] S1_LGB_KD310_Pop ({int(pop_mask.sum())} lag-proof cols!) ===", flush=True)
    X_tr_p = np.ascontiguousarray(X_tr[:, pop_mask])
    del X_tr; malloc_trim()
    X_ho_p = np.ascontiguousarray(X_ho[:, pop_mask])
    del X_ho; malloc_trim()
    Xv_p = np.ascontiguousarray(Xv[:, pop_mask])
    Xt_p = np.ascontiguousarray(Xt[:, pop_mask])
    del Xv, Xt; malloc_trim()

    ts = time.time()
    dtr_p = lgb.Dataset(X_tr_p, label=tr_y.astype(np.float32), free_raw_data=False)
    dho_p = lgb.Dataset(X_ho_p, label=ho_y.astype(np.float32), reference=dtr_p, free_raw_data=False)
    bst_p = lgb.train(
        dict(objective=obj_lgb, boosting_type="gbdt", num_leaves=127, max_depth=10,
             min_data_in_leaf=250, learning_rate=0.055, feature_fraction=0.62,
             bagging_fraction=0.80, bagging_freq=1, lambda_l2=35.0, max_bin=127,
             num_threads=a.threads, seed=941, verbose=-1),
        dtr_p, num_boost_round=1600, valid_sets=[dho_p], valid_names=["clone"],
        feval=eval_ho_lgb, callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(200)],
    )
    bip = bst_p.best_iteration
    lph = fc(bst_p.predict(X_ho_p, num_iteration=bip), ho_m)
    lpv = fc(bst_p.predict(Xv_p, num_iteration=bip), vm)
    lpt = fc(bst_p.predict(Xt_p, num_iteration=bip), tm)
    np.save(OUT / "clone48k_S1_LGB_KD310_Pop.npy", lph.astype(np.float32))
    np.save(OUT / "val_S1_LGB_KD310_Pop.npy", lpv.astype(np.float32))
    np.save(OUT / "test_S1_LGB_KD310_Pop.npy", lpt.astype(np.float32))
    log_scores(f"LGB_KD310_Pop(bi={bip})", lph, ho_y, ho_m, lpv, vy, vm, late_v, v60_v, time.time() - ts)
    del dtr_p, dho_p, bst_p; malloc_trim()

    print(f"\n=== [5/5] S1_CB_KD310_Pop ({int(pop_mask.sum())} lag-proof cols, Oblivious d7!) ===", flush=True)
    ts = time.time()
    p_tr_cbp = Pool(data=X_tr_p[:cb_rows], label=q_mix[:cb_rows], group_id=cb_gid_tr, weight=cb_w_tr)
    p_ho_cbp = Pool(data=X_ho_p, label=ho_lbl, group_id=cb_gid_ho, weight=ho_w)
    cbp = CatBoostRanker(
        loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
        iterations=1800, learning_rate=0.065, depth=7, l2_leaf_reg=18.0,
        random_strength=1.0, border_count=128, rsm=0.60,
        thread_count=a.threads, random_seed=951, verbose=200,
    )
    cbp.fit(p_tr_cbp, eval_set=p_ho_cbp, early_stopping_rounds=80, use_best_model=True)
    cph = fc(cbp.predict(X_ho_p), ho_m)
    cpv = fc(cbp.predict(Xv_p), vm)
    cpt = fc(cbp.predict(Xt_p), tm)
    np.save(OUT / "clone48k_S1_CB_KD310_Pop.npy", cph.astype(np.float32))
    np.save(OUT / "val_S1_CB_KD310_Pop.npy", cpv.astype(np.float32))
    np.save(OUT / "test_S1_CB_KD310_Pop.npy", cpt.astype(np.float32))
    log_scores(f"CB_KD310_Pop(bi={cbp.get_best_iteration()})", cph, ho_y, ho_m, cpv, vy, vm, late_v, v60_v, time.time() - ts)

    # 3-Paradigm Tree Blend Summary!
    ens_ho = (0.45 * lgb_ho + 0.30 * xh + 0.25 * ch)
    ens_v = (0.45 * lgb_v + 0.30 * xv + 0.25 * cv)
    ens_t = (0.45 * lgb_t + 0.30 * xt + 0.25 * ct)
    np.save(OUT / "clone48k_S1_TREES_KD420_ENS3.npy", ens_ho.astype(np.float32))
    np.save(OUT / "val_S1_TREES_KD420_ENS3.npy", ens_v.astype(np.float32))
    np.save(OUT / "test_S1_TREES_KD420_ENS3.npy", ens_t.astype(np.float32))
    log_scores("S1_TREES_KD420_ENS3", ens_ho, ho_y, ho_m, ens_v, vy, vm, late_v, v60_v, time.time() - t0)
    print(f"\n[DONE Engine 2B in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
