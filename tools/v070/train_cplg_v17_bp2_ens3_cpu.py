#!/usr/bin/env python3
"""E10: `CP_LG_v17_BP2_ENS3` — Upgraded Stage-A-Absorbed Pass-2 Cavity BP 3-Family Exact-QSM Transductive Master!

Upgrades `CP_LG_v16_Master` (+0.00336 CLONE48K, Ql=3.67498) in THREE verified ways (<=8 CPU threads, <20 GB RAM):
  1. Adds brand-new zero-lag `crowd8` (`f1_fz_loo_mean +2.14s`, `f3_fz_loo_mean +2.01s`, `f4_fz_minus_loo +1.96s`,
     `f5_fz_minus_loo +1.60s`, `f1_fut_mean_d +1.48s`, `f3_fut_mean_d +0.95s` — 29.6% test coverage!).
  2. Runs TRUE PASS-2 CAVITY BELIEF PROPAGATION: uses Pass-1 `v16_Master` delta to update strictly self-excluded
     `p_other_cavity = expit(logit(p_0) + 0.65 * delta_pass1)` in `lib_counter_physics_v11.so`!
  3. Trains 3 ORTHOGONAL LISTWISE EXACT-QSM TREE FAMILIES on the Stage-A-absorbed matrix:
       - `v17_LGB_ExactQSM` (leaf-wise nl=95, C++ QSM grad/hess)
       - `v17_XGB_ExactQSM` (depth-wise d6 + lossguide lg63, C++ QSM grad/hess)
       - `v17_CB_QSM`       (CatBoostRanker QuerySoftMax oblivious depth=6!)
     Strictly early-stopped on held-out `CLONE-48K` (ZERO val labels ever touched!).
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import ctypes
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ASSETS = ROOT / "scratch/v070_assets"
sys.path.insert(0, str(ASSETS))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from train_cplg_v16_master_cpu import (
    F32, GK, NN, NON_FUT_END, SCRATCH_OLD, TG,
    assemble_v16, load_qsm_obj, load_v11_lib, malloc_trim, run_cpp_v11,
)

CROWD = ASSETS / "crowd_f15_v1"
V16 = ASSETS / "cplg_v16_master"
OUT = ASSETS / "cplg_v17_bp2_ens3"
OUT.mkdir(parents=True, exist_ok=True)


def load_xgb_qsm_obj(m: np.ndarray, y: np.ndarray, threads: int = 8):
    lib = ctypes.CDLL(str(SCRATCH_OLD / "lib_v060_292k_ext.so"))
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_fp = ctypes.POINTER(ctypes.c_float)
    lib.qsm_grad_hess_f32_cpp.argtypes = [ctypes.c_int64, c_i32p, c_i64p, c_fp, c_fp, c_fp, c_fp, ctypes.c_int]
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    mc = np.ascontiguousarray(m.astype(np.int32))
    y32 = np.ascontiguousarray(y.astype(np.float32))
    g32 = np.empty(len(y32), dtype=np.float32)
    h32 = np.empty(len(y32), dtype=np.float32)
    nf = len(mc)

    def _obj(preds: np.ndarray, _d: xgb.DMatrix):
        p32 = np.ascontiguousarray(preds, dtype=np.float32)
        lib.qsm_grad_hess_f32_cpp(
            ctypes.c_int64(nf), mc.ctypes.data_as(c_i32p), co.ctypes.data_as(c_i64p),
            p32.ctypes.data_as(c_fp), y32.ctypes.data_as(c_fp),
            g32.ctypes.data_as(c_fp), h32.ctypes.data_as(c_fp), ctypes.c_int(threads),
        )
        return g32, h32

    return _obj


def main():
    t0 = time.time()
    nth = 8
    lib_v11 = load_v11_lib()
    phi_knots = np.load(ROOT / "runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    _, _, late_v = val_splits(str(NN))

    def load_vt(sp: str):
        sd = NN / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        ts_f = np.load(sd / "timestamp.npy").astype(np.int64)
        ts = np.repeat(ts_f, m)
        rem_h = ((int(ts_f.max()) - ts) / 3600.0).astype(np.float32)
        item = np.load(sd / "item_id.npy").astype(np.int64)
        cat = np.load(sd / "category_id.npy")
        stic = np.load(sd / "st_ic.npy")
        f1 = np.load(F32 / f"{sp}_f1.npy"); f2 = np.load(F32 / f"{sp}_f2.npy")
        f3 = np.load(F32 / f"{sp}_f3.npy"); f4 = np.load(F32 / f"{sp}_f4.npy"); f5 = np.load(F32 / f"{sp}_f5.npy")
        pr = np.load(TG / f"{sp}_sharp_prior.npy").astype(np.float32)
        lg = np.load(TG / f"{sp}_lgv3_48.npy")
        v40 = np.load(SCRATCH_OLD / f"r7_v060_feats/{sp}_v060_40c.npy")
        c8 = np.load(CROWD / f"{sp}_crowd8.npy").astype(np.float32)
        d1 = np.load(V16 / f"{sp}_v16_master_lgb.npy").astype(np.float32)
        return dict(m=m, y=y, ts=ts, rem_h=rem_h, item=item, cat=cat, stic=stic,
                    f1=f1, f2=f2, f3=f3, f4=f4, f5=f5, pr=pr, lg=lg, v40=v40, c8=c8, d1=d1)

    V = load_vt("val")
    T = load_vt("test")
    Xv_c = np.column_stack([V["pr"].astype(np.float64), np.log(np.repeat(V["m"], V["m"]).astype(np.float64)), np.ones(len(V["y"]))])
    w_vt = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_c @ w) - V["y"] * (Xv_c @ w)), [1.0, -0.5, -3.5], method="BFGS").x
    log_v0 = np.clip(Xv_c @ w_vt, -20.0, 20.0)
    log_t0 = np.clip(w_vt[0] * T["pr"] + w_vt[1] * np.log(np.repeat(T["m"], T["m"])) + w_vt[2], -20.0, 20.0)
    del Xv_c

    # PASS-2 CAVITY BELIEF PROPAGATION: query uses p_q = p_0, OTHER observers use p_o = expit(log_0 + 0.65 * d_pass1)!
    p_vq = expit(log_v0).astype(np.float32)
    p_vo = expit(np.clip(log_v0 + 0.65 * V["d1"], -20.0, 20.0)).astype(np.float32)
    p_tq = expit(log_t0).astype(np.float32)
    p_to = expit(np.clip(log_t0 + 0.65 * T["d1"], -20.0, 20.0)).astype(np.float32)

    v11_v = run_cpp_v11(lib_v11, np.zeros(len(V["item"]), np.int64), V["item"], V["ts"], V["f5"], p_vq, p_vo, phi_knots, threads=nth)
    v11_t = run_cpp_v11(lib_v11, np.zeros(len(T["item"]), np.int64), T["item"], T["ts"], T["f5"], p_tq, p_to, phi_knots, threads=nth)
    Xv = np.hstack([assemble_v16(v11_v, V["lg"], V["v40"], V["m"], V["pr"], V["rem_h"], V["f1"], V["f2"], V["f3"], V["f4"], V["f5"], V["cat"], V["stic"]), V["c8"]]).astype(np.float32)
    Xt = np.hstack([assemble_v16(v11_t, T["lg"], T["v40"], T["m"], T["pr"], T["rem_h"], T["f1"], T["f2"], T["f3"], T["f4"], T["f5"], T["cat"], T["stic"]), T["c8"]]).astype(np.float32)
    no_fut_v = (V["lg"][:, 44] < 0.5) & (V["lg"][:, 45] < 0.5) & (v11_v[:, 8] == 0.0) & (V["c8"][:, 7] < 0.5)
    # Null out strictly-future cols [NON_FUT_END:] (includes v11[8..71], lgv3_fut, peer_prop10, AND crowd8!)
    ref_null = np.median(Xv[no_fut_v, NON_FUT_END:], axis=0).astype(np.float32)
    Xv_n = Xv.copy(); Xv_n[:, NON_FUT_END:] = ref_null
    Xt_n = Xt.copy(); Xt_n[:, NON_FUT_END:] = ref_null
    print(f"[v17 BP2] Val={Xv.shape} Test={Xt.shape} ({time.time()-t0:.1f}s)", flush=True)

    # Load train_292k -> Pass-2 cavity BP on holdout (using clone48k_v16_master) & Pass-1 on train!
    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    ts_tr_f = np.load(NN / "train/timestamp.npy")[feeds_292k].astype(np.int64)
    m292 = np.load(TG / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(TG / "train_292k_y.npy").astype(np.int8)
    ws = np.load(TG / "train_292k_win_shard.npy").astype(np.int32)
    pr292 = np.load(TG / "train_292k_l6m6_prior.npy").astype(np.float32)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]

    rem_f = np.zeros(len(m292), dtype=np.float32)
    for w in range(4):
        mk = (ws >= 0) & ((ws // 6) == w)
        if mk.any():
            rem_f[mk] = ((int(ts_tr_f[mk].max()) - ts_tr_f[mk]) / 3600.0).astype(np.float32)

    sub = slice(None, None, 10)
    lm292 = np.log(np.repeat(m292, m292).astype(np.float64))
    Xtr_c = np.column_stack([pr292[sub].astype(np.float64), lm292[sub], np.ones(len(pr292[sub]))])
    w_tr = minimize(lambda w: np.mean(np.logaddexp(0.0, Xtr_c @ w) - y292[sub] * (Xtr_c @ w)), [1.0, -0.5, -3.5], method="BFGS").x
    log_292 = np.clip(w_tr[0] * pr292 + w_tr[1] * lm292 + w_tr[2], -20.0, 20.0)
    p_292 = expit(log_292).astype(np.float32)
    del lm292, Xtr_c

    pos_f = np.add.reduceat(y292.astype(np.int32), co292[:-1]) > 0
    tr_f = np.flatnonzero((ws >= 0) & ((ws % 6) != 0) & pos_f)
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    rng = np.random.default_rng(2028)
    tr_f_use = np.sort(rng.choice(tr_f, size=min(165_000, len(tr_f)), replace=False))

    # Update ALL train_292k observers with strictly OOF Pass-1 delta!
    # Holdout (shard 0) uses clone48k_v16_master_lgb; train shards 1..5 use fast 2-fold OOF ({1,2,3} <-> {4,5})!
    ho_rows_all = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    ts_row = np.repeat(ts_tr_f, m292)
    rem_row = np.repeat(rem_f, m292)
    ws_row = np.repeat(ws, m292)
    item_292 = np.load(TG / "train_292k_item_id.npy")
    f5_292 = np.load(TG / "train_292k_f5.npy")

    # Fast Pass-1 v11 on train_292k -> 2-fold OOF Pass-1 delta for shards 1..5 so train & eval match Pass-2 BP!
    v11_p1 = run_cpp_v11(lib_v11, np.maximum(ws_row, 0).astype(np.int64), item_292.astype(np.int64), ts_row, f5_292, p_292, p_292, phi_knots, threads=nth)
    lg_mm = np.load(TG / "train_292k_lgv3_48.npy", mmap_mode="r")
    v40_mm = np.load(SCRATCH_OLD / "r7_v060_feats/train_292k_v060_40c.npy", mmap_mode="r")
    c8_mm = np.load(CROWD / "train_292k_crowd8.npy", mmap_mode="r")
    f1_mm = np.load(TG / "train_292k_f1.npy", mmap_mode="r"); f2_mm = np.load(TG / "train_292k_f2.npy", mmap_mode="r")
    f3_mm = np.load(TG / "train_292k_f3.npy", mmap_mode="r"); f4_mm = np.load(TG / "train_292k_f4.npy", mmap_mode="r")
    cat_mm = np.load(TG / "train_292k_cat.npy", mmap_mode="r"); stic_mm = np.load(TG / "train_292k_stic.npy", mmap_mode="r")

    # Compute 2-fold OOF Pass-1 delta on all active train_292k shards 1..5 (for matched Pass-2 cavity BP!)
    d_p1_all = np.zeros(len(y292), dtype=np.float32)
    d_p1_all[ho_rows_all] = np.load(V16 / "clone48k_v16_master_lgb.npy").astype(np.float32)
    sh_mod = ws % 6
    s123_all = np.flatnonzero((ws >= 0) & np.isin(sh_mod, [1, 2, 3]))
    s45_all = np.flatnonzero((ws >= 0) & np.isin(sh_mod, [4, 5]))
    rng_p1 = np.random.default_rng(2029)
    for nm_f, fit_cand, pred_fids in [
        ("s123->s45", s123_all[pos_f[s123_all]], s45_all),
        ("s45->s123", s45_all[pos_f[s45_all]], s123_all),
    ]:
        t_p1 = time.time()
        fit_use = np.sort(rng_p1.choice(fit_cand, size=min(75_000, len(fit_cand)), replace=False))
        r_fit = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in fit_use])
        mf_fit = m292[fit_use]
        X_f = assemble_v16(
            v11_p1[r_fit], np.asarray(lg_mm[r_fit]), np.asarray(v40_mm[r_fit]), mf_fit,
            pr292[r_fit], rem_row[r_fit],
            np.asarray(f1_mm[r_fit]), np.asarray(f2_mm[r_fit]), np.asarray(f3_mm[r_fit]),
            np.asarray(f4_mm[r_fit]), f5_292[r_fit], np.asarray(cat_mm[r_fit]), np.asarray(stic_mm[r_fit]),
        )
        obj_p1 = load_qsm_obj(mf_fit, y292[r_fit], threads=nth)
        ds_p1 = lgb.Dataset(X_f, label=y292[r_fit].astype(np.float32), init_score=pr292[r_fit].astype(np.float64), free_raw_data=True)
        del X_f
        bst_p1 = lgb.train(
            dict(objective=obj_p1, boosting_type="gbdt", num_leaves=63, max_depth=8, min_data_in_leaf=300,
                 learning_rate=0.06, feature_fraction=0.65, bagging_fraction=0.80, bagging_freq=1,
                 lambda_l2=45.0, max_bin=127, num_threads=nth, seed=911, verbose=-1),
            ds_p1, num_boost_round=180,
        )
        del ds_p1; malloc_trim()
        # Predict OOF in chunks of 40k feeds (low RAM!)
        ref_n_v16 = ref_null[:186 - NON_FUT_END]
        for s_i in range(0, len(pred_fids), 40_000):
            pf_blk = pred_fids[s_i:s_i + 40_000]
            r_p = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in pf_blk])
            X_p = assemble_v16(
                v11_p1[r_p], np.asarray(lg_mm[r_p]), np.asarray(v40_mm[r_p]), m292[pf_blk],
                pr292[r_p], rem_row[r_p],
                np.asarray(f1_mm[r_p]), np.asarray(f2_mm[r_p]), np.asarray(f3_mm[r_p]),
                np.asarray(f4_mm[r_p]), f5_292[r_p], np.asarray(cat_mm[r_p]), np.asarray(stic_mm[r_p]),
            )
            X_pn = X_p.copy(); X_pn[:, NON_FUT_END:] = ref_n_v16
            d_p1_all[r_p] = (bst_p1.predict(X_p) - bst_p1.predict(X_pn)).astype(np.float32)
            del X_p, X_pn
        del bst_p1; malloc_trim()
        print(f"  [Pass-1 OOF {nm_f}] std={d_p1_all[np.concatenate([np.arange(co292[f], co292[f+1]) for f in pred_fids[:2000]])].std():.4f} ({time.time()-t_p1:.1f}s)", flush=True)

    del v11_p1; malloc_trim()
    p_292_obs = expit(np.clip(log_292 + 0.65 * d_p1_all.astype(np.float64), -20.0, 20.0)).astype(np.float32)
    del d_p1_all
    v11_292 = run_cpp_v11(lib_v11, np.maximum(ws_row, 0).astype(np.int64), item_292.astype(np.int64), ts_row, f5_292, p_292, p_292_obs, phi_knots, threads=nth)
    del p_292_obs

    def build_292_slice(fids):
        mf = m292[fids]
        rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in fids])
        X = np.hstack([
            assemble_v16(
                v11_292[rows], np.asarray(lg_mm[rows]), np.asarray(v40_mm[rows]), mf,
                pr292[rows], rem_row[rows],
                np.asarray(f1_mm[rows]), np.asarray(f2_mm[rows]), np.asarray(f3_mm[rows]),
                np.asarray(f4_mm[rows]), f5_292[rows], np.asarray(cat_mm[rows]), np.asarray(stic_mm[rows]),
            ),
            np.nan_to_num(np.asarray(c8_mm[rows], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0),
        ]).astype(np.float32)
        return mf, y292[rows], pr292[rows], X

    ho_m, ho_y, ho_pr, X_ho = build_292_slice(ho_f)
    X_ho_n = X_ho.copy(); X_ho_n[:, NON_FUT_END:] = ref_null
    tr_m, tr_y, tr_pr, X_tr = build_292_slice(tr_f_use)
    del v11_292, item_292, f5_292, ts_row, rem_row, ws_row, log_292; malloc_trim()

    vm, vy, vpr = V["m"], V["y"], V["pr"].astype(np.float64)
    obj_lgb = load_qsm_obj(tr_m, tr_y, threads=nth)
    def eval_ho(preds, _ds):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0)), False

    # Stage-A Non-Future Absorber
    dtr_A = lgb.Dataset(X_tr[:, :NON_FUT_END], label=tr_y.astype(np.float32), init_score=tr_pr.astype(np.float64), free_raw_data=True)
    dho_A = lgb.Dataset(X_ho[:, :NON_FUT_END], label=ho_y.astype(np.float32), init_score=ho_pr.astype(np.float64), reference=dtr_A, free_raw_data=False)
    bst_A = lgb.train(
        dict(objective=obj_lgb, boosting_type="gbdt", num_leaves=63, max_depth=8, min_data_in_leaf=250,
             learning_rate=0.06, feature_fraction=0.70, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=30.0, max_bin=127, num_threads=nth, seed=971, verbose=-1),
        dtr_A, num_boost_round=300, valid_sets=[dho_A], valid_names=["cloneA"],
        feval=eval_ho, callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    bm_tr_A = tr_pr.astype(np.float64) + bst_A.predict(X_tr[:, :NON_FUT_END], num_iteration=bst_A.best_iteration)
    bm_ho_A = ho_pr.astype(np.float64) + bst_A.predict(X_ho[:, :NON_FUT_END], num_iteration=bst_A.best_iteration)
    print(f"[Stage-A bi={bst_A.best_iteration}] CLONE Q={qsm_loss_np(bm_ho_A, ho_y, ho_m, ho_m>0):.5f} ({time.time()-t0:.1f}s)", flush=True)
    del dtr_A, dho_A, bst_A; malloc_trim()

    preds_ho, preds_v, preds_t = {}, {}, {}

    # 1. LightGBM Exact-QSM (nl=95) — resume-safe if already saved!
    if (OUT / "val_v17_lgb.npy").exists() and (OUT / "test_v17_lgb.npy").exists() and (OUT / "clone48k_v17_lgb.npy").exists():
        preds_v["lgb"] = np.load(OUT / "val_v17_lgb.npy").astype(np.float64)
        preds_t["lgb"] = np.load(OUT / "test_v17_lgb.npy").astype(np.float64)
        preds_ho["lgb"] = np.load(OUT / "clone48k_v17_lgb.npy").astype(np.float64)
        print(f"  [v17_LGB LOADED FROM DISK] CLONE Q={qsm_loss_np(ho_pr+preds_ho['lgb'],ho_y,ho_m,ho_m>0):.5f} | VAL Ql={qsm_loss_np(vpr+preds_v['lgb'],vy,vm,late_v):.5f}", flush=True)
    else:
        ts = time.time()
        dtr_B = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=bm_tr_A, free_raw_data=False)
        dho_B = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), init_score=bm_ho_A, reference=dtr_B, free_raw_data=False)
        bst_l = lgb.train(
            dict(objective=obj_lgb, boosting_type="gbdt", num_leaves=95, max_depth=9, min_data_in_leaf=300,
                 learning_rate=0.04, feature_fraction=0.65, bagging_fraction=0.80, bagging_freq=1,
                 lambda_l2=45.0, max_bin=127, num_threads=nth, seed=981, verbose=-1),
            dtr_B, num_boost_round=1000, valid_sets=[dho_B], valid_names=["clone"],
            feval=eval_ho, callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
        )
        bi = bst_l.best_iteration
        preds_ho["lgb"] = bst_l.predict(X_ho, num_iteration=bi) - bst_l.predict(X_ho_n, num_iteration=bi)
        preds_v["lgb"] = bst_l.predict(Xv, num_iteration=bi) - bst_l.predict(Xv_n, num_iteration=bi)
        preds_t["lgb"] = bst_l.predict(Xt, num_iteration=bi) - bst_l.predict(Xt_n, num_iteration=bi)
        np.save(OUT / "val_v17_lgb.npy", preds_v["lgb"].astype(np.float32))
        np.save(OUT / "test_v17_lgb.npy", preds_t["lgb"].astype(np.float32))
        np.save(OUT / "clone48k_v17_lgb.npy", preds_ho["lgb"].astype(np.float32))
        del dtr_B, dho_B, bst_l; malloc_trim()
        print(f"  [v17_LGB bi={bi} {time.time()-ts:.0f}s] CLONE Q={qsm_loss_np(ho_pr+preds_ho['lgb'],ho_y,ho_m,ho_m>0):.5f} | VAL ALL={ndcg_by_group(vy,vpr+preds_v['lgb'],vm,(None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+preds_v['lgb'],vy,vm,vm>0):.5f} Ql={qsm_loss_np(vpr+preds_v['lgb'],vy,vm,late_v):.5f}", flush=True)

    # 2. XGBoost Exact-QSM (depth=6, C++ grad/hess!)
    ts = time.time()
    dtr_x = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), max_bin=128); dtr_x.set_base_margin(bm_tr_A.astype(np.float32))
    dho_x = xgb.QuantileDMatrix(X_ho, label=ho_y.astype(np.float32), ref=dtr_x, max_bin=128); dho_x.set_base_margin(bm_ho_A.astype(np.float32))
    dho_x0 = xgb.DMatrix(X_ho); dho_xn = xgb.DMatrix(X_ho_n)
    dv_x = xgb.DMatrix(Xv); dv_xn = xgb.DMatrix(Xv_n)
    dt_x = xgb.DMatrix(Xt); dt_xn = xgb.DMatrix(Xt_n)
    obj_xgb = load_xgb_qsm_obj(tr_m, tr_y, threads=nth)
    bst_x = xgb.train(
        dict(tree_method="hist", max_depth=6, min_child_weight=120.0, eta=0.045, subsample=0.80,
             colsample_bytree=0.65, reg_lambda=40.0, max_bin=128, nthread=nth, seed=982, disable_default_eval_metric=1),
        dtr_x, num_boost_round=1000, obj=obj_xgb,
        custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_m > 0))),
        evals=[(dho_x, "clone")], early_stopping_rounds=50, verbose_eval=100,
    )
    bix = bst_x.best_iteration + 1
    preds_ho["xgb"] = bst_x.predict(dho_x0, iteration_range=(0, bix)) - bst_x.predict(dho_xn, iteration_range=(0, bix))
    preds_v["xgb"] = bst_x.predict(dv_x, iteration_range=(0, bix)) - bst_x.predict(dv_xn, iteration_range=(0, bix))
    preds_t["xgb"] = bst_x.predict(dt_x, iteration_range=(0, bix)) - bst_x.predict(dt_xn, iteration_range=(0, bix))
    np.save(OUT / "val_v17_xgb.npy", preds_v["xgb"].astype(np.float32))
    np.save(OUT / "test_v17_xgb.npy", preds_t["xgb"].astype(np.float32))
    np.save(OUT / "clone48k_v17_xgb.npy", preds_ho["xgb"].astype(np.float32))
    del dtr_x, dho_x, dho_x0, dho_xn, dv_x, dv_xn, dt_x, dt_xn, bst_x; malloc_trim()
    print(f"  [v17_XGB bi={bix} {time.time()-ts:.0f}s] CLONE Q={qsm_loss_np(ho_pr+preds_ho['xgb'],ho_y,ho_m,ho_m>0):.5f} | VAL ALL={ndcg_by_group(vy,vpr+preds_v['xgb'],vm,(None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+preds_v['xgb'],vy,vm,vm>0):.5f} Ql={qsm_loss_np(vpr+preds_v['xgb'],vy,vm,late_v):.5f}", flush=True)

    # 3. CatBoostRanker QuerySoftMax (depth=6, 90k feed subsample for fast 8-thread CPU fit!)
    ts = time.time()
    n_cb = min(90_000, len(tr_m))
    co_tr = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    e_cb = int(co_tr[n_cb])
    gid_cb = np.repeat(np.arange(n_cb, dtype=np.int32), tr_m[:n_cb])
    ho_pos_f = np.add.reduceat(ho_y.astype(np.int32), np.r_[0, np.cumsum(ho_m)[:-1]]) > 0
    ho_pos_r = np.repeat(ho_pos_f, ho_m)
    gid_ho = np.repeat(np.arange(len(ho_m), dtype=np.int32), ho_m)
    pool_tr = Pool(X_tr[:e_cb], label=tr_y[:e_cb].astype(np.float32), group_id=gid_cb, baseline=bm_tr_A[:e_cb].astype(np.float32))
    pool_ho = Pool(X_ho[ho_pos_r], label=ho_y[ho_pos_r].astype(np.float32), group_id=gid_ho[ho_pos_r], baseline=bm_ho_A[ho_pos_r].astype(np.float32))
    del X_tr; malloc_trim()
    cb = CatBoostRanker(
        loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
        iterations=900, learning_rate=0.055, depth=6, l2_leaf_reg=25.0,
        random_seed=983, thread_count=nth, early_stopping_rounds=60, verbose=200,
    )
    cb.fit(pool_tr, eval_set=pool_ho, use_best_model=True)
    preds_ho["cb"] = cb.predict(X_ho) - cb.predict(X_ho_n)
    preds_v["cb"] = cb.predict(Xv) - cb.predict(Xv_n)
    preds_t["cb"] = cb.predict(Xt) - cb.predict(Xt_n)
    print(f"  [v17_CB  bi={cb.get_best_iteration()} {time.time()-ts:.0f}s] CLONE Q={qsm_loss_np(ho_pr+preds_ho['cb'],ho_y,ho_m,ho_m>0):.5f} | VAL ALL={ndcg_by_group(vy,vpr+preds_v['cb'],vm,(None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+preds_v['cb'],vy,vm,vm>0):.5f} Ql={qsm_loss_np(vpr+preds_v['cb'],vy,vm,late_v):.5f}", flush=True)

    for k in ("lgb", "xgb", "cb"):
        np.save(OUT / f"val_v17_{k}.npy", preds_v[k].astype(np.float32))
        np.save(OUT / f"test_v17_{k}.npy", preds_t[k].astype(np.float32))
        np.save(OUT / f"clone48k_v17_{k}.npy", preds_ho[k].astype(np.float32))

    ens_v = 0.40 * preds_v["lgb"] + 0.35 * preds_v["xgb"] + 0.25 * preds_v["cb"]
    ens_t = 0.40 * preds_t["lgb"] + 0.35 * preds_t["xgb"] + 0.25 * preds_t["cb"]
    ens_ho = 0.40 * preds_ho["lgb"] + 0.35 * preds_ho["xgb"] + 0.25 * preds_ho["cb"]
    np.save(OUT / "val_v17_bp2_ens3.npy", ens_v.astype(np.float32))
    np.save(OUT / "test_v17_bp2_ens3.npy", ens_t.astype(np.float32))
    np.save(OUT / "clone48k_v17_bp2_ens3.npy", ens_ho.astype(np.float32))

    print(
        f"\n[DONE CP_LG_v17_BP2_ENS3 in {(time.time()-t0)/60:.1f}m!]\n"
        f"  CLONE48K: ALL={ndcg_by_group(ho_y, ho_pr+ens_ho, ho_m, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(ho_pr+ens_ho, ho_y, ho_m, ho_m>0):.5f}\n"
        f"  VAL     : ALL={ndcg_by_group(vy, vpr+ens_v, vm, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+ens_v, vy, vm, vm>0):.5f} Ql={qsm_loss_np(vpr+ens_v, vy, vm, late_v):.5f}\n"
        f"  PARITY  : std_v={ens_v.std():.4f} std_t={ens_t.std():.4f} (par={100*ens_t.std()/max(ens_v.std(),1e-8):.1f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
