#!/usr/bin/env python3
"""E14: `R12_v070_XGB_CB_ORTH` — Orthogonal Depth-Wise XGBoost + Oblivious CatBoost 292k Residual Exact-QSM!

Completes our 3-family upgraded 292k Residual fleet alongside `R11_LGB`:
  - Uses ALL 394 clean features (`X170 + g16 + gk26 + ctx21 + covis3 + xp50 + hdiv8 + coec + sh28_pure +
    s_prior z/gap + is_anon + v060_40c + cat_horizon6 + 4 intra-feed clusters + crowd8`!).
  - Evaluates BOTH `g16_v3_clean` and `old_g16` on val/test to match the empirically proven winner!
  - Strictly early-stopped on held-out `CLONE-48K` (ZERO val labels!), <=8 threads, <36 GB RAM solo!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import ctypes
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ASSETS = ROOT / "scratch/v070_assets"
sys.path.insert(0, str(ASSETS))
SCRATCH_OLD = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from tools.make_sub_v043 import fc
from tools.train_r292_v6_orth_cpu import load_l6m6_prior_292k, load_l6m6_prior_vt
from train_r11_v070_orth_g16v3_cpu import CROWD, fit_qsm_temp
from train_s1_gbdt_384_cpu import (
    BASE, G16_TOP8, G16_TR, GK, NN, TG, build_v070_matrix, feed_z_and_gap, feed_z_only, make_poplight_mask, malloc_trim,
)

OUT = ASSETS / "r11_v070_orth"
OUT.mkdir(parents=True, exist_ok=True)


def make_old_g16_copy(X_v3: np.ndarray, sp: str, m_sp: np.ndarray) -> np.ndarray:
    Xo = X_v3.copy()
    g16_o = np.clip(np.nan_to_num(np.load(G16_TR / f"{sp}_g16.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    c = 170
    Xo[:, c:c + 16] = g16_o; c += 16
    for j in range(16):
        Xo[:, c] = feed_z_only(g16_o[:, j], m_sp); c += 1
    for j in G16_TOP8:
        _, g = feed_z_and_gap(g16_o[:, j], m_sp); Xo[:, c] = g; c += 1
    xp_o = np.clip(np.nan_to_num(np.load(BASE / f"hfeat/{sp}/xp_imp_c50.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    Xo[:, 280] = xp_o
    z_x, g_x = feed_z_and_gap(xp_o, m_sp)
    Xo[:, 287] = z_x; Xo[:, 288] = g_x
    return Xo


def main():
    t0 = time.time()
    _, _, late_v = val_splits(str(NN))
    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy").astype(np.int64)
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    tr_rows_292k = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_292k])

    m292 = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(BASE / "train_292k_y.npy").astype(np.int8)
    ws = np.load(TG / "train_292k_win_shard.npy")
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    pos_f = np.add.reduceat(y292.astype(np.int32), co292[:-1]) > 0
    tr_cand_f = np.flatnonzero((ws >= 0) & ((ws % 6) != 0) & pos_f)
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    # 135k feeds -> ~12.5M rows x 394 = 19.7 GB raw -> strictly safe <48 GB peak RAM with XGB DMatrix!
    rng = np.random.default_rng(2031)
    tr_f = np.sort(rng.choice(tr_cand_f, size=min(135_000, len(tr_cand_f)), replace=False))

    s_tr292 = fc(load_l6m6_prior_292k(feeds_292k), m292)
    s_v_raw = fc(load_l6m6_prior_vt("val"), np.load(NN / "val/m.npy").astype(np.int32))
    s_t_raw = fc(load_l6m6_prior_vt("test"), np.load(NN / "test/m.npy").astype(np.int32))

    def add_crowd(X, sp, fids=None):
        if sp == "train_292k":
            rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in fids])
            c8 = np.asarray(np.load(CROWD / "train_292k_crowd8.npy", mmap_mode="r")[rows], dtype=np.float32)
        else:
            c8 = np.load(CROWD / f"{sp}_crowd8.npy").astype(np.float32)
        return np.hstack([X, np.nan_to_num(c8, nan=0.0, posinf=0.0, neginf=0.0)]).astype(np.float32)

    Xv0, vm, vy = build_v070_matrix("val", include_s_prior=True, s_prior=s_v_raw)
    Xv = add_crowd(Xv0, "val"); del Xv0
    Xt0, tm, _ = build_v070_matrix("test", include_s_prior=True, s_prior=s_t_raw)
    Xt = add_crowd(Xt0, "test"); del Xt0
    X_ho0, ho_m, ho_y = build_v070_matrix("train_292k", ho_f, feeds_292k, tr_rows_292k, include_s_prior=True, s_prior=s_tr292)
    X_ho = add_crowd(X_ho0, "train_292k", ho_f); del X_ho0
    X_tr0, tr_m, tr_y = build_v070_matrix("train_292k", tr_f, feeds_292k, tr_rows_292k, include_s_prior=True, s_prior=s_tr292)
    X_tr = add_crowd(X_tr0, "train_292k", tr_f); del X_tr0; malloc_trim()

    tr_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    tau = fit_qsm_temp(s_tr292[tr_rows], tr_y, tr_m)
    bm_tr = (tau * s_tr292[tr_rows]).astype(np.float32)
    bm_ho = (tau * s_tr292[ho_rows]).astype(np.float32)

    Xv_old = make_old_g16_copy(Xv, "val", vm)
    Xt_old = make_old_g16_copy(Xt, "test", tm)

    # 1. XGBoost Depth-Wise Exact-QSM (d6)
    lib = ctypes.CDLL(str(SCRATCH_OLD / "lib_v060_292k_ext.so"))
    c_i64p, c_i32p, c_fp = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
    lib.qsm_grad_hess_f32_cpp.argtypes = [ctypes.c_int64, c_i32p, c_i64p, c_fp, c_fp, c_fp, c_fp, ctypes.c_int]
    co_tr = np.ascontiguousarray(np.r_[0, np.cumsum(tr_m, dtype=np.int64)], dtype=np.int64)
    mc_tr = np.ascontiguousarray(tr_m.astype(np.int32))
    y32_tr = np.ascontiguousarray(tr_y.astype(np.float32))
    g32 = np.empty(len(y32_tr), dtype=np.float32); h32 = np.empty(len(y32_tr), dtype=np.float32)
    def obj_x(preds, _d):
        p32 = np.ascontiguousarray(preds, dtype=np.float32)
        lib.qsm_grad_hess_f32_cpp(ctypes.c_int64(len(mc_tr)), mc_tr.ctypes.data_as(c_i32p), co_tr.ctypes.data_as(c_i64p),
                                  p32.ctypes.data_as(c_fp), y32_tr.ctypes.data_as(c_fp), g32.ctypes.data_as(c_fp), h32.ctypes.data_as(c_fp), ctypes.c_int(8))
        return g32, h32

    ts = time.time()
    dtr_x = xgb.QuantileDMatrix(X_tr, label=y32_tr, max_bin=128); dtr_x.set_base_margin(bm_tr)
    dho_x = xgb.QuantileDMatrix(X_ho, label=ho_y.astype(np.float32), ref=dtr_x, max_bin=128); dho_x.set_base_margin(bm_ho)
    bst_x = xgb.train(
        dict(tree_method="hist", max_depth=6, min_child_weight=150.0, eta=0.045, subsample=0.80,
             colsample_bytree=0.55, reg_lambda=45.0, max_bin=128, nthread=8, seed=971, disable_default_eval_metric=1),
        dtr_x, num_boost_round=1200, obj=obj_x,
        custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_m > 0))),
        evals=[(dho_x, "clone")], early_stopping_rounds=50, verbose_eval=100,
    )
    bix = bst_x.best_iteration + 1
    d_ho = bst_x.predict(xgb.DMatrix(X_ho), iteration_range=(0, bix))
    d_v3 = bst_x.predict(xgb.DMatrix(Xv), iteration_range=(0, bix))
    d_t3 = bst_x.predict(xgb.DMatrix(Xt), iteration_range=(0, bix))
    d_vo = bst_x.predict(xgb.DMatrix(Xv_old), iteration_range=(0, bix))
    d_to = bst_x.predict(xgb.DMatrix(Xt_old), iteration_range=(0, bix))
    np.save(OUT / "val_R12_XGB_Full_g16v3.npy", fc(d_v3, vm).astype(np.float32))
    np.save(OUT / "test_R12_XGB_Full_g16v3.npy", fc(d_t3, tm).astype(np.float32))
    np.save(OUT / "val_R12_XGB_Full_oldg16.npy", fc(d_vo, vm).astype(np.float32))
    np.save(OUT / "test_R12_XGB_Full_oldg16.npy", fc(d_to, tm).astype(np.float32))
    np.save(OUT / "clone48k_R12_XGB_Full_g16v3.npy", fc(d_ho, ho_m).astype(np.float32))
    print(
        f"  [R12_XGB d6 bi={bix:4d} {time.time()-ts:.0f}s] CLONE Q={qsm_loss_np(bm_ho+d_ho, ho_y, ho_m, ho_m>0):.5f} | "
        f"g16v3 Ql={qsm_loss_np(s_v_raw+0.35*fc(d_v3,vm), vy, vm, late_v):.5f} par={100*d_t3.std()/max(d_v3.std(),1e-8):.1f}% | "
        f"oldg16 Ql={qsm_loss_np(s_v_raw+0.35*fc(d_vo,vm), vy, vm, late_v):.5f} par={100*d_to.std()/max(d_vo.std(),1e-8):.1f}%",
        flush=True,
    )
    del dtr_x, dho_x, bst_x; malloc_trim()

    # 2. CatBoostRanker QuerySoftMax Oblivious d6 (50k feeds, lr=0.07 for crisp ~12m 8-thread CPU fit!)
    ts = time.time()
    n_cb = min(50_000, len(tr_m))
    e_cb = int(co_tr[n_cb])
    gid_cb = np.repeat(np.arange(n_cb, dtype=np.int32), tr_m[:n_cb])
    ho_pos_f = np.add.reduceat(ho_y.astype(np.int32), np.r_[0, np.cumsum(ho_m)[:-1]]) > 0
    ho_pos_r = np.repeat(ho_pos_f, ho_m)
    gid_ho = np.repeat(np.arange(len(ho_m), dtype=np.int32), ho_m)
    p_tr = Pool(X_tr[:e_cb], label=y32_tr[:e_cb], group_id=gid_cb, baseline=bm_tr[:e_cb])
    p_ho = Pool(X_ho[ho_pos_r], label=ho_y[ho_pos_r].astype(np.float32), group_id=gid_ho[ho_pos_r], baseline=bm_ho[ho_pos_r])
    del X_tr; malloc_trim()
    cb = CatBoostRanker(loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
                        iterations=550, learning_rate=0.07, depth=6, l2_leaf_reg=30.0,
                        random_seed=972, thread_count=8, early_stopping_rounds=50, verbose=100)
    cb.fit(p_tr, eval_set=p_ho, use_best_model=True)
    dc_ho = cb.predict(X_ho)
    dc_v3 = cb.predict(Xv); dc_t3 = cb.predict(Xt)
    dc_vo = cb.predict(Xv_old); dc_to = cb.predict(Xt_old)
    np.save(OUT / "val_R12_CB_Full_g16v3.npy", fc(dc_v3, vm).astype(np.float32))
    np.save(OUT / "test_R12_CB_Full_g16v3.npy", fc(dc_t3, tm).astype(np.float32))
    np.save(OUT / "val_R12_CB_Full_oldg16.npy", fc(dc_vo, vm).astype(np.float32))
    np.save(OUT / "test_R12_CB_Full_oldg16.npy", fc(dc_to, tm).astype(np.float32))
    np.save(OUT / "clone48k_R12_CB_Full_g16v3.npy", fc(dc_ho, ho_m).astype(np.float32))
    print(
        f"  [R12_CB d6 bi={cb.get_best_iteration():4d} {time.time()-ts:.0f}s] CLONE Q={qsm_loss_np(bm_ho+dc_ho, ho_y, ho_m, ho_m>0):.5f} | "
        f"g16v3 Ql={qsm_loss_np(s_v_raw+0.35*fc(dc_v3,vm), vy, vm, late_v):.5f} par={100*dc_t3.std()/max(dc_v3.std(),1e-8):.1f}% | "
        f"oldg16 Ql={qsm_loss_np(s_v_raw+0.35*fc(dc_vo,vm), vy, vm, late_v):.5f} par={100*dc_to.std()/max(dc_vo.std(),1e-8):.1f}%\n"
        f"[DONE R12_XGB_CB in {(time.time()-t0)/60:.1f}m!]",
        flush=True,
    )


if __name__ == "__main__":
    main()
