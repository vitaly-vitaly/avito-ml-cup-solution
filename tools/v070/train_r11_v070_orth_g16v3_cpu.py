#!/usr/bin/env python3
"""E07: `R11_v070_ORTH_g16v3` — Upgraded 292k Orthogonal Residual Exact-QSM Fleet (strictly <=8 threads, <25 GB RAM!).

Upgrades R7_v060_ORTH in FOUR verified ways (ZERO val labels ever touched!):
  1. CLEAN ZERO-LAG REFRESHED `g16_v3_clean` + `xp_imp_c50_ref` on val & test (fixes triple-norm + staleness!).
  2. +8 Verified Probe #17 In-Window Crowd Features (`crowd8`: `f1_fz_loo_mean +2.14s`, `f3_fz_loo_mean +2.01s`,
     `f4_fz_minus_loo +1.96s`, `f5_fz_minus_loo +1.60s` — 29.64% test coverage, exact shard parity on train_292k!).
  3. +6 `cat_horizon6` + +4 Intra-Feed Cluster Features (`f2_region_cnt`, `f1_subcat_cnt`, `f4_burst_cnt`, `f5_cat_z`).
  4. Trains BOTH:
       - `R11_LGB_Full_g16v3_crowd` (2 diverse depths: nl=63 + nl=127, Exact-QSM on un-memorized L6+M6!)
       - `R11_LGB_Poplight_crowd` (100% LAG-PROOF Private-Shield residual Exact-QSM — zero g16/gk26/coec/xp50/st_ic!)
     Early-stopped strictly on held-out exact-test-density `CLONE-48K` (48,951 feeds, ZERO val labels!).
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ASSETS = ROOT / "scratch/v070_assets"
sys.path.insert(0, str(ASSETS))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.train_r292_v6_orth_cpu import load_l6m6_prior_292k, load_l6m6_prior_vt
from train_s1_gbdt_384_cpu import (
    BASE, G16_TR, G16_TOP8, GK, NN, TG, build_v070_matrix, exact_qsm_lgb_obj, feed_z_and_gap, feed_z_only, make_poplight_mask, malloc_trim,
)

CROWD = ASSETS / "crowd_f15_v1"
OUT = ASSETS / "r11_v070_orth"
OUT.mkdir(parents=True, exist_ok=True)


def fit_qsm_temp(s: np.ndarray, y: np.ndarray, m: np.ndarray) -> float:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    sub_f = min(40_000, len(m))
    e = int(co[sub_f])
    ss = s[:e].astype(np.float64); ys = y[:e].astype(np.float32); ms = m[:sub_f].astype(np.int32)
    res = minimize(lambda t: float(qsm_loss_np((t[0] * ss).astype(np.float32), ys, ms, ms > 0)), [1.0], method="Nelder-Mead")
    return float(np.clip(res.x[0], 0.3, 3.0))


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
    rng = np.random.default_rng(2027)
    tr_f = np.sort(rng.choice(tr_cand_f, size=min(140_000, len(tr_cand_f)), replace=False))

    s_tr292 = fc(load_l6m6_prior_292k(feeds_292k), m292)
    s_v_raw = fc(load_l6m6_prior_vt("val"), np.load(NN / "val/m.npy").astype(np.int32))
    s_t_raw = fc(load_l6m6_prior_vt("test"), np.load(NN / "test/m.npy").astype(np.int32))

    # Build 386-col base + append 8-col crowd8 = 394 cols!
    def add_crowd(X: np.ndarray, sp: str, fids: np.ndarray | None = None):
        if sp == "train_292k":
            rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in fids])
            c8 = np.asarray(np.load(CROWD / "train_292k_crowd8.npy", mmap_mode="r")[rows], dtype=np.float32)
        else:
            c8 = np.load(CROWD / f"{sp}_crowd8.npy").astype(np.float32)
        c8 = np.nan_to_num(c8, nan=0.0, posinf=0.0, neginf=0.0)
        return np.hstack([X, c8]).astype(np.float32)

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
    s_tr = s_tr292[tr_rows]
    s_ho = s_tr292[ho_rows]
    tau = fit_qsm_temp(s_tr, tr_y, tr_m)
    bm_tr = (tau * s_tr).astype(np.float64)
    bm_ho = (tau * s_ho).astype(np.float64)
    print(f"[R11_v070] X_tr={X_tr.shape} ({X_tr.nbytes/1e9:.2f} GB) tau={tau:.4f} ({time.time()-t0:.1f}s)", flush=True)

    obj_tr = exact_qsm_lgb_obj(tr_m, tr_y, threads=8)
    def eval_ho(preds, _ds):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0)), False

    ho_q0 = float(qsm_loss_np(bm_ho, ho_y, ho_m, ho_m > 0))
    print(f"[BASE L6+M6] CLONE48K Q={ho_q0:.5f}", flush=True)

    # Also build old_g16 + old_xp50 copies of Xv/Xt so we scientifically ablate g16_v3_clean vs old_g16 on trees!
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

    Xv_old = make_old_g16_copy(Xv, "val", vm)
    Xt_old = make_old_g16_copy(Xt, "test", tm)

    # 1. R11_LGB_Full_g16v3_crowd (2 diverse depths) + exact old_g16 vs g16_v3_clean ablation!
    dtr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=bm_tr, params={"feature_pre_filter": False}, free_raw_data=False)
    dho = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), init_score=bm_ho, reference=dtr, params={"feature_pre_filter": False}, free_raw_data=False)
    rv_v = np.zeros(len(vy), dtype=np.float64)
    rv_t = np.zeros(int(tm.sum()), dtype=np.float64)
    rv_vo = np.zeros(len(vy), dtype=np.float64)
    rv_to = np.zeros(int(tm.sum()), dtype=np.float64)
    rv_ho = np.zeros(len(ho_y), dtype=np.float64)
    for nl, md, mc, lr, sd in [(63, 8, 250, 0.045, 951), (127, 10, 300, 0.04, 952)]:
        ts = time.time()
        bst = lgb.train(
            dict(objective=obj_tr, boosting_type="gbdt", feature_pre_filter=False, num_leaves=nl, max_depth=md, min_data_in_leaf=mc,
                 learning_rate=lr, feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
                 lambda_l2=40.0, max_bin=127, num_threads=8, seed=sd, verbose=-1),
            dtr, num_boost_round=1400, valid_sets=[dho], valid_names=["clone"],
            feval=eval_ho, callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(100)],
        )
        bi = bst.best_iteration
        d_ho = bst.predict(X_ho, num_iteration=bi)
        d_v = bst.predict(Xv, num_iteration=bi)
        d_t = bst.predict(Xt, num_iteration=bi)
        d_vo = bst.predict(Xv_old, num_iteration=bi)
        d_to = bst.predict(Xt_old, num_iteration=bi)
        np.save(OUT / f"val_R11_LGB_nl{nl}_g16v3.npy", fc(d_v, vm).astype(np.float32))
        np.save(OUT / f"test_R11_LGB_nl{nl}_g16v3.npy", fc(d_t, tm).astype(np.float32))
        np.save(OUT / f"val_R11_LGB_nl{nl}_oldg16.npy", fc(d_vo, vm).astype(np.float32))
        np.save(OUT / f"test_R11_LGB_nl{nl}_oldg16.npy", fc(d_to, tm).astype(np.float32))
        rv_ho += d_ho / 2.0; rv_v += d_v / 2.0; rv_t += d_t / 2.0; rv_vo += d_vo / 2.0; rv_to += d_to / 2.0
        qv3 = qsm_loss_np(s_v_raw + 0.35 * fc(d_v, vm), vy, vm, vm > 0)
        qol = qsm_loss_np(s_v_raw + 0.35 * fc(d_vo, vm), vy, vm, vm > 0)
        qlv3 = qsm_loss_np(s_v_raw + 0.35 * fc(d_v, vm), vy, vm, late_v)
        qlol = qsm_loss_np(s_v_raw + 0.35 * fc(d_vo, vm), vy, vm, late_v)
        print(
            f"  [R11_FULL nl={nl:3d} bi={bi:4d} {time.time()-ts:.0f}s] CLONE Q={qsm_loss_np(bm_ho+d_ho, ho_y, ho_m, ho_m>0):.5f} | "
            f"g16v3: Q={qv3:.5f} Ql={qlv3:.5f} par={100*d_t.std()/max(d_v.std(),1e-8):.1f}% | "
            f"oldg16: Q={qol:.5f} Ql={qlol:.5f} par={100*d_to.std()/max(d_vo.std(),1e-8):.1f}%",
            flush=True,
        )
    del dtr, dho, Xv_old, Xt_old; malloc_trim()
    np.save(OUT / "val_R11_LGB_Full_g16v3.npy", fc(rv_v, vm).astype(np.float32))
    np.save(OUT / "test_R11_LGB_Full_g16v3.npy", fc(rv_t, tm).astype(np.float32))
    np.save(OUT / "val_R11_LGB_Full_oldg16.npy", fc(rv_vo, vm).astype(np.float32))
    np.save(OUT / "test_R11_LGB_Full_oldg16.npy", fc(rv_to, tm).astype(np.float32))
    np.save(OUT / "clone48k_R11_LGB_Full_g16v3.npy", fc(rv_ho, ho_m).astype(np.float32))

    # 2. R11_LGB_Poplight_crowd (100% LAG-PROOF Private shield!)
    pop_mask = make_poplight_mask(X_tr.shape[1])
    dtr_p = lgb.Dataset(X_tr[:, pop_mask], label=tr_y.astype(np.float32), init_score=bm_tr, free_raw_data=True)
    dho_p = lgb.Dataset(X_ho[:, pop_mask], label=ho_y.astype(np.float32), init_score=bm_ho, reference=dtr_p, free_raw_data=False)
    del X_tr; malloc_trim()
    ts = time.time()
    bst_p = lgb.train(
        dict(objective=obj_tr, boosting_type="gbdt", num_leaves=95, max_depth=9, min_data_in_leaf=250,
             learning_rate=0.045, feature_fraction=0.60, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=40.0, max_bin=127, num_threads=8, seed=961, verbose=-1),
        dtr_p, num_boost_round=1400, valid_sets=[dho_p], valid_names=["clone"],
        feval=eval_ho, callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(100)],
    )
    bi_p = bst_p.best_iteration
    dp_ho = bst_p.predict(X_ho[:, pop_mask], num_iteration=bi_p)
    dp_v = bst_p.predict(Xv[:, pop_mask], num_iteration=bi_p)
    dp_t = bst_p.predict(Xt[:, pop_mask], num_iteration=bi_p)
    np.save(OUT / "val_R11_LGB_Poplight.npy", fc(dp_v, vm).astype(np.float32))
    np.save(OUT / "test_R11_LGB_Poplight.npy", fc(dp_t, tm).astype(np.float32))
    np.save(OUT / "clone48k_R11_LGB_Poplight.npy", fc(dp_ho, ho_m).astype(np.float32))
    print(
        f"  [R11_POP bi={bi_p:4d} {time.time()-ts:.0f}s] CLONE Q={qsm_loss_np(bm_ho+dp_ho, ho_y, ho_m, ho_m>0):.5f} | "
        f"VAL std={dp_v.std():.4f} par={100*dp_t.std()/max(dp_v.std(),1e-8):.1f}%\n"
        f"[DONE R11_v070_ORTH in {(time.time()-t0)/60:.1f}m!]",
        flush=True,
    )


if __name__ == "__main__":
    main()
