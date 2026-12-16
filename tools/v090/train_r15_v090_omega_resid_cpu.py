#!/usr/bin/env python3
"""v090 PILLAR-2 BREAKTHROUGH ENGINE: `R15_v090_Omega` (Exact 2D-Deconfounded + Within-Cat + 1/IDCG*M^0.20 Residuals)!

Fixes ALL 3 systemic bottlenecks of `R7/R11/R12/R14`:
  1. Adds EXACT 2D `v090_deconf_tables.npz` (`0.85*delta_end[M, dist] + 0.90*p_rand_v2*b_pos[rk]`) on `train_292k`!
     (`R7/R11/R12/R14` had ZERO deconfounding — half their capacity chased session-end `dist=0` stopping bias!)
  2. Adds 12 stationary Within-(Feed, Category) Relative Physics features (`compute_wcat12`) -> 434 Full / 324 Poplight cols!
  3. Upgrades objective to exact `1/IDCG(K) * clip((M/64)^0.20, 0.75, 1.45)` Smooth-QSM across 5 fast orthogonal models:
       - `R15_v090_LGB_Full`    (Leaf-wise LightGBM)
       - `R15_v090_LGB_ET_Full` (Randomized ExtraTrees LightGBM — set our 0.39917 LA tree record!)
       - `R15_v090_XGB_Full`    (Depth-wise XGBoost Hist)
       - `R15_v090_LGB_ET_Pop`  (100% Lag-Proof ExtraTrees Poplight!)
       - `R15_v090_XGB_Pop`     (100% Lag-Proof Depth-wise XGBoost Poplight!)
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "24")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")

import argparse
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
BASE = Path("/data/avito_v049_cpu")
F32 = Path("/data/avito_v042/f32")
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"
OUT = ROOT / "runs/v090/r15_v090_resid"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.train_r292_v6_orth_cpu import load_l6m6_prior_292k, load_l6m6_prior_vt
from tools.train_v5_standalone_292k_cpu import feed_z_and_gap
from tools.v070.train_s1_gbdt_384_cpu import make_poplight_mask
from tools.v080.gpu.train_cplg_v23_round2_gpu import calibrate_prior_temp
from tools.v080.train_s1_tabm_dcn_kd_cpu import build_420_matrix, malloc_trim
from tools.v090.train_cplg_v24_omega_cpu import compute_2d_deconf_292k, exact_idcg_qsm_obj_factory
from tools.v090.train_s1_v090_wcat_godkd_cpu import compute_wcat12


def append_wcat_and_prior(X: np.ndarray, pr: np.ndarray, m: np.ndarray, cat: np.ndarray, f_cols: list[np.ndarray]) -> np.ndarray:
    wc = compute_wcat12(m, cat, f_cols)
    sz, sg = feed_z_and_gap(pr.astype(np.float32), m)
    out = np.empty((X.shape[0], X.shape[1] + 14), dtype=np.float32)
    out[:, :-14] = X
    out[:, -14:-2] = wc
    out[:, -2] = sz
    out[:, -1] = sg
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--max-tr-feeds", type=int, default=175000)
    ap.add_argument("--m-pow", type=float, default=0.20)
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    _, _, late_v = val_splits(str(NN))
    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy").astype(np.int64)
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    tr_rows_292k = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_292k])

    m292 = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(BASE / "train_292k_y.npy").astype(np.int8)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    ws = np.load(SCR70 / "transgraph_v1/train_292k_win_shard.npy")
    pos_f = np.add.reduceat(y292.astype(np.int32), co292[:-1]) > 0
    tr_cand = np.flatnonzero((ws >= 0) & ((ws % 6) != 0) & pos_f)
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    rng = np.random.default_rng(2095)
    tr_f = np.sort(rng.choice(tr_cand, size=min(a.max_tr_feeds, len(tr_cand)), replace=False))
    print(f"=== v090 PILLAR-2: R15_v090_Omega (2D-Deconf + WCat12 + 1/IDCG*M^{a.m_pow}) | tr={len(tr_f):,} ho={len(ho_f):,} th={a.threads} ===", flush=True)

    # Exact 2D deconfounding offset on train_292k!
    off_292k = compute_2d_deconf_292k(
        NN, ROOT / "runs/v090/v090_deconf_tables.npz", ROOT / "runs/v090/train_p_rand_v2.npy",
        feeds_292k, m292, end_alpha=0.85, pos_alpha=0.90,
    )
    pr292_raw = load_l6m6_prior_292k(feeds_292k).astype(np.float64)
    pr_v = load_l6m6_prior_vt("val").astype(np.float64)
    pr_t = load_l6m6_prior_vt("test").astype(np.float64)

    tr_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    cal_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f[:40000]])
    T_opt = calibrate_prior_temp(pr292_raw[cal_loc], y292[cal_loc], m292[tr_f[:40000]], offset=off_292k[cal_loc])
    pr_tr_fit = (pr292_raw[tr_loc] * T_opt + off_292k[tr_loc]).astype(np.float32)
    pr_ho_fit = (pr292_raw[ho_loc] * T_opt + off_292k[ho_loc]).astype(np.float32)
    pr_tr_raw = (pr292_raw[tr_loc] * T_opt).astype(np.float32)
    pr_ho_raw = (pr292_raw[ho_loc] * T_opt).astype(np.float32)
    print(f"[R15_v090] T_opt={T_opt:.4f} off_mean={off_292k.mean():+.4f} off_std={off_292k.std():.4f} ({time.time()-t0:.1f}s)", flush=True)
    del pr292_raw, off_292k, cal_loc; gc.collect()

    # Load cat & f1..f5 for wcat12
    cat_292 = np.load(SCR70 / "transgraph_v1/train_292k_cat.npy").astype(np.int32)
    f_292 = [np.load(SCR70 / f"transgraph_v1/train_292k_f{k}.npy").astype(np.float32) for k in range(1, 6)]

    Xv0, vm, vy, _ = build_420_matrix("val")
    Xv = append_wcat_and_prior(Xv0, pr_v, vm, np.load(NN / "val/category_id.npy").astype(np.int32), [np.load(F32 / f"val_f{k}.npy") for k in range(1, 6)])
    del Xv0

    Xt0, tm, _, _ = build_420_matrix("test")
    Xt = append_wcat_and_prior(Xt0, pr_t, tm, np.load(NN / "test/category_id.npy").astype(np.int32), [np.load(F32 / f"test_f{k}.npy") for k in range(1, 6)])
    del Xt0

    X_ho0, ho_m, ho_y, _ = build_420_matrix("train_292k", ho_f, feeds_292k, tr_rows_292k)
    X_ho = append_wcat_and_prior(X_ho0, pr_ho_raw, ho_m, cat_292[ho_loc], [fk[ho_loc] for fk in f_292])
    del X_ho0, ho_loc

    X_tr0, tr_m, tr_y, _ = build_420_matrix("train_292k", tr_f, feeds_292k, tr_rows_292k)
    X_tr = append_wcat_and_prior(X_tr0, pr_tr_raw, tr_m, cat_292[tr_loc], [fk[tr_loc] for fk in f_292])
    del X_tr0, tr_loc, cat_292, f_292; gc.collect(); malloc_trim()
    print(f"[R15_v090] Matrices built: X_tr={X_tr.shape} X_ho={X_ho.shape} Xv={Xv.shape} ({time.time()-t0:.1f}s)", flush=True)

    obj_tr = exact_idcg_qsm_obj_factory(tr_m, tr_y, m_pow=a.m_pow)
    ni2_v = fc(np.load(SCR60 / "outputs/ni2_full_g4_e60/val_scores_qsm.npy").astype(np.float64), vm)
    ni2_q0 = float(qsm_loss_np(ni2_v, vy, vm, vm > 0))
    ni2_ql0 = float(qsm_loss_np(ni2_v, vy, vm, late_v))
    q_ho0 = float(qsm_loss_np(pr_ho_fit.astype(np.float64), ho_y, ho_m, ho_m > 0))

    def log_res(nm, dh, dv, dt_s):
        q_ho = float(qsm_loss_np(pr_ho_fit.astype(np.float64) + dh, ho_y, ho_m, ho_m > 0))
        q_v = float(qsm_loss_np(ni2_v + 0.25 * dv, vy, vm, vm > 0))
        ql_v = float(qsm_loss_np(ni2_v + 0.25 * dv, vy, vm, late_v))
        print(f"  [{nm:22s} {dt_s:4.0f}s] CLONE dQ={q_ho-q_ho0:+.5f} | +0.25@NI2 dQ={q_v-ni2_q0:+.5f} dQl={ql_v-ni2_ql0:+.5f}", flush=True)

    # 1. R15_v090_LGB_Full
    if not (OUT / "val_R15_v090_LGB_Full.npy").exists():
        ts = time.time()
        dtr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=pr_tr_fit, params={"feature_pre_filter": False}, free_raw_data=False)
        dho = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), init_score=pr_ho_fit, reference=dtr, params={"feature_pre_filter": False}, free_raw_data=False)
        bl = lgb.train(
            dict(objective=obj_tr, boosting_type="gbdt", num_leaves=95, max_depth=9, min_data_in_leaf=300,
                 learning_rate=0.045, feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
                 lambda_l2=45.0, max_bin=127, num_threads=a.threads, seed=1501, verbose=-1),
            dtr, num_boost_round=1400, valid_sets=[dho],
            feval=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_m > 0)), False),
            callbacks=[lgb.early_stopping(55, verbose=False), lgb.log_evaluation(200)],
        )
        dh = fc(bl.predict(X_ho, num_iteration=bl.best_iteration), ho_m)
        dv = fc(bl.predict(Xv, num_iteration=bl.best_iteration), vm)
        dt = fc(bl.predict(Xt, num_iteration=bl.best_iteration), tm)
        np.save(OUT / "clone48k_R15_v090_LGB_Full.npy", dh.astype(np.float32))
        np.save(OUT / "val_R15_v090_LGB_Full.npy", dv.astype(np.float32))
        np.save(OUT / "test_R15_v090_LGB_Full.npy", dt.astype(np.float32))
        log_res(f"R15_LGB_Full({bl.best_iteration})", dh, dv, time.time() - ts)
        del dtr, dho, bl; gc.collect(); malloc_trim()

    # 2. R15_v090_LGB_ET_Full (ExtraTrees randomized split diversity!)
    if not (OUT / "val_R15_v090_LGB_ET_Full.npy").exists():
        ts = time.time()
        dtr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=pr_tr_fit, params={"feature_pre_filter": False}, free_raw_data=False)
        dho = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), init_score=pr_ho_fit, reference=dtr, params={"feature_pre_filter": False}, free_raw_data=False)
        bl = lgb.train(
            dict(objective=obj_tr, boosting_type="gbdt", extra_trees=True, num_leaves=127, max_depth=10, min_data_in_leaf=300,
                 learning_rate=0.05, feature_fraction=0.60, bagging_fraction=0.80, bagging_freq=1,
                 lambda_l2=50.0, max_bin=127, num_threads=a.threads, seed=1502, verbose=-1),
            dtr, num_boost_round=1600, valid_sets=[dho],
            feval=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_m > 0)), False),
            callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(200)],
        )
        dh = fc(bl.predict(X_ho, num_iteration=bl.best_iteration), ho_m)
        dv = fc(bl.predict(Xv, num_iteration=bl.best_iteration), vm)
        dt = fc(bl.predict(Xt, num_iteration=bl.best_iteration), tm)
        np.save(OUT / "clone48k_R15_v090_LGB_ET_Full.npy", dh.astype(np.float32))
        np.save(OUT / "val_R15_v090_LGB_ET_Full.npy", dv.astype(np.float32))
        np.save(OUT / "test_R15_v090_LGB_ET_Full.npy", dt.astype(np.float32))
        log_res(f"R15_LGB_ET({bl.best_iteration})", dh, dv, time.time() - ts)
        del dtr, dho, bl; gc.collect(); malloc_trim()

    # 3. R15_v090_XGB_Full
    if not (OUT / "val_R15_v090_XGB_Full.npy").exists():
        ts = time.time()
        dtr_x = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), max_bin=128)
        dtr_x.set_base_margin(pr_tr_fit)
        dho_x = xgb.QuantileDMatrix(X_ho, label=ho_y.astype(np.float32), ref=dtr_x, max_bin=128)
        dho_x.set_base_margin(pr_ho_fit)
        bx = xgb.train(
            dict(tree_method="hist", max_depth=6, min_child_weight=200.0, eta=0.045, subsample=0.80,
                 colsample_bytree=0.50, reg_lambda=50.0, max_bin=128, nthread=a.threads, seed=1503, disable_default_eval_metric=1),
            dtr_x, num_boost_round=1400, obj=obj_tr,
            custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_m > 0))),
            evals=[(dho_x, "clone")], early_stopping_rounds=55, verbose_eval=200,
        )
        bix = bx.best_iteration + 1
        dh = fc(bx.inplace_predict(X_ho, iteration_range=(0, bix)), ho_m)
        dv = fc(bx.inplace_predict(Xv, iteration_range=(0, bix)), vm)
        dt = fc(bx.inplace_predict(Xt, iteration_range=(0, bix)), tm)
        np.save(OUT / "clone48k_R15_v090_XGB_Full.npy", dh.astype(np.float32))
        np.save(OUT / "val_R15_v090_XGB_Full.npy", dv.astype(np.float32))
        np.save(OUT / "test_R15_v090_XGB_Full.npy", dt.astype(np.float32))
        log_res(f"R15_XGB_Full({bix})", dh, dv, time.time() - ts)
        del dtr_x, dho_x, bx; gc.collect(); malloc_trim()

    # 4 & 5. Lag-Proof Poplight Twins (324 stationary cols: poplight + wcat12 + sz/sg!)
    pop_mask = np.r_[make_poplight_mask(X_tr.shape[1] - 14), np.ones(14, dtype=bool)]
    X_tr_p = np.ascontiguousarray(X_tr[:, pop_mask])
    X_ho_p = np.ascontiguousarray(X_ho[:, pop_mask])
    Xv_p = np.ascontiguousarray(Xv[:, pop_mask])
    Xt_p = np.ascontiguousarray(Xt[:, pop_mask])
    del X_tr, X_ho, Xv, Xt; gc.collect(); malloc_trim()
    print(f"[R15_v090] Switched to lag-proof Poplight slice: {X_tr_p.shape[1]} cols", flush=True)

    if not (OUT / "val_R15_v090_LGB_ET_Pop.npy").exists():
        ts = time.time()
        dtr = lgb.Dataset(X_tr_p, label=tr_y.astype(np.float32), init_score=pr_tr_fit, params={"feature_pre_filter": False}, free_raw_data=False)
        dho = lgb.Dataset(X_ho_p, label=ho_y.astype(np.float32), init_score=pr_ho_fit, reference=dtr, params={"feature_pre_filter": False}, free_raw_data=False)
        bl = lgb.train(
            dict(objective=obj_tr, boosting_type="gbdt", extra_trees=True, num_leaves=111, max_depth=9, min_data_in_leaf=300,
                 learning_rate=0.05, feature_fraction=0.62, bagging_fraction=0.80, bagging_freq=1,
                 lambda_l2=50.0, max_bin=127, num_threads=a.threads, seed=1504, verbose=-1),
            dtr, num_boost_round=1600, valid_sets=[dho],
            feval=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_m > 0)), False),
            callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(200)],
        )
        dh = fc(bl.predict(X_ho_p, num_iteration=bl.best_iteration), ho_m)
        dv = fc(bl.predict(Xv_p, num_iteration=bl.best_iteration), vm)
        dt = fc(bl.predict(Xt_p, num_iteration=bl.best_iteration), tm)
        np.save(OUT / "clone48k_R15_v090_LGB_ET_Pop.npy", dh.astype(np.float32))
        np.save(OUT / "val_R15_v090_LGB_ET_Pop.npy", dv.astype(np.float32))
        np.save(OUT / "test_R15_v090_LGB_ET_Pop.npy", dt.astype(np.float32))
        log_res(f"R15_LGB_ET_Pop({bl.best_iteration})", dh, dv, time.time() - ts)
        del dtr, dho, bl; gc.collect(); malloc_trim()

    if not (OUT / "val_R15_v090_XGB_Pop.npy").exists():
        ts = time.time()
        dtr_x = xgb.QuantileDMatrix(X_tr_p, label=tr_y.astype(np.float32), max_bin=128)
        dtr_x.set_base_margin(pr_tr_fit)
        dho_x = xgb.QuantileDMatrix(X_ho_p, label=ho_y.astype(np.float32), ref=dtr_x, max_bin=128)
        dho_x.set_base_margin(pr_ho_fit)
        bx = xgb.train(
            dict(tree_method="hist", max_depth=6, min_child_weight=200.0, eta=0.045, subsample=0.80,
                 colsample_bytree=0.55, reg_lambda=50.0, max_bin=128, nthread=a.threads, seed=1505, disable_default_eval_metric=1),
            dtr_x, num_boost_round=1400, obj=obj_tr,
            custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_m > 0))),
            evals=[(dho_x, "clone")], early_stopping_rounds=55, verbose_eval=200,
        )
        bix = bx.best_iteration + 1
        dh = fc(bx.inplace_predict(X_ho_p, iteration_range=(0, bix)), ho_m)
        dv = fc(bx.inplace_predict(Xv_p, iteration_range=(0, bix)), vm)
        dt = fc(bx.inplace_predict(Xt_p, iteration_range=(0, bix)), tm)
        np.save(OUT / "clone48k_R15_v090_XGB_Pop.npy", dh.astype(np.float32))
        np.save(OUT / "val_R15_v090_XGB_Pop.npy", dv.astype(np.float32))
        np.save(OUT / "test_R15_v090_XGB_Pop.npy", dt.astype(np.float32))
        log_res(f"R15_XGB_Pop({bix})", dh, dv, time.time() - ts)
        del dtr_x, dho_x, bx; gc.collect(); malloc_trim()

    print(f"\n[DONE R15_v090_Omega ALL 5 MODELS in {(time.time()-t0)/60:.1f}m! Saved to {OUT}]", flush=True)


if __name__ == "__main__":
    main()
