#!/usr/bin/env python3
"""v080 ENGINE 2C: Upgraded `R14` 422-Col Multi-Family Orthogonal Residual Suite on Un-Memorized `L6+M6`!

Upgrades over `v060` `R7` & `v070` `R11/R12`:
  - Adds brand-new `hist_taste16` + `hgran20` + `g16_v3_clean` + `xp_imp_c50_ref` + `cluster4` (`422` cols w/ `sz,sg`!).
  - Trains 4 orthogonal residual models strictly on 170k random train feeds (shards 1..5), early-stopping strictly
    on held-out `CLONE-48K` hard-click QSM (ZERO val labels ever touched!):
      1. `R14_LGB_422_Full` (Leaf-wise LightGBM Exact-QSM)
      2. `R14_XGB_422_Full` (Depth-wise XGBoost Exact-QSM, max_depth=6)
      3. `R14_CB_422_Full`  (Oblivious CatBoost QuerySoftMax, depth=7)
      4. `R14_LGB_312_Pop`  (100% Lag-Proof Private Shield Poplight Residual!)
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "14"
os.environ["OPENBLAS_NUM_THREADS"] = "14"

import argparse
import ctypes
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
OUT = OUT80 / "r14_422_orth"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.train_r292_v6_orth_cpu import load_l6m6_prior_292k, load_l6m6_prior_vt
from tools.train_v5_standalone_292k_cpu import feed_z_and_gap
from tools.v070.train_s1_gbdt_384_cpu import make_poplight_mask
from tools.v080.train_s1_tabm_dcn_kd_cpu import build_420_matrix, malloc_trim
from tools.v080.train_stage3_fullslate_k256_cpu import load_qsm_cpp


def append_prior_sz_sg(X: np.ndarray, pr: np.ndarray, m: np.ndarray) -> np.ndarray:
    sz, sg = feed_z_and_gap(pr.astype(np.float32), m)
    out = np.empty((X.shape[0], X.shape[1] + 2), dtype=np.float32)
    out[:, :-2] = X
    out[:, -2] = sz
    out[:, -1] = sg
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=14)
    ap.add_argument("--max-tr-feeds", type=int, default=165000)
    a = ap.parse_args()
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
    rng = np.random.default_rng(2084)
    tr_f = np.sort(rng.choice(tr_cand, size=min(a.max_tr_feeds, len(tr_cand)), replace=False))
    print(f"=== v080 Engine 2C: R14 422-Col Multi-Family Residuals | tr={len(tr_f):,} ho={len(ho_f):,} th={a.threads} ===", flush=True)

    pr292 = load_l6m6_prior_292k().astype(np.float64)
    pr_v = load_l6m6_prior_vt("val").astype(np.float64)
    pr_t = load_l6m6_prior_vt("test").astype(np.float64)
    tr_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    pr_tr, pr_ho = pr292[tr_loc], pr292[ho_loc]
    del pr292, tr_loc, ho_loc

    Xv0, vm, vy, _ = build_420_matrix("val"); Xv = append_prior_sz_sg(Xv0, pr_v, vm); del Xv0
    Xt0, tm, _, _ = build_420_matrix("test"); Xt = append_prior_sz_sg(Xt0, pr_t, tm); del Xt0
    X_ho0, ho_m, ho_y, _ = build_420_matrix("train_292k", ho_f, feeds_292k, tr_rows_292k)
    X_ho = append_prior_sz_sg(X_ho0, pr_ho, ho_m); del X_ho0
    X_tr0, tr_m, tr_y, _ = build_420_matrix("train_292k", tr_f, feeds_292k, tr_rows_292k)
    X_tr = append_prior_sz_sg(X_tr0, pr_tr, tr_m); del X_tr0
    malloc_trim()

    obj_l, obj_x = load_qsm_cpp(tr_m, tr_y, threads=a.threads)
    ni2_v = fc(np.load(SCR60 / "outputs/ni2_full_g4_e60/val_scores_qsm.npy").astype(np.float64), vm)
    ni2_q0 = float(qsm_loss_np(ni2_v, vy, vm, vm > 0))

    def log_res(nm, dh, dv, dt_s):
        q_ho = float(qsm_loss_np(pr_ho + dh, ho_y, ho_m, ho_m > 0))
        q_ho0 = float(qsm_loss_np(pr_ho, ho_y, ho_m, ho_m > 0))
        q_v = float(qsm_loss_np(ni2_v + 0.25 * dv, vy, vm, vm > 0))
        print(f"  [{nm:18s} {dt_s:4.0f}s] CLONE dQ={q_ho-q_ho0:+.5f} | +0.25@NI2 dQ={q_v-ni2_q0:+.5f}", flush=True)

    # 1. R14 LGB Full
    ts = time.time()
    dtr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=pr_tr, params={"feature_pre_filter": False}, free_raw_data=False)
    dho = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), init_score=pr_ho, reference=dtr, params={"feature_pre_filter": False}, free_raw_data=False)
    bl = lgb.train(
        dict(objective=obj_l, boosting_type="gbdt", num_leaves=95, max_depth=9, min_data_in_leaf=300,
             learning_rate=0.045, feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=45.0, max_bin=127, num_threads=a.threads, seed=1401, verbose=-1),
        dtr, num_boost_round=1400, valid_sets=[dho],
        feval=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_m > 0)), False),
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
    )
    dh = fc(bl.predict(X_ho, num_iteration=bl.best_iteration), ho_m)
    dv = fc(bl.predict(Xv, num_iteration=bl.best_iteration), vm)
    dt = fc(bl.predict(Xt, num_iteration=bl.best_iteration), tm)
    np.save(OUT / "clone48k_R14_LGB_422_Full.npy", dh.astype(np.float32))
    np.save(OUT / "val_R14_LGB_422_Full.npy", dv.astype(np.float32))
    np.save(OUT / "test_R14_LGB_422_Full.npy", dt.astype(np.float32))
    log_res(f"R14_LGB({bl.best_iteration})", dh, dv, time.time() - ts)
    del dtr, dho, bl; malloc_trim()

    # 2. R14 XGB Full
    ts = time.time()
    dtr_x = xgb.DMatrix(X_tr, label=tr_y.astype(np.float32), base_margin=pr_tr.astype(np.float32))
    dho_x = xgb.DMatrix(X_ho, label=ho_y.astype(np.float32), base_margin=pr_ho.astype(np.float32))
    bx = xgb.train(
        dict(tree_method="hist", max_depth=6, min_child_weight=200.0, eta=0.045, subsample=0.80,
             colsample_bytree=0.50, reg_lambda=50.0, max_bin=128, nthread=a.threads, seed=1402, disable_default_eval_metric=1),
        dtr_x, num_boost_round=1300, obj=obj_x,
        custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_m > 0))),
        evals=[(dho_x, "clone")], early_stopping_rounds=50, verbose_eval=200,
    )
    bix = bx.best_iteration + 1
    dh = fc(bx.predict(xgb.DMatrix(X_ho), iteration_range=(0, bix)), ho_m)
    dv = fc(bx.predict(xgb.DMatrix(Xv), iteration_range=(0, bix)), vm)
    dt = fc(bx.predict(xgb.DMatrix(Xt), iteration_range=(0, bix)), tm)
    np.save(OUT / "clone48k_R14_XGB_422_Full.npy", dh.astype(np.float32))
    np.save(OUT / "val_R14_XGB_422_Full.npy", dv.astype(np.float32))
    np.save(OUT / "test_R14_XGB_422_Full.npy", dt.astype(np.float32))
    log_res(f"R14_XGB({bix})", dh, dv, time.time() - ts)
    del dtr_x, dho_x, bx; malloc_trim()

    # 3. R14 CatBoost Oblivious Full (115k feeds for ~12m run; exact per-feed normalized QSM!)
    ts = time.time()
    cb_nf = min(115000, len(tr_m))
    cb_rows = int(np.sum(tr_m[:cb_nf]))
    tr_pos_cb = np.add.reduceat(tr_y[:cb_rows].astype(np.float64), np.r_[0, np.cumsum(tr_m[:cb_nf - 1], dtype=np.int64)])
    tr_lbl_cb = (tr_y[:cb_rows].astype(np.float32) / np.maximum(np.repeat(tr_pos_cb, tr_m[:cb_nf]), 1.0).astype(np.float32))
    ho_pos_cb = np.add.reduceat(ho_y.astype(np.float64), np.r_[0, np.cumsum(ho_m[:-1], dtype=np.int64)])
    ho_lbl_cb = np.where(np.repeat(ho_pos_cb > 0, ho_m), ho_y.astype(np.float32) / np.maximum(np.repeat(ho_pos_cb, ho_m), 1.0).astype(np.float32), 0.0)
    ho_w_cb = np.repeat((ho_pos_cb > 0).astype(np.float32), ho_m)
    p_tr_cb = Pool(X_tr[:cb_rows], label=tr_lbl_cb, group_id=np.repeat(np.arange(cb_nf, dtype=np.int32), tr_m[:cb_nf]), baseline=pr_tr[:cb_rows].astype(np.float32))
    p_ho_cb = Pool(X_ho, label=ho_lbl_cb, group_id=np.repeat(np.arange(len(ho_m), dtype=np.int32), ho_m), weight=ho_w_cb, baseline=pr_ho.astype(np.float32))
    cb = CatBoostRanker(
        loss_function="QuerySoftMax", eval_metric="QuerySoftMax", iterations=1400, learning_rate=0.055,
        depth=7, l2_leaf_reg=25.0, rsm=0.55, border_count=128, thread_count=a.threads, random_seed=1403, verbose=200,
    )
    cb.fit(p_tr_cb, eval_set=p_ho_cb, early_stopping_rounds=60, use_best_model=True)
    dh = fc(cb.predict(X_ho), ho_m); dv = fc(cb.predict(Xv), vm); dt = fc(cb.predict(Xt), tm)
    np.save(OUT / "clone48k_R14_CB_422_Full.npy", dh.astype(np.float32))
    np.save(OUT / "val_R14_CB_422_Full.npy", dv.astype(np.float32))
    np.save(OUT / "test_R14_CB_422_Full.npy", dt.astype(np.float32))
    log_res(f"R14_CB({cb.get_best_iteration()})", dh, dv, time.time() - ts)
    del p_tr_cb, p_ho_cb, cb; malloc_trim()

    # 4. R14 Poplight Lag-Proof Private Shield (312 cols!)
    ts = time.time()
    pop_mask = np.r_[make_poplight_mask(X_tr.shape[1] - 2), True, True]
    dtr_p = lgb.Dataset(X_tr[:, pop_mask], label=tr_y.astype(np.float32), init_score=pr_tr, free_raw_data=True)
    dho_p = lgb.Dataset(X_ho[:, pop_mask], label=ho_y.astype(np.float32), init_score=pr_ho, reference=dtr_p, free_raw_data=False)
    del X_tr; malloc_trim()
    bp = lgb.train(
        dict(objective=obj_l, boosting_type="gbdt", num_leaves=95, max_depth=9, min_data_in_leaf=300,
             learning_rate=0.045, feature_fraction=0.60, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=45.0, max_bin=127, num_threads=a.threads, seed=1404, verbose=-1),
        dtr_p, num_boost_round=1400, valid_sets=[dho_p],
        feval=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_m > 0)), False),
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
    )
    dh = fc(bp.predict(X_ho[:, pop_mask], num_iteration=bp.best_iteration), ho_m)
    dv = fc(bp.predict(Xv[:, pop_mask], num_iteration=bp.best_iteration), vm)
    dt = fc(bp.predict(Xt[:, pop_mask], num_iteration=bp.best_iteration), tm)
    np.save(OUT / "clone48k_R14_LGB_312_Pop.npy", dh.astype(np.float32))
    np.save(OUT / "val_R14_LGB_312_Pop.npy", dv.astype(np.float32))
    np.save(OUT / "test_R14_LGB_312_Pop.npy", dt.astype(np.float32))
    log_res(f"R14_POP({bp.best_iteration})", dh, dv, time.time() - ts)
    print(f"\n[DONE R14 422-Col Suite in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
