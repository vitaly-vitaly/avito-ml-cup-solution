#!/usr/bin/env python3
"""v090 WAVE-3 ZERO-TEACHER PURE-DECONFOUNDED-QSM STAGE-1 TREE SUITE (`S1_v090_Wave3`, ZERO val labels!).

Why: All Wave-1/Wave-2 QSM trees used `tw=0.65` teacher distillation; ONLY LambdaRank was zero-teacher
(and `LGB_ET_DeconfLambda_Pop` was our #1 highest-`LA` single Poplight tree at `LA=0.39685, +0.00068 dLA @ 5% LIVE`!).
Here we train 4 orthogonal **ZERO-TEACHER (`tw=0.0`)** pure-deconfounded exact-IDCG-QSM Stage-1 trees on 185k train feeds:
  1. `S1_v090_LGB_PureDeconfQSM_WCat_Pop`    (100% lag-proof Poplight, Leafwise 127 leaves)
  2. `S1_v090_LGB_ET_PureDeconfQSM_WCat_Pop` (100% lag-proof Poplight, ExtraTrees 191 leaves)
  3. `S1_v090_XGB_d7_PureDeconfQSM_WCat_Pop` (100% lag-proof Poplight, Depth-7 XGBoost)
  4. `S1_v090_XGB_d7_PureDeconfQSM_WCat_Full`(Full features, Depth-7 XGBoost, zero teacher!)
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
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
OUT = ROOT / "runs/v090/s1_trees_v090"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.v080.train_s1_tabm_dcn_kd_cpu import malloc_trim
from tools.v080.train_s1_trees_v2_scrollmle_cpu import make_clean_masks
from tools.v090.train_s1_v090_deconf_trees_cpu import (
    compute_off_for_subset,
    make_deconf_godkd_obj,
    make_deconf_qsm_eval,
)
from tools.v090.train_s1_v090_wcat_godkd_cpu import build_augmented_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(a.threads)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    _, _, late_v = val_splits(str(NN))
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), vm)
    nd_l0 = ndcg_by_group(vy, live_v, vm, (None,))["ndcg"]
    q_l0 = float(qsm_loss_np(live_v, vy, vm, vm > 0))
    ql_l0 = float(qsm_loss_np(live_v, vy, vm, late_v))

    deconf = np.load(ROOT / "runs/v090/v090_deconf_tables.npz")
    delta_end = deconf["delta_end"].astype(np.float32)
    b_pos = deconf["b_pos"].astype(np.float32)
    p_rand_all = np.load(ROOT / "runs/v090/train_p_rand_v2.npy").astype(np.float32)

    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy").astype(np.int64)
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    tr_rows_292k = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_292k])

    m292 = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(BASE / "train_292k_y.npy").astype(np.int8)
    pos292 = np.load(OUT80 / "train_292k_pos.npy").astype(np.int32)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    ws = np.load(SCR70 / "transgraph_v1/train_292k_win_shard.npy")
    pos_f = np.add.reduceat(y292.astype(np.int32), co292[:-1]) > 0
    tr_cand = np.flatnonzero((ws >= 0) & ((ws % 6) != 0) & pos_f)
    ho_cand = np.flatnonzero((ws >= 0) & ((ws % 6) == 0) & pos_f)
    rng = np.random.default_rng(9494)
    tr_f = np.sort(rng.choice(tr_cand, size=min(185000, len(tr_cand)), replace=False))
    ho_f = np.sort(rng.choice(ho_cand, size=min(30000, len(ho_cand)), replace=False))

    full_m, pop_m = make_clean_masks(420)
    pop_aug = np.concatenate([pop_m[full_m], np.ones(12, dtype=bool)])
    print(f"=== v090 S1_Wave3_PureDeconfQSM (tw=0.0, 185k tr / 30k ho, full={int(full_m.sum())+12} pop={int(pop_aug.sum())}) ===", flush=True)

    Xv, vm, vy = build_augmented_split("val", full_m)
    Xt, tm, _ = build_augmented_split("test", full_m)
    X_ho, ho_m, ho_y = build_augmented_split("train_292k", full_m, ho_f, feeds_292k, tr_rows_292k, co292)
    X_tr, tr_m, tr_y = build_augmented_split("train_292k", full_m, tr_f, feeds_292k, tr_rows_292k, co292)
    malloc_trim()

    tr_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    tr_off = compute_off_for_subset(tr_m, pos292[tr_loc], p_rand_all[feeds_292k[tr_f]], delta_end, b_pos)
    ho_off = compute_off_for_subset(ho_m, pos292[ho_loc], p_rand_all[feeds_292k[ho_f]], delta_end, b_pos)
    zero_god = np.zeros_like(tr_off, dtype=np.float32)
    del tr_loc, ho_loc; gc.collect()

    obj_fn = make_deconf_godkd_obj(tr_m, tr_y, tr_off, zero_god, tw=0.0)
    ev_fn = make_deconf_qsm_eval(ho_m, ho_y, ho_off)
    def xgb_eval(preds, dmat):
        nm, val, _ = ev_fn(preds, dmat)
        return nm, val

    def save_and_audit(nm: str, pv: np.ndarray, pt: np.ndarray, pho: np.ndarray, dt_s: float):
        pv = fc(pv.astype(np.float64), vm); pt = fc(pt.astype(np.float64), tm); pho = fc(pho.astype(np.float64), ho_m)
        np.save(OUT / f"val_{nm}.npy", pv.astype(np.float32))
        np.save(OUT / f"test_{nm}.npy", pt.astype(np.float32))
        np.save(OUT / f"clone30k_{nm}.npy", pho.astype(np.float32))
        nd = ndcg_by_group(vy, pv, vm, (None,))["ndcg"]
        pv_s = pv * (live_v.std() / max(pv.std(), 1e-8))
        q = float(qsm_loss_np(pv_s, vy, vm, vm > 0)); ql = float(qsm_loss_np(pv_s, vy, vm, late_v))
        par = 100.0 * pt.std() / max(pv.std(), 1e-8)
        s5 = 0.95 * live_v + 0.05 * pv_s
        nd5 = ndcg_by_group(vy, s5, vm, (None,))["ndcg"]
        print(
            f"  [SAVED {nm:38s} {dt_s/60:4.1f}m] ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} M>160={nd[vm>160].mean():.5f} "
            f"| Q={q:.5f} Ql={ql:.5f} par={par:.1f}% corr_LIVE={np.corrcoef(pv, live_v)[0,1]:.4f}\n"
            f"    +5%@LIVE: dALL={nd5.mean()-nd_l0.mean():+.5f} dLA={nd5[late_v].mean()-nd_l0[late_v].mean():+.5f} "
            f"dM160={nd5[vm>160].mean()-nd_l0[vm>160].mean():+.5f} dQ={qsm_loss_np(s5,vy,vm,vm>0)-q_l0:+.5f} dQl={qsm_loss_np(s5,vy,vm,late_v)-ql_l0:+.5f}",
            flush=True,
        )

    # 1. Poplight subset (100% lag-proof, zero teacher!)
    Xp_tr = np.ascontiguousarray(X_tr[:, pop_aug])
    Xp_ho = np.ascontiguousarray(X_ho[:, pop_aug])
    Xp_v = np.ascontiguousarray(Xv[:, pop_aug])
    Xp_t = np.ascontiguousarray(Xt[:, pop_aug])

    ds_p_tr = lgb.Dataset(Xp_tr, label=tr_y.astype(np.float32), free_raw_data=False)
    ds_p_ho = lgb.Dataset(Xp_ho, label=ho_y.astype(np.float32), reference=ds_p_tr, free_raw_data=False)
    for nm, extra, nl, lr, sd in [
        ("S1_v090_LGB_PureDeconfQSM_WCat_Pop", False, 127, 0.045, 9701),
        ("S1_v090_LGB_ET_PureDeconfQSM_WCat_Pop", True, 191, 0.055, 9702),
    ]:
        t1 = time.time()
        bst = lgb.train(
            dict(objective=obj_fn, learning_rate=lr, num_leaves=nl, extra_trees=extra, min_child_samples=450,
                 subsample=0.78, subsample_freq=1, colsample_bytree=0.52, reg_lambda=25.0, reg_alpha=2.0,
                 max_bin=255, num_threads=a.threads, seed=sd, verbose=-1),
            ds_p_tr, num_boost_round=1800, valid_sets=[ds_p_ho], valid_names=["ho"],
            feval=ev_fn, callbacks=[lgb.early_stopping(70, verbose=False), lgb.log_evaluation(200)],
        )
        bi = bst.best_iteration
        save_and_audit(nm, bst.predict(Xp_v, num_iteration=bi), bst.predict(Xp_t, num_iteration=bi), bst.predict(Xp_ho, num_iteration=bi), time.time() - t1)
    del ds_p_tr, ds_p_ho; gc.collect(); malloc_trim()

    # 2. XGBoost Depth-7 PureDeconfQSM Poplight!
    t1 = time.time()
    dtr_p = xgb.QuantileDMatrix(Xp_tr, label=tr_y.astype(np.float32), max_bin=256)
    dho_p = xgb.QuantileDMatrix(Xp_ho, label=ho_y.astype(np.float32), ref=dtr_p, max_bin=256)
    bst_xp = xgb.train(
        dict(tree_method="hist", device="cpu", nthread=a.threads, max_bin=256, max_depth=7, grow_policy="depthwise",
             min_child_weight=90.0, subsample=0.78, colsample_bytree=0.52, reg_lambda=30.0, reg_alpha=2.0,
             eta=0.045, seed=9703, disable_default_eval_metric=1),
        dtr_p, num_boost_round=1600, obj=obj_fn, custom_metric=xgb_eval, evals=[(dho_p, "ho")],
        early_stopping_rounds=70, verbose_eval=200,
    )
    bi = bst_xp.best_iteration + 1
    save_and_audit("S1_v090_XGB_d7_PureDeconfQSM_WCat_Pop",
                   bst_xp.inplace_predict(Xp_v, iteration_range=(0, bi)),
                   bst_xp.inplace_predict(Xp_t, iteration_range=(0, bi)),
                   bst_xp.inplace_predict(Xp_ho, iteration_range=(0, bi)),
                   time.time() - t1)
    del dtr_p, dho_p, bst_xp, Xp_tr, Xp_ho, Xp_v, Xp_t; gc.collect(); malloc_trim()

    # 3. XGBoost Depth-7 PureDeconfQSM Full!
    t1 = time.time()
    dtr_f = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), max_bin=256)
    dho_f = xgb.QuantileDMatrix(X_ho, label=ho_y.astype(np.float32), ref=dtr_f, max_bin=256)
    bst_xf = xgb.train(
        dict(tree_method="hist", device="cpu", nthread=a.threads, max_bin=256, max_depth=7, grow_policy="depthwise",
             min_child_weight=90.0, subsample=0.78, colsample_bytree=0.50, reg_lambda=30.0, reg_alpha=2.0,
             eta=0.045, seed=9704, disable_default_eval_metric=1),
        dtr_f, num_boost_round=1600, obj=obj_fn, custom_metric=xgb_eval, evals=[(dho_f, "ho")],
        early_stopping_rounds=70, verbose_eval=200,
    )
    bi = bst_xf.best_iteration + 1
    save_and_audit("S1_v090_XGB_d7_PureDeconfQSM_WCat_Full",
                   bst_xf.inplace_predict(Xv, iteration_range=(0, bi)),
                   bst_xf.inplace_predict(Xt, iteration_range=(0, bi)),
                   bst_xf.inplace_predict(X_ho, iteration_range=(0, bi)),
                   time.time() - t1)
    print(f"[ALL DONE S1_Wave3_PureDeconfQSM in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
