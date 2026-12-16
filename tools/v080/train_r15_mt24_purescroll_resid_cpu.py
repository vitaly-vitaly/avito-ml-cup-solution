#!/usr/bin/env python3
"""v080 GEN-12 ENGINE (Local CPU, $0 GPU):
`R15_MT24_PureScroll` — 100% Pure Scroll-MLE v2 Multi-Family Orthogonal Residual Suite on `MT24_PureScroll`!

Upgrades over legacy `R14` (`L6+M6` prior, no Scroll-MLE, leaked `hist_taste16[8..11]`):
  1. BASE PRIOR = `MT24_d320_4L_full_g16_PureScroll` (100% Pure Scroll-MLE v2, ZERO old biased teacher,
     ZERO val labels, ALL=0.39626, LA=0.39729, Q=3.72559!), temperature-calibrated strictly on `train_292k`!
  2. EXACT `Scroll-MLE v2` (`0.85 * beta_mle[pos]`) added to `init_score` / `base_margin` / `baseline`
     during BOTH training AND held-out `CLONE-48K` early stopping -> ZERO position bias at val/test!
  3. CLEAN ZERO-DRIFT FEATURES: `make_clean_masks(420)` purges ALL 8 leaked/drifted cols (`hist_taste16[8..11]`
     + drifted `pq_u` cols `95, 96, 97, 146`) -> `412 + 2 (MT24 sz,sg) = 414` clean Full cols,
     and `296` strict True-Poplight cols (`<0.21σ` shift across train->val->test, ZERO `g16` leak!).
  4. 4 ORTHOGONAL PARADIGMS trained on ALL positive feeds of `train_292k` shards 1..5 (`~190k` pos feeds!):
       - `R15_MT24_LGB_Full`    (Leaf-wise LightGBM Exact-QSM)
       - `R15_MT24_XGB_Full`    (Depth-wise XGBoost Exact-QSM, max_depth=6)
       - `R15_MT24_CB_Full`     (Oblivious CatBoost QuerySoftMax, depth=7)
       - `R15_MT24_LGB_TruePop` (100% Lag-Proof True-Poplight Private Shield, 296 cols!)
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "24")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")
os.environ.setdefault("MKL_NUM_THREADS", "24")

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
BASE = Path("/data/avito_v049_cpu")
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
OUT = OUT80 / "r15_mt24_purescroll"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.train_v5_standalone_292k_cpu import feed_z_and_gap
from tools.v080.train_s1_tabm_dcn_kd_cpu import build_420_matrix, malloc_trim
from tools.v080.train_s1_trees_v2_scrollmle_cpu import make_clean_masks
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
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--max-tr-feeds", type=int, default=200000)
    ap.add_argument("--scroll-alpha", type=float, default=0.85)
    ap.add_argument("--cb-feeds", type=int, default=125000)
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(a.threads)
    t0 = time.time()

    _, _, late_v = val_splits(str(NN))
    vst = np.load(NN / "val/st_ic.npy").astype(np.int32)
    live_p = OUT80 / "val_v080_gen11_gpu_fullval.npy"
    live_v = np.load(live_p).astype(np.float64) if live_p.exists() else np.load(OUT80 / "candidates/val_v080_pregpu_eqqsm_hgate.npy").astype(np.float64)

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

    full_m, pop_m = make_clean_masks(420)
    print(
        f"=== Gen-12 Engine: R15_MT24_PureScroll Residuals (100% Pure Scroll-MLE v2, ZERO val labels!) ===\n"
        f"    tr_pos={len(tr_f):,}/{len(tr_cand):,} ho={len(ho_f):,} | cols: full={int(full_m.sum())}+2 pop={int(pop_m.sum())} | th={a.threads}",
        flush=True,
    )

    # Extract & save reusable train_292k_mt24_purescroll.npy (also used for Meta-v6 pretraining!)
    mt24_dir = OUT80 / "gpu_outputs/mt24_d320_full_g16_purescroll"
    pr292_p = OUT80 / "train_292k_mt24_purescroll.npy"
    if pr292_p.exists():
        pr292_raw = np.load(pr292_p).astype(np.float64)
    else:
        tr_mm = np.load(mt24_dir / "train_mt24_purescroll_fp16.npy", mmap_mode="r")
        pr292_raw = fc(np.asarray(tr_mm[tr_rows_292k], dtype=np.float64), m292)
        np.save(pr292_p, pr292_raw.astype(np.float32))
        print(f"  [SAVED] {pr292_p} shape={pr292_raw.shape} std={pr292_raw.std():.4f}", flush=True)
    pr_v_raw = fc(np.load(mt24_dir / "val_scores_qsm.npy").astype(np.float64), np.load(NN / "val/m.npy").astype(np.int32))
    pr_t_raw = fc(np.load(mt24_dir / "test_scores_qsm.npy").astype(np.float64), np.load(NN / "test/m.npy").astype(np.int32))

    # Load exact Scroll-MLE v2 offset on train_292k
    beta_mle = np.load(OUT80 / "exact_scroll_mle_v2.npz")["beta_mle"].astype(np.float64)
    pos292 = np.load(OUT80 / "train_292k_pos.npy").astype(np.int32)
    tr_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    scroll_tr = a.scroll_alpha * beta_mle[np.clip(pos292[tr_loc], 0, len(beta_mle) - 1)]
    scroll_ho = a.scroll_alpha * beta_mle[np.clip(pos292[ho_loc], 0, len(beta_mle) - 1)]

    # Temperature-calibrate MT24 prior strictly on 20k train_292k subset (ZERO val labels!)
    cal_f = tr_f[::max(1, len(tr_f) // 20000)][:20000]
    cal_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in cal_f])
    cal_sb = a.scroll_alpha * beta_mle[np.clip(pos292[cal_loc], 0, len(beta_mle) - 1)]
    cal_pr = pr292_raw[cal_loc]
    cal_y = y292[cal_loc]
    cal_m = m292[cal_f]
    cal_pm = np.add.reduceat(cal_y.astype(np.int32), np.r_[0, np.cumsum(cal_m)[:-1]]) > 0
    t_opt = float(minimize_scalar(lambda t: float(qsm_loss_np(cal_pr * t + cal_sb, cal_y, cal_m, cal_pm)), bounds=(0.5, 2.0), method="bounded").x)
    print(f"  [MT24 Prior Calib] T_opt={t_opt:.4f} (strictly on tr_292k w/ {a.scroll_alpha}*beta_mle!)", flush=True)

    pr_tr = pr292_raw[tr_loc] * t_opt
    pr_ho = pr292_raw[ho_loc] * t_opt
    pr_v = pr_v_raw * t_opt
    pr_t = pr_t_raw * t_opt
    init_tr = pr_tr + scroll_tr
    init_ho = pr_ho + scroll_ho
    del pr292_raw, pos292, tr_loc, ho_loc, cal_loc, cal_sb, cal_pr, cal_y, cal_m, cal_pm

    # Build clean zero-drift matrices (412 Full clean + 2 sz/sg = 414; TruePop is strict subset of full_m -> 0 extra RAM!)
    pop_in_full = np.r_[pop_m[full_m], False, False]
    assert int(pop_in_full.sum()) == int(pop_m.sum())
    Xv0, vm, vy, _ = build_420_matrix("val")
    Xv = append_prior_sz_sg(Xv0[:, full_m], pr_v, vm); del Xv0
    Xt0, tm, _, _ = build_420_matrix("test")
    Xt = append_prior_sz_sg(Xt0[:, full_m], pr_t, tm); del Xt0
    X_ho0, ho_m, ho_y, _ = build_420_matrix("train_292k", ho_f, feeds_292k, tr_rows_292k)
    X_ho = append_prior_sz_sg(X_ho0[:, full_m], pr_ho, ho_m); del X_ho0
    X_tr0, tr_m, tr_y, _ = build_420_matrix("train_292k", tr_f, feeds_292k, tr_rows_292k)
    X_tr = append_prior_sz_sg(X_tr0[:, full_m], pr_tr, tr_m); del X_tr0
    malloc_trim()

    obj_l, obj_x = load_qsm_cpp(tr_m, tr_y, threads=a.threads)
    ho_pos_m = np.add.reduceat(ho_y.astype(np.int32), np.r_[0, np.cumsum(ho_m)[:-1]]) > 0
    q_ho0 = float(qsm_loss_np(init_ho, ho_y, ho_m, ho_pos_m))
    q_v0 = float(qsm_loss_np(pr_v, vy, vm, vm > 0))
    ql_v0 = float(qsm_loss_np(pr_v, vy, vm, late_v))
    nd_v0 = ndcg_by_group(vy, pr_v, vm, (None,))["ndcg"]
    q_live0 = float(qsm_loss_np(live_v, vy, vm, vm > 0))
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    pos_seen = np.add.reduceat(((vy > 0) & (vst > 0)).astype(np.int32), co_v[:-1]) > 0
    print(f"  [BASE MT24*T] CLONE Qm={q_ho0:.5f} | VAL ALL={nd_v0.mean():.5f} LA={nd_v0[late_v].mean():.5f} COLD={nd_v0[~pos_seen].mean():.5f} Q={q_v0:.5f} Ql={ql_v0:.5f}", flush=True)

    def log_res(nm: str, dh: np.ndarray, dv: np.ndarray, dt: np.ndarray, dt_s: float):
        q_ho = float(qsm_loss_np(init_ho + dh, ho_y, ho_m, ho_pos_m))
        sc_v = pr_v + dv
        q_v = float(qsm_loss_np(sc_v, vy, vm, vm > 0))
        ql_v = float(qsm_loss_np(sc_v, vy, vm, late_v))
        nd = ndcg_by_group(vy, sc_v, vm, (None,))["ndcg"]
        par = 100.0 * dt.std() / max(dv.std(), 1e-8)
        d_live = float(qsm_loss_np(live_v + 0.15 * dv, vy, vm, vm > 0)) - q_live0
        print(
            f"  [{nm:22s} {dt_s:4.0f}s] CLONE dQ={q_ho-q_ho0:+.5f} | "
            f"MT24+R15: ALL={nd.mean():.5f}({nd.mean()-nd_v0.mean():+.5f}) LA={nd[late_v].mean():.5f}({nd[late_v].mean()-nd_v0[late_v].mean():+.5f}) "
            f"COLD={nd[~pos_seen].mean():.5f} dQ={q_v-q_v0:+.5f} dQl={ql_v-ql_v0:+.5f} | +0.15@LIVE dQ={d_live:+.5f} par={par:.1f}%",
            flush=True,
        )

    # 1. R15_MT24_LGB_Full
    if not (OUT / "test_R15_MT24_LGB_Full.npy").exists():
        ts = time.time()
        dtr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=init_tr, params={"feature_pre_filter": False}, free_raw_data=False)
        dho = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), init_score=init_ho, reference=dtr, params={"feature_pre_filter": False}, free_raw_data=False)
        bl = lgb.train(
            dict(objective=obj_l, boosting_type="gbdt", num_leaves=95, max_depth=9, min_data_in_leaf=350,
                 learning_rate=0.045, feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
                 lambda_l2=50.0, max_bin=127, num_threads=a.threads, seed=1501, verbose=-1),
            dtr, num_boost_round=1500, valid_sets=[dho],
            feval=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_pos_m)), False),
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
        )
        dh = fc(bl.predict(X_ho, num_iteration=bl.best_iteration), ho_m)
        dv = fc(bl.predict(Xv, num_iteration=bl.best_iteration), vm)
        dt = fc(bl.predict(Xt, num_iteration=bl.best_iteration), tm)
        np.save(OUT / "clone48k_R15_MT24_LGB_Full.npy", dh.astype(np.float32))
        np.save(OUT / "val_R15_MT24_LGB_Full.npy", dv.astype(np.float32))
        np.save(OUT / "test_R15_MT24_LGB_Full.npy", dt.astype(np.float32))
        log_res(f"R15_LGB({bl.best_iteration})", dh, dv, dt, time.time() - ts)
        del dtr, dho, bl; malloc_trim()
    else:
        print("  [SKIP EXISTING] R15_MT24_LGB_Full already saved!", flush=True)

    # 2. R15_MT24_XGB_Full (QuantileDMatrix -> zero dense CSR copy, peak RAM < 38 GB!)
    if not (OUT / "test_R15_MT24_XGB_Full.npy").exists():
        ts = time.time()
        dtr_x = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), base_margin=init_tr.astype(np.float32), max_bin=128)
        dho_x = xgb.QuantileDMatrix(X_ho, label=ho_y.astype(np.float32), base_margin=init_ho.astype(np.float32), ref=dtr_x, max_bin=128)
        bx = xgb.train(
            dict(tree_method="hist", max_depth=6, min_child_weight=250.0, eta=0.045, subsample=0.80,
                 colsample_bytree=0.50, reg_lambda=60.0, max_bin=128, nthread=a.threads, seed=1502, disable_default_eval_metric=1),
            dtr_x, num_boost_round=1400, obj=obj_x,
            custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_pos_m))),
            evals=[(dho_x, "clone")], early_stopping_rounds=50, verbose_eval=200,
        )
        bix = bx.best_iteration + 1
        dh = fc(bx.inplace_predict(X_ho, iteration_range=(0, bix)), ho_m)
        dv = fc(bx.inplace_predict(Xv, iteration_range=(0, bix)), vm)
        dt = fc(bx.inplace_predict(Xt, iteration_range=(0, bix)), tm)
        np.save(OUT / "clone48k_R15_MT24_XGB_Full.npy", dh.astype(np.float32))
        np.save(OUT / "val_R15_MT24_XGB_Full.npy", dv.astype(np.float32))
        np.save(OUT / "test_R15_MT24_XGB_Full.npy", dt.astype(np.float32))
        log_res(f"R15_XGB({bix})", dh, dv, dt, time.time() - ts)
        del dtr_x, dho_x, bx; malloc_trim()
    else:
        print("  [SKIP EXISTING] R15_MT24_XGB_Full already saved!", flush=True)

    # 3. R15_MT24_CB_Full (Oblivious CatBoost depth=7, exact Scroll-MLE baseline!)
    ts = time.time()
    cb_nf = min(a.cb_feeds, len(tr_m))
    cb_rows = int(np.sum(tr_m[:cb_nf]))
    tr_pos_cb = np.add.reduceat(tr_y[:cb_rows].astype(np.float64), np.r_[0, np.cumsum(tr_m[:cb_nf - 1], dtype=np.int64)])
    tr_lbl_cb = (tr_y[:cb_rows].astype(np.float32) / np.maximum(np.repeat(tr_pos_cb, tr_m[:cb_nf]), 1.0).astype(np.float32))
    ho_pos_cb = np.add.reduceat(ho_y.astype(np.float64), np.r_[0, np.cumsum(ho_m[:-1], dtype=np.int64)])
    ho_lbl_cb = np.where(np.repeat(ho_pos_cb > 0, ho_m), ho_y.astype(np.float32) / np.maximum(np.repeat(ho_pos_cb, ho_m), 1.0).astype(np.float32), 0.0)
    ho_w_cb = np.repeat((ho_pos_cb > 0).astype(np.float32), ho_m)
    p_tr_cb = Pool(X_tr[:cb_rows], label=tr_lbl_cb, group_id=np.repeat(np.arange(cb_nf, dtype=np.int32), tr_m[:cb_nf]), baseline=init_tr[:cb_rows].astype(np.float32))
    p_ho_cb = Pool(X_ho, label=ho_lbl_cb, group_id=np.repeat(np.arange(len(ho_m), dtype=np.int32), ho_m), weight=ho_w_cb, baseline=init_ho.astype(np.float32))
    cb = CatBoostRanker(
        loss_function="QuerySoftMax", eval_metric="QuerySoftMax", iterations=1500, learning_rate=0.055,
        depth=7, l2_leaf_reg=30.0, rsm=0.55, border_count=128, thread_count=a.threads, random_seed=1503, verbose=200,
    )
    cb.fit(p_tr_cb, eval_set=p_ho_cb, early_stopping_rounds=60, use_best_model=True)
    dh = fc(cb.predict(X_ho), ho_m); dv = fc(cb.predict(Xv), vm); dt = fc(cb.predict(Xt), tm)
    np.save(OUT / "clone48k_R15_MT24_CB_Full.npy", dh.astype(np.float32))
    np.save(OUT / "val_R15_MT24_CB_Full.npy", dv.astype(np.float32))
    np.save(OUT / "test_R15_MT24_CB_Full.npy", dt.astype(np.float32))
    log_res(f"R15_CB({cb.get_best_iteration()})", dh, dv, dt, time.time() - ts)
    del p_tr_cb, p_ho_cb, cb; malloc_trim()

    # 4. R15_MT24_LGB_TruePop (100% Lag-Proof True-Poplight 296 cols, ZERO g16!)
    ts = time.time()
    dtr_p = lgb.Dataset(X_tr[:, pop_in_full], label=tr_y.astype(np.float32), init_score=init_tr, free_raw_data=True)
    dho_p = lgb.Dataset(X_ho[:, pop_in_full], label=ho_y.astype(np.float32), init_score=init_ho, reference=dtr_p, free_raw_data=False)
    del X_tr; malloc_trim()
    bp = lgb.train(
        dict(objective=obj_l, boosting_type="gbdt", num_leaves=95, max_depth=9, min_data_in_leaf=350,
             learning_rate=0.045, feature_fraction=0.60, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=50.0, max_bin=127, num_threads=a.threads, seed=1504, verbose=-1),
        dtr_p, num_boost_round=1500, valid_sets=[dho_p],
        feval=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_pos_m)), False),
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
    )
    dh = fc(bp.predict(X_ho[:, pop_in_full], num_iteration=bp.best_iteration), ho_m)
    dv = fc(bp.predict(Xv[:, pop_in_full], num_iteration=bp.best_iteration), vm)
    dt = fc(bp.predict(Xt[:, pop_in_full], num_iteration=bp.best_iteration), tm)
    np.save(OUT / "clone48k_R15_MT24_LGB_TruePop.npy", dh.astype(np.float32))
    np.save(OUT / "val_R15_MT24_LGB_TruePop.npy", dv.astype(np.float32))
    np.save(OUT / "test_R15_MT24_LGB_TruePop.npy", dt.astype(np.float32))
    log_res(f"R15_TruePop({bp.best_iteration})", dh, dv, dt, time.time() - ts)

    # Log 3-paradigm Full ensemble immediately!
    dv_ens = (
        0.40 * np.load(OUT / "val_R15_MT24_LGB_Full.npy")
        + 0.35 * np.load(OUT / "val_R15_MT24_XGB_Full.npy")
        + 0.25 * np.load(OUT / "val_R15_MT24_CB_Full.npy")
    )
    dt_ens = (
        0.40 * np.load(OUT / "test_R15_MT24_LGB_Full.npy")
        + 0.35 * np.load(OUT / "test_R15_MT24_XGB_Full.npy")
        + 0.25 * np.load(OUT / "test_R15_MT24_CB_Full.npy")
    )
    dh_ens = (
        0.40 * np.load(OUT / "clone48k_R15_MT24_LGB_Full.npy")
        + 0.35 * np.load(OUT / "clone48k_R15_MT24_XGB_Full.npy")
        + 0.25 * np.load(OUT / "clone48k_R15_MT24_CB_Full.npy")
    )
    log_res("R15_ENS3_FULL", dh_ens, dv_ens, dt_ens, time.time() - t0)
    print(f"\n[DONE R15_MT24_PureScroll Suite in {(time.time()-t0)/60:.1f}m! Saved to {OUT}]", flush=True)


if __name__ == "__main__":
    main()
