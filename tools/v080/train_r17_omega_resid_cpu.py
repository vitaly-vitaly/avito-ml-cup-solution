#!/usr/bin/env python3
"""v080 GEN-12 OMEGA ENGINE (Local CPU, $0 GPU, Peak RAM < 42 GiB):
`R17_Omega_Orth` — 4-Family Exact-QSM Orthogonal Residual Suite directly above our 5-Arch
`gen11_super_teacher_fp16.npy` (`ALL=0.40201, LATE=0.40196, Q=3.69960, Ql=3.69328`, ZERO val labels!)
with Unconfounded Randomized Scroll-MLE (`0.65 * beta_mle[pos]`)!

Upgrades over R15 (single MT24) & R16 (weak 0.3979 CleanSuper):
  1. BASE PRIOR = `gen11_super_teacher_fp16` (+0.0041 ALL / -0.0195 QSM stronger than R16's 0.3979 base!)
  2. Exact `corr=1.000000` train/val/test parity via `reconstruct_gen11_teacher_vt`.
  3. 4 Orthogonal Exact-QSM Residual Families:
       - `R17_Omega_LGB_Full` (GBDT leaves=95)
       - `R17_Omega_LGB_ET_Full` (ExtraTrees randomized splits leaves=127)
       - `R17_Omega_XGB_Full` (XGBoost depth=6 QuantileDMatrix)
       - `R17_Omega_LGB_TruePop` (294 lag-proof zero-pop cols for Private Day 25-29!)
  4. Strict `< 42 GiB` peak RAM (`165k` pos feeds, `QuantileDMatrix`, `max_bin=128`, `malloc_trim()`).
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "22")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "22")
os.environ.setdefault("MKL_NUM_THREADS", "22")

import argparse
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
BASE = Path("/data/avito_v049_cpu")
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCR70 = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
OUT = OUT80 / "r17_omega_orth"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.train_v5_standalone_292k_cpu import feed_z_and_gap
from tools.v080.train_s1_omega_lambdarank_cpu import reconstruct_gen11_teacher_vt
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
    ap.add_argument("--threads", type=int, default=22)
    ap.add_argument("--max-tr-feeds", type=int, default=165000)
    ap.add_argument("--scroll-alpha", type=float, default=0.65)
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(a.threads)
    t0 = time.time()

    _, _, late_v = val_splits(str(NN))
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    vst = np.load(NN / "val/st_ic.npy").astype(np.int32)
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), vm)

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
    rng = np.random.default_rng(2097)
    tr_f = np.sort(rng.choice(tr_cand, size=min(a.max_tr_feeds, len(tr_cand)), replace=False))

    full_m, pop_m = make_clean_masks(420)
    print(
        f"=== Gen-12 OMEGA Engine: R17_Omega_Orth Exact-QSM Residuals (gen11_super_teacher 0.40201, scroll={a.scroll_alpha}) ===\n"
        f"    tr_pos={len(tr_f):,}/{len(tr_cand):,} ho={len(ho_f):,} | cols: full={int(full_m.sum())}+2 pop={int(pop_m.sum())} | th={a.threads}",
        flush=True,
    )

    t_mm = np.load(OUT80 / "gpu_outputs/gen11_super_teacher_fp16.npy", mmap_mode="r")
    pr_v_raw, pr_t_raw = reconstruct_gen11_teacher_vt(vm, tm)
    pr_v_raw = fc(pr_v_raw.astype(np.float64), vm)
    pr_t_raw = fc(pr_t_raw.astype(np.float64), tm)

    beta_mle = np.load(OUT80 / "exact_scroll_mle_v2.npz")["beta_mle"].astype(np.float64)
    pos292 = np.load(OUT80 / "train_292k_pos.npy").astype(np.int32)
    tr_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
    ho_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    scroll_tr = a.scroll_alpha * beta_mle[np.clip(pos292[tr_loc], 0, len(beta_mle) - 1)]
    scroll_ho = a.scroll_alpha * beta_mle[np.clip(pos292[ho_loc], 0, len(beta_mle) - 1)]

    pr_tr_raw = np.asarray(t_mm[tr_rows_292k[tr_loc]], dtype=np.float64)
    pr_ho_raw = np.asarray(t_mm[tr_rows_292k[ho_loc]], dtype=np.float64)

    # Calibrate scalar temperature strictly on 20k train_292k slice (ZERO val labels!)
    cal_f = tr_f[::max(1, len(tr_f) // 20000)][:20000]
    cal_loc = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in cal_f])
    cal_sb = a.scroll_alpha * beta_mle[np.clip(pos292[cal_loc], 0, len(beta_mle) - 1)]
    cal_pr = np.asarray(t_mm[tr_rows_292k[cal_loc]], dtype=np.float64)
    cal_y = y292[cal_loc]
    cal_m = m292[cal_f]
    cal_pm = np.add.reduceat(cal_y.astype(np.int32), np.r_[0, np.cumsum(cal_m)[:-1]]) > 0
    t_opt = float(minimize_scalar(lambda t: float(qsm_loss_np(cal_pr * t + cal_sb, cal_y, cal_m, cal_pm)), bounds=(0.5, 2.0), method="bounded").x)
    print(f"  [Omega Prior Calib] T_opt={t_opt:.4f} (strictly on tr_292k w/ {a.scroll_alpha}*beta_mle!)", flush=True)

    pr_tr = pr_tr_raw * t_opt
    pr_ho = pr_ho_raw * t_opt
    pr_v = pr_v_raw * t_opt
    pr_t = pr_t_raw * t_opt
    init_tr = pr_tr + scroll_tr
    init_ho = pr_ho + scroll_ho
    del pr_tr_raw, pr_ho_raw, pos292, tr_loc, ho_loc, cal_loc, cal_sb, cal_pr, cal_y, cal_m, cal_pm

    pop_in_full = np.r_[pop_m[full_m], False, False]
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
    nd_live0 = ndcg_by_group(vy, live_v, vm, (None,))["ndcg"].mean()
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    pos_seen = np.add.reduceat(((vy > 0) & (vst > 0)).astype(np.int32), co_v[:-1]) > 0
    print(f"  [BASE Omega*T] CLONE Qm={q_ho0:.5f} | VAL ALL={nd_v0.mean():.5f} LA={nd_v0[late_v].mean():.5f} COLD={nd_v0[~pos_seen].mean():.5f} Q={q_v0:.5f} Ql={ql_v0:.5f}", flush=True)

    def log_res(nm: str, dh: np.ndarray, dv: np.ndarray, dt: np.ndarray, dt_s: float):
        q_ho = float(qsm_loss_np(init_ho + dh, ho_y, ho_m, ho_pos_m))
        sc_v = pr_v + dv
        q_v = float(qsm_loss_np(sc_v, vy, vm, vm > 0))
        ql_v = float(qsm_loss_np(sc_v, vy, vm, late_v))
        nd = ndcg_by_group(vy, sc_v, vm, (None,))["ndcg"]
        par = 100.0 * dt.std() / max(dv.std(), 1e-8)
        d_live = float(qsm_loss_np(live_v + 0.15 * dv, vy, vm, vm > 0)) - q_live0
        d_nd_live = float(ndcg_by_group(vy, live_v + 0.15 * dv, vm, (None,))["ndcg"].mean()) - nd_live0
        print(
            f"  [{nm:24s} {dt_s:4.0f}s] CLONE dQ={q_ho-q_ho0:+.5f} | "
            f"OM+R17: ALL={nd.mean():.5f}({nd.mean()-nd_v0.mean():+.5f}) LA={nd[late_v].mean():.5f}({nd[late_v].mean()-nd_v0[late_v].mean():+.5f}) "
            f"COLD={nd[~pos_seen].mean():.5f} dQ={q_v-q_v0:+.5f} dQl={ql_v-ql_v0:+.5f} | +0.15@LIVE dQ={d_live:+.5f} dND={d_nd_live:+.5f} par={par:.1f}%",
            flush=True,
        )

    # 1. R17_Omega_LGB_Full
    ts = time.time()
    dtr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=init_tr, params={"feature_pre_filter": False}, free_raw_data=False)
    dho = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), init_score=init_ho, reference=dtr, params={"feature_pre_filter": False}, free_raw_data=False)
    bl = lgb.train(
        dict(objective=obj_l, boosting_type="gbdt", num_leaves=95, max_depth=9, min_data_in_leaf=350,
             learning_rate=0.045, feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=55.0, max_bin=127, num_threads=a.threads, seed=1701, verbose=-1),
        dtr, num_boost_round=1400, valid_sets=[dho],
        feval=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_pos_m)), False),
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
    )
    dh = fc(bl.predict(X_ho, num_iteration=bl.best_iteration), ho_m)
    dv = fc(bl.predict(Xv, num_iteration=bl.best_iteration), vm)
    dt = fc(bl.predict(Xt, num_iteration=bl.best_iteration), tm)
    np.save(OUT / "clone48k_R17_Omega_LGB_Full.npy", dh.astype(np.float32))
    np.save(OUT / "val_R17_Omega_LGB_Full.npy", dv.astype(np.float32))
    np.save(OUT / "test_R17_Omega_LGB_Full.npy", dt.astype(np.float32))
    log_res(f"R17_LGB({bl.best_iteration})", dh, dv, dt, time.time() - ts)
    del bl

    # 2. R17_Omega_LGB_ET_Full (ExtraTrees randomized splits — high orthogonal diversity!)
    ts = time.time()
    bet = lgb.train(
        dict(objective=obj_l, boosting_type="gbdt", extra_trees=True, num_leaves=127, max_depth=10, min_data_in_leaf=350,
             learning_rate=0.045, feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=55.0, max_bin=127, num_threads=a.threads, seed=1702, verbose=-1),
        dtr, num_boost_round=1500, valid_sets=[dho],
        feval=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_pos_m)), False),
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
    )
    dh = fc(bet.predict(X_ho, num_iteration=bet.best_iteration), ho_m)
    dv = fc(bet.predict(Xv, num_iteration=bet.best_iteration), vm)
    dt = fc(bet.predict(Xt, num_iteration=bet.best_iteration), tm)
    np.save(OUT / "clone48k_R17_Omega_LGB_ET_Full.npy", dh.astype(np.float32))
    np.save(OUT / "val_R17_Omega_LGB_ET_Full.npy", dv.astype(np.float32))
    np.save(OUT / "test_R17_Omega_LGB_ET_Full.npy", dt.astype(np.float32))
    log_res(f"R17_LGB_ET({bet.best_iteration})", dh, dv, dt, time.time() - ts)
    del dtr, dho, bet; malloc_trim()

    # 3. R17_Omega_XGB_Full (QuantileDMatrix < 42 GiB!)
    ts = time.time()
    dtr_x = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), base_margin=init_tr.astype(np.float32), max_bin=128)
    dho_x = xgb.QuantileDMatrix(X_ho, label=ho_y.astype(np.float32), base_margin=init_ho.astype(np.float32), ref=dtr_x, max_bin=128)
    bx = xgb.train(
        dict(tree_method="hist", max_depth=6, min_child_weight=250.0, eta=0.045, subsample=0.80,
             colsample_bytree=0.50, reg_lambda=65.0, max_bin=128, nthread=a.threads, seed=1703, disable_default_eval_metric=1),
        dtr_x, num_boost_round=1300, obj=obj_x,
        custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_pos_m))),
        evals=[(dho_x, "clone")], early_stopping_rounds=50, verbose_eval=200,
    )
    bix = bx.best_iteration + 1
    dh = fc(bx.inplace_predict(X_ho, iteration_range=(0, bix)), ho_m)
    dv = fc(bx.inplace_predict(Xv, iteration_range=(0, bix)), vm)
    dt = fc(bx.inplace_predict(Xt, iteration_range=(0, bix)), tm)
    np.save(OUT / "clone48k_R17_Omega_XGB_Full.npy", dh.astype(np.float32))
    np.save(OUT / "val_R17_Omega_XGB_Full.npy", dv.astype(np.float32))
    np.save(OUT / "test_R17_Omega_XGB_Full.npy", dt.astype(np.float32))
    log_res(f"R17_XGB({bix})", dh, dv, dt, time.time() - ts)
    del dtr_x, dho_x, bx; malloc_trim()

    # 4. R17_Omega_LGB_TruePop (294 lag-proof zero-pop cols!)
    ts = time.time()
    dtr_p = lgb.Dataset(X_tr[:, pop_in_full], label=tr_y.astype(np.float32), init_score=init_tr, free_raw_data=True)
    dho_p = lgb.Dataset(X_ho[:, pop_in_full], label=ho_y.astype(np.float32), init_score=init_ho, reference=dtr_p, free_raw_data=False)
    del X_tr; malloc_trim()
    bp = lgb.train(
        dict(objective=obj_l, boosting_type="gbdt", num_leaves=95, max_depth=9, min_data_in_leaf=350,
             learning_rate=0.045, feature_fraction=0.60, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=55.0, max_bin=127, num_threads=a.threads, seed=1704, verbose=-1),
        dtr_p, num_boost_round=1400, valid_sets=[dho_p],
        feval=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_pos_m)), False),
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
    )
    dh = fc(bp.predict(X_ho[:, pop_in_full], num_iteration=bp.best_iteration), ho_m)
    dv = fc(bp.predict(Xv[:, pop_in_full], num_iteration=bp.best_iteration), vm)
    dt = fc(bp.predict(Xt[:, pop_in_full], num_iteration=bp.best_iteration), tm)
    np.save(OUT / "clone48k_R17_Omega_LGB_TruePop.npy", dh.astype(np.float32))
    np.save(OUT / "val_R17_Omega_LGB_TruePop.npy", dv.astype(np.float32))
    np.save(OUT / "test_R17_Omega_LGB_TruePop.npy", dt.astype(np.float32))
    log_res(f"R17_TruePop({bp.best_iteration})", dh, dv, dt, time.time() - ts)

    dv_ens = 0.35 * np.load(OUT / "val_R17_Omega_LGB_Full.npy") + 0.30 * np.load(OUT / "val_R17_Omega_LGB_ET_Full.npy") + 0.35 * np.load(OUT / "val_R17_Omega_XGB_Full.npy")
    dt_ens = 0.35 * np.load(OUT / "test_R17_Omega_LGB_Full.npy") + 0.30 * np.load(OUT / "test_R17_Omega_LGB_ET_Full.npy") + 0.35 * np.load(OUT / "test_R17_Omega_XGB_Full.npy")
    dh_ens = 0.35 * np.load(OUT / "clone48k_R17_Omega_LGB_Full.npy") + 0.30 * np.load(OUT / "clone48k_R17_Omega_LGB_ET_Full.npy") + 0.35 * np.load(OUT / "clone48k_R17_Omega_XGB_Full.npy")
    log_res("R17_OMEGA_ENS3", dh_ens, dv_ens, dt_ens, time.time() - t0)
    print(f"\n[DONE R17_Omega_Orth Suite in {(time.time()-t0)/60:.1f}m! Saved to {OUT}]", flush=True)


if __name__ == "__main__":
    main()
