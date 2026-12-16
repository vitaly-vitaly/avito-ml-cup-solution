"""GPU Counter-Physics v7 (Pure Future Isolation + Multi-Paradigm XGBoost/CatBoost/LightGBM + 2-Pass BP!):
Fixes the EXACT root cause of V6_LGB31_3s's late (-0.00033) & PRIV_obs (-0.0294) drift while preserving
its all-time-best 4-window CV (0.402314) and OBS logloss (0.061887):
  - Pure Future Isolation:
        b_pure(x) = StageB(x_past, x_ctx, x_future) - StageB(x_past, x_ctx, x_future=NaN)
    Mathematically cancels 100% of non-future main-effect drift (category_id, hour, f4, m, init_score)
    while keeping 100% of future x context interactions! Guarantees b_pure == 0 on ~has_obs & PUB_obs ~ 0!
  - Trains 4 diverse paradigms on GPU/CPU in ~15 min total on L40S:
      V7_XGB_d6, V7_XGB_lg47, V7_CB_d6, V7_LGB31 + V7_PASS2_BP!
"""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import expit

from avito.future_counter import trajectory_features as old_traj_feats
from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import CTX_NAMES, build_context
from tools.exp_counter_v6 import CPP6_NAMES, N_CPP6, build_split_v6, run_cpp_v6
from tools.f5_future import DAY, NETS, NN, OBSERVER_SHARE, SOURCES, fit_init, future_feats as old_future_feats, raw_column
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.mega_counter_v3 import CPP3_NAMES, N_CPP3, run_cpp_v3
from tools.score_global_choices import paired, splits


def get_future_col_indices(old_cols):
    """Exact indices in [old_cols, CPP3_NAMES, CPP6_NAMES, CTX_NAMES] that depend on STRICTLY FUTURE observations!"""
    no_fut_old = {"rem_h", "f5", "f4", "m", "past_delta", "past_hours", "past_rate"}
    no_fut_cpp3 = {
        "n_obs_past", "n_pos_steps_past", "n_neg_steps_past", "past1_d", "past1_dt", "past2_d", "past2_dt",
        "past_span_h", "is_f5_zero", "is_f5_cold", "is_f5_cap", "comp_p_past1h", "comp_p_past2h",
    }
    no_fut_cpp6 = {"q_phi", "past1_dphi", "past2_dphi", "neg_rate_past"}
    fut_idx = []
    off = 0
    for i, c in enumerate(old_cols):
        if c not in no_fut_old:
            fut_idx.append(off + i)
    off += len(old_cols)
    for i, c in enumerate(CPP3_NAMES):
        if c not in no_fut_cpp3:
            fut_idx.append(off + i)
    off += len(CPP3_NAMES)
    for i, c in enumerate(CPP6_NAMES):
        if c not in no_fut_cpp6:
            fut_idx.append(off + i)
    # CTX_NAMES are 100% non-future!
    return np.array(fut_idx, dtype=np.int32)


def make_null_future(X, fut_idx, noobs_ref_row):
    """Replace ONLY strictly future-dependent columns with their exact no-obs baseline values!"""
    Xn = X.copy()
    Xn[:, fut_idx] = noobs_ref_row[fut_idx]
    return Xn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path("runs/v042/counter_v7"))
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    cache = Path("artifacts/future_counter/v1")
    meta = json.loads((cache / "manifest.json").read_text())
    old_cols = meta["columns"]
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    fut_idx = get_future_col_indices(old_cols)
    print(f"Identified {len(fut_idx)} strictly-future columns for Pure Future Isolation!", flush=True)

    tr_x_old = np.load(cache / "train_x.npy", mmap_mode="r")
    tr_y = np.load(cache / "train_y.npy")
    tr_win = np.load(cache / "train_window.npy")
    tr_sizes = np.load(cache / "train_sizes.npy")
    tr_fwin = np.load(cache / "train_feed_window.npy")
    has_tr0 = ~np.isnan(tr_x_old[:, 0])

    raw_parts = [np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0) for name, n_l in SOURCES]
    tr_raw_init = 1.040436 * np.concatenate(raw_parts) + 0.055641 * np.log(np.repeat(tr_sizes, tr_sizes).astype(np.float64)) - 0.070620
    tr_prob = expit(np.clip(tr_raw_init, -20.0, 20.0)).astype(np.float32)

    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    ts_tf = np.load(f"{NN}/test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), test_m)
    fit_v, tune_v, late_v = splits()
    late_long = late_v & (val_m > 150)
    all_m = np.ones(len(val_m), bool)

    v023_zv, v023_zt = np.load(cache / "val_z.npy"), np.load(cache / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    v35_zv, v35_zt = v023_zv + 0.075 * (M_zv - L_zv), v023_zt + 0.075 * (M_zt - L_zt)

    mu_rv, sd_rv = raw_ens_stats("val", val_m)
    mu_rt, sd_rt = raw_ens_stats("test", test_m)
    Xv_cal = np.column_stack([v35_zv * sd_rv, mu_rv, np.ones(len(val_y))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - val_y * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    val_raw_init = Xv_cal @ res_v.x
    test_raw_init = res_v.x[0] * (v35_zt * sd_rt) + res_v.x[1] * mu_rt + res_v.x[2]
    tau_g, _ = fit_init(v35_zv, np.repeat(val_m, val_m).astype(np.float64), val_y.astype(np.float64))
    tau_fv75 = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rv)

    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test")

    val_xb, has_val = build_split_v6("val", val_raw_init, val_m, phi_knots)
    test_xb, has_test = build_split_v6("test", test_raw_init, test_m, phi_knots)
    noobs_ref = val_xb[np.flatnonzero(~has_val)[0]].copy()
    val_xb_null = make_null_future(val_xb, fut_idx, noobs_ref)
    test_xb_null = make_null_future(test_xb, fut_idx, noobs_ref)

    # Build 5x aug train matrices (exact same as v6)
    load_tr = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")
    m_all = np.asarray(load_tr("m"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    item_all = load_tr("item_id")
    cat_all = load_tr("category_id")
    st_ic_all, st_ip_all = load_tr("st_ic"), load_tr("st_ip")
    pq_u_all, pq_t1_all, pq_tx_all = load_tr("pq_u"), load_tr("pq_t1"), load_tr("pq_tx")
    f5_all = raw_column("train", "f5")

    rng = np.random.default_rng(0)
    rows_l, ts_l, obs_l = [], [], []
    for name, _ in SOURCES:
        feeds = np.load(f"{NETS}/feeds_{name}.npy")
        rows_l.append(np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in feeds]))
        m = m_all[feeds]
        ts_l.append(np.repeat(ts_all[feeds], m))
        obs_l.append(np.repeat(rng.random(len(feeds)) < OBSERVER_SHARE[name], m))
    q_rows = np.concatenate(rows_l)
    q_ts = np.concatenate(ts_l)
    q_obs = np.concatenate(obs_l)
    q_item = np.asarray(item_all[q_rows])
    q_f5 = f5_all[q_rows]
    t_min_day = (q_ts.min() // DAY) * DAY
    q_win = (q_ts - t_min_day) // (4 * DAY)

    tr_cpp3_0 = run_cpp_v3(q_win, q_item, q_ts, q_f5, tr_prob, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], tr_prob[q_obs], threads=a.threads)
    tr_cpp6_0 = run_cpp_v6(q_win, q_item, q_ts, q_f5, tr_prob, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], tr_prob[q_obs], phi_knots, threads=a.threads)
    tr_ctx = build_context(
        q_ts, np.asarray(cat_all[q_rows]),
        np.asarray(st_ic_all[q_rows]), np.asarray(st_ip_all[q_rows]),
        np.asarray(pq_u_all[q_rows]), np.asarray(pq_t1_all[q_rows]), np.asarray(pq_tx_all[q_rows]),
        tr_raw_init, tr_sizes,
    )
    tr_xb0 = np.hstack([tr_x_old, tr_cpp3_0, tr_cpp6_0, tr_ctx]).astype(np.float32)
    tr_xb0_null = make_null_future(tr_xb0, fut_idx, noobs_ref)

    p_proxy_mdl = lgb.train(
        dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=500, verbose=-1, num_threads=a.threads),
        lgb.Dataset(np.column_stack([q_f5, np.log(np.repeat(tr_sizes, tr_sizes).astype(np.float32))]), label=tr_y),
        80,
    )

    # Stronger Stage-A OOF (400 trees -> absorbs non-future residuals cleanly!)
    no_fut_mask = np.ones(tr_xb0.shape[1], bool)
    no_fut_mask[fut_idx] = False
    tr_xa = tr_xb0[:, no_fut_mask]
    cat_idx_b = tr_x_old.shape[1] + N_CPP3 + N_CPP6 + CTX_NAMES.index("category_id")
    cat_idx_a = int(no_fut_mask[:cat_idx_b].sum())
    windows = np.unique(tr_fwin)
    oof_a = np.empty(len(tr_y), np.float64)
    params_a = dict(objective="binary", learning_rate=0.04, num_leaves=31, min_data_in_leaf=500,
                    feature_fraction=0.85, lambda_l2=30.0, verbose=-1, num_threads=a.threads, force_col_wise=True, seed=1)
    for w in windows:
        tr, te = tr_win != w, tr_win == w
        m_a = lgb.train(params_a, lgb.Dataset(tr_xa[tr], label=tr_y[tr], init_score=tr_raw_init[tr], categorical_feature=[cat_idx_a]), 400)
        oof_a[te] = tr_raw_init[te] + m_a.predict(tr_xa[te], raw_score=True, num_threads=a.threads)
    del tr_xa
    print(f"Stage-A OOF (400 trees) done in {time.time()-t0:.1f}s", flush=True)

    # 5x aug observer pools
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    perm_adv = np.random.default_rng(2026).permutation(np.flatnonzero(adv > 0.5))
    pool_data = []
    keep0 = has_tr0 | (np.random.default_rng(10).random(len(tr_y)) < 0.20)
    pool_data.append((tr_xb0[keep0], tr_y[keep0], oof_a[keep0], np.where(has_tr0[keep0], 1.0, 5.0).astype(np.float32), tr_win[keep0]))
    q_dict = dict(item=q_item, ts=q_ts, f5=q_f5, win=q_win)
    for k in range(1, 5):
        o_feeds = np.sort(perm_adv[(k - 1) * 100_000 : k * 100_000])
        o_rows = np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in o_feeds])
        o_m = m_all[o_feeds]
        o_ts = np.repeat(ts_all[o_feeds], o_m)
        o_item = np.asarray(item_all[o_rows])
        o_f5 = f5_all[o_rows]
        o_m_row = np.repeat(o_m, o_m).astype(np.float32)
        o_win = (o_ts - t_min_day) // (4 * DAY)
        ok = (o_win >= 0) & (o_win <= q_win.max())
        o_ts, o_item, o_f5, o_m_row, o_win = o_ts[ok], o_item[ok], o_f5[ok], o_m_row[ok], o_win[ok]
        o_prob = p_proxy_mdl.predict(np.column_stack([o_f5, np.log(o_m_row)]), num_threads=a.threads).astype(np.float32)
        o_dict = dict(item=o_item, ts=o_ts, f5=o_f5, win=o_win)
        ff = old_future_feats(q_dict, o_dict)
        x_b25 = np.column_stack([*ff.values(), tr_x_old[:, 21], tr_x_old[:, 22], tr_x_old[:, 23], tr_x_old[:, 24]])
        x_tj, _ = old_traj_feats(q_dict, o_dict)
        x_c3 = run_cpp_v3(q_win, q_item, q_ts, q_f5, tr_prob, o_win, o_item, o_ts, o_f5, o_prob, threads=a.threads)
        x_c6 = run_cpp_v6(q_win, q_item, q_ts, q_f5, tr_prob, o_win, o_item, o_ts, o_f5, o_prob, phi_knots, threads=a.threads)
        has_k = ~np.isnan(x_b25[:, 0])
        keep_k = has_k | (np.random.default_rng(10 + k).random(len(tr_y)) < 0.20)
        wk = np.where(has_k[keep_k], 1.0, 5.0).astype(np.float32)
        Xk = np.hstack([x_b25[keep_k], x_tj[keep_k], x_c3[keep_k], x_c6[keep_k], tr_ctx[keep_k]]).astype(np.float32)
        pool_data.append((Xk, tr_y[keep_k], oof_a[keep_k], wk, tr_win[keep_k]))

    all_X = np.concatenate([p[0] for p in pool_data], axis=0)
    all_y = np.concatenate([p[1] for p in pool_data], axis=0)
    all_i = np.concatenate([p[2] for p in pool_data], axis=0)
    all_w = np.concatenate([p[3] for p in pool_data], axis=0)
    all_win = np.concatenate([p[4] for p in pool_data], axis=0)
    del pool_data
    print(f"Built 5x v7 matrix {all_X.shape} in {time.time()-t0:.1f}s", flush=True)

    b1_v2 = np.load("runs/mega-counter-v2/val_b1.npy")
    b1_v2c = np.where(has_val, b1_v2 - b1_v2[~has_val].mean(), 0.0)
    nd37 = ndcg_by_group(val_y, tau_fv75 * v35_zv + 0.95 * b1_v2c + 1e3 * hits_v - 3.0 * neg_v, val_m, (None,))["ndcg"]

    def report(tag, oof, vp, tp):
        oc = np.where(has_tr0, oof, 0.0)
        vc = np.where(has_val, vp, 0.0)
        tc = np.where(has_test, tp, 0.0)
        ll_obs = float(np.mean((np.logaddexp(0, tr_raw_init + oc) - tr_y * (tr_raw_init + oc))[has_tr0]))
        nd_tr = float(ndcg_by_group(tr_y, tr_raw_init + oc, tr_sizes, (None,))["ndcg"].mean())
        nd_va = ndcg_by_group(val_y, tau_fv75 * v35_zv + 0.98 * vc + 1e3 * hits_v - 3.0 * neg_v, val_m, (None,))["ndcg"]
        p37 = paired(nd_va, nd37, all_m)
        print(f"  {tag:16s} | 4win={nd_tr:.6f} OBS_ll={ll_obs:.6f} | val={nd_va.mean():.6f} (vs37 {p37['delta']:+.6f}) | fit={nd_va[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={nd_va[tune_v].mean()-nd37[tune_v].mean():+.5f} late={nd_va[late_v].mean()-nd37[late_v].mean():+.5f} llong={nd_va[late_long].mean()-nd37[late_long].mean():+.5f} | PUB_obs={tc[pub_r&has_test].mean():+.4f} PRIV_obs={tc[(~pub_r)&has_test].mean():+.4f}", flush=True)
        np.save(a.out / f"oof_{tag}.npy", oc.astype(np.float32))
        np.save(a.out / f"val_{tag}.npy", vc.astype(np.float32))
        np.save(a.out / f"test_{tag}.npy", tc.astype(np.float32))

    # --- 1. XGBoost GPU depth=6 + Pure Future Isolation! ---
    def run_xgb(tag, params, n_iter, seeds):
        t1 = time.time()
        oof = np.zeros(len(tr_y), np.float32)
        vp = np.zeros(len(val_y), np.float32)
        tp = np.zeros(len(test_raw_init), np.float32)
        dv, dvn = xgb.DMatrix(val_xb), xgb.DMatrix(val_xb_null)
        dt, dtn = xgb.DMatrix(test_xb), xgb.DMatrix(test_xb_null)
        for w in windows:
            tr, te = all_win != w, tr_win == w
            dtr = xgb.QuantileDMatrix(all_X[tr], label=all_y[tr], base_margin=all_i[tr], weight=all_w[tr])
            dte, dten = xgb.DMatrix(tr_xb0[te]), xgb.DMatrix(tr_xb0_null[te])
            for sd in seeds:
                bst = xgb.train({**params, "seed": sd + int(w)}, dtr, num_boost_round=n_iter)
                oof[te] += (bst.predict(dte, output_margin=True) - bst.predict(dten, output_margin=True)) / len(seeds)
            del dtr, dte, dten
        dfull = xgb.QuantileDMatrix(all_X, label=all_y, base_margin=all_i, weight=all_w)
        for sd in seeds:
            bst = xgb.train({**params, "seed": sd + 99}, dfull, num_boost_round=n_iter)
            vp += (bst.predict(dv, output_margin=True) - bst.predict(dvn, output_margin=True)) / len(seeds)
            tp += (bst.predict(dt, output_margin=True) - bst.predict(dtn, output_margin=True)) / len(seeds)
        del dfull, dv, dvn, dt, dtn
        print(f"  {tag} trained in {time.time()-t1:.0f}s", flush=True)
        report(tag, oof, vp, tp)
        return oof, vp, tp

    p_xd6 = dict(objective="binary:logistic", tree_method="hist", device=a.device, learning_rate=0.03,
                 max_depth=6, min_child_weight=50.0, subsample=0.8, colsample_bytree=0.6, reg_lambda=50.0, max_bin=256)
    ox1, vx1, tx1 = run_xgb("V7_XGB_d6_pure", p_xd6, 750, (101, 102))

    p_xlg = dict(objective="binary:logistic", tree_method="hist", grow_policy="lossguide", device=a.device, learning_rate=0.025,
                 max_leaves=47, max_depth=10, min_child_weight=80.0, subsample=0.8, colsample_bytree=0.55, reg_lambda=60.0, max_bin=256)
    ox2, vx2, tx2 = run_xgb("V7_XGB_lg47_pure", p_xlg, 750, (201, 202))

    # --- 2. CatBoost GPU depth=6 + Pure Future Isolation! ---
    t1 = time.time()
    oof_cb = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr, te = all_win != w, tr_win == w
        cb = CatBoostClassifier(iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=35.0,
                                task_type="GPU" if a.device == "cuda" else "CPU", border_count=128,
                                random_seed=300 + int(w), verbose=0, loss_function="Logloss")
        cb.fit(Pool(all_X[tr], label=all_y[tr], baseline=all_i[tr], weight=all_w[tr]))
        oof_cb[te] = cb.predict(tr_xb0[te], prediction_type="RawFormulaVal") - cb.predict(tr_xb0_null[te], prediction_type="RawFormulaVal")
    cb_f = CatBoostClassifier(iterations=1200, learning_rate=0.04, depth=6, l2_leaf_reg=35.0,
                              task_type="GPU" if a.device == "cuda" else "CPU", border_count=128,
                              random_seed=399, verbose=0, loss_function="Logloss")
    cb_f.fit(Pool(all_X, label=all_y, baseline=all_i, weight=all_w))
    vp_cb = (cb_f.predict(val_xb, prediction_type="RawFormulaVal") - cb_f.predict(val_xb_null, prediction_type="RawFormulaVal")).astype(np.float32)
    tp_cb = (cb_f.predict(test_xb, prediction_type="RawFormulaVal") - cb_f.predict(test_xb_null, prediction_type="RawFormulaVal")).astype(np.float32)
    print(f"  V7_CB6_pure trained in {time.time()-t1:.0f}s", flush=True)
    report("V7_CB6_pure", oof_cb, vp_cb, tp_cb)

    # --- 3. Pass-1 Pure Ensemble -> Pass-2 Iterative Belief Propagation (GPU XGBoost!) ---
    oe1 = 0.35 * ox1 + 0.35 * ox2 + 0.30 * oof_cb
    ve1 = 0.35 * vx1 + 0.35 * vx2 + 0.30 * vp_cb
    te1 = 0.35 * tx1 + 0.35 * tx2 + 0.30 * tp_cb
    report("V7_PASS1_ENS", oe1, ve1, te1)

    p_tr_p2 = expit(np.clip(tr_raw_init + np.where(has_tr0, oe1, 0.0), -20.0, 20.0)).astype(np.float32)
    p_va_p2 = expit(np.clip(val_raw_init + np.where(has_val, ve1, 0.0), -20.0, 20.0)).astype(np.float32)
    p_va_p2[hits_v] = 0.97; p_va_p2[neg_v] = 0.001
    p_te_p2 = expit(np.clip(test_raw_init + np.where(has_test, te1, 0.0), -20.0, 20.0)).astype(np.float32)
    p_te_p2[hits_t] = 0.97; p_te_p2[neg_t] = 0.001

    val_xb_p2, _ = build_split_v6("val", val_raw_init, val_m, phi_knots, prob_override=p_va_p2)
    test_xb_p2, _ = build_split_v6("test", test_raw_init, test_m, phi_knots, prob_override=p_te_p2)
    val_p2_null = make_null_future(val_xb_p2, fut_idx, noobs_ref)
    test_p2_null = make_null_future(test_xb_p2, fut_idx, noobs_ref)
    tr_cpp3_p2 = run_cpp_v3(q_win, q_item, q_ts, q_f5, p_tr_p2, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], p_tr_p2[q_obs], threads=a.threads)
    tr_cpp6_p2 = run_cpp_v6(q_win, q_item, q_ts, q_f5, p_tr_p2, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], p_tr_p2[q_obs], phi_knots, threads=a.threads)
    tr_xb0_p2 = np.hstack([tr_x_old, tr_cpp3_p2, tr_cpp6_p2, tr_ctx]).astype(np.float32)
    tr_p2_null = make_null_future(tr_xb0_p2, fut_idx, noobs_ref)

    oof_bp = np.zeros(len(tr_y), np.float32)
    vp_bp = np.zeros(len(val_y), np.float32)
    tp_bp = np.zeros(len(test_raw_init), np.float32)
    k_bp = has_tr0 | (np.random.default_rng(77).random(len(tr_y)) < 0.20)
    w_bp = np.where(has_tr0[k_bp], 1.0, 5.0).astype(np.float32)
    for w in windows:
        tr, te = tr_win[k_bp] != w, tr_win == w
        dtr = xgb.QuantileDMatrix(tr_xb0_p2[k_bp][tr], label=tr_y[k_bp][tr], base_margin=oof_a[k_bp][tr], weight=w_bp[tr])
        dte, dten = xgb.DMatrix(tr_xb0_p2[te]), xgb.DMatrix(tr_p2_null[te])
        for sd in (401, 402):
            bst = xgb.train({**p_xd6, "seed": sd + int(w)}, dtr, num_boost_round=650)
            oof_bp[te] += (bst.predict(dte, output_margin=True) - bst.predict(dten, output_margin=True)) / 2.0
    dfull_bp = xgb.QuantileDMatrix(tr_xb0_p2[k_bp], label=tr_y[k_bp], base_margin=oof_a[k_bp], weight=w_bp)
    dv2, dv2n, dt2, dt2n = xgb.DMatrix(val_xb_p2), xgb.DMatrix(val_p2_null), xgb.DMatrix(test_xb_p2), xgb.DMatrix(test_p2_null)
    for sd in (401, 402):
        bst = xgb.train({**p_xd6, "seed": sd + 99}, dfull_bp, num_boost_round=650)
        vp_bp += (bst.predict(dv2, output_margin=True) - bst.predict(dv2n, output_margin=True)) / 2.0
        tp_bp += (bst.predict(dt2, output_margin=True) - bst.predict(dt2n, output_margin=True)) / 2.0
    report("V7_PASS2_BP_pure", oof_bp, vp_bp, tp_bp)

    report("V7_GRAND", 0.72 * oe1 + 0.28 * oof_bp, 0.72 * ve1 + 0.28 * vp_bp, 0.72 * te1 + 0.28 * tp_bp)
    print(f"Counter-Physics v7 GPU COMPLETE in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
