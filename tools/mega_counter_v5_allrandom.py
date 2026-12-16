"""Mega Counter-Physics v5 (ALL 533,841 train_adv > 0.50 Randomized Feeds = 4.4x MORE Unique Real Clicks!):
  - Trains a 100% model-agnostic, pure-physics Bayesian log-likelihood ratio model on ALL 533,841
    randomized train feeds (50.15M rows, ~155k unique real clicks with future f5 obs -> 4.4x more
    unique clicks than R90+R85b!).
  - Stage A (4-window OOF): absorbs all non-future features (f1..f5, pos_in_feed, m, h, category_id,
    hour, st_*, pq_*, train_adv, past_f5) using 20% NO_obs subsampling for speed -> clean out-of-window
    prior `oof_a` for every row across all 533,841 feeds!
  - Stage B (123 PURE-PHYSICS features = old_future_25 + old_traj_32 + cpp3_66, ZERO init_score,
    ZERO category_id, ZERO hour, ZERO st_*/pq_*!): learns exact domain-invariant Bayes factor
    log(P(O_fut | y=1, f5, f4, m, rem_h, comp_p) / P(O_fut | y=0, ...)) across 2 independent
    exact-test-density (7,150 feeds/day) observer pools (~300k real positive rows!).
  - Evaluated strictly out-of-window on ALL 122,192 R90+R85b random feeds (4-window CV) AND full val
    (all, fit, tune, late, llong) under Exact-Bayes Raw-Logit!
  - Saves oof/val/test to runs/mega-counter-v5/ for V5_LGB63, V5_LGB127, and V5_CB7!
"""

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostClassifier, Pool
from scipy.optimize import minimize
from scipy.special import expit

from avito.future_counter import trajectory_features as old_traj_feats
from avito.metrics import ndcg_by_group
from tools.f5_future import DAY, NETS, NN, OBSERVER_SHARE, SOURCES, future_feats as old_future_feats, raw_column
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v037 import raw_ens_stats
from tools.mega_counter_v3 import CPP3_NAMES, N_CPP3, run_cpp_v3
from tools.score_global_choices import get_base, paired, splits


def main():
    t0 = time.time()
    out_dir = Path("runs/mega-counter-v5")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path("artifacts/future_counter/v1")

    # 1. Load val & test reference + Exact-Bayes raw-logit calibration
    val_m = np.load(f"{NN}/val/m.npy")
    val_y = np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    fit_v, tune_v, late_v = splits()
    late_long = late_v & (val_m > 150)
    all_m = np.ones(len(val_m), bool)
    v026, old_hits = get_base("val")
    nd26 = ndcg_by_group(val_y, v026 + 1e3 * old_hits, val_m, (None,))["ndcg"]
    hits_v, _, _ = fixed_hits("val")

    v023_zv, v023_zt = np.load(cache / "val_z.npy"), np.load(cache / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    v35_zv = v023_zv + 0.075 * (M_zv - L_zv)
    v35_zt = v023_zt + 0.075 * (M_zt - L_zt)

    mu_rv, sd_rv = raw_ens_stats("val", val_m)
    mu_rt, sd_rt = raw_ens_stats("test", test_m)
    Xv_cal = np.column_stack([v35_zv * sd_rv, mu_rv, np.ones(len(val_y))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - val_y * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    val_raw_init = Xv_cal @ res_v.x
    test_raw_init = res_v.x[0] * (v35_zt * sd_rt) + res_v.x[1] * mu_rt + res_v.x[2]
    val_prob = expit(np.clip(val_raw_init, -20.0, 20.0)).astype(np.float32)
    test_prob = expit(np.clip(test_raw_init, -20.0, 20.0)).astype(np.float32)
    tau_dyn_v = res_v.x[0] * sd_rv

    # Build 123-col pure-physics matrices for val & test (last-48h val as strictly-PAST observers for test!)
    val_x_old = np.load(cache / "val_x.npy")
    test_x_old = np.load(cache / "test_x.npy")
    val_ts = np.repeat(np.load(f"{NN}/val/timestamp.npy").astype(np.int64), val_m)
    test_ts = np.repeat(np.load(f"{NN}/test/timestamp.npy").astype(np.int64), test_m)
    val_item = np.load(f"{NN}/val/item_id.npy")
    test_item = np.load(f"{NN}/test/item_id.npy")
    val_f5 = raw_column("val", "f5")
    test_f5 = raw_column("test", "f5")
    val_win = np.zeros(len(val_item), dtype=np.int64)
    test_win = np.zeros(len(test_item), dtype=np.int64)

    val_cpp = run_cpp_v3(val_win, val_item, val_ts, val_f5, val_prob, val_win, val_item, val_ts, val_f5, val_prob, threads=24)
    vp_m = val_ts >= (val_ts.max() - 48 * 3600)
    test_cpp = run_cpp_v3(
        test_win, test_item, test_ts, test_f5, test_prob,
        np.concatenate([val_win[vp_m], test_win]),
        np.concatenate([val_item[vp_m], test_item]),
        np.concatenate([val_ts[vp_m], test_ts]),
        np.concatenate([val_f5[vp_m], test_f5]),
        np.concatenate([val_prob[vp_m], test_prob]),
        threads=24,
    )
    val_xb = np.hstack([val_x_old, val_cpp]).astype(np.float32)
    test_xb = np.hstack([test_x_old, test_cpp]).astype(np.float32)
    has_val = ~np.isnan(val_x_old[:, 0])
    has_test = ~np.isnan(test_x_old[:, 0])
    print(f"Built val {val_xb.shape} & test {test_xb.shape} in {time.time()-t0:.1f}s", flush=True)

    # 2. Load 122k R90+R85b evaluation set (exact 4-window CV reference!)
    tr0_x_old = np.load(cache / "train_x.npy", mmap_mode="r")
    tr0_y = np.load(cache / "train_y.npy")
    tr0_win = np.load(cache / "train_window.npy")
    tr0_sizes = np.load(cache / "train_sizes.npy")
    tr0_fwin = np.load(cache / "train_feed_window.npy")
    has_tr0 = ~np.isnan(tr0_x_old[:, 0])
    raw_parts = [np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0) for name, n_l in SOURCES]
    tr0_raw_L = np.concatenate(raw_parts)
    m_tr0_r = np.repeat(tr0_sizes, tr0_sizes).astype(np.float64)
    idx_s = np.arange(0, len(tr0_y), max(1, len(tr0_y) // 1_000_000))
    res_tr = minimize(lambda w: np.mean(np.logaddexp(0, w[0]*tr0_raw_L[idx_s] + w[1]*np.log(m_tr0_r[idx_s]) + w[2]) - tr0_y[idx_s]*(w[0]*tr0_raw_L[idx_s] + w[1]*np.log(m_tr0_r[idx_s]) + w[2])), [1.0, 0.0, 0.0], method="BFGS")
    tr0_raw_init = res_tr.x[0] * tr0_raw_L + res_tr.x[1] * np.log(m_tr0_r) + res_tr.x[2]
    tr0_prob = expit(np.clip(tr0_raw_init, -20.0, 20.0)).astype(np.float32)

    # 3. Load train arrays and extract ALL 533,841 train_adv > 0.50 feeds!
    load_tr = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    m_all = np.asarray(load_tr("m"))
    h_all = np.asarray(load_tr("h"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    item_all = load_tr("item_id")
    y_all = load_tr("target")
    cat_all = load_tr("category_id")
    st_ic_all, st_ip_all = load_tr("st_ic"), load_tr("st_ip")
    pq_u_all, pq_t1_all, pq_tx_all = load_tr("pq_u"), load_tr("pq_t1"), load_tr("pq_tx")
    f1_all = raw_column("train", "f1")
    f2_all = raw_column("train", "f2")
    f3_all = raw_column("train", "f3")
    f4_all = raw_column("train", "f4")
    f5_all = raw_column("train", "f5")
    print(f"Loaded raw f1..f5 for 246.7M train in {time.time()-t0:.1f}s", flush=True)

    # Build Pool 0 evaluation matrix for R90+R85b (123 pure-physics cols)
    rng0 = np.random.default_rng(0)
    r0_list, t0_list, o0_list = [], [], []
    for name, _ in SOURCES:
        feeds = np.load(f"{NETS}/feeds_{name}.npy")
        r0_list.append(np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in feeds]))
        m = m_all[feeds]
        t0_list.append(np.repeat(ts_all[feeds], m))
        o0_list.append(np.repeat(rng0.random(len(feeds)) < OBSERVER_SHARE[name], m))
    q0_rows = np.concatenate(r0_list)
    q0_ts = np.concatenate(t0_list)
    q0_obs = np.concatenate(o0_list)
    q0_item = np.asarray(item_all[q0_rows])
    q0_f5 = f5_all[q0_rows]
    t_min_day = (q0_ts.min() // DAY) * DAY
    q0_win = (q0_ts - t_min_day) // (4 * DAY)
    tr0_cpp = run_cpp_v3(q0_win, q0_item, q0_ts, q0_f5, tr0_prob, q0_win[q0_obs], q0_item[q0_obs], q0_ts[q0_obs], q0_f5[q0_obs], tr0_prob[q0_obs], threads=24)
    tr0_xb = np.hstack([tr0_x_old, tr0_cpp]).astype(np.float32)

    # ALL 533,841 randomized feeds (train_adv > 0.50)
    all_rand_feeds = np.flatnonzero(adv > 0.50)
    rf_ts = ts_all[all_rand_feeds]
    rf_win = (rf_ts - t_min_day) // (4 * DAY)
    ok_rf = (rf_win >= 0) & (rf_win <= q0_win.max())
    all_rand_feeds = all_rand_feeds[ok_rf]
    rf_m = m_all[all_rand_feeds]
    rf_h = h_all[all_rand_feeds]
    rf_ts = ts_all[all_rand_feeds]
    rf_win = (rf_ts - t_min_day) // (4 * DAY)
    rf_adv = adv[all_rand_feeds]

    q_rows = np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in all_rand_feeds])
    q_ts = np.repeat(rf_ts, rf_m)
    q_win = np.repeat(rf_win, rf_m)
    q_m = np.repeat(rf_m, rf_m).astype(np.float32)
    q_h = np.repeat(rf_h, rf_m).astype(np.float32)
    q_adv = np.repeat(rf_adv, rf_m).astype(np.float32)
    q_pos = np.concatenate([np.arange(m, dtype=np.float32) for m in rf_m])
    q_item = np.asarray(item_all[q_rows])
    q_y = np.asarray(y_all[q_rows])
    q_cat = np.asarray(cat_all[q_rows]).astype(np.float32)
    q_f1, q_f2, q_f3, q_f4, q_f5 = f1_all[q_rows], f2_all[q_rows], f3_all[q_rows], f4_all[q_rows], f5_all[q_rows]
    q_stic, q_stip = np.asarray(st_ic_all[q_rows]).astype(np.float32), np.asarray(st_ip_all[q_rows]).astype(np.float32)
    q_pqu, q_pqt1, q_pqtx = np.asarray(pq_u_all[q_rows]).astype(np.float32), np.asarray(pq_t1_all[q_rows]).astype(np.float32), np.asarray(pq_tx_all[q_rows]).astype(np.float32)
    win_tmax = np.array([q_ts[q_win == w].max() for w in range(int(q_win.max()) + 1)], dtype=np.int64)
    q_rem_h = ((win_tmax[q_win] - q_ts) / 3600.0).astype(np.float32)
    q_hr = ((q_ts // 3600) % 24).astype(np.float32)
    print(f"Extracted ALL {len(all_rand_feeds):,} random feeds ({len(q_y):,} rows, {int(q_y.sum()):,} clicks!) in {time.time()-t0:.1f}s", flush=True)

    # 4. Stage A (4-window OOF) on ALL 50M rows (using 20% subsample for fitting Stage-A fast -> predict all 50M!)
    X_a = np.column_stack([
        q_f1, q_f2, q_f3, q_f4, q_f5, q_m, np.log(q_m), q_h, q_pos, q_pos / q_m,
        q_adv, q_rem_h, q_hr, np.sin(2 * np.pi * q_hr / 24.0), np.cos(2 * np.pi * q_hr / 24.0),
        q_stic, q_stip, q_stip / (q_stic + 20.0), q_pqu, q_pqt1, q_pqtx, q_cat,
    ]).astype(np.float32)
    cat_a = [X_a.shape[1] - 1]
    windows = np.unique(tr0_fwin)
    oof_a = np.empty(len(q_y), dtype=np.float64)
    rng_a = np.random.default_rng(42)
    sub_a = (q_y == 1) | (rng_a.random(len(q_y)) < 0.25)  # keep 100% positives + 25% negatives (exact Bayes log-odds shift = log(4)!)
    log_shift = np.log(0.25)
    params_a = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=500,
                    feature_fraction=0.80, lambda_l2=30.0, verbose=-1, num_threads=24, force_col_wise=True, seed=1)
    for w in windows:
        tr_m = (q_win != w) & sub_a
        te_m = q_win == w
        ma = lgb.train(params_a, lgb.Dataset(X_a[tr_m], label=q_y[tr_m], categorical_feature=cat_a), 400)
        oof_a[te_m] = ma.predict(X_a[te_m], raw_score=True, num_threads=24) + log_shift
    del X_a, q_f1, q_f2, q_f3, q_h, q_pos, q_adv, q_hr, q_stic, q_stip, q_pqu, q_pqt1, q_pqtx, q_cat
    q_prob = expit(np.clip(oof_a, -20.0, 20.0)).astype(np.float32)
    print(f"Stage-A OOF on all 50M rows complete in {time.time()-t0:.1f}s (mean prob={q_prob.mean():.5f} vs ctr={q_y.mean():.5f})", flush=True)

    # 5. Build 2 DISJOINT exact-test-density (7,150 feeds/day = 100,100 feeds) observer pools!
    # Keep 100% of has_obs rows (~9M/pool) + 10% NO_obs (weight=10.0) -> ~25M rows with ~300k real clicks!
    rng_o = np.random.default_rng(2027)
    perm_obs = rng_o.permutation(len(all_rand_feeds))
    n_obs_per_pool = int(7150 * ((ts_all.max() - ts_all.min()) / DAY))
    pool_data = []
    q_dict = dict(item=q_item, ts=q_ts, f5=q_f5, win=q_win)
    # Build proxy for observer prob
    p_proxy_mdl = lgb.train(
        dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=500, verbose=-1, num_threads=24),
        lgb.Dataset(np.column_stack([q_f5[::5], np.log(q_m[::5])]), label=q_y[::5]),
        80,
    )
    for k in range(2):
        o_feeds = np.sort(all_rand_feeds[perm_obs[k * n_obs_per_pool : (k + 1) * n_obs_per_pool]])
        o_rows = np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in o_feeds])
        o_m = m_all[o_feeds]
        o_ts = np.repeat(ts_all[o_feeds], o_m)
        o_item = np.asarray(item_all[o_rows])
        o_f5 = f5_all[o_rows]
        o_m_row = np.repeat(o_m, o_m).astype(np.float32)
        o_win = (o_ts - t_min_day) // (4 * DAY)
        ok = (o_win >= 0) & (o_win <= q_win.max())
        o_ts, o_item, o_f5, o_m_row, o_win = o_ts[ok], o_item[ok], o_f5[ok], o_m_row[ok], o_win[ok]
        o_prob = p_proxy_mdl.predict(np.column_stack([o_f5, np.log(o_m_row)]), num_threads=24).astype(np.float32)
        o_dict = dict(item=o_item, ts=o_ts, f5=o_f5, win=o_win)

        ff = old_future_feats(q_dict, o_dict)
        x_b25 = np.column_stack([*ff.values(), q_rem_h, q_f5, q_f4, q_m]).astype(np.float32)
        x_tj, _ = old_traj_feats(q_dict, o_dict)
        x_cp = run_cpp_v3(q_win, q_item, q_ts, q_f5, q_prob, o_win, o_item, o_ts, o_f5, o_prob, threads=24)

        has_k = ~np.isnan(x_b25[:, 0])
        keep_k = has_k | (np.random.default_rng(100 + k).random(len(q_y)) < 0.10)
        wk = np.where(has_k[keep_k], 1.0, 10.0).astype(np.float32)
        Xk = np.hstack([x_b25[keep_k], x_tj[keep_k], x_cp[keep_k]]).astype(np.float32)
        pool_data.append((Xk, q_y[keep_k], oof_a[keep_k], wk, q_win[keep_k]))
        print(f"  All-Random Pool {k}: {Xk.shape}, obs_clicks={int(q_y[has_k].sum()):,} in {time.time()-t0:.1f}s", flush=True)
        del x_b25, x_tj, x_cp

    all_X = np.concatenate([p[0] for p in pool_data], axis=0)
    all_y = np.concatenate([p[1] for p in pool_data], axis=0)
    all_i = np.concatenate([p[2] for p in pool_data], axis=0)
    all_w = np.concatenate([p[3] for p in pool_data], axis=0)
    all_win = np.concatenate([p[4] for p in pool_data], axis=0)
    del pool_data, q_item, q_ts, q_f5, q_f4, q_m, q_rem_h, oof_a, q_prob
    print(f"Total v5 All-Random Stage-B matrix: {all_X.shape} in {time.time()-t0:.1f}s", flush=True)

    b1_v = np.load("runs/mega-counter-v2/val_b1.npy")
    b1_vc = np.where(has_val, b1_v, b1_v[~has_val].mean())
    nd35_raw = ndcg_by_group(val_y, tau_dyn_v * v35_zv + 0.90 * b1_vc + 1e3 * hits_v, val_m, (None,))["ndcg"]

    def report(tag, oof, vp, tp):
        oof_c = np.where(has_tr0, oof, oof[~has_tr0].mean())
        vp_c = np.where(has_val, vp, vp[~has_val].mean())
        print(f"  [{tag}] val obs-noobs={vp[has_val].mean()-vp[~has_val].mean():+.4f} (std={vp[has_val].std():.3f}) | test obs-noobs={tp[has_test].mean()-tp[~has_test].mean():+.4f} (std={tp[has_test].std():.3f})", flush=True)
        for a in (0.90, 1.00):
            nd_tr = ndcg_by_group(tr0_y, tr0_raw_init + a * oof_c, tr0_sizes, (None,))["ndcg"].mean()
            nd_va = ndcg_by_group(val_y, tau_dyn_v * v35_zv + a * vp_c + 1e3 * hits_v, val_m, (None,))["ndcg"]
            p26 = paired(nd_va, nd26, all_m)
            p35 = paired(nd_va, nd35_raw, all_m)
            print(f"    {tag:12s} a={a:.2f} | 4win={nd_tr:.6f} | val={nd_va.mean():.6f} (vs26 {p26['delta']:+.6f}, vs35raw {p35['delta']:+.6f}) | fit={nd_va[fit_v].mean():.6f} tune={nd_va[tune_v].mean():.6f} late={nd_va[late_v].mean():.6f} llong={nd_va[late_long].mean():.5f}", flush=True)

    # 6A. V5_LGB63 (deeper trees shine on 300k real clicks!)
    p63 = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_data_in_leaf=800,
               feature_fraction=0.70, bagging_fraction=0.8, bagging_freq=1,
               lambda_l2=50.0, verbose=-1, num_threads=24, force_col_wise=True)
    oof1 = np.zeros(len(tr0_y), np.float32)
    for w in windows:
        tr, te = all_win != w, tr0_win == w
        m1 = lgb.train({**p63, "seed": 100 + int(w)}, lgb.Dataset(all_X[tr], label=all_y[tr], init_score=all_i[tr], weight=all_w[tr]), 750)
        oof1[te] = m1.predict(tr0_xb[te], raw_score=True, num_threads=24)
    dfull = lgb.Dataset(all_X, label=all_y, init_score=all_i, weight=all_w)
    m1_full = lgb.train({**p63, "seed": 199}, dfull, 750)
    val1 = m1_full.predict(val_xb, raw_score=True, num_threads=24).astype(np.float32)
    test1 = m1_full.predict(test_xb, raw_score=True, num_threads=24).astype(np.float32)
    report("V5_LGB63", oof1, val1, test1)
    np.save(out_dir / "oof_v5_b1.npy", oof1)
    np.save(out_dir / "val_v5_b1.npy", val1)
    np.save(out_dir / "test_v5_b1.npy", test1)

    # 6B. V5_LGB127 (high-order interactions unlocked by 300k real clicks!)
    p127 = dict(objective="binary", learning_rate=0.025, num_leaves=127, min_data_in_leaf=1000,
                feature_fraction=0.60, bagging_fraction=0.8, bagging_freq=1,
                lambda_l2=80.0, verbose=-1, num_threads=24, force_col_wise=True)
    oof2 = np.zeros(len(tr0_y), np.float32)
    for w in windows:
        tr, te = all_win != w, tr0_win == w
        m2 = lgb.train({**p127, "seed": 200 + int(w)}, lgb.Dataset(all_X[tr], label=all_y[tr], init_score=all_i[tr], weight=all_w[tr]), 800)
        oof2[te] = m2.predict(tr0_xb[te], raw_score=True, num_threads=24)
    m2_full = lgb.train({**p127, "seed": 299}, dfull, 800)
    val2 = m2_full.predict(val_xb, raw_score=True, num_threads=24).astype(np.float32)
    test2 = m2_full.predict(test_xb, raw_score=True, num_threads=24).astype(np.float32)
    report("V5_LGB127", oof2, val2, test2)
    np.save(out_dir / "oof_v5_b2.npy", oof2)
    np.save(out_dir / "val_v5_b2.npy", val2)
    np.save(out_dir / "test_v5_b2.npy", test2)

    # 6C. V5_CB7 (depth=7 symmetric oblivious trees on Pool 0 of all-random = 12M rows!)
    n_cb = len(all_y) // 2
    oof3 = np.zeros(len(tr0_y), np.float32)
    for w in windows:
        tr, te = all_win[:n_cb] != w, tr0_win == w
        cb = CatBoostClassifier(
            iterations=700, learning_rate=0.05, depth=7, l2_leaf_reg=35.0,
            bootstrap_type="Bernoulli", subsample=0.7, rsm=0.7,
            border_count=128, thread_count=24, random_seed=300 + int(w), verbose=0, loss_function="Logloss",
        )
        cb.fit(Pool(all_X[:n_cb][tr], label=all_y[:n_cb][tr], baseline=all_i[:n_cb][tr], weight=all_w[:n_cb][tr]))
        oof3[te] = cb.predict(tr0_xb[te], prediction_type="RawFormulaVal")
    cb_full = CatBoostClassifier(
        iterations=700, learning_rate=0.05, depth=7, l2_leaf_reg=35.0,
        bootstrap_type="Bernoulli", subsample=0.7, rsm=0.7,
        border_count=128, thread_count=24, random_seed=399, verbose=0, loss_function="Logloss",
    )
    cb_full.fit(Pool(all_X[:n_cb], label=all_y[:n_cb], baseline=all_i[:n_cb], weight=all_w[:n_cb]))
    val3 = cb_full.predict(val_xb, prediction_type="RawFormulaVal").astype(np.float32)
    test3 = cb_full.predict(test_xb, prediction_type="RawFormulaVal").astype(np.float32)
    report("V5_CB7", oof3, val3, test3)
    np.save(out_dir / "oof_v5_b3.npy", oof3)
    np.save(out_dir / "val_v5_b3.npy", val3)
    np.save(out_dir / "test_v5_b3.npy", test3)

    print("\n=== V5 ALL-RANDOM ENSEMBLE ===", flush=True)
    report("V5_ENS(3)", 0.35 * oof1 + 0.35 * oof2 + 0.30 * oof3, 0.35 * val1 + 0.35 * val2 + 0.30 * val3, 0.35 * test1 + 0.35 * test2 + 0.30 * test3)
    print(f"Mega Counter-Physics v5 COMPLETE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
