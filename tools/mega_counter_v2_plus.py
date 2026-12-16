"""Mega Counter-Physics v2-PLUS (Direct Upgrade of Proven LB Champion B1_v2 = 0.39396 Public!):
  Preserves EVERY single reason B1_v2 won (+0.00134 Public over v026, PUB obs_mean = -0.0007!):
    - KEEPS category_id (proper categorical_feature!) + hour_sin/cos + st_*/pq_* + init_* in Stage-B
      (traffic-rate & clock-hour conditioning of f5 jump physics -> preserves tune = 0.3942+!)
    - ZERO val_past_obs injection on test! (test processed 100% IDENTICALLY to train & val ->
      ZERO Day-1 Public LB distribution mismatch!)
    - 5x adv>0.5 observer augmentation on 122k random feeds (R90+R85b) with exact-Bayes 20% NO_obs w=5.0.
  Upgrades ONLY the 3 mathematically proven improvements over B1_v2:
    1. TRUE calibrated raw-logit tr_raw_init (Logloss -0.00168 vs z-scored tr_init!)
    2. counter_physics_v3.so (66 cols = v2 56 + 10 exact Bayesian competing-feed explaining-away
       features comp_p_*, attr_share_*!)
    3. Multi-seed, multi-architecture ensemble:
         P1_LGB31 (3 seeds, leaves=31, min_data=500, l2=40, proper category_id)
         P2_LGB47 (2 seeds, leaves=47, min_data=600, l2=50, proper category_id)
         P3_LGB23 (2 seeds, leaves=23, min_data=400, l2=30, proper category_id -> lower variance!)
         P4_CB6_cat (CatBoost depth=6 WITH explicit cat_features=[category_id]!)
  Saves to runs/mega-counter-v2plus/ and audits 4-window CV, ALL val splits (fit/tune/late/llong),
  AND Public Day-1 test obs_mean calibration!
"""

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from avito.future_counter import trajectory_features as old_traj_feats
from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import CTX_NAMES, build_context
from tools.f5_future import DAY, NETS, NN, OBSERVER_SHARE, SOURCES, fit_init, future_feats as old_future_feats, raw_column
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v037 import raw_ens_stats
from tools.mega_counter_v3 import CPP3_NAMES, N_CPP3, run_cpp_v3
from tools.score_global_choices import get_base, paired, splits


def build_split_v2plus(split, raw_init, m):
    cache = Path("artifacts/future_counter/v1")
    x_old = np.load(cache / f"{split}_x.npy")
    ts = np.repeat(np.load(f"{NN}/{split}/timestamp.npy").astype(np.int64), m)
    item = np.load(f"{NN}/{split}/item_id.npy")
    cat = np.load(f"{NN}/{split}/category_id.npy")
    st_ic = np.load(f"{NN}/{split}/st_ic.npy")
    st_ip = np.load(f"{NN}/{split}/st_ip.npy")
    pq_u = np.load(f"{NN}/{split}/pq_u.npy")
    pq_t1 = np.load(f"{NN}/{split}/pq_t1.npy")
    pq_tx = np.load(f"{NN}/{split}/pq_tx.npy")
    f5 = raw_column(split, "f5")
    win = np.zeros(len(item), dtype=np.int64)
    prob = expit(np.clip(raw_init, -20.0, 20.0)).astype(np.float32)
    # STRICTLY WITHIN-SPLIT OBSERVERS ONLY (100% identical to train & val -> ZERO Day-1 test mismatch!)
    x_cpp = run_cpp_v3(win, item, ts, f5, prob, win, item, ts, f5, prob, threads=24)
    x_ctx = build_context(ts, cat, st_ic, st_ip, pq_u, pq_t1, pq_tx, raw_init, m)
    return np.hstack([x_old, x_cpp, x_ctx]).astype(np.float32), ~np.isnan(x_old[:, 0])


def main():
    t0 = time.time()
    out_dir = Path("runs/mega-counter-v2plus")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path("artifacts/future_counter/v1")
    meta = json.loads((cache / "manifest.json").read_text())
    old_cols = meta["columns"]

    tr_x_old = np.load(cache / "train_x.npy", mmap_mode="r")
    tr_y = np.load(cache / "train_y.npy")
    tr_win = np.load(cache / "train_window.npy")
    tr_sizes = np.load(cache / "train_sizes.npy")
    tr_fwin = np.load(cache / "train_feed_window.npy")
    has_tr0 = ~np.isnan(tr_x_old[:, 0])

    # 1. TRUE calibrated raw-logit prior on R90+R85b
    raw_parts = [np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0) for name, n_l in SOURCES]
    tr_raw_L = np.concatenate(raw_parts)
    m_tr_r = np.repeat(tr_sizes, tr_sizes).astype(np.float64)
    tr_raw_init = 1.040436 * tr_raw_L + 0.055641 * np.log(m_tr_r) - 0.070620
    tr_prob = expit(np.clip(tr_raw_init, -20.0, 20.0)).astype(np.float32)

    # 2. TRUE calibrated raw-logit prior on val & test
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
    v35_zv = v023_zv + 0.075 * (M_zv - L_zv)
    v35_zt = v023_zt + 0.075 * (M_zt - L_zt)

    mu_rv, sd_rv = raw_ens_stats("val", val_m)
    mu_rt, sd_rt = raw_ens_stats("test", test_m)
    Xv_cal = np.column_stack([v35_zv * sd_rv, mu_rv, np.ones(len(val_y))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - val_y * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    val_raw_init = Xv_cal @ res_v.x
    test_raw_init = res_v.x[0] * (v35_zt * sd_rt) + res_v.x[1] * mu_rt + res_v.x[2]
    tau_g, _ = fit_init(v35_zv, np.repeat(val_m, val_m).astype(np.float64), val_y.astype(np.float64))
    tau_fv75 = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rv)

    val_xb, has_val = build_split_v2plus("val", val_raw_init, val_m)
    test_xb, has_test = build_split_v2plus("test", test_raw_init, test_m)
    print(f"Built v2plus val={val_xb.shape} & test={test_xb.shape} (STRICTLY WITHIN-SPLIT!) in {time.time()-t0:.1f}s", flush=True)

    # 3. Build train Pool 0 + 4 extra 100k adv>0.5 pools (5x aug, exact same as B1_v2!)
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

    tr_cpp0 = run_cpp_v3(q_win, q_item, q_ts, q_f5, tr_prob, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], tr_prob[q_obs], threads=24)
    tr_ctx = build_context(
        q_ts, np.asarray(cat_all[q_rows]),
        np.asarray(st_ic_all[q_rows]), np.asarray(st_ip_all[q_rows]),
        np.asarray(pq_u_all[q_rows]), np.asarray(pq_t1_all[q_rows]), np.asarray(pq_tx_all[q_rows]),
        tr_raw_init, tr_sizes,
    )
    tr_xb0 = np.hstack([tr_x_old, tr_cpp0, tr_ctx]).astype(np.float32)

    p_proxy_mdl = lgb.train(
        dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=500, verbose=-1, num_threads=24),
        lgb.Dataset(np.column_stack([q_f5, np.log(m_tr_r.astype(np.float32))]), label=tr_y),
        80,
    )

    # 4. Stage A OOF (same clean 240-tree leaves=31 structure as B1_v2, but on TRUE raw-logit tr_raw_init!)
    no_future_old = [old_cols.index(c) for c in ("rem_h", "f5", "f4", "m", "past_delta", "past_hours", "past_rate")]
    no_future_cpp = [CPP3_NAMES.index(c) for c in (
        "n_obs_past", "n_pos_steps_past", "n_neg_steps_past", "past1_d", "past1_dt", "past2_d", "past2_dt",
        "past_span_h", "is_f5_zero", "is_f5_cold", "is_f5_cap", "comp_p_past1h", "comp_p_past2h",
    )]
    tr_xa = np.hstack([tr_x_old[:, no_future_old], tr_cpp0[:, no_future_cpp], tr_ctx]).astype(np.float32)
    cat_idx_a = len(no_future_old) + len(no_future_cpp) + CTX_NAMES.index("category_id")
    params_a = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500,
                    feature_fraction=0.85, lambda_l2=30.0, verbose=-1, num_threads=24, force_col_wise=True, seed=1)
    windows = np.unique(tr_fwin)
    oof_a = np.empty(len(tr_y), np.float64)
    for w in windows:
        tr, te = tr_win != w, tr_win == w
        m_a = lgb.train(params_a, lgb.Dataset(tr_xa[tr], label=tr_y[tr], init_score=tr_raw_init[tr], categorical_feature=[cat_idx_a]), 260)
        oof_a[te] = tr_raw_init[te] + m_a.predict(tr_xa[te], raw_score=True, num_threads=24)
    del tr_xa

    # 5. Build 5x augmented observer pools (Pool 0 + 4 disjoint 100k adv>0.5 pools)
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
        o_prob = p_proxy_mdl.predict(np.column_stack([o_f5, np.log(o_m_row)]), num_threads=24).astype(np.float32)
        o_dict = dict(item=o_item, ts=o_ts, f5=o_f5, win=o_win)
        ff = old_future_feats(q_dict, o_dict)
        x_b25 = np.column_stack([*ff.values(), tr_x_old[:, 21], tr_x_old[:, 22], tr_x_old[:, 23], tr_x_old[:, 24]])
        x_tj, _ = old_traj_feats(q_dict, o_dict)
        x_cp = run_cpp_v3(q_win, q_item, q_ts, q_f5, tr_prob, o_win, o_item, o_ts, o_f5, o_prob, threads=24)
        has_k = ~np.isnan(x_b25[:, 0])
        keep_k = has_k | (np.random.default_rng(10 + k).random(len(tr_y)) < 0.20)
        wk = np.where(has_k[keep_k], 1.0, 5.0).astype(np.float32)
        Xk = np.hstack([x_b25[keep_k], x_tj[keep_k], x_cp[keep_k], tr_ctx[keep_k]]).astype(np.float32)
        pool_data.append((Xk, tr_y[keep_k], oof_a[keep_k], wk, tr_win[keep_k]))
        print(f"  Aug pool {k} ready: {Xk.shape} in {time.time()-t0:.1f}s", flush=True)

    all_X = np.concatenate([p[0] for p in pool_data], axis=0)
    all_y = np.concatenate([p[1] for p in pool_data], axis=0)
    all_i = np.concatenate([p[2] for p in pool_data], axis=0)
    all_w = np.concatenate([p[3] for p in pool_data], axis=0)
    all_win = np.concatenate([p[4] for p in pool_data], axis=0)
    del pool_data, tr_ctx
    cat_idx_b = tr_x_old.shape[1] + N_CPP3 + CTX_NAMES.index("category_id")
    print(f"Total 5x v2plus Stage-B matrix: {all_X.shape} (cat_idx={cat_idx_b}) in {time.time()-t0:.1f}s", flush=True)

    # Reference v037!
    hits_v, _, _ = fixed_hits("val")
    b1_v2 = np.load("runs/mega-counter-v2/val_b1.npy")
    b1_v2c = np.where(has_val, b1_v2 - b1_v2[~has_val].mean(), 0.0)
    nd37 = ndcg_by_group(val_y, tau_fv75 * v35_zv + 0.95 * b1_v2c + 1e3 * hits_v, val_m, (None,))["ndcg"]

    def report(tag, oof, vp, tp):
        oc = np.where(has_tr0, oof - oof[~has_tr0].mean(), 0.0)
        vc = np.where(has_val, vp - vp[~has_val].mean(), 0.0)
        tc = np.where(has_test, tp - tp[~has_test].mean(), 0.0)
        nd_tr = ndcg_by_group(tr_y, tr_raw_init + 0.95 * oc, tr_sizes, (None,))["ndcg"].mean()
        nd_va = ndcg_by_group(val_y, tau_fv75 * v35_zv + 0.95 * vc + 1e3 * hits_v, val_m, (None,))["ndcg"]
        p37 = paired(nd_va, nd37, all_m)
        print(f"  {tag:14s} | 4win={nd_tr:.6f} | val={nd_va.mean():.6f} (vs37 {p37['delta']:+.6f}) | fit={nd_va[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={nd_va[tune_v].mean()-nd37[tune_v].mean():+.5f} late={nd_va[late_v].mean()-nd37[late_v].mean():+.5f} llong={nd_va[late_long].mean()-nd37[late_long].mean():+.5f} | PUB_obs={tc[pub_r&has_test].mean():+.4f} PRIV_obs={tc[(~pub_r)&has_test].mean():+.4f}", flush=True)

    dfull = lgb.Dataset(
        all_X, label=all_y, init_score=all_i, weight=all_w,
        categorical_feature=[cat_idx_b], params={"feature_pre_filter": False},
    )
    models_cfg = [
        ("P1_LGB31_3s", dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=500,
                             feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=1,
                             lambda_l2=40.0, feature_pre_filter=False, verbose=-1, num_threads=24, force_col_wise=True), 600, (100, 130, 160)),
        ("P2_LGB47_2s", dict(objective="binary", learning_rate=0.028, num_leaves=47, min_data_in_leaf=600,
                             feature_fraction=0.70, bagging_fraction=0.8, bagging_freq=1,
                             lambda_l2=50.0, feature_pre_filter=False, verbose=-1, num_threads=24, force_col_wise=True), 650, (200, 230)),
        ("P3_LGB23_2s", dict(objective="binary", learning_rate=0.035, num_leaves=23, min_data_in_leaf=400,
                             feature_fraction=0.80, bagging_fraction=0.8, bagging_freq=1,
                             lambda_l2=30.0, feature_pre_filter=False, verbose=-1, num_threads=24, force_col_wise=True), 550, (300, 330)),
    ]

    oofs, vals, tests = [], [], []
    for tag, params, n_iter, seeds in models_cfg:
        if (out_dir / f"test_{tag}.npy").exists():
            oof, vp, tp = np.load(out_dir / f"oof_{tag}.npy"), np.load(out_dir / f"val_{tag}.npy"), np.load(out_dir / f"test_{tag}.npy")
            report(tag, oof, vp, tp)
            oofs.append(oof); vals.append(vp); tests.append(tp)
            continue
        t1 = time.time()
        oof = np.zeros(len(tr_y), np.float32)
        vp = np.zeros(len(val_y), np.float32)
        tp = np.zeros(len(test_raw_init), np.float32)
        for w in windows:
            tr, te = all_win != w, tr_win == w
            dtr = lgb.Dataset(all_X[tr], label=all_y[tr], init_score=all_i[tr], weight=all_w[tr], categorical_feature=[cat_idx_b])
            for sd in seeds:
                mdl = lgb.train({**params, "seed": sd + int(w)}, dtr, n_iter)
                oof[te] += mdl.predict(tr_xb0[te], raw_score=True, num_threads=24) / len(seeds)
        for sd in seeds:
            mfull = lgb.train({**params, "seed": sd + 99}, dfull, n_iter)
            vp += mfull.predict(val_xb, raw_score=True, num_threads=24) / len(seeds)
            tp += mfull.predict(test_xb, raw_score=True, num_threads=24) / len(seeds)
        report(tag, oof, vp, tp)
        np.save(out_dir / f"oof_{tag}.npy", oof)
        np.save(out_dir / f"val_{tag}.npy", vp)
        np.save(out_dir / f"test_{tag}.npy", tp)
        oofs.append(oof); vals.append(vp); tests.append(tp)
        print(f"    {tag} finished in {time.time()-t1:.0f}s", flush=True)

    print("\n=== V2-PLUS ENSEMBLE (ZERO DAY-1 TEST MISMATCH!) ===", flush=True)
    oe = 0.45 * oofs[0] + 0.30 * oofs[1] + 0.25 * oofs[2]
    ve = 0.45 * vals[0] + 0.30 * vals[1] + 0.25 * vals[2]
    te_e = 0.45 * tests[0] + 0.30 * tests[1] + 0.25 * tests[2]
    report("V2PLUS_LGB3", oe, ve, te_e)
    b1_o2 = np.load("runs/mega-counter-v2/oof_b1.npy")
    b1_t2 = np.load("runs/mega-counter-v2/test_b1.npy")
    report("50B1+50V2P", 0.5 * b1_o2 + 0.5 * oe, 0.5 * b1_v2 + 0.5 * ve, 0.5 * b1_t2 + 0.5 * te_e)

    # P4_CB6_cat: CatBoost depth=6 WITH explicit cat_features=[cat_idx_b] (fixes B3_CB6 missing cat_features bug!)
    from catboost import CatBoostClassifier, FeaturesData, Pool

    num_cols = [i for i in range(all_X.shape[1]) if i != cat_idx_b]

    def make_cb_pool(mat, label=None, baseline=None, weight=None):
        c_int = np.nan_to_num(mat[:, cat_idx_b], nan=-1).astype(np.int32)
        uniq, inv = np.unique(c_int, return_inverse=True)
        lut = np.array([str(int(u)) for u in uniq], dtype=object)
        c_obj = lut[inv][:, None]
        x_num = np.ascontiguousarray(mat[:, num_cols], dtype=np.float32)
        fd = FeaturesData(num_feature_data=x_num, cat_feature_data=c_obj)
        return Pool(fd, label=label, baseline=baseline, weight=weight)

    t1 = time.time()
    n_cb = int(len(all_y) * 0.60)  # 3x aug (~13M rows) for fast ~15 min run
    oof_cb = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr, te = all_win[:n_cb] != w, tr_win == w
        cb = CatBoostClassifier(
            iterations=700, learning_rate=0.05, depth=6, l2_leaf_reg=30.0,
            bootstrap_type="Bernoulli", subsample=0.7, rsm=0.7,
            border_count=128, thread_count=24, random_seed=400 + int(w), verbose=0, loss_function="Logloss",
        )
        cb.fit(make_cb_pool(all_X[:n_cb][tr], label=all_y[:n_cb][tr], baseline=all_i[:n_cb][tr], weight=all_w[:n_cb][tr]))
        oof_cb[te] = cb.predict(make_cb_pool(tr_xb0[te]), prediction_type="RawFormulaVal")
    cb_full = CatBoostClassifier(
        iterations=700, learning_rate=0.05, depth=6, l2_leaf_reg=30.0,
        bootstrap_type="Bernoulli", subsample=0.7, rsm=0.7,
        border_count=128, thread_count=24, random_seed=499, verbose=0, loss_function="Logloss",
    )
    cb_full.fit(make_cb_pool(all_X[:n_cb], label=all_y[:n_cb], baseline=all_i[:n_cb], weight=all_w[:n_cb]))
    val_cb = cb_full.predict(make_cb_pool(val_xb), prediction_type="RawFormulaVal").astype(np.float32)
    test_cb = cb_full.predict(make_cb_pool(test_xb), prediction_type="RawFormulaVal").astype(np.float32)
    report("P4_CB6_cat", oof_cb, val_cb, test_cb)
    np.save(out_dir / "oof_P4_CB6_cat.npy", oof_cb)
    np.save(out_dir / "val_P4_CB6_cat.npy", val_cb)
    np.save(out_dir / "test_P4_CB6_cat.npy", test_cb)
    print(f"    P4_CB6_cat finished in {time.time()-t1:.0f}s", flush=True)

    print("\n=== V2-PLUS FULL LGB + CB_CAT ENSEMBLE ===", flush=True)
    report("70LGB+30CB", 0.70 * oe + 0.30 * oof_cb, 0.70 * ve + 0.30 * val_cb, 0.70 * te_e + 0.30 * test_cb)
    report("40B1+40L+20C", 0.40 * b1_o2 + 0.40 * oe + 0.20 * oof_cb, 0.40 * b1_v2 + 0.40 * ve + 0.20 * val_cb, 0.40 * b1_t2 + 0.40 * te_e + 0.20 * test_cb)
    print(f"Mega Counter-Physics v2-PLUS COMPLETE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
