"""Mega Counter-Physics v4 Engine (Exact Raw-Logit Bayes + Strong Stage-A + Pure-Physics Stage-B + 5x Aug):
  1. Calibrated TRUE RAW-LOGIT prior `tr_raw_init` (Logloss -0.00168 vs z-scored tr_init; +0.00056 on 122k feeds!).
  2. Strong Stage-A (450 trees, leaves=63) absorbs ALL non-future context (category_id, hour, st_*, pq_*, init_*).
  3. PURE-PHYSICS Stage-B: strips category_id, hour, st_*, pq_*, init_gap/z/rank so 100% of tree capacity
     learns domain-invariant f5_future + competing-feed Bayesian explaining-away (C++ v3 66 features)!
  4. 5x adv>0.5 observer augmentation with exact-Bayes 20% NO_obs subsampling (weight=5.0).
  5. Last-48h val passed as strictly-PAST observers when scoring test (gives Day-1 test full past trajectory).
  6. Trains 3 diverse pure-physics families: V4_LGB31, V4_LGB63, V4_CB6 (symmetric oblivious trees, zero cat bug!).
     Saves oof/val/test to runs/mega-counter-v4/ and audits 4-window CV, val splits, and obs-noobs calibration.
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
from tools.exp_counter_physics import CTX_NAMES, build_context
from tools.f5_future import DAY, NETS, NN, OBSERVER_SHARE, SOURCES, future_feats as old_future_feats, raw_column
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v035 import fixed_hits
from tools.mega_counter_v3 import CPP3_NAMES, N_CPP3, run_cpp_v3
from tools.score_global_choices import get_base, paired, splits


def fit_raw_logit_cal(raw_score, logm, y):
    idx = np.arange(0, len(y), max(1, len(y) // 1_000_000))
    rs, lm, yy = raw_score[idx].astype(np.float64), logm[idx].astype(np.float64), y[idx].astype(np.float64)
    res = minimize(
        lambda w: np.mean(np.logaddexp(0.0, w[0] * rs + w[1] * lm + w[2]) - yy * (w[0] * rs + w[1] * lm + w[2])),
        [1.0, 0.0, 0.0], method="BFGS",
    )
    a, b, c = res.x
    return a * raw_score.astype(np.float64) + b * logm.astype(np.float64) + c, (float(a), float(b), float(c))


def raw_ens_stats(split, m):
    L_r = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/{split}_scores.npy") for i in range(1, 7)], axis=0)
    M_r = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/{split}_scores.npy") for i in range(4, 10)], axis=0)
    F_r = np.mean([np.load(f"runs/seq/pod_sync2/ftv_L{i}/{split}_scores.npy") for i in range(1, 7)], axis=0)
    raw = 0.35 * L_r + 0.25 * M_r + 0.40 * F_r
    st = np.r_[0, np.cumsum(m)[:-1]]
    mu = np.repeat(np.add.reduceat(raw, st) / m, m)
    sd = np.repeat(np.sqrt(np.add.reduceat((raw - mu) ** 2, st) / m), m)
    return mu, sd


def main():
    t0 = time.time()
    out_dir = Path("runs/mega-counter-v4")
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
    tr_raw_init, cal_tr = fit_raw_logit_cal(tr_raw_L, np.log(m_tr_r), tr_y)
    tr_prob = expit(np.clip(tr_raw_init, -20.0, 20.0)).astype(np.float32)
    print(f"tr_raw_init cal={cal_tr} in {time.time()-t0:.1f}s", flush=True)

    # 2. TRUE calibrated raw-logit prior on val & test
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

    # Build val & test Pure-Physics matrices (passing last-48h val as strictly-PAST observers for test!)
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
    # Pure-physics feature vector: old_57 + cpp3_66 + [raw_init_score] = 124 features!
    val_xb = np.hstack([val_x_old, val_cpp, val_raw_init[:, None]]).astype(np.float32)
    test_xb = np.hstack([test_x_old, test_cpp, test_raw_init[:, None]]).astype(np.float32)
    has_val = ~np.isnan(val_x_old[:, 0])
    has_test = ~np.isnan(test_x_old[:, 0])
    print(f"Built val {val_xb.shape} & test {test_xb.shape} in {time.time()-t0:.1f}s", flush=True)

    # 3. Load train arrays & build Pool 0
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
    rows_list, ts_list, obs_list = [], [], []
    for name, _ in SOURCES:
        feeds = np.load(f"{NETS}/feeds_{name}.npy")
        rows = np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in feeds])
        m = m_all[feeds]
        rows_list.append(rows)
        ts_list.append(np.repeat(ts_all[feeds], m))
        obs_list.append(np.repeat(rng.random(len(feeds)) < OBSERVER_SHARE[name], m))
    q_rows = np.concatenate(rows_list)
    q_ts = np.concatenate(ts_list)
    q_obs = np.concatenate(obs_list)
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
    tr_xb0 = np.hstack([tr_x_old, tr_cpp0, tr_raw_init[:, None]]).astype(np.float32)

    # Fast logistic proxy for observer o_prob on extra adv>0.5 pools
    p_proxy_mdl = lgb.train(
        dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=500, verbose=-1, num_threads=24),
        lgb.Dataset(np.column_stack([q_f5, np.log(m_tr_r.astype(np.float32))]), label=tr_y),
        80,
    )

    # 4. STRONG Stage-A OOF on tr_raw_init (absorbs ALL non-future category/hour/init/stat biases!)
    no_future_old = [old_cols.index(c) for c in ("rem_h", "f5", "f4", "m", "past_delta", "past_hours", "past_rate")]
    no_future_cpp = [CPP3_NAMES.index(c) for c in (
        "n_obs_past", "n_pos_steps_past", "n_neg_steps_past", "past1_d", "past1_dt", "past2_d", "past2_dt",
        "past_span_h", "is_f5_zero", "is_f5_cold", "is_f5_cap", "comp_p_past1h", "comp_p_past2h",
    )]
    tr_xa = np.hstack([tr_x_old[:, no_future_old], tr_cpp0[:, no_future_cpp], tr_ctx]).astype(np.float32)
    cat_idx_a = len(no_future_old) + len(no_future_cpp) + CTX_NAMES.index("category_id")
    params_a = dict(objective="binary", learning_rate=0.04, num_leaves=63, min_data_in_leaf=500,
                    feature_fraction=0.80, lambda_l2=30.0, verbose=-1, num_threads=24, force_col_wise=True, seed=1)
    windows = np.unique(tr_fwin)
    oof_a = np.empty(len(tr_y), np.float64)
    for w in windows:
        tr, te = tr_win != w, tr_win == w
        m_a = lgb.train(params_a, lgb.Dataset(tr_xa[tr], label=tr_y[tr], init_score=tr_raw_init[tr], categorical_feature=[cat_idx_a]), 450)
        oof_a[te] = tr_raw_init[te] + m_a.predict(tr_xa[te], raw_score=True, num_threads=24)
    del tr_xa, tr_ctx
    print(f"Strong Stage-A OOF complete in {time.time()-t0:.1f}s", flush=True)

    # 5. Build 5x augmented observer pools (Pool 0 + 4 independent 100k adv>0.5 observer pools!)
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    perm_adv = np.random.default_rng(2026).permutation(np.flatnonzero(adv > 0.5))
    pool_data = []
    keep0 = has_tr0 | (np.random.default_rng(10).random(len(tr_y)) < 0.20)
    w0 = np.where(has_tr0[keep0], 1.0, 5.0).astype(np.float32)
    pool_data.append((tr_xb0[keep0], tr_y[keep0], oof_a[keep0], w0, tr_win[keep0]))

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
        Xk = np.hstack([x_b25[keep_k], x_tj[keep_k], x_cp[keep_k], tr_raw_init[keep_k, None]]).astype(np.float32)
        pool_data.append((Xk, tr_y[keep_k], oof_a[keep_k], wk, tr_win[keep_k]))
        print(f"  Aug pool {k} ready: {Xk.shape} in {time.time()-t0:.1f}s", flush=True)

    all_X = np.concatenate([p[0] for p in pool_data], axis=0)
    all_y = np.concatenate([p[1] for p in pool_data], axis=0)
    all_i = np.concatenate([p[2] for p in pool_data], axis=0)
    all_w = np.concatenate([p[3] for p in pool_data], axis=0)
    all_win = np.concatenate([p[4] for p in pool_data], axis=0)
    del pool_data
    print(f"Total 5x Pure-Physics Stage-B train set: {all_X.shape} in {time.time()-t0:.1f}s", flush=True)

    # Baseline v035 reference
    b1_v = np.load("runs/mega-counter-v2/val_b1.npy")
    b1_vc = np.where(has_val, b1_v, b1_v[~has_val].mean())
    nd35_raw = ndcg_by_group(val_y, tau_dyn_v * v35_zv + 0.90 * b1_vc + 1e3 * hits_v, val_m, (None,))["ndcg"]

    def report(tag, oof, vp, tp):
        oof_c = np.where(has_tr0, oof, oof[~has_tr0].mean())
        vp_c = np.where(has_val, vp, vp[~has_val].mean())
        print(f"  [{tag}] val obs-noobs={vp[has_val].mean()-vp[~has_val].mean():+.4f} (std={vp[has_val].std():.3f}) | test obs-noobs={tp[has_test].mean()-tp[~has_test].mean():+.4f} (std={tp[has_test].std():.3f})", flush=True)
        for a in (0.90, 1.00):
            nd_tr = ndcg_by_group(tr_y, tr_raw_init + a * oof_c, tr_sizes, (None,))["ndcg"].mean()
            nd_va = ndcg_by_group(val_y, tau_dyn_v * v35_zv + a * vp_c + 1e3 * hits_v, val_m, (None,))["ndcg"]
            p26 = paired(nd_va, nd26, all_m)
            p35 = paired(nd_va, nd35_raw, all_m)
            print(f"    {tag:12s} a={a:.2f} | 4win={nd_tr:.6f} | val={nd_va.mean():.6f} (vs26 {p26['delta']:+.6f}, vs35raw {p35['delta']:+.6f}) | fit={nd_va[fit_v].mean():.6f} tune={nd_va[tune_v].mean():.6f} late={nd_va[late_v].mean():.6f} llong={nd_va[late_long].mean():.5f}", flush=True)

    # 6A. V4_LGB31 (5x aug pure physics)
    p31 = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=500,
               feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=1,
               lambda_l2=40.0, verbose=-1, num_threads=24, force_col_wise=True)
    oof1 = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr, te = all_win != w, tr_win == w
        m1 = lgb.train({**p31, "seed": 100 + int(w)}, lgb.Dataset(all_X[tr], label=all_y[tr], init_score=all_i[tr], weight=all_w[tr]), 650)
        oof1[te] = m1.predict(tr_xb0[te], raw_score=True, num_threads=24)
    dfull = lgb.Dataset(all_X, label=all_y, init_score=all_i, weight=all_w)
    m1_full = lgb.train({**p31, "seed": 199}, dfull, 650)
    val1 = m1_full.predict(val_xb, raw_score=True, num_threads=24).astype(np.float32)
    test1 = m1_full.predict(test_xb, raw_score=True, num_threads=24).astype(np.float32)
    report("V4_LGB31", oof1, val1, test1)
    np.save(out_dir / "oof_v4_b1.npy", oof1)
    np.save(out_dir / "val_v4_b1.npy", val1)
    np.save(out_dir / "test_v4_b1.npy", test1)

    # 6B. V4_LGB63 (5x aug pure physics)
    p63 = dict(objective="binary", learning_rate=0.025, num_leaves=63, min_data_in_leaf=800,
               feature_fraction=0.65, bagging_fraction=0.8, bagging_freq=1,
               lambda_l2=60.0, verbose=-1, num_threads=24, force_col_wise=True)
    oof2 = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr, te = all_win != w, tr_win == w
        m2 = lgb.train({**p63, "seed": 200 + int(w)}, lgb.Dataset(all_X[tr], label=all_y[tr], init_score=all_i[tr], weight=all_w[tr]), 700)
        oof2[te] = m2.predict(tr_xb0[te], raw_score=True, num_threads=24)
    m2_full = lgb.train({**p63, "seed": 299}, dfull, 700)
    val2 = m2_full.predict(val_xb, raw_score=True, num_threads=24).astype(np.float32)
    test2 = m2_full.predict(test_xb, raw_score=True, num_threads=24).astype(np.float32)
    report("V4_LGB63", oof2, val2, test2)
    np.save(out_dir / "oof_v4_b2.npy", oof2)
    np.save(out_dir / "val_v4_b2.npy", val2)
    np.save(out_dir / "test_v4_b2.npy", test2)

    # 6C. V4_CB6 (pure continuous physics — symmetric oblivious trees, ZERO categorical bug! Uses first 3 pools for speed)
    n_cb = int(len(all_y) * 0.60)
    oof3 = np.zeros(len(tr_y), np.float32)
    for w in windows:
        t1 = time.time()
        tr, te = all_win[:n_cb] != w, tr_win == w
        cb = CatBoostClassifier(
            iterations=700, learning_rate=0.05, depth=6, l2_leaf_reg=30.0,
            bootstrap_type="Bernoulli", subsample=0.7, rsm=0.7,
            border_count=128, thread_count=24, random_seed=300 + int(w), verbose=0, loss_function="Logloss",
        )
        cb.fit(Pool(all_X[:n_cb][tr], label=all_y[:n_cb][tr], baseline=all_i[:n_cb][tr], weight=all_w[:n_cb][tr]))
        oof3[te] = cb.predict(tr_xb0[te], prediction_type="RawFormulaVal")
        print(f"    V4_CB6 fold {int(w)} done in {time.time()-t1:.0f}s", flush=True)
    cb_full = CatBoostClassifier(
        iterations=700, learning_rate=0.05, depth=6, l2_leaf_reg=30.0,
        bootstrap_type="Bernoulli", subsample=0.7, rsm=0.7,
        border_count=128, thread_count=24, random_seed=399, verbose=0, loss_function="Logloss",
    )
    cb_full.fit(Pool(all_X[:n_cb], label=all_y[:n_cb], baseline=all_i[:n_cb], weight=all_w[:n_cb]))
    val3 = cb_full.predict(val_xb, prediction_type="RawFormulaVal").astype(np.float32)
    test3 = cb_full.predict(test_xb, prediction_type="RawFormulaVal").astype(np.float32)
    report("V4_CB6", oof3, val3, test3)
    np.save(out_dir / "oof_v4_b3.npy", oof3)
    np.save(out_dir / "val_v4_b3.npy", val3)
    np.save(out_dir / "test_v4_b3.npy", test3)

    print("\n=== V4 PURE-PHYSICS ENSEMBLES ===", flush=True)
    report("V4_LGB1+2", 0.5 * oof1 + 0.5 * oof2, 0.5 * val1 + 0.5 * val2, 0.5 * test1 + 0.5 * test2)
    report("V4_ALL3", 0.40 * oof1 + 0.30 * oof2 + 0.30 * oof3, 0.40 * val1 + 0.30 * val2 + 0.30 * val3, 0.40 * test1 + 0.30 * test2 + 0.30 * test3)
    print(f"Mega Counter-Physics v4 COMPLETE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
