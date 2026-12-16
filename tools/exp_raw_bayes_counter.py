"""Fast 4-window CV (122k random feeds) + full val ablation of Counter-Physics v4:
  - True calibrated RAW-LOGIT prior tr_raw_init (Logloss -0.00168 vs z-scored tr_init!)
  - Strong Stage-A non-future prior absorber (500 trees, leaves=63)
  - PURE PHYSICS Stage-B (strips category_id, hour, st_*, pq_*, init_gap/z/rank so 100% of
    tree capacity learns domain-invariant f5_future + competing-feed Bayes factors!)
  - Evaluates on 122k random feeds + full val (all, fit, tune, late, llong) with TRUE raw-logit tau_f!
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import CTX_NAMES, build_context
from tools.f5_future import DAY, NETS, NN, OBSERVER_SHARE, SOURCES, fit_init, raw_column
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.mega_counter_v3 import CPP3_NAMES, N_CPP3, run_cpp_v3
from tools.score_global_choices import get_base, paired, splits


def fit_raw_logit_cal(raw_score, logm, y):
    idx = np.arange(0, len(y), max(1, len(y) // 1_000_000))
    rs, lm, yy = raw_score[idx].astype(np.float64), logm[idx].astype(np.float64), y[idx].astype(np.float64)
    res = minimize(
        lambda w: np.mean(np.logaddexp(0.0, w[0]*rs + w[1]*lm + w[2]) - yy*(w[0]*rs + w[1]*lm + w[2])),
        [1.0, 0.0, 0.0], method="BFGS",
    )
    a, b, c = res.x
    return a * raw_score.astype(np.float64) + b * logm.astype(np.float64) + c, (a, b, c)


def main():
    t0 = time.time()
    cache = Path("artifacts/future_counter/v1")
    meta = json.loads((cache / "manifest.json").read_text())
    old_cols = meta["columns"]

    tr_x_old = np.load(cache / "train_x.npy", mmap_mode="r")
    tr_y = np.load(cache / "train_y.npy")
    tr_init_z = np.load(cache / "train_init.npy")
    tr_win = np.load(cache / "train_window.npy")
    tr_sizes = np.load(cache / "train_sizes.npy")
    tr_fwin = np.load(cache / "train_feed_window.npy")
    has_tr = ~np.isnan(tr_x_old[:, 0])

    # Load TRUE RAW 6L logits on R90 + R85b!
    raw_parts = []
    for name, n_l in SOURCES:
        raw_parts.append(np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0))
    tr_raw_L = np.concatenate(raw_parts)
    m_tr_r = np.repeat(tr_sizes, tr_sizes).astype(np.float64)
    tr_raw_init, cal_tr = fit_raw_logit_cal(tr_raw_L, np.log(m_tr_r), tr_y)
    tr_prob = expit(np.clip(tr_raw_init, -20.0, 20.0)).astype(np.float32)
    print(f"tr_raw_init cal={tuple(round(x, 4) for x in cal_tr)} in {time.time()-t0:.1f}s", flush=True)

    # Load val arrays & TRUE RAW-LOGIT calibration on val!
    val_m = np.load(f"{NN}/val/m.npy")
    val_y = np.load(f"{NN}/val/target.npy")
    fit_v, tune_v, late_v = splits()
    late_long = late_v & (val_m > 150)
    all_m = np.ones(len(val_m), bool)
    v026, old_hits = get_base("val")
    nd26 = ndcg_by_group(val_y, v026 + 1e3 * old_hits, val_m, (None,))["ndcg"]
    hits_v, _, _ = fixed_hits("val")

    v023_zv = np.load(cache / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    v35_z = v023_zv + 0.075 * (M_zv - L_zv)

    # True feed-level raw std & mean from 6L + 6M + 6ftv_L
    L_raw = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/val_scores.npy") for i in range(1, 7)], axis=0)
    M_raw = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/val_scores.npy") for i in range(4, 10)], axis=0)
    F_raw = np.mean([np.load(f"runs/seq/pod_sync2/ftv_L{i}/val_scores.npy") for i in range(1, 7)], axis=0)
    raw_ens_v = 0.35 * L_raw + 0.25 * M_raw + 0.40 * F_raw
    sv_starts = np.r_[0, np.cumsum(val_m)[:-1]]
    mu_rv = np.repeat(np.add.reduceat(raw_ens_v, sv_starts) / val_m, val_m)
    sd_rv = np.repeat(np.sqrt(np.add.reduceat((raw_ens_v - mu_rv) ** 2, sv_starts) / val_m), val_m)
    m_vr = np.repeat(val_m, val_m).astype(np.float64)

    # Calibrate 3-param raw-scale logit on val: w0*(v35_z*sd_rv) + w1*mu_rv + w2
    Xv_cal = np.column_stack([v35_z * sd_rv, mu_rv, np.ones(len(val_y))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - val_y * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    val_raw_init = Xv_cal @ res_v.x
    val_prob = expit(np.clip(val_raw_init, -20.0, 20.0)).astype(np.float32)
    tau_dyn_v = res_v.x[0] * sd_rv
    print(f"val_raw_init cal={res_v.x.round(4)} logloss={res_v.fun:.6f}", flush=True)

    # Baseline v035 B1 (with old z-tau AND with new raw-scale tau_dyn!)
    has_v = ~np.isnan(np.load(cache / "val_x.npy")[:, 0])
    b1_v = np.load("runs/mega-counter-v2/val_b1.npy")
    b1_vc = np.where(has_v, b1_v, b1_v[~has_v].mean())
    b1_tr = np.load("runs/mega-counter-v2/oof_b1.npy")
    b1_trc = np.where(has_tr, b1_tr, b1_tr[~has_tr].mean())
    tau35, _ = fit_init(v35_z, m_vr, val_y.astype(np.float64))
    nd35 = ndcg_by_group(val_y, tau35 * v35_z + 0.90 * b1_vc + 1e3 * hits_v, val_m, (None,))["ndcg"]
    nd35_raw = ndcg_by_group(val_y, tau_dyn_v * v35_z + 0.90 * b1_vc + 1e3 * hits_v, val_m, (None,))["ndcg"]
    nd_tr_b1_z = ndcg_by_group(tr_y, tr_init_z + 0.90 * b1_trc, tr_sizes, (None,))["ndcg"].mean()
    nd_tr_b1_raw = ndcg_by_group(tr_y, tr_raw_init + 0.90 * b1_trc, tr_sizes, (None,))["ndcg"].mean()
    print(f"BASELINE v035 (z)  : 4win={nd_tr_b1_z:.6f} | val={nd35.mean():.6f} fit={nd35[fit_v].mean():.6f} tune={nd35[tune_v].mean():.6f} late={nd35[late_v].mean():.6f} llong={nd35[late_long].mean():.5f}")
    print(f"BASELINE v035 (raw): 4win={nd_tr_b1_raw:.6f} | val={nd35_raw.mean():.6f} fit={nd35_raw[fit_v].mean():.6f} tune={nd35_raw[tune_v].mean():.6f} late={nd35_raw[late_v].mean():.6f} llong={nd35_raw[late_long].mean():.5f}", flush=True)

    # Build Pool 0 C++ v3 features + val C++ v3 features (fast, ~15s!)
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

    tr_cpp = run_cpp_v3(q_win, q_item, q_ts, q_f5, tr_prob, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], tr_prob[q_obs], threads=24)
    tr_ctx = build_context(
        q_ts, np.asarray(cat_all[q_rows]),
        np.asarray(st_ic_all[q_rows]), np.asarray(st_ip_all[q_rows]),
        np.asarray(pq_u_all[q_rows]), np.asarray(pq_t1_all[q_rows]), np.asarray(pq_tx_all[q_rows]),
        tr_raw_init, tr_sizes,
    )

    val_x_old = np.load(cache / "val_x.npy")
    val_ts = np.repeat(np.load(f"{NN}/val/timestamp.npy").astype(np.int64), val_m)
    val_item = np.load(f"{NN}/val/item_id.npy")
    val_f5 = raw_column("val", "f5")
    val_win = np.zeros(len(val_item), dtype=np.int64)
    val_cpp = run_cpp_v3(val_win, val_item, val_ts, val_f5, val_prob, val_win, val_item, val_ts, val_f5, val_prob, threads=24)
    val_ctx = build_context(
        val_ts, np.load(f"{NN}/val/category_id.npy"),
        np.load(f"{NN}/val/st_ic.npy"), np.load(f"{NN}/val/st_ip.npy"),
        np.load(f"{NN}/val/pq_u.npy"), np.load(f"{NN}/val/pq_t1.npy"), np.load(f"{NN}/val/pq_tx.npy"),
        val_raw_init, val_m,
    )
    print(f"Built Pool0 + val v3 matrices in {time.time()-t0:.1f}s", flush=True)

    # STRONG Stage-A OOF on tr_raw_init (absorbs ALL non-future category/hour/init/stat biases!)
    no_future_old = [old_cols.index(c) for c in ("rem_h", "f5", "f4", "m", "past_delta", "past_hours", "past_rate")]
    no_future_cpp = [CPP3_NAMES.index(c) for c in (
        "n_obs_past", "n_pos_steps_past", "n_neg_steps_past", "past1_d", "past1_dt", "past2_d", "past2_dt",
        "past_span_h", "is_f5_zero", "is_f5_cold", "is_f5_cap", "comp_p_past1h", "comp_p_past2h",
    )]
    tr_xa = np.hstack([tr_x_old[:, no_future_old], tr_cpp[:, no_future_cpp], tr_ctx]).astype(np.float32)
    cat_idx_a = len(no_future_old) + len(no_future_cpp) + CTX_NAMES.index("category_id")
    params_a = dict(objective="binary", learning_rate=0.04, num_leaves=63, min_data_in_leaf=500,
                    feature_fraction=0.80, lambda_l2=30.0, verbose=-1, num_threads=24, force_col_wise=True, seed=1)
    windows = np.unique(tr_fwin)
    oof_a = np.empty(len(tr_y), np.float64)
    for w in windows:
        tr, te = tr_win != w, tr_win == w
        m_a = lgb.train(params_a, lgb.Dataset(tr_xa[tr], label=tr_y[tr], init_score=tr_raw_init[tr], categorical_feature=[cat_idx_a]), 450)
        oof_a[te] = tr_raw_init[te] + m_a.predict(tr_xa[te], raw_score=True, num_threads=24)
    del tr_xa
    print(f"Strong Stage-A OOF done in {time.time()-t0:.1f}s", flush=True)

    # Exact-Bayes 20% NO_obs subsampling for Pool 0
    keep = has_tr | (np.random.default_rng(10).random(len(tr_y)) < 0.20)
    w_s = np.where(has_tr[keep], 1.0, 5.0).astype(np.float32)
    win_s = tr_win[keep]
    y_s = tr_y[keep]
    i_s = oof_a[keep]

    # Compare 3 Stage-B feature sets on Pool 0:
    #   v4A_pure: ONLY old_57 + cpp3_66 + [init_score] (ZERO category_id, hour, st_*, pq_*, init_gap/z/rank!)
    #   v4B_cat : v4A_pure + [category_id]
    #   v4C_full: old_57 + cpp3_66 + ALL ctx_16 (with strong Stage A + raw_init)
    idx_init = [CTX_NAMES.index("init_score")]
    idx_init_cat = [CTX_NAMES.index("init_score"), CTX_NAMES.index("category_id")]

    configs = [
        ("v4A_pure_phys", idx_init, []),
        ("v4B_phys+cat",  idx_init_cat, [tr_x_old.shape[1] + N_CPP3 + 1]),
        ("v4C_full_ctx",  list(range(len(CTX_NAMES))), [tr_x_old.shape[1] + N_CPP3 + CTX_NAMES.index("category_id")]),
    ]
    p_b = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=500,
               feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=1,
               lambda_l2=40.0, verbose=-1, num_threads=24, force_col_wise=True)

    for tag, ctx_cols, cat_b in configs:
        t1 = time.time()
        X_tr_all = np.hstack([tr_x_old, tr_cpp, tr_ctx[:, ctx_cols]]).astype(np.float32)
        X_va = np.hstack([val_x_old, val_cpp, val_ctx[:, ctx_cols]]).astype(np.float32)
        X_s = X_tr_all[keep]
        oof = np.zeros(len(tr_y), np.float32)
        for w in windows:
            tr, te = win_s != w, tr_win == w
            dtr = lgb.Dataset(X_s[tr], label=y_s[tr], init_score=i_s[tr], weight=w_s[tr], categorical_feature=cat_b)
            mdl = lgb.train({**p_b, "seed": 100 + int(w)}, dtr, 550)
            oof[te] = mdl.predict(X_tr_all[te], raw_score=True, num_threads=24)
        dfull = lgb.Dataset(X_s, label=y_s, init_score=i_s, weight=w_s, categorical_feature=cat_b)
        mfull = lgb.train({**p_b, "seed": 199}, dfull, 550)
        vp = mfull.predict(X_va, raw_score=True, num_threads=24).astype(np.float32)

        oof_c = np.where(has_tr, oof, oof[~has_tr].mean())
        vp_c = np.where(has_v, vp, vp[~has_v].mean())
        print(f"\n=== {tag} ({time.time()-t1:.0f}s) | val obs-noobs={vp[has_v].mean()-vp[~has_v].mean():+.4f}, obs_std={vp[has_v].std():.3f} ===", flush=True)
        for a in (0.90, 1.00):
            nd_tr = ndcg_by_group(tr_y, tr_raw_init + a * oof_c, tr_sizes, (None,))["ndcg"].mean()
            nd_va = ndcg_by_group(val_y, tau_dyn_v * v35_z + a * vp_c + 1e3 * hits_v, val_m, (None,))["ndcg"]
            p35 = paired(nd_va, nd35, all_m)
            lo, hi = p35["cluster_ci95"]
            print(f"  a={a:.2f} | 4win={nd_tr:.6f} (vsB1z {nd_tr-nd_tr_b1_z:+.6f}, vsB1r {nd_tr-nd_tr_b1_raw:+.6f}) | val={nd_va.mean():.6f} (vs35 {p35['delta']:+.6f}±{0.5*(hi-lo):.6f}) | fit={nd_va[fit_v].mean()-nd35[fit_v].mean():+.5f} tune={nd_va[tune_v].mean()-nd35[tune_v].mean():+.5f} late={nd_va[late_v].mean()-nd35[late_v].mean():+.5f} llong={nd_va[late_long].mean()-nd35[late_long].mean():+.5f}", flush=True)
        # Print top-10 gain features
        fnames = list(old_cols) + CPP3_NAMES + [CTX_NAMES[i] for i in ctx_cols]
        imp = mfull.feature_importance(importance_type="gain")
        tot = imp.sum() + 1e-9
        top10 = ", ".join(f"{fnames[i]}:{100*imp[i]/tot:.1f}%" for i in np.argsort(-imp)[:10])
        print(f"  Top-10 gain: {top10}", flush=True)


if __name__ == "__main__":
    main()
