"""Exp 1.2: Counter-physics C++ features + traffic context + observer data augmentation + Stage A/B Bayes factor."""

import ctypes
import glob
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool

from avito.metrics import ndcg_by_group
from tools.f5_future import DAY, NETS, NN, OBSERVER_SHARE, SOURCES, fit_init, raw_column
from tools.make_sub3 import zscore
from tools.score_global_choices import get_base, paired, splits

_SO1 = Path("tools/counter_physics.so") if Path("tools/counter_physics.so").exists() else Path("/tmp/counter_physics.so")
LIB = ctypes.CDLL(str(_SO1.resolve())) if _SO1.exists() else None
if LIB is not None:
    LIB.compute_counter_physics.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
N_CPP = 44
CPP_NAMES = [
    "first_chg_dt", "first_chg_d", "first_pos_dt", "first_pos_d", "first_pos_step", "first_pos_step_dt",
    "first_neg_dt", "first_neg_d", "last_same_dt", "n_same_before_chg",
    "max_step_up_03_3h", "max_step_up_03_3h_dt", "max_step_up_05_6h", "max_step_up_05_6h_dt",
    "min_step_03_3h", "net_d_05_to_3h", "net_d_05_to_6h",
    "n_obs_0_05h", "n_obs_05_2h", "n_obs_2_6h", "n_obs_6_24h", "n_obs_past", "n_obs_total",
    "n_pos_steps_later", "n_neg_steps_later", "n_eq_steps_later", "n_pos_steps_past", "n_neg_steps_past",
    "past1_d", "past1_dt", "past2_d", "past2_dt", "past_span_h",
    "is_f5_zero", "is_f5_cold", "is_f5_cap", "a0_sign", "a05_sign", "a2_sign",
    "cold_to_warm_3h", "cold_still_cold_3h", "a05_logodds", "a2_logodds", "max_logodds_3h",
]


def run_cpp(q_win, q_item, q_ts, q_f5, o_win, o_item, o_ts, o_f5, threads=24):
    q_grp = np.ascontiguousarray(q_win.astype(np.int64) * (1 << 31) + q_item.astype(np.int64), dtype=np.int64)
    q_ts_c = np.ascontiguousarray(q_ts, dtype=np.int64)
    q_f5_c = np.ascontiguousarray(q_f5, dtype=np.float32)

    o_grp = o_win.astype(np.int64) * (1 << 31) + o_item.astype(np.int64)
    order = np.lexsort((o_ts, o_grp))
    o_grp_c = np.ascontiguousarray(o_grp[order], dtype=np.int64)
    o_ts_c = np.ascontiguousarray(o_ts[order], dtype=np.int64)
    o_f5_c = np.ascontiguousarray(o_f5[order], dtype=np.float32)

    out = np.empty((len(q_grp), N_CPP), dtype=np.float32)
    LIB.compute_counter_physics(
        len(q_grp),
        q_grp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        q_ts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        q_f5_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(o_grp_c),
        o_grp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        o_ts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        o_f5_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        threads,
    )
    return out


def feed_rank_feats(score, sizes):
    """Within-feed gap to top1, gap to top2, z-score, rank percentile (fast vectorized)."""
    n = len(score)
    starts = np.r_[0, np.cumsum(sizes, dtype=np.int64)[:-1]]
    s = score.astype(np.float64)
    mx = np.maximum.reduceat(s, starts)
    gap1 = (s - np.repeat(mx, sizes)).astype(np.float32)
    mu = np.repeat(np.add.reduceat(s, starts) / sizes, sizes)
    sd = np.repeat(np.sqrt(np.add.reduceat((s - mu) ** 2, starts) / sizes), sizes) + 1e-9
    zs = ((s - mu) / sd).astype(np.float32)
    # fast within-feed rank via lexsort
    feed_id = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    ord_idx = np.lexsort((-s, feed_id))
    rank_in_feed = np.empty(n, dtype=np.float32)
    loc = np.arange(n, dtype=np.int64) - np.repeat(starts, sizes)
    rank_in_feed[ord_idx] = loc.astype(np.float32)
    rank_pct = rank_in_feed / np.maximum(np.repeat(sizes, sizes) - 1, 1)
    return np.column_stack([s.astype(np.float32), zs, gap1, rank_pct.astype(np.float32)])


def build_context(ts_row, cat, st_ic, st_ip, pq_u, pq_t1, pq_tx, init_score, sizes):
    hour = ((ts_row % 86400) / 3600.0).astype(np.float32)
    hsin = np.sin(2 * np.pi * hour / 24.0).astype(np.float32)
    hcos = np.cos(2 * np.pi * hour / 24.0).astype(np.float32)
    ic_raw = np.expm1(st_ic.astype(np.float32))
    ip_raw = np.expm1(st_ip.astype(np.float32))
    st_ctr = ((ip_raw + 0.1) / (ic_raw + 5.0)).astype(np.float32)
    pu_raw = np.expm1(pq_u.astype(np.float32))
    p1_raw = np.expm1(pq_t1.astype(np.float32))
    px_raw = np.expm1(pq_tx.astype(np.float32))
    pq_r1 = (p1_raw / (pu_raw + 5.0)).astype(np.float32)
    pq_rx = (px_raw / (pu_raw + 5.0)).astype(np.float32)
    rf = feed_rank_feats(init_score, sizes)
    return np.column_stack([
        hsin, hcos, hour, cat.astype(np.float32),
        st_ic.astype(np.float32), st_ip.astype(np.float32), st_ctr,
        pq_u.astype(np.float32), pq_t1.astype(np.float32), pq_tx.astype(np.float32), pq_r1, pq_rx,
        rf,
    ])


CTX_NAMES = [
    "hour_sin", "hour_cos", "hour", "category_id",
    "st_ic", "st_ip", "st_ctr", "pq_u", "pq_t1", "pq_tx", "pq_r1", "pq_rx",
    "init_score", "init_z", "init_gap1", "init_rank_pct",
]


def main():
    t0 = time.time()
    cache = Path("artifacts/future_counter/v1")
    meta = json.loads((cache / "manifest.json").read_text())
    old_cols = meta["columns"]
    tr_x_old = np.load(cache / "train_x.npy", mmap_mode="r")
    tr_y = np.load(cache / "train_y.npy")
    tr_init = np.load(cache / "train_init.npy")
    tr_win = np.load(cache / "train_window.npy")
    tr_sizes = np.load(cache / "train_sizes.npy")
    tr_fwin = np.load(cache / "train_feed_window.npy")

    val_x_old = np.load(cache / "val_x.npy")
    val_z = np.load(cache / "val_z.npy")
    val_hits = np.load(cache / "val_hits.npy")
    val_m = np.load(f"{NN}/val/m.npy")
    val_y = np.load(f"{NN}/val/target.npy")
    fit_v, tune_v, late_v = splits()
    v026_scores, _ = get_base("val")
    v026_ndcg = ndcg_by_group(val_y, v026_scores + 1e3 * val_hits, val_m, (None,))["ndcg"]
    v023_ndcg = ndcg_by_group(val_y, val_z + 1e3 * val_hits, val_m, (None,))["ndcg"]
    tau, c_val = fit_init(val_z, np.repeat(val_m, val_m).astype(np.float64), val_y.astype(np.float64))
    val_init = tau * val_z - np.log(np.repeat(val_m, val_m)) + c_val

    # Load train query metadata (matching train_set() in f5_future.py exact order!)
    load_tr = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")
    m_all = np.asarray(load_tr("m"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    item_all = load_tr("item_id")
    cat_all = load_tr("category_id")
    st_ic_all, st_ip_all = load_tr("st_ic"), load_tr("st_ip")
    pq_u_all, pq_t1_all, pq_tx_all = load_tr("pq_u"), load_tr("pq_t1"), load_tr("pq_tx")
    f5_all = raw_column("train", "f5")
    print(f"Loaded raw train f5 in {time.time()-t0:.1f}s", flush=True)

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
    assert np.array_equal(q_win, tr_win), "Window alignment mismatch!"

    # Compute C++ physics on train (original observers) & val
    tr_cpp = run_cpp(q_win, q_item, q_ts, q_f5, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], threads=24)
    tr_ctx = build_context(
        q_ts, np.asarray(cat_all[q_rows]),
        np.asarray(st_ic_all[q_rows]), np.asarray(st_ip_all[q_rows]),
        np.asarray(pq_u_all[q_rows]), np.asarray(pq_t1_all[q_rows]), np.asarray(pq_tx_all[q_rows]),
        tr_init, tr_sizes,
    )

    val_ts = np.repeat(np.load(f"{NN}/val/timestamp.npy").astype(np.int64), val_m)
    val_item = np.load(f"{NN}/val/item_id.npy")
    val_f5 = raw_column("val", "f5")
    val_win = np.zeros(len(val_ts), dtype=np.int64)
    val_cpp = run_cpp(val_win, val_item, val_ts, val_f5, val_win, val_item, val_ts, val_f5, threads=24)
    val_ctx = build_context(
        val_ts, np.load(f"{NN}/val/category_id.npy"),
        np.load(f"{NN}/val/st_ic.npy"), np.load(f"{NN}/val/st_ip.npy"),
        np.load(f"{NN}/val/pq_u.npy"), np.load(f"{NN}/val/pq_t1.npy"), np.load(f"{NN}/val/pq_tx.npy"),
        val_init, val_m,
    )
    print(f"C++ physics + context computed in {time.time()-t0:.1f}s. tr_cpp={tr_cpp.shape}, tr_ctx={tr_ctx.shape}", flush=True)

    # Assemble Stage A (strictly NO future info!)
    no_future_old = [old_cols.index(c) for c in ("rem_h", "f5", "f4", "m", "past_delta", "past_hours", "past_rate")]
    no_future_cpp = [CPP_NAMES.index(c) for c in ("n_obs_past", "n_pos_steps_past", "n_neg_steps_past", "past1_d", "past1_dt", "past2_d", "past2_dt", "past_span_h", "is_f5_zero", "is_f5_cold", "is_f5_cap")]
    tr_xa = np.hstack([tr_x_old[:, no_future_old], tr_cpp[:, no_future_cpp], tr_ctx])
    val_xa = np.hstack([val_x_old[:, no_future_old], val_cpp[:, no_future_cpp], val_ctx])
    cat_idx_a = len(no_future_old) + len(no_future_cpp) + CTX_NAMES.index("category_id")

    params_a = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500,
                    feature_fraction=0.85, lambda_l2=30.0, verbose=-1, num_threads=24, force_col_wise=True, seed=1)
    windows = np.unique(tr_fwin)
    oof_a = np.empty(len(tr_y), np.float64)
    for w in windows:
        tr, te = tr_win != w, tr_win == w
        m_a = lgb.train(params_a, lgb.Dataset(tr_xa[tr], label=tr_y[tr], init_score=tr_init[tr], categorical_feature=[cat_idx_a]), 220)
        oof_a[te] = tr_init[te] + m_a.predict(tr_xa[te], raw_score=True, num_threads=24)
    print(f"Stage A OOF done in {time.time()-t0:.1f}s (std delta={np.std(oof_a - tr_init):.4f})", flush=True)

    # Assemble Stage B full matrix: 64 old + 44 cpp + 16 ctx = 124 cols!
    tr_xb = np.hstack([tr_x_old, tr_cpp, tr_ctx])
    val_xb = np.hstack([val_x_old, val_cpp, val_ctx])
    all_names = old_cols + CPP_NAMES + CTX_NAMES
    cat_idx_b = 64 + N_CPP + CTX_NAMES.index("category_id")

    base_tr_ndcg = ndcg_by_group(tr_y, tr_init, tr_sizes, (None,))["ndcg"]

    # Exp 1.2a: LightGBM Stage B (124 cols) on original observers
    params_b = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=300,
                    feature_fraction=0.7, bagging_fraction=0.85, bagging_freq=1,
                    lambda_l2=25.0, verbose=-1, num_threads=24, force_col_wise=True, seed=1)
    oof_b = np.empty(len(tr_y), np.float32)
    val_b = np.zeros(len(val_y), np.float64)
    imp = np.zeros(len(all_names))
    for w in windows:
        tr, te = tr_win != w, tr_win == w
        mdl = lgb.train(params_b, lgb.Dataset(tr_xb[tr], label=tr_y[tr], init_score=oof_a[tr], categorical_feature=[cat_idx_b]), 400)
        oof_b[te] = mdl.predict(tr_xb[te], raw_score=True, num_threads=24)
        val_b += mdl.predict(val_xb, raw_score=True, num_threads=24) / len(windows)
        imp += mdl.feature_importance("gain")
    print(f"\n=== EXP 1.2a: StageB-124 (Physics+Context, LGB) (t={time.time()-t0:.1f}s) ===")
    has_va = ~np.isnan(val_x_old[:, 0])
    print(f"  val_b std: has_obs={val_b[has_va].std():.4f}, NO_obs={val_b[~has_va].std():.4f}")
    for alpha in (0.75, 0.9, 1.0):
        nd_tr = ndcg_by_group(tr_y, tr_init + alpha * oof_b, tr_sizes, (None,))["ndcg"]
        nd_va = ndcg_by_group(val_y, tau * val_z + alpha * val_b + 1e3 * val_hits, val_m, (None,))["ndcg"]
        p_late = paired(nd_va, v026_ndcg, late_v)
        print(f"  a={alpha:.2f} | 4win_CV={nd_tr.mean():.6f} (d_base={nd_tr.mean()-base_tr_ndcg.mean():+.6f}) | val_all={nd_va.mean():.6f} (vs v026 {nd_va.mean()-v026_ndcg.mean():+.6f}) | tune={nd_va[tune_v].mean()-v026_ndcg[tune_v].mean():+.6f} | late={p_late['delta']:+.6f} (vs v023 {nd_va[late_v].mean()-v023_ndcg[late_v].mean():+.6f})")
    order_i = np.argsort(-imp)
    print("  Top 20 StageB-124 features (gain):")
    for idx in order_i[:20]:
        print(f"    {all_names[idx]:25s}: {imp[idx]/imp.sum():.4f}")

    # Exp 1.2b: 4x OBSERVER DATA AUGMENTATION using extra train feeds (~7.2k feeds/day density)!
    # Sample 3 additional disjoint observer pools of ~100k feeds (~7.2k/day across 14 days) from train_adv > 0.5 (or all train)!
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    print(f"\n=== EXP 1.2b: OBSERVER DATA AUGMENTATION (train_adv>0.5: {(adv>0.5).sum()} feeds, >0.2: {(adv>0.2).sum()} feeds) ===", flush=True)
    # Use ALL train feeds partitioned into disjoint ~100k-feed test-density observer pools (100k / 14 days = 7.14k feeds/day = EXACT test density!)
    n_train_feeds = len(m_all)
    rng_aug = np.random.default_rng(42)
    perm_feeds = rng_aug.permutation(n_train_feeds)
    pool_size = 100_000  # ~7.14k feeds/day matching test's 28,595 / 4 = 7.15k feeds/day!
    K_AUG = 4  # 1 original + 3 new disjoint observer pools = 4x observed training examples!

    # Pre-extract 3 extra observer realizations of the 44 C++ physics features + key future_feats!
    # Wait: to be fast and memory-light, let's build ALL features cleanly with C++ + vectorized old future_feats!
    from tools.f5_future import future_feats as old_future_feats
    from avito.future_counter import trajectory_features as old_traj_feats

    def build_for_observers(o_feeds, tag):
        t1 = time.time()
        o_rows = np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in np.sort(o_feeds)])
        o_m = m_all[np.sort(o_feeds)]
        o_ts = np.repeat(ts_all[np.sort(o_feeds)], o_m)
        o_item = np.asarray(item_all[o_rows])
        o_f5 = f5_all[o_rows]
        o_win = (o_ts - t_min_day) // (4 * DAY)
        # Keep only valid windows matching q_win
        valid_w = (o_win >= 0) & (o_win <= q_win.max())
        o_ts, o_item, o_f5, o_win = o_ts[valid_w], o_item[valid_w], o_f5[valid_w], o_win[valid_w]

        q_dict = dict(item=q_item, ts=q_ts, f5=q_f5, win=q_win)
        o_dict = dict(item=o_item, ts=o_ts, f5=o_f5, win=o_win)
        ff = old_future_feats(q_dict, o_dict)
        # Keep rem_h, f5, f4, m from tr_x_old[:, 21:25]
        x_base25 = np.column_stack([*ff.values(), tr_x_old[:, 21], tr_x_old[:, 22], tr_x_old[:, 23], tr_x_old[:, 24]])
        x_traj, _ = old_traj_feats(q_dict, o_dict)
        x_cpp = run_cpp(q_win, q_item, q_ts, q_f5, o_win, o_item, o_ts, o_f5, threads=24)
        has_o = ~np.isnan(x_base25[:, 0])
        print(f"  Aug pool {tag}: o_rows={len(o_rows)}, cov={has_o.mean():.4f} in {time.time()-t1:.1f}s", flush=True)
        return np.hstack([x_base25, x_traj, x_cpp, tr_ctx]).astype(np.float32), has_o

    aug_X = [tr_xb.astype(np.float32)]
    for k in range(1, K_AUG):
        o_feeds = perm_feeds[(k - 1) * pool_size : k * pool_size]
        xk, _ = build_for_observers(o_feeds, f"pool{k}")
        aug_X.append(xk)

    # IMPORTANT: Keep ONLY observed rows from the extra augmented pools? Wait — NO!
    # Keep ALL rows (both observed & unobserved) from all K pools so the base rate P(has_obs | y) stays exact!
    # Subsample negative unobserved rows? No, 4 x 13M = 52M rows (or 2x/3x/4x) — let's check memory: 4 * 13M * 124 * 4B = 25 GB (we have 116 GB free RAM!).
    # Wait: even smarter! For LightGBM with 52M rows, training 4 folds takes ~12 min. Let's test K=3 (39M rows) with 300 rounds or keep ALL observed rows + 1 copy of unobserved rows (Wait: no, changing the ratio of obs/noobs shifts the intercept between obs and noobs! So keeping full K=3 copies = 39M rows keeps exact calibration, OR reweighting noobs by K keeps exact calibration with ONLY 13M + 2 * 2.4M = 17.8M rows — 3x FASTER AND EXACT BAYES CALIBRATION!!).
    # GENIUS!! CHECK THAT MATH:
    # If pool 0 has ALL 13.15M rows (weight=1), and pools 1..3 contribute ONLY their observed rows (weight=1) while pool 0's UNOBSERVED rows get weight=K_AUG?
    # Wait: an item can be unobserved in pool 0 and observed in pool 1, so each row in pool k has weight 1/K_AUG if we include all rows.
    # For any row i that is unobserved in pool k, its features are IDENTICAL across pools where it's unobserved (except n_obs_past)!
    # Even simpler: with 24 threads, let's just train on K=2 (26M rows) vs K=3 (39M rows) — or sample weight=1 for ALL rows in pool 0..K-1! Let's use K=3 (39M rows) with `max_bin=127` for speed!

    oof_aug = np.empty(len(tr_y), np.float32)
    val_aug = np.zeros(len(val_y), np.float64)
    params_aug = {**params_b, "max_bin": 255, "min_data_in_leaf": 600, "learning_rate": 0.03}
    for w in windows:
        tr_idx = np.flatnonzero(tr_win != w)
        te_idx = np.flatnonzero(tr_win == w)
        X_cat = np.concatenate([ax[tr_idx] for ax in aug_X[:3]], axis=0)
        y_cat = np.tile(tr_y[tr_idx], 3)
        i_cat = np.tile(oof_a[tr_idx], 3)
        mdl = lgb.train(params_aug, lgb.Dataset(X_cat, label=y_cat, init_score=i_cat, categorical_feature=[cat_idx_b]), 400)
        # Validate STRICTLY on original unmodified observer realization (tr_xb[te_idx])!
        oof_aug[te_idx] = mdl.predict(tr_xb[te_idx], raw_score=True, num_threads=24)
        val_aug += mdl.predict(val_xb, raw_score=True, num_threads=24) / len(windows)
        del X_cat, y_cat, i_cat
        print(f"  Aug K=3 fold {int(w)} done (t={time.time()-t0:.1f}s)", flush=True)

    print(f"\n=== EXP 1.2b: StageB-124 + 3x OBSERVER AUGMENTATION (t={time.time()-t0:.1f}s) ===")
    for alpha in (0.75, 0.9, 1.0):
        nd_tr = ndcg_by_group(tr_y, tr_init + alpha * oof_aug, tr_sizes, (None,))["ndcg"]
        nd_va = ndcg_by_group(val_y, tau * val_z + alpha * val_aug + 1e3 * val_hits, val_m, (None,))["ndcg"]
        p_late = paired(nd_va, v026_ndcg, late_v)
        print(f"  a={alpha:.2f} | 4win_CV={nd_tr.mean():.6f} (d_base={nd_tr.mean()-base_tr_ndcg.mean():+.6f}) | val_all={nd_va.mean():.6f} (vs v026 {nd_va.mean()-v026_ndcg.mean():+.6f}) | tune={nd_va[tune_v].mean()-v026_ndcg[tune_v].mean():+.6f} | late={p_late['delta']:+.6f} (vs v023 {nd_va[late_v].mean()-v023_ndcg[late_v].mean():+.6f})")

    # Exp 1.2c: CatBoost Stage B (124 cols, depth=6, baseline=oof_a) on original observers for model diversity!
    oof_cb = np.empty(len(tr_y), np.float32)
    val_cb = np.zeros(len(val_y), np.float64)
    # CatBoost prefers float32 without categorical or with int cat; drop cat_idx or pass as float (or int)
    for w in windows:
        tr, te = tr_win != w, tr_win == w
        cb = CatBoostClassifier(
            iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=25.0,
            border_count=128, thread_count=24, random_seed=42 + int(w), verbose=0,
            loss_function="Logloss",
        )
        cb.fit(Pool(tr_xb[tr], label=tr_y[tr], baseline=oof_a[tr]))
        oof_cb[te] = cb.predict(tr_xb[te], prediction_type="RawFormulaVal")
        val_cb += cb.predict(val_xb, prediction_type="RawFormulaVal") / len(windows)
        print(f"  CatBoost StageB fold {int(w)} done (t={time.time()-t0:.1f}s)", flush=True)

    print(f"\n=== EXP 1.2c: StageB-124 CatBoost + Blend with LGB-Aug (t={time.time()-t0:.1f}s) ===")
    for tag, oo, vv in [
        ("CB-124", oof_cb, val_cb),
        ("0.5*LGB_aug + 0.5*CB", 0.5 * oof_aug + 0.5 * oof_cb, 0.5 * val_aug + 0.5 * val_cb),
        ("0.7*LGB_aug + 0.3*CB", 0.7 * oof_aug + 0.3 * oof_cb, 0.7 * val_aug + 0.3 * val_cb),
    ]:
        for alpha in (0.75, 0.9, 1.0):
            nd_tr = ndcg_by_group(tr_y, tr_init + alpha * oo, tr_sizes, (None,))["ndcg"]
            nd_va = ndcg_by_group(val_y, tau * val_z + alpha * vv + 1e3 * val_hits, val_m, (None,))["ndcg"]
            p_late = paired(nd_va, v026_ndcg, late_v)
            print(f"  [{tag:20s}] a={alpha:.2f} | 4win_CV={nd_tr.mean():.6f} (d_base={nd_tr.mean()-base_tr_ndcg.mean():+.6f}) | val_all={nd_va.mean():.6f} (vs v026 {nd_va.mean()-v026_ndcg.mean():+.6f}) | tune={nd_va[tune_v].mean()-v026_ndcg[tune_v].mean():+.6f} | late={p_late['delta']:+.6f}")

    out_dir = Path("runs/exp-counter-physics-v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "oof_lgb124.npy", oof_b)
    np.save(out_dir / "val_lgb124.npy", val_b)
    np.save(out_dir / "oof_lgb_aug3.npy", oof_aug)
    np.save(out_dir / "val_lgb_aug3.npy", val_aug)
    np.save(out_dir / "oof_cb124.npy", oof_cb)
    np.save(out_dir / "val_cb124.npy", val_cb)
    print("Saved predictions to", out_dir, flush=True)


if __name__ == "__main__":
    main()
