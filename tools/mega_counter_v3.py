"""Mega Counter-Physics v3 Engine:
  1. Counter-Physics v3 C++ (66 features = v2 56 + 10 exact Bayesian competing-feed explaining-away
     features: comp_p_past1h/2h, comp_p_to_a0/a025/fpos, comp_p_0_2h, comp_max_p_1h, attr_share_a0/a025/fpos).
  2. Strictly-causal future & past OTHER-USER history__item_id features (8 features, window-density scaled),
     covering 129k+ test rows that have ZERO future f5 observations!
  3. Last 48h of val passed as strictly-PAST observers when scoring test (gives Day-1 test full past trajectory).
  4. Stage A (non-future prior absorber) -> Stage B (pure Bayes factor) on 3x adv>0.5 augmented observer pools
     with exact-Bayes 20% NO_obs subsampling (weight=5.0).
  5. Trains 3 diverse families: V3_LGB31, V3_LGB63, V3_CB6_fast -> saves to runs/mega-counter-v3/.
"""

import ctypes
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool
from scipy.special import expit

from avito.future_counter import trajectory_features as old_traj_feats
from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import CTX_NAMES, build_context
from tools.f5_future import DAY, NETS, NN, OBSERVER_SHARE, SOURCES, fit_init, future_feats as old_future_feats, raw_column
from tools.score_global_choices import get_base, splits

CPP_V2_NAMES = [
    "first_chg_dt", "first_chg_d", "first_pos_dt", "first_pos_d", "first_pos_step", "first_pos_step_dt",
    "first_neg_dt", "first_neg_d", "last_same_dt", "n_same_before_chg",
    "max_step_up_03_3h", "max_step_up_03_3h_dt", "max_step_up_05_6h", "max_step_up_05_6h_dt",
    "min_step_03_3h", "net_d_05_to_3h", "net_d_05_to_6h",
    "n_obs_0_05h", "n_obs_05_2h", "n_obs_2_6h", "n_obs_6_24h", "n_obs_past", "n_obs_total",
    "n_pos_steps_later", "n_neg_steps_later", "n_eq_steps_later", "n_pos_steps_past", "n_neg_steps_past",
    "past1_d", "past1_dt", "past2_d", "past2_dt", "past_span_h",
    "is_f5_zero", "is_f5_cold", "is_f5_cap", "a0_sign", "a05_sign", "a2_sign",
    "cold_to_warm_3h", "cold_still_cold_3h", "a05_logodds", "a2_logodds", "max_logodds_3h",
    "a025_d", "a025_v", "a025_dt", "a025_sign", "a025_logodds",
    "crossed_hr_a0", "crossed_hr_a025", "crossed_hr_fpos",
    "max_step_up_015_1h", "max_step_up_015_2h", "cold_to_warm_1h", "cold_still_cold_1h",
]

_SO3 = Path("tools/counter_physics_v3.so") if Path("tools/counter_physics_v3.so").exists() else Path("/tmp/counter_physics_v3.so")
LIB = ctypes.CDLL(str(_SO3.resolve()))
LIB.compute_counter_physics_v3.argtypes = [
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
]
N_CPP3 = 66
CPP3_NAMES = CPP_V2_NAMES + [
    "comp_p_past1h", "comp_p_past2h", "comp_p_to_a0", "comp_p_to_a025", "comp_p_to_fpos",
    "comp_p_0_2h", "comp_max_p_1h", "attr_share_a0", "attr_share_a025", "attr_share_fpos",
]
OH_NAMES = [
    "oh_fut_all", "oh_fut_6h", "oh_fut_24h", "oh_fut_rec10",
    "oh_fut_tx", "oh_past_all", "oh_fut_rate", "oh_has_fut",
]


def run_cpp_v3(q_win, q_item, q_ts, q_f5, q_prob, o_win, o_item, o_ts, o_f5, o_prob, threads=24):
    q_grp = np.ascontiguousarray(q_win.astype(np.int64) * (1 << 31) + q_item.astype(np.int64))
    o_grp_raw = o_win.astype(np.int64) * (1 << 31) + o_item.astype(np.int64)
    order = np.lexsort((o_ts, o_grp_raw))
    o_grp = np.ascontiguousarray(o_grp_raw[order], dtype=np.int64)
    o_ts_s = np.ascontiguousarray(o_ts[order], dtype=np.int64)
    o_f5_s = np.ascontiguousarray(o_f5[order], dtype=np.float32)
    o_p_s = np.ascontiguousarray(o_prob[order], dtype=np.float32)
    q_ts_c = np.ascontiguousarray(q_ts, dtype=np.int64)
    q_f5_c = np.ascontiguousarray(q_f5, dtype=np.float32)
    q_p_c = np.ascontiguousarray(q_prob, dtype=np.float32)
    out = np.empty((len(q_grp), N_CPP3), dtype=np.float32)
    LIB.compute_counter_physics_v3(
        len(q_grp),
        q_grp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        q_ts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        q_f5_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q_p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(o_grp),
        o_grp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        o_ts_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        o_f5_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        o_p_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(threads),
    )
    return out


def other_history_features(q_win, q_item, q_ts, q_uid, q_rem_h, h_win, h_item, h_ts, h_uid, h_pos, h_type, n_obs_feeds_per_win):
    """Strictly causal within-window other-user history__item_id features (scaled to 10k feeds/window)."""
    df_q = pl.DataFrame({
        "row": np.arange(len(q_item), dtype=np.int32),
        "win": q_win.astype(np.int32),
        "iid": q_item.astype(np.int32),
        "qts": q_ts.astype(np.int64),
        "quid": q_uid.astype(np.int64),
    })
    df_h = pl.DataFrame({
        "win": h_win.astype(np.int32),
        "iid": h_item.astype(np.int32),
        "hts": h_ts.astype(np.int64),
        "huid": h_uid.astype(np.int64),
        "hpos": h_pos.astype(np.int32),
        "htype": h_type.astype(np.int32),
    }).filter(pl.col("iid") > 0)
    # Deduplicate to (win, iid, huid, hts) keeping min_pos & max_type
    df_h = df_h.group_by(["win", "iid", "huid", "hts"]).agg([
        pl.col("hpos").min().alias("min_pos"),
        pl.col("htype").max().alias("max_type"),
    ])
    j = df_q.join(df_h, on=["win", "iid"], how="inner").filter(
        (pl.col("quid") == 0) | (pl.col("quid") != pl.col("huid"))
    )
    dt_h = (j["hts"] - j["qts"]).cast(pl.Float64) / 3600.0
    j = j.with_columns(dt_h.alias("dt_h"))
    agg = j.group_by("row").agg([
        (pl.col("dt_h") > 0).sum().alias("fut_all"),
        ((pl.col("dt_h") > 0) & (pl.col("dt_h") <= 6.0)).sum().alias("fut_6h"),
        ((pl.col("dt_h") > 0) & (pl.col("dt_h") <= 24.0)).sum().alias("fut_24h"),
        ((pl.col("dt_h") > 0) & (pl.col("min_pos") < 10)).sum().alias("fut_rec10"),
        ((pl.col("dt_h") > 0) & (pl.col("max_type") > 1)).sum().alias("fut_tx"),
        (pl.col("dt_h") < 0).sum().alias("past_all"),
    ])
    out = df_q.select(["row", "win"]).join(agg, on="row", how="left").fill_null(0).sort("row")
    scale = np.array([10000.0 / max(n_obs_feeds_per_win.get(int(w), 10000.0), 1.0) for w in q_win], dtype=np.float64)
    fut_all = out["fut_all"].to_numpy().astype(np.float64) * scale
    fut_6h = out["fut_6h"].to_numpy().astype(np.float64) * scale
    fut_24h = out["fut_24h"].to_numpy().astype(np.float64) * scale
    fut_rec10 = out["fut_rec10"].to_numpy().astype(np.float64) * scale
    fut_tx = out["fut_tx"].to_numpy().astype(np.float64) * scale
    past_all = out["past_all"].to_numpy().astype(np.float64) * scale
    fut_rate = np.log1p(fut_all / (np.maximum(q_rem_h, 0.0) + 6.0))
    has_fut = (fut_all > 0).astype(np.float32)
    return np.column_stack([
        np.log1p(fut_all), np.log1p(fut_6h), np.log1p(fut_24h), np.log1p(fut_rec10),
        np.log1p(fut_tx), np.log1p(past_all), fut_rate, has_fut,
    ]).astype(np.float32)


def extract_split_hist(split):
    h = np.load(f"{NN}/{split}/h.npy")
    hiid = np.load(f"{NN}/{split}/history__item_id.npy")
    htype = np.load(f"{NN}/{split}/history__event_type.npy")
    ts_f = np.load(f"{NN}/{split}/timestamp.npy").astype(np.int64)
    uid_f = np.load(f"{NN}/{split}/user_id.npy")
    hf = np.repeat(np.arange(len(h), dtype=np.int32), h)
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    hpos = (np.arange(len(hiid), dtype=np.int64) - np.repeat(ho[:-1], h)).astype(np.int32)
    return np.zeros(len(hiid), dtype=np.int64), hiid, ts_f[hf], uid_f[hf], hpos, htype, len(h)


def build_split_matrix_v3(split, z_score, tau, c, val_past_obs=None):
    cache = Path("artifacts/future_counter/v1")
    x_old = np.load(cache / f"{split}_x.npy")
    m = np.load(f"{NN}/{split}/m.npy")
    ts_f = np.load(f"{NN}/{split}/timestamp.npy").astype(np.int64)
    uid_f = np.load(f"{NN}/{split}/user_id.npy")
    ts = np.repeat(ts_f, m)
    uid = np.repeat(uid_f, m)
    item = np.load(f"{NN}/{split}/item_id.npy")
    cat = np.load(f"{NN}/{split}/category_id.npy")
    st_ic = np.load(f"{NN}/{split}/st_ic.npy")
    st_ip = np.load(f"{NN}/{split}/st_ip.npy")
    pq_u = np.load(f"{NN}/{split}/pq_u.npy")
    pq_t1 = np.load(f"{NN}/{split}/pq_t1.npy")
    pq_tx = np.load(f"{NN}/{split}/pq_tx.npy")
    f5 = raw_column(split, "f5")
    win = np.zeros(len(item), dtype=np.int64)
    init = tau * z_score - np.log(np.repeat(m, m)) + c
    prob = expit(np.clip(init, -20.0, 20.0)).astype(np.float32)

    if val_past_obs is not None:
        ow = np.concatenate([val_past_obs["win"], win])
        oi = np.concatenate([val_past_obs["item"], item])
        ot = np.concatenate([val_past_obs["ts"], ts])
        of = np.concatenate([val_past_obs["f5"], f5])
        op = np.concatenate([val_past_obs["prob"], prob])
    else:
        ow, oi, ot, of, op = win, item, ts, f5, prob

    x_cpp = run_cpp_v3(win, item, ts, f5, prob, ow, oi, ot, of, op, threads=24)
    x_ctx = build_context(ts, cat, st_ic, st_ip, pq_u, pq_t1, pq_tx, init, m)
    rem_h = (ts.max() - ts).astype(np.float64) / 3600.0
    hw, hi, hts, huid, hpos, htype, n_hf = extract_split_hist(split)
    x_oh = other_history_features(win, item, ts, uid, rem_h, hw, hi, hts, huid, hpos, htype, {0: float(n_hf)})
    has_f5 = ~np.isnan(x_old[:, 0])
    has_oh = x_oh[:, -1] > 0.5
    return np.hstack([x_old, x_cpp, x_ctx, x_oh]).astype(np.float32), has_f5, has_oh, dict(
        win=win, item=item, ts=ts, f5=f5, prob=prob, ts_max=int(ts.max()),
    )


def main():
    t0 = time.time()
    out_dir = Path("runs/mega-counter-v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path("artifacts/future_counter/v1")
    meta = json.loads((cache / "manifest.json").read_text())
    old_cols = meta["columns"]

    tr_x_old = np.load(cache / "train_x.npy", mmap_mode="r")
    tr_y = np.load(cache / "train_y.npy")
    tr_init = np.load(cache / "train_init.npy")
    tr_win = np.load(cache / "train_window.npy")
    tr_sizes = np.load(cache / "train_sizes.npy")
    tr_fwin = np.load(cache / "train_feed_window.npy")

    val_z = np.load(cache / "val_z.npy")
    test_z = np.load(cache / "test_z.npy")
    val_hits = np.load(cache / "val_hits.npy")
    val_m = np.load(f"{NN}/val/m.npy")
    val_y = np.load(f"{NN}/val/target.npy")
    fit_v, tune_v, late_v = splits()
    v026, _ = get_base("val")
    v026_nd = ndcg_by_group(val_y, v026 + 1e3 * val_hits, val_m, (None,))["ndcg"]
    v023_nd = ndcg_by_group(val_y, val_z + 1e3 * val_hits, val_m, (None,))["ndcg"]
    tau_val, c_val = fit_init(val_z, np.repeat(val_m, val_m).astype(np.float64), val_y.astype(np.float64))

    val_xb, has_f5_val, has_oh_val, val_pack = build_split_matrix_v3("val", val_z, tau_val, c_val)
    # Pass last 48h of val as strictly-PAST observers for test!
    vp_mask = val_pack["ts"] >= (val_pack["ts_max"] - 48 * 3600)
    val_past_obs = {k: val_pack[k][vp_mask] for k in ("win", "item", "ts", "f5", "prob")}
    test_xb, has_f5_test, has_oh_test, _ = build_split_matrix_v3("test", test_z, tau_val, c_val, val_past_obs=val_past_obs)
    del val_pack, val_past_obs
    print(f"Built val {val_xb.shape} (f5={has_f5_val.mean():.3f}, oh={has_oh_val.mean():.3f}) & test {test_xb.shape} (f5={has_f5_test.mean():.3f}, oh={has_oh_test.mean():.3f}) in {time.time()-t0:.1f}s", flush=True)

    # Load train arrays
    load_tr = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")
    m_all = np.asarray(load_tr("m"))
    h_all = np.asarray(load_tr("h"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    uid_all = np.asarray(load_tr("user_id"))
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    ho_all = np.r_[0, np.cumsum(h_all, dtype=np.int64)]
    item_all = load_tr("item_id")
    hiid_all = load_tr("history__item_id")
    htype_all = load_tr("history__event_type")
    cat_all = load_tr("category_id")
    st_ic_all, st_ip_all = load_tr("st_ic"), load_tr("st_ip")
    pq_u_all, pq_t1_all, pq_tx_all = load_tr("pq_u"), load_tr("pq_t1"), load_tr("pq_tx")
    f5_all = raw_column("train", "f5")

    rng = np.random.default_rng(0)
    rows_list, ts_list, uid_list, obs_list, feeds_list, f_obs_list = [], [], [], [], [], []
    for name, _ in SOURCES:
        feeds = np.load(f"{NETS}/feeds_{name}.npy")
        rows = np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in feeds])
        m = m_all[feeds]
        f_obs = rng.random(len(feeds)) < OBSERVER_SHARE[name]
        rows_list.append(rows)
        ts_list.append(np.repeat(ts_all[feeds], m))
        uid_list.append(np.repeat(uid_all[feeds], m))
        obs_list.append(np.repeat(f_obs, m))
        feeds_list.append(feeds)
        f_obs_list.append(f_obs)
    q_rows = np.concatenate(rows_list)
    q_ts = np.concatenate(ts_list)
    q_uid = np.concatenate(uid_list)
    q_obs = np.concatenate(obs_list)
    q_feeds = np.concatenate(feeds_list)
    q_f_obs = np.concatenate(f_obs_list)
    q_item = np.asarray(item_all[q_rows])
    q_f5 = f5_all[q_rows]
    t_min_day = (q_ts.min() // DAY) * DAY
    q_win = (q_ts - t_min_day) // (4 * DAY)
    q_prob = expit(np.clip(tr_init, -20.0, 20.0)).astype(np.float32)

    # Extract observer-feed histories for Pool 0!
    def extract_train_hist_for_feeds(obs_feeds):
        obs_ts_f = ts_all[obs_feeds]
        obs_win_f = (obs_ts_f - t_min_day) // (4 * DAY)
        ok_f = (obs_win_f >= 0) & (obs_win_f <= q_win.max())
        obs_feeds = obs_feeds[ok_f]
        obs_ts_f = obs_ts_f[ok_f]
        obs_win_f = obs_win_f[ok_f]
        obs_uid_f = uid_all[obs_feeds]
        oh = h_all[obs_feeds]
        h_rows = np.concatenate([np.arange(ho_all[f], ho_all[f + 1]) for f in obs_feeds])
        h_item = np.asarray(hiid_all[h_rows])
        h_type = np.asarray(htype_all[h_rows])
        h_win = np.repeat(obs_win_f, oh)
        h_ts = np.repeat(obs_ts_f, oh)
        h_uid = np.repeat(obs_uid_f, oh)
        h_off = np.r_[0, np.cumsum(oh, dtype=np.int64)]
        h_pos = (np.arange(len(h_rows), dtype=np.int64) - np.repeat(h_off[:-1], oh)).astype(np.int32)
        u_w, c_w = np.unique(obs_win_f, return_counts=True)
        n_map = {int(w): float(c) for w, c in zip(u_w, c_w)}
        return h_win, h_item, h_ts, h_uid, h_pos, h_type, n_map

    # Window rem_h for train queries
    win_tmax = np.array([q_ts[q_win == w].max() for w in range(int(q_win.max()) + 1)], dtype=np.int64)
    q_rem_h = (win_tmax[q_win] - q_ts).astype(np.float64) / 3600.0

    tr_cpp0 = run_cpp_v3(q_win, q_item, q_ts, q_f5, q_prob, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], q_prob[q_obs], threads=24)
    tr_ctx = build_context(
        q_ts, np.asarray(cat_all[q_rows]),
        np.asarray(st_ic_all[q_rows]), np.asarray(st_ip_all[q_rows]),
        np.asarray(pq_u_all[q_rows]), np.asarray(pq_t1_all[q_rows]), np.asarray(pq_tx_all[q_rows]),
        tr_init, tr_sizes,
    )
    hw0, hi0, hts0, huid0, hpos0, htype0, nmap0 = extract_train_hist_for_feeds(q_feeds[q_f_obs])
    tr_oh0 = other_history_features(q_win, q_item, q_ts, q_uid, q_rem_h, hw0, hi0, hts0, huid0, hpos0, htype0, nmap0)
    tr_xb0 = np.hstack([tr_x_old, tr_cpp0, tr_ctx, tr_oh0]).astype(np.float32)
    has_f5_tr0 = ~np.isnan(tr_x_old[:, 0])
    has_oh_tr0 = tr_oh0[:, -1] > 0.5
    print(f"Pool 0 ready: {tr_xb0.shape} (f5={has_f5_tr0.mean():.3f}, oh={has_oh_tr0.mean():.3f}) in {time.time()-t0:.1f}s", flush=True)

    # Fit fast logistic proxy for observer o_prob on extra adv>0.5 pools (using f5, log(m))!
    q_m_row = np.repeat(tr_sizes, tr_sizes).astype(np.float32)
    p_proxy_X = np.column_stack([q_f5, np.log(q_m_row)])
    p_proxy_mdl = lgb.train(
        dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=500, verbose=-1, num_threads=24),
        lgb.Dataset(p_proxy_X, label=tr_y),
        80,
    )
    del p_proxy_X, q_m_row

    # Stage A OOF (strictly NO future features!)
    no_future_old = [old_cols.index(c) for c in ("rem_h", "f5", "f4", "m", "past_delta", "past_hours", "past_rate")]
    no_future_cpp = [CPP3_NAMES.index(c) for c in (
        "n_obs_past", "n_pos_steps_past", "n_neg_steps_past", "past1_d", "past1_dt", "past2_d", "past2_dt",
        "past_span_h", "is_f5_zero", "is_f5_cold", "is_f5_cap", "comp_p_past1h", "comp_p_past2h",
    )]
    no_future_oh = [OH_NAMES.index("oh_past_all")]
    tr_xa = np.hstack([tr_x_old[:, no_future_old], tr_cpp0[:, no_future_cpp], tr_ctx, tr_oh0[:, no_future_oh]])
    cat_idx_a = len(no_future_old) + len(no_future_cpp) + CTX_NAMES.index("category_id")
    params_a = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500,
                    feature_fraction=0.85, lambda_l2=30.0, verbose=-1, num_threads=24, force_col_wise=True, seed=1)
    windows = np.unique(tr_fwin)
    oof_a = np.empty(len(tr_y), np.float64)
    for w in windows:
        tr, te = tr_win != w, tr_win == w
        m_a = lgb.train(params_a, lgb.Dataset(tr_xa[tr], label=tr_y[tr], init_score=tr_init[tr], categorical_feature=[cat_idx_a]), 240)
        oof_a[te] = tr_init[te] + m_a.predict(tr_xa[te], raw_score=True, num_threads=24)
    del tr_xa

    # Build 3x augmented pools (Pool 0 + 2 adv>0.5 observer pools, keeping all f5_obs OR oh_fut rows + 20% NO_obs w=5.0)
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    perm_adv = np.random.default_rng(2026).permutation(np.flatnonzero(adv > 0.5))
    pool_data = []
    has_any0 = has_f5_tr0 | has_oh_tr0
    keep0 = has_any0 | (np.random.default_rng(10).random(len(tr_y)) < 0.20)
    w0 = np.where(has_any0[keep0], 1.0, 5.0).astype(np.float32)
    pool_data.append((tr_xb0[keep0], tr_y[keep0], oof_a[keep0], w0, tr_win[keep0]))

    q_dict = dict(item=q_item, ts=q_ts, f5=q_f5, win=q_win)
    for k in range(1, 3):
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
        x_cp = run_cpp_v3(q_win, q_item, q_ts, q_f5, q_prob, o_win, o_item, o_ts, o_f5, o_prob, threads=24)
        hwk, hik, htsk, huidk, hposk, htypek, nmapk = extract_train_hist_for_feeds(o_feeds)
        x_ohk = other_history_features(q_win, q_item, q_ts, q_uid, q_rem_h, hwk, hik, htsk, huidk, hposk, htypek, nmapk)
        has_k = (~np.isnan(x_b25[:, 0])) | (x_ohk[:, -1] > 0.5)
        keep_k = has_k | (np.random.default_rng(10 + k).random(len(tr_y)) < 0.20)
        wk = np.where(has_k[keep_k], 1.0, 5.0).astype(np.float32)
        Xk = np.hstack([x_b25[keep_k], x_tj[keep_k], x_cp[keep_k], tr_ctx[keep_k], x_ohk[keep_k]]).astype(np.float32)
        pool_data.append((Xk, tr_y[keep_k], oof_a[keep_k], wk, tr_win[keep_k]))
        print(f"  Aug pool {k} done: {Xk.shape} in {time.time()-t0:.1f}s", flush=True)

    all_X = np.concatenate([p[0] for p in pool_data], axis=0)
    all_y = np.concatenate([p[1] for p in pool_data], axis=0)
    all_i = np.concatenate([p[2] for p in pool_data], axis=0)
    all_w = np.concatenate([p[3] for p in pool_data], axis=0)
    all_win = np.concatenate([p[4] for p in pool_data], axis=0)
    del pool_data
    cat_idx_b = tr_x_old.shape[1] + N_CPP3 + CTX_NAMES.index("category_id")
    print(f"Total v3 Stage-B matrix: {all_X.shape} in {time.time()-t0:.1f}s", flush=True)

    base_tr_nd = ndcg_by_group(tr_y, tr_init, tr_sizes, (None,))["ndcg"]
    has_any_tr0 = has_f5_tr0 | has_oh_tr0
    has_any_val = has_f5_val | has_oh_val

    def report(tag, oof, val_p):
        for mode, m_tr, m_va in [("const_noany", has_any_tr0, has_any_val), ("const_nof5", has_f5_tr0, has_f5_val)]:
            oof_c = np.where(m_tr, oof, oof[~m_tr].mean())
            val_c = np.where(m_va, val_p, val_p[~m_va].mean())
            for a in (0.90, 1.0):
                nd_tr = ndcg_by_group(tr_y, tr_init + a * oof_c, tr_sizes, (None,))["ndcg"]
                nd_va = ndcg_by_group(val_y, tau_val * val_z + a * val_c + 1e3 * val_hits, val_m, (None,))["ndcg"]
                print(f"  {tag:14s} [{mode:11s}] a={a:.2f} | 4win={nd_tr.mean():.6f} (d={nd_tr.mean()-base_tr_nd.mean():+.6f}) | val={nd_va.mean():.6f} (vs26 {nd_va.mean()-v026_nd.mean():+.6f}) | tune={nd_va[tune_v].mean()-v026_nd[tune_v].mean():+.6f} | late_vs23={nd_va[late_v].mean()-v023_nd[late_v].mean():+.6f}", flush=True)

    # Save masks for inference
    np.save(out_dir / "has_any_val.npy", has_any_val)
    np.save(out_dir / "has_any_test.npy", has_f5_test | has_oh_test)

    # 1. V3_LGB31
    p31 = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=500,
               feature_fraction=0.75, bagging_fraction=0.8, bagging_freq=1,
               lambda_l2=40.0, verbose=-1, num_threads=24, force_col_wise=True)
    oof1 = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr, te = all_win != w, tr_win == w
        dtr = lgb.Dataset(all_X[tr], label=all_y[tr], init_score=all_i[tr], weight=all_w[tr], categorical_feature=[cat_idx_b])
        m1 = lgb.train({**p31, "seed": 100 + int(w)}, dtr, 600)
        oof1[te] = m1.predict(tr_xb0[te], raw_score=True, num_threads=24)
    dfull = lgb.Dataset(all_X, label=all_y, init_score=all_i, weight=all_w, categorical_feature=[cat_idx_b])
    m1_full = lgb.train({**p31, "seed": 199}, dfull, 600)
    val1 = m1_full.predict(val_xb, raw_score=True, num_threads=24).astype(np.float32)
    test1 = m1_full.predict(test_xb, raw_score=True, num_threads=24).astype(np.float32)
    report("V3_LGB31", oof1, val1)
    np.save(out_dir / "oof_v3_b1.npy", oof1)
    np.save(out_dir / "val_v3_b1.npy", val1)
    np.save(out_dir / "test_v3_b1.npy", test1)

    # Print top feature importances!
    fnames = list(old_cols) + CPP3_NAMES + CTX_NAMES + OH_NAMES
    imp = m1_full.feature_importance(importance_type="gain")
    top_idx = np.argsort(-imp)[:25]
    print("  Top-25 V3_LGB31 gain features:", flush=True)
    tot_imp = imp.sum() + 1e-9
    for idx in top_idx:
        print(f"    {fnames[idx]:28s}: {100.0*imp[idx]/tot_imp:5.2f}%", flush=True)

    # 2. V3_LGB63
    p63 = dict(objective="binary", learning_rate=0.025, num_leaves=63, min_data_in_leaf=700,
               feature_fraction=0.65, bagging_fraction=0.8, bagging_freq=1,
               lambda_l2=60.0, verbose=-1, num_threads=24, force_col_wise=True)
    oof2 = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr, te = all_win != w, tr_win == w
        dtr = lgb.Dataset(all_X[tr], label=all_y[tr], init_score=all_i[tr], weight=all_w[tr], categorical_feature=[cat_idx_b])
        m2 = lgb.train({**p63, "seed": 200 + int(w)}, dtr, 700)
        oof2[te] = m2.predict(tr_xb0[te], raw_score=True, num_threads=24)
    m2_full = lgb.train({**p63, "seed": 299}, dfull, 700)
    val2 = m2_full.predict(val_xb, raw_score=True, num_threads=24).astype(np.float32)
    test2 = m2_full.predict(test_xb, raw_score=True, num_threads=24).astype(np.float32)
    report("V3_LGB63", oof2, val2)
    np.save(out_dir / "oof_v3_b2.npy", oof2)
    np.save(out_dir / "val_v3_b2.npy", val2)
    np.save(out_dir / "test_v3_b2.npy", test2)

    # 3. V3_CB6_fast
    oof3 = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr, te = all_win != w, tr_win == w
        cb = CatBoostClassifier(
            iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=30.0,
            bootstrap_type="Bernoulli", subsample=0.6, rsm=0.7,
            border_count=128, thread_count=24, random_seed=300 + int(w), verbose=0, loss_function="Logloss",
        )
        cb.fit(Pool(all_X[tr], label=all_y[tr], baseline=all_i[tr], weight=all_w[tr]))
        oof3[te] = cb.predict(tr_xb0[te], prediction_type="RawFormulaVal")
    cb_full = CatBoostClassifier(
        iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=30.0,
        bootstrap_type="Bernoulli", subsample=0.6, rsm=0.7,
        border_count=128, thread_count=24, random_seed=399, verbose=0, loss_function="Logloss",
    )
    cb_full.fit(Pool(all_X, label=all_y, baseline=all_i, weight=all_w))
    val3 = cb_full.predict(val_xb, prediction_type="RawFormulaVal").astype(np.float32)
    test3 = cb_full.predict(test_xb, prediction_type="RawFormulaVal").astype(np.float32)
    report("V3_CB6_fast", oof3, val3)
    np.save(out_dir / "oof_v3_b3.npy", oof3)
    np.save(out_dir / "val_v3_b3.npy", val3)
    np.save(out_dir / "test_v3_b3.npy", test3)

    oof_ens = 0.35 * oof1 + 0.30 * oof2 + 0.35 * oof3
    val_ens = 0.35 * val1 + 0.30 * val2 + 0.35 * val3
    print("\n=== COUNTER-PHYSICS V3 ENSEMBLE ===", flush=True)
    report("V3_ENS(3)", oof_ens, val_ens)
    print(f"Mega Counter-Physics v3 COMPLETE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
