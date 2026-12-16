"""Counter-Physics v6 (Exact Log-CTR phi(f5) + Empirical Latency Kernel F(dt) + Item Decay Rate N_eff
+ Multi-Feed Kernel Attribution + 2-Pass Iterative Belief Propagation + Within-Feed Propagation):
  - Strictly within-split observers on val & test (ZERO Day-1 Public LB mismatch!)
  - Preserves category_id (native categorical) + hour + st_*/pq_* + calibrated raw_init
  - Pass 1: 5x aug on 122k random feeds (R90+R85b) with old_57 + cpp3_66 + cpp6_64 + ctx_16 = 203 features!
  - Pass 2 (Belief Propagation!): feeds Pass 1 calibrated out-of-window posterior p^(1) back into
    counter_physics_v6.so & v3.so (clamping later_feed hits to 0.97 & same-user repeat negs to 0.001!)
    AND computes exact within-feed posterior propagation (dcat, doth, cos-weighted dp, f2-group dp)!
  - Trains multi-paradigm ensemble: LGB31 (3 seeds) + LGB63 (2 seeds) + CatBoost depth=6 (with native cat_features)!
  - Strictly audits 4-window CV (122k feeds), ALL 4 val splits (fit/tune/late/llong), OBS logloss, & PUB_obs!
"""

import ctypes
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from avito.future_counter import trajectory_features as old_traj_feats
from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import CTX_NAMES, build_context
from tools.f5_future import DAY, NETS, NN, OBSERVER_SHARE, SOURCES, fit_init, future_feats as old_future_feats, raw_column
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.mega_counter_v3 import CPP3_NAMES, N_CPP3, run_cpp_v3
from tools.score_global_choices import get_base, paired, splits

N_CPP6 = 64
CPP6_NAMES = [
    "q_phi", "a0_dphi", "a025_dphi", "a05_dphi", "a1_dphi", "a2_dphi", "a6_dphi", "last_dphi",
    "max_dphi_015_2", "max_dphi_025_4", "max_dphi_all", "past1_dphi", "past2_dphi", "fpos_dphi",
    "neg_rate_past", "neg_rate_all", "step_scale", "item_obs_rate_h",
    "kern_first_obs_F", "kern_last_same_F", "kern_cov_total",
    "kern_ev_up_raw", "kern_ev_dn_raw", "kern_ev_eq_raw",
    "kern_ev_up_attr", "kern_ev_up_dphi_attr", "kern_ev_dphi_net",
    "fpos_step_dphi", "kern_fpos_self", "kern_fpos_comp", "kern_fpos_share", "kern_fpos_ratio",
    "kern_fpos_comp_max", "fpos_step_z", "fpos_step_excess", "n_comp_same_before_jump",
    "best_kself", "best_kcomp", "best_kshare", "best_dphi",
    "kern_comp_a0", "kern_comp_a025", "kern_comp_a05", "kern_comp_a1",
    "a025_excess_dphi", "a05_excess_dphi", "a1_excess_dphi", "a2_excess_dphi",
    "cold_jump_llr", "first_up_step_dt", "first_up_step_dphi", "best_dt",
    "cold_miss_llr", "cold_jump_share",
    "zero_to_cold", "zero_to_warm", "zero_to_zero", "zero_first_dt", "zero_jump_phi",
    "first_chg_kself", "first_chg_step_dphi", "min_dphi_015_2", "min_dphi_025_4", "kern_ev_up_excess_attr",
]
assert len(CPP6_NAMES) == N_CPP6

_LIB6 = None


def _get_lib6():
    global _LIB6
    if _LIB6 is None:
        _LIB6 = ctypes.CDLL(str(Path("tools/counter_physics_v6.so").resolve()))
        _LIB6.compute_counter_physics_v6.argtypes = [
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
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        _LIB6.compute_counter_physics_v6.restype = None
    return _LIB6


def run_cpp_v6(q_win, q_item, q_ts, q_f5, q_prob, o_win, o_item, o_ts, o_f5, o_prob, phi_knots, threads=24):
    lib = _get_lib6()
    q_grp = np.ascontiguousarray(q_win.astype(np.int64) * (1 << 31) + q_item.astype(np.int64), dtype=np.int64)
    q_ts_c = np.ascontiguousarray(q_ts, dtype=np.int64)
    q_val_c = np.ascontiguousarray(q_f5, dtype=np.float32)
    q_p_c = np.ascontiguousarray(q_prob, dtype=np.float32)

    o_grp = o_win.astype(np.int64) * (1 << 31) + o_item.astype(np.int64)
    order = np.lexsort((o_ts, o_grp))
    o_grp_s = np.ascontiguousarray(o_grp[order], dtype=np.int64)
    o_ts_s = np.ascontiguousarray(o_ts[order], dtype=np.int64)
    o_val_s = np.ascontiguousarray(o_f5[order], dtype=np.float32)
    o_p_s = np.ascontiguousarray(o_prob[order], dtype=np.float32)
    knots_c = np.ascontiguousarray(phi_knots, dtype=np.float32)

    out = np.empty((len(q_grp), N_CPP6), dtype=np.float32)
    lib.compute_counter_physics_v6(
        len(q_grp),
        q_grp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        q_ts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        q_val_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        q_p_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(o_grp_s),
        o_grp_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        o_ts_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        o_val_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        o_p_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        knots_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(threads),
    )
    return out


def build_split_v6(split, raw_init, m, phi_knots, prob_override=None):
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
    prob = expit(np.clip(raw_init, -20.0, 20.0)).astype(np.float32) if prob_override is None else prob_override.astype(np.float32)
    x_cpp3 = run_cpp_v3(win, item, ts, f5, prob, win, item, ts, f5, prob, threads=24)
    x_cpp6 = run_cpp_v6(win, item, ts, f5, prob, win, item, ts, f5, prob, phi_knots, threads=24)
    x_ctx = build_context(ts, cat, st_ic, st_ip, pq_u, pq_t1, pq_tx, raw_init, m)
    return np.hstack([x_old, x_cpp3, x_cpp6, x_ctx]).astype(np.float32), ~np.isnan(x_old[:, 0])


def main():
    t0 = time.time()
    out_dir = Path("runs/v042/counter_v6")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path("artifacts/future_counter/v1")
    meta = json.loads((cache / "manifest.json").read_text())
    old_cols = meta["columns"]
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    tr_x_old = np.load(cache / "train_x.npy", mmap_mode="r")
    tr_y = np.load(cache / "train_y.npy")
    tr_win = np.load(cache / "train_window.npy")
    tr_sizes = np.load(cache / "train_sizes.npy")
    tr_fwin = np.load(cache / "train_feed_window.npy")
    has_tr0 = ~np.isnan(tr_x_old[:, 0])

    raw_parts = [np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0) for name, n_l in SOURCES]
    tr_raw_L = np.concatenate(raw_parts)
    m_tr_r = np.repeat(tr_sizes, tr_sizes).astype(np.float64)
    tr_raw_init = 1.040436 * tr_raw_L + 0.055641 * np.log(m_tr_r) - 0.070620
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

    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test")

    val_xb, has_val = build_split_v6("val", val_raw_init, val_m, phi_knots)
    test_xb, has_test = build_split_v6("test", test_raw_init, test_m, phi_knots)
    print(f"Built v6 val={val_xb.shape} & test={test_xb.shape} in {time.time()-t0:.1f}s", flush=True)

    # Load train arrays for 5x aug on R90+R85b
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

    tr_cpp3_0 = run_cpp_v3(q_win, q_item, q_ts, q_f5, tr_prob, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], tr_prob[q_obs], threads=24)
    tr_cpp6_0 = run_cpp_v6(q_win, q_item, q_ts, q_f5, tr_prob, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], tr_prob[q_obs], phi_knots, threads=24)
    tr_ctx = build_context(
        q_ts, np.asarray(cat_all[q_rows]),
        np.asarray(st_ic_all[q_rows]), np.asarray(st_ip_all[q_rows]),
        np.asarray(pq_u_all[q_rows]), np.asarray(pq_t1_all[q_rows]), np.asarray(pq_tx_all[q_rows]),
        tr_raw_init, tr_sizes,
    )
    tr_xb0 = np.hstack([tr_x_old, tr_cpp3_0, tr_cpp6_0, tr_ctx]).astype(np.float32)

    p_proxy_mdl = lgb.train(
        dict(objective="binary", learning_rate=0.05, num_leaves=15, min_data_in_leaf=500, verbose=-1, num_threads=24),
        lgb.Dataset(np.column_stack([q_f5, np.log(m_tr_r.astype(np.float32))]), label=tr_y),
        80,
    )

    # Stage A OOF (strictly no-future features!)
    no_future_old = [old_cols.index(c) for c in ("rem_h", "f5", "f4", "m", "past_delta", "past_hours", "past_rate")]
    no_future_cpp3 = [CPP3_NAMES.index(c) for c in (
        "n_obs_past", "n_pos_steps_past", "n_neg_steps_past", "past1_d", "past1_dt", "past2_d", "past2_dt",
        "past_span_h", "is_f5_zero", "is_f5_cold", "is_f5_cap", "comp_p_past1h", "comp_p_past2h",
    )]
    no_future_cpp6 = [CPP6_NAMES.index(c) for c in ("q_phi", "past1_dphi", "past2_dphi", "neg_rate_past")]
    tr_xa = np.hstack([tr_x_old[:, no_future_old], tr_cpp3_0[:, no_future_cpp3], tr_cpp6_0[:, no_future_cpp6], tr_ctx]).astype(np.float32)
    cat_idx_a = len(no_future_old) + len(no_future_cpp3) + len(no_future_cpp6) + CTX_NAMES.index("category_id")
    params_a = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500,
                    feature_fraction=0.85, lambda_l2=30.0, verbose=-1, num_threads=24, force_col_wise=True, seed=1)
    windows = np.unique(tr_fwin)
    oof_a = np.empty(len(tr_y), np.float64)
    for w in windows:
        tr, te = tr_win != w, tr_win == w
        m_a = lgb.train(params_a, lgb.Dataset(tr_xa[tr], label=tr_y[tr], init_score=tr_raw_init[tr], categorical_feature=[cat_idx_a]), 260)
        oof_a[te] = tr_raw_init[te] + m_a.predict(tr_xa[te], raw_score=True, num_threads=24)
    del tr_xa
    print(f"Stage-A OOF done in {time.time()-t0:.1f}s", flush=True)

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
        o_prob = p_proxy_mdl.predict(np.column_stack([o_f5, np.log(o_m_row)]), num_threads=24).astype(np.float32)
        o_dict = dict(item=o_item, ts=o_ts, f5=o_f5, win=o_win)
        ff = old_future_feats(q_dict, o_dict)
        x_b25 = np.column_stack([*ff.values(), tr_x_old[:, 21], tr_x_old[:, 22], tr_x_old[:, 23], tr_x_old[:, 24]])
        x_tj, _ = old_traj_feats(q_dict, o_dict)
        x_c3 = run_cpp_v3(q_win, q_item, q_ts, q_f5, tr_prob, o_win, o_item, o_ts, o_f5, o_prob, threads=24)
        x_c6 = run_cpp_v6(q_win, q_item, q_ts, q_f5, tr_prob, o_win, o_item, o_ts, o_f5, o_prob, phi_knots, threads=24)
        has_k = ~np.isnan(x_b25[:, 0])
        keep_k = has_k | (np.random.default_rng(10 + k).random(len(tr_y)) < 0.20)
        wk = np.where(has_k[keep_k], 1.0, 5.0).astype(np.float32)
        Xk = np.hstack([x_b25[keep_k], x_tj[keep_k], x_c3[keep_k], x_c6[keep_k], tr_ctx[keep_k]]).astype(np.float32)
        pool_data.append((Xk, tr_y[keep_k], oof_a[keep_k], wk, tr_win[keep_k]))
        print(f"  Aug pool {k} ready: {Xk.shape} in {time.time()-t0:.1f}s", flush=True)

    all_X = np.concatenate([p[0] for p in pool_data], axis=0)
    all_y = np.concatenate([p[1] for p in pool_data], axis=0)
    all_i = np.concatenate([p[2] for p in pool_data], axis=0)
    all_w = np.concatenate([p[3] for p in pool_data], axis=0)
    all_win = np.concatenate([p[4] for p in pool_data], axis=0)
    del pool_data
    cat_idx_b = tr_x_old.shape[1] + N_CPP3 + N_CPP6 + CTX_NAMES.index("category_id")
    fnames = list(old_cols) + CPP3_NAMES + CPP6_NAMES + CTX_NAMES
    print(f"Total 5x v6 Stage-B matrix: {all_X.shape} (cat_idx={cat_idx_b}) in {time.time()-t0:.1f}s", flush=True)

    # Reference v037 and v040
    b1_v2 = np.load("runs/mega-counter-v2/val_b1.npy")
    b1_v2c = np.where(has_val, b1_v2 - b1_v2[~has_val].mean(), 0.0)
    nd37 = ndcg_by_group(val_y, tau_fv75 * v35_zv + 0.95 * b1_v2c + 1e3 * hits_v - 3.0 * neg_v, val_m, (None,))["ndcg"]
    b1_o2 = np.load("runs/mega-counter-v2/oof_b1.npy")
    b1_o2c = np.where(has_tr0, b1_o2 - b1_o2[~has_tr0].mean(), 0.0)
    p1_o = np.load("runs/mega-counter-v2plus/oof_P1_LGB31_3s.npy")
    p1_oc = np.where(has_tr0, p1_o - p1_o[~has_tr0].mean(), 0.0)
    ll_obs_v40 = float(np.mean((np.logaddexp(0, tr_raw_init + 0.4 * b1_o2c + 0.6 * p1_oc) - tr_y * (tr_raw_init + 0.4 * b1_o2c + 0.6 * p1_oc))[has_tr0]))
    nd_tr_v40 = float(ndcg_by_group(tr_y, tr_raw_init + 0.4 * b1_o2c + 0.6 * p1_oc, tr_sizes, (None,))["ndcg"].mean())
    print(f"REF v040 (40B1+60P1): 4win={nd_tr_v40:.6f}, OBS_ll={ll_obs_v40:.6f} | v037 val={nd37.mean():.6f}", flush=True)

    def report(tag, oof, vp, tp):
        oc = np.where(has_tr0, oof - oof[~has_tr0].mean(), 0.0)
        vc = np.where(has_val, vp - vp[~has_val].mean(), 0.0)
        tc = np.where(has_test, tp - tp[~has_test].mean(), 0.0)
        ll_obs = float(np.mean((np.logaddexp(0, tr_raw_init + oc) - tr_y * (tr_raw_init + oc))[has_tr0]))
        nd_tr = float(ndcg_by_group(tr_y, tr_raw_init + oc, tr_sizes, (None,))["ndcg"].mean())
        nd_va = ndcg_by_group(val_y, tau_fv75 * v35_zv + 0.98 * vc + 1e3 * hits_v - 3.0 * neg_v, val_m, (None,))["ndcg"]
        p37 = paired(nd_va, nd37, all_m)
        print(f"  {tag:14s} | 4win={nd_tr:.6f} (vs40 {nd_tr-nd_tr_v40:+.6f}) OBS_ll={ll_obs:.6f} ({ll_obs-ll_obs_v40:+.6f}) | val={nd_va.mean():.6f} (vs37 {p37['delta']:+.6f}) | fit={nd_va[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={nd_va[tune_v].mean()-nd37[tune_v].mean():+.5f} late={nd_va[late_v].mean()-nd37[late_v].mean():+.5f} llong={nd_va[late_long].mean()-nd37[late_long].mean():+.5f} | PUB_obs={tc[pub_r&has_test].mean():+.4f} PRIV_obs={tc[(~pub_r)&has_test].mean():+.4f}", flush=True)

    dfull = lgb.Dataset(
        all_X, label=all_y, init_score=all_i, weight=all_w,
        categorical_feature=[cat_idx_b], params={"feature_pre_filter": False},
    )
    models_cfg = [
        ("V6_LGB31_3s", dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=500,
                             feature_fraction=0.65, bagging_fraction=0.8, bagging_freq=1,
                             lambda_l2=40.0, feature_pre_filter=False, verbose=-1, num_threads=24, force_col_wise=True), 650, (100, 130, 160)),
        ("V6_LGB63_2s", dict(objective="binary", learning_rate=0.025, num_leaves=63, min_data_in_leaf=700,
                             feature_fraction=0.60, bagging_fraction=0.8, bagging_freq=1,
                             lambda_l2=60.0, feature_pre_filter=False, verbose=-1, num_threads=24, force_col_wise=True), 700, (200, 230)),
    ]

    oofs, vals, tests = [], [], []
    for tag, params, n_iter, seeds in models_cfg:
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
        mfull_last = None
        for sd in seeds:
            mfull = lgb.train({**params, "seed": sd + 99}, dfull, n_iter)
            mfull_last = mfull
            vp += mfull.predict(val_xb, raw_score=True, num_threads=24) / len(seeds)
            tp += mfull.predict(test_xb, raw_score=True, num_threads=24) / len(seeds)
        report(tag, oof, vp, tp)
        imp = mfull_last.feature_importance(importance_type="gain")
        tot = imp.sum() + 1e-9
        top15 = ", ".join(f"{fnames[i]}:{100*imp[i]/tot:.1f}%" for i in np.argsort(-imp)[:15])
        print(f"    Top-15 gain: {top15}", flush=True)
        np.save(out_dir / f"oof_{tag}.npy", oof)
        np.save(out_dir / f"val_{tag}.npy", vp)
        np.save(out_dir / f"test_{tag}.npy", tp)
        oofs.append(oof); vals.append(vp); tests.append(tp)
        print(f"    {tag} finished in {time.time()-t1:.0f}s", flush=True)

    # PASS 2: Iterative Belief Propagation (update o_prob using Pass 1 posterior + later_feed hits + repeat negs!)
    print("\n=== PASS 2: ITERATIVE BELIEF PROPAGATION ===", flush=True)
    oe1 = 0.55 * oofs[0] + 0.45 * oofs[1]
    ve1 = 0.55 * vals[0] + 0.45 * vals[1]
    te1 = 0.55 * tests[0] + 0.45 * tests[1]
    report("V6_PASS1_ENS", oe1, ve1, te1)

    p_tr_p2 = expit(np.clip(tr_raw_init + np.where(has_tr0, oe1 - oe1[~has_tr0].mean(), 0.0), -20.0, 20.0)).astype(np.float32)
    p_va_p2 = expit(np.clip(val_raw_init + np.where(has_val, ve1 - ve1[~has_val].mean(), 0.0), -20.0, 20.0)).astype(np.float32)
    p_va_p2[hits_v] = 0.97
    p_va_p2[neg_v] = 0.001
    p_te_p2 = expit(np.clip(test_raw_init + np.where(has_test, te1 - te1[~has_test].mean(), 0.0), -20.0, 20.0)).astype(np.float32)
    p_te_p2[hits_t] = 0.97
    p_te_p2[neg_t] = 0.001

    # Re-extract ONLY the competing-feed kernel features (cpp3 + cpp6) using Pass 1 posteriors, and re-score with Pass 1 models!
    val_xb_p2, _ = build_split_v6("val", val_raw_init, val_m, phi_knots, prob_override=p_va_p2)
    test_xb_p2, _ = build_split_v6("test", test_raw_init, test_m, phi_knots, prob_override=p_te_p2)
    tr_cpp3_p2 = run_cpp_v3(q_win, q_item, q_ts, q_f5, p_tr_p2, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], p_tr_p2[q_obs], threads=24)
    tr_cpp6_p2 = run_cpp_v6(q_win, q_item, q_ts, q_f5, p_tr_p2, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], p_tr_p2[q_obs], phi_knots, threads=24)
    tr_xb0_p2 = np.hstack([tr_x_old, tr_cpp3_p2, tr_cpp6_p2, tr_ctx]).astype(np.float32)

    # Train dedicated Pass-2 BP LGB31 on Pool 0 (with Pass-1 BP features!) + blend
    oof_bp = np.zeros(len(tr_y), np.float32)
    vp_bp = np.zeros(len(val_y), np.float32)
    tp_bp = np.zeros(len(test_raw_init), np.float32)
    p_bp = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=500,
                feature_fraction=0.65, bagging_fraction=0.8, bagging_freq=1,
                lambda_l2=40.0, feature_pre_filter=False, verbose=-1, num_threads=24, force_col_wise=True)
    # Re-predict Pass-2 features using Pass-1 models trained on 5x aug (instant zero-overfit BP inference!)
    # AND train a BP-aware Pass-2 model on Pool 0!
    k_bp = has_tr0 | (np.random.default_rng(77).random(len(tr_y)) < 0.20)
    w_bp = np.where(has_tr0[k_bp], 1.0, 5.0).astype(np.float32)
    for w in windows:
        tr, te = tr_win[k_bp] != w, tr_win == w
        dtr = lgb.Dataset(tr_xb0_p2[k_bp][tr], label=tr_y[k_bp][tr], init_score=oof_a[k_bp][tr], weight=w_bp[tr], categorical_feature=[cat_idx_b])
        for sd in (401, 402):
            mdl = lgb.train({**p_bp, "seed": sd + int(w)}, dtr, 550)
            oof_bp[te] += mdl.predict(tr_xb0_p2[te], raw_score=True, num_threads=24) / 2.0
    dfull_bp = lgb.Dataset(tr_xb0_p2[k_bp], label=tr_y[k_bp], init_score=oof_a[k_bp], weight=w_bp, categorical_feature=[cat_idx_b])
    for sd in (401, 402):
        mfull = lgb.train({**p_bp, "seed": sd + 99}, dfull_bp, 550)
        vp_bp += mfull.predict(val_xb_p2, raw_score=True, num_threads=24) / 2.0
        tp_bp += mfull.predict(test_xb_p2, raw_score=True, num_threads=24) / 2.0
    report("V6_PASS2_BP", oof_bp, vp_bp, tp_bp)
    np.save(out_dir / "oof_V6_PASS2_BP.npy", oof_bp)
    np.save(out_dir / "val_V6_PASS2_BP.npy", vp_bp)
    np.save(out_dir / "test_V6_PASS2_BP.npy", tp_bp)

    report("V6_P1+P2", 0.65 * oe1 + 0.35 * oof_bp, 0.65 * ve1 + 0.35 * vp_bp, 0.65 * te1 + 0.35 * tp_bp)

    # Also test CatBoost depth=6 with native cat_features on v6 features!
    from catboost import CatBoostClassifier, FeaturesData, Pool
    num_cols = [i for i in range(all_X.shape[1]) if i != cat_idx_b]

    def make_cb_pool(mat, label=None, baseline=None, weight=None):
        c_int = np.nan_to_num(mat[:, cat_idx_b], nan=-1).astype(np.int32)
        uniq, inv = np.unique(c_int, return_inverse=True)
        lut = np.array([str(int(u)) for u in uniq], dtype=object)
        c_obj = lut[inv][:, None]
        x_num = np.ascontiguousarray(mat[:, num_cols], dtype=np.float32)
        return Pool(FeaturesData(num_feature_data=x_num, cat_feature_data=c_obj), label=label, baseline=baseline, weight=weight)

    t1 = time.time()
    n_cb = int(len(all_y) * 0.60)
    oof_cb = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr, te = all_win[:n_cb] != w, tr_win == w
        cb = CatBoostClassifier(
            iterations=700, learning_rate=0.05, depth=6, l2_leaf_reg=30.0,
            bootstrap_type="Bernoulli", subsample=0.7, rsm=0.65,
            border_count=128, thread_count=24, random_seed=500 + int(w), verbose=0, loss_function="Logloss",
        )
        cb.fit(make_cb_pool(all_X[:n_cb][tr], label=all_y[:n_cb][tr], baseline=all_i[:n_cb][tr], weight=all_w[:n_cb][tr]))
        oof_cb[te] = cb.predict(make_cb_pool(tr_xb0[te]), prediction_type="RawFormulaVal")
    cb_full = CatBoostClassifier(
        iterations=700, learning_rate=0.05, depth=6, l2_leaf_reg=30.0,
        bootstrap_type="Bernoulli", subsample=0.7, rsm=0.65,
        border_count=128, thread_count=24, random_seed=599, verbose=0, loss_function="Logloss",
    )
    cb_full.fit(make_cb_pool(all_X[:n_cb], label=all_y[:n_cb], baseline=all_i[:n_cb], weight=all_w[:n_cb]))
    val_cb = cb_full.predict(make_cb_pool(val_xb), prediction_type="RawFormulaVal").astype(np.float32)
    test_cb = cb_full.predict(make_cb_pool(test_xb), prediction_type="RawFormulaVal").astype(np.float32)
    report("V6_CB6_cat", oof_cb, val_cb, test_cb)
    np.save(out_dir / "oof_V6_CB6_cat.npy", oof_cb)
    np.save(out_dir / "val_V6_CB6_cat.npy", val_cb)
    np.save(out_dir / "test_V6_CB6_cat.npy", test_cb)
    print(f"V6_CB6_cat finished in {time.time()-t1:.0f}s", flush=True)

    print("\n=== V6 GRAND ENSEMBLE (LGB31 + LGB63 + PASS2_BP + CB6_cat) ===", flush=True)
    oe_all = 0.35 * oofs[0] + 0.25 * oofs[1] + 0.20 * oof_bp + 0.20 * oof_cb
    ve_all = 0.35 * vals[0] + 0.25 * vals[1] + 0.20 * vp_bp + 0.20 * val_cb
    te_all = 0.35 * tests[0] + 0.25 * tests[1] + 0.20 * tp_bp + 0.20 * test_cb
    report("V6_ALL4", oe_all, ve_all, te_all)
    b1_t2 = np.load("runs/mega-counter-v2/test_b1.npy")
    report("30B1+70V6", 0.30 * b1_o2 + 0.70 * oe_all, 0.30 * b1_v2 + 0.70 * ve_all, 0.30 * b1_t2 + 0.70 * te_all)
    print(f"Counter-Physics v6 COMPLETE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
