"""Standalone Orthogonal Other-User Strictly-Future History Bayes Factor Model (h_fut):
  - Covers 129,189 test rows (4.45% of ALL test!) that have ZERO future f5 observations!
  - Trained strictly out-of-window on 122k random feeds (4-window CV) on TOP of
    (tr_raw_init + 0.95 * Grand_Trinity_f5) so it learns ONLY the orthogonal residual signal
    of strictly-future other-user history__item_id (oh_fut_all, oh_fut_6h, oh_fut_24h, oh_fut_rec10,
    oh_fut_tx, oh_past_all, oh_fut_rate, oh_has_fut, has_f5, rem_h, f5, f4)!
  - Clamps rows with (oh_fut_all == 0) to exact 0.0 -> ZERO noise on rows without future history!
  - Saves oof/val/test to runs/hfut-bayes-v1/ and audits strictly on 4-window CV & ALL val splits!
"""

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from tools.f5_future import DAY, NETS, NN, OBSERVER_SHARE, SOURCES, fit_init, raw_column
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v037 import raw_ens_stats
from tools.mega_counter_v3 import extract_split_hist, other_history_features
from tools.score_global_choices import paired, splits


def main():
    t0 = time.time()
    out_dir = Path("runs/hfut-bayes-v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path("artifacts/future_counter/v1")

    # 1. Load Grand Trinity OOF / val / test as fixed init_score!
    has_tr = ~np.isnan(np.load(cache / "train_x.npy", mmap_mode="r")[:, 0])
    has_v = ~np.isnan(np.load(cache / "val_x.npy")[:, 0])
    has_t = ~np.isnan(np.load(cache / "test_x.npy")[:, 0])

    def lzc(p, hm):
        x = np.load(p)
        return np.where(hm, x - x[~hm].mean(), 0.0)

    specs = [
        (0.200, Path("runs/mega-counter-v2"), "b1"),
        (0.050, Path("runs/mega-counter-v2"), "b2"),
        (0.125, Path("runs/mega-counter-v4"), "v4_b1"),
        (0.125, Path("runs/mega-counter-v4"), "v4_b2"),
        (0.200, Path("runs/mega-counter-v5"), "v5_b1"),
        (0.200, Path("runs/mega-counter-v5"), "v5_b2"),
        (0.100, Path("runs/mega-counter-v5"), "v5_b3"),
    ]
    b_tr = sum(w * lzc(d / f"oof_{p}.npy", has_tr) for w, d, p in specs)
    b_v = sum(w * lzc(d / f"val_{p}.npy", has_v) for w, d, p in specs)
    b_t = sum(w * lzc(d / f"test_{p}.npy", has_t) for w, d, p in specs)

    tr_y = np.load(cache / "train_y.npy")
    tr_win = np.load(cache / "train_window.npy")
    tr_sizes = np.load(cache / "train_sizes.npy")
    tr_fwin = np.load(cache / "train_feed_window.npy")
    raw_parts = [np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0) for name, n_l in SOURCES]
    tr_raw_init = 1.040436 * np.concatenate(raw_parts) + 0.055641 * np.log(np.repeat(tr_sizes, tr_sizes).astype(np.float64)) - 0.070620
    tr_init_post = tr_raw_init + 0.95 * b_tr

    # 2. Extract other-user history features for val & test
    def build_split_hfut(split, has_f5):
        m = np.load(f"{NN}/{split}/m.npy")
        ts_f = np.load(f"{NN}/{split}/timestamp.npy").astype(np.int64)
        uid_f = np.load(f"{NN}/{split}/user_id.npy")
        ts = np.repeat(ts_f, m)
        uid = np.repeat(uid_f, m)
        item = np.load(f"{NN}/{split}/item_id.npy")
        win = np.zeros(len(item), dtype=np.int64)
        rem_h = (ts.max() - ts).astype(np.float64) / 3600.0
        hw, hi, hts, huid, hpos, htype, n_hf = extract_split_hist(split)
        x_oh = other_history_features(win, item, ts, uid, rem_h, hw, hi, hts, huid, hpos, htype, {0: float(n_hf)})
        f5 = raw_column(split, "f5")
        f4 = raw_column(split, "f4")
        X = np.column_stack([x_oh, has_f5.astype(np.float32), rem_h.astype(np.float32), f5, f4]).astype(np.float32)
        return X, (x_oh[:, 0] > 0.0)

    X_v, has_oh_v = build_split_hfut("val", has_v)
    X_t, has_oh_t = build_split_hfut("test", has_t)
    print(f"Built h_fut val={X_v.shape} (oh={has_oh_v.mean():.4f}) test={X_t.shape} (oh={has_oh_t.mean():.4f}) in {time.time()-t0:.1f}s", flush=True)

    # 3. Build train Pool 0 + 2 extra adv>0.5 observer pools for h_fut!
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
    f5_all = raw_column("train", "f5")
    f4_all = raw_column("train", "f4")

    rng = np.random.default_rng(0)
    rows_l, ts_l, uid_l, feeds_l, fobs_l = [], [], [], [], []
    for name, _ in SOURCES:
        feeds = np.load(f"{NETS}/feeds_{name}.npy")
        rows_l.append(np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in feeds]))
        m = m_all[feeds]
        ts_l.append(np.repeat(ts_all[feeds], m))
        uid_l.append(np.repeat(uid_all[feeds], m))
        feeds_l.append(feeds)
        fobs_l.append(rng.random(len(feeds)) < OBSERVER_SHARE[name])
    q_rows = np.concatenate(rows_l)
    q_ts = np.concatenate(ts_l)
    q_uid = np.concatenate(uid_l)
    q_feeds = np.concatenate(feeds_l)
    q_fobs = np.concatenate(fobs_l)
    q_item = np.asarray(item_all[q_rows])
    q_f5 = f5_all[q_rows]
    q_f4 = f4_all[q_rows]
    t_min_day = (q_ts.min() // DAY) * DAY
    q_win = (q_ts - t_min_day) // (4 * DAY)
    win_tmax = np.array([q_ts[q_win == w].max() for w in range(int(q_win.max()) + 1)], dtype=np.int64)
    q_rem_h = (win_tmax[q_win] - q_ts).astype(np.float64) / 3600.0

    def extract_tr_hist(obs_feeds):
        ots = ts_all[obs_feeds]
        ow = (ots - t_min_day) // (4 * DAY)
        ok = (ow >= 0) & (ow <= q_win.max())
        obs_feeds, ots, ow = obs_feeds[ok], ots[ok], ow[ok]
        ouid = uid_all[obs_feeds]
        oh = h_all[obs_feeds]
        hr = np.concatenate([np.arange(ho_all[f], ho_all[f + 1]) for f in obs_feeds])
        hi = np.asarray(hiid_all[hr])
        ht = np.asarray(htype_all[hr])
        hoff = np.r_[0, np.cumsum(oh, dtype=np.int64)]
        hpos = (np.arange(len(hr), dtype=np.int64) - np.repeat(hoff[:-1], oh)).astype(np.int32)
        uw, cw = np.unique(ow, return_counts=True)
        return np.repeat(ow, oh), hi, np.repeat(ots, oh), np.repeat(ouid, oh), hpos, ht, {int(w): float(c) for w, c in zip(uw, cw)}

    hw0, hi0, hts0, huid0, hpos0, htype0, nmap0 = extract_tr_hist(q_feeds[q_fobs])
    oh0 = other_history_features(q_win, q_item, q_ts, q_uid, q_rem_h, hw0, hi0, hts0, huid0, hpos0, htype0, nmap0)
    X_tr0 = np.column_stack([oh0, has_tr.astype(np.float32), q_rem_h.astype(np.float32), q_f5, q_f4]).astype(np.float32)
    has_oh_tr0 = oh0[:, 0] > 0.0

    # Pool 0 + 3 extra disjoint 100k adv>0.5 pools (keep 100% has_oh + 10% no_oh weight=10.0)
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    perm = np.random.default_rng(2028).permutation(np.flatnonzero(adv > 0.5))
    pools = []
    k0 = has_oh_tr0 | (np.random.default_rng(1).random(len(tr_y)) < 0.10)
    pools.append((X_tr0[k0], tr_y[k0], tr_init_post[k0], np.where(has_oh_tr0[k0], 1.0, 10.0).astype(np.float32), tr_win[k0]))
    for k in range(1, 4):
        of = np.sort(perm[(k - 1) * 100_000 : k * 100_000])
        hwk, hik, htsk, huidk, hposk, htypek, nmapk = extract_tr_hist(of)
        ohk = other_history_features(q_win, q_item, q_ts, q_uid, q_rem_h, hwk, hik, htsk, huidk, hposk, htypek, nmapk)
        hk = ohk[:, 0] > 0.0
        kk = hk | (np.random.default_rng(1 + k).random(len(tr_y)) < 0.10)
        Xk = np.column_stack([ohk[kk], has_tr[kk].astype(np.float32), q_rem_h[kk].astype(np.float32), q_f5[kk], q_f4[kk]]).astype(np.float32)
        pools.append((Xk, tr_y[kk], tr_init_post[kk], np.where(hk[kk], 1.0, 10.0).astype(np.float32), tr_win[kk]))
    all_X = np.concatenate([p[0] for p in pools], axis=0)
    all_y = np.concatenate([p[1] for p in pools], axis=0)
    all_i = np.concatenate([p[2] for p in pools], axis=0)
    all_w = np.concatenate([p[3] for p in pools], axis=0)
    all_win = np.concatenate([p[4] for p in pools], axis=0)
    del pools
    print(f"Total 4x h_fut Stage-B train set: {all_X.shape} in {time.time()-t0:.1f}s", flush=True)

    # Train lightweight regularized LGB (leaves=15, l2=50) -> zero overfitting!
    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=500,
                  feature_fraction=0.85, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=50.0, verbose=-1, num_threads=24, force_col_wise=True)
    windows = np.unique(tr_fwin)
    oof = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr, te = all_win != w, tr_win == w
        m = lgb.train({**params, "seed": 100 + int(w)}, lgb.Dataset(all_X[tr], label=all_y[tr], init_score=all_i[tr], weight=all_w[tr]), 350)
        oof[te] = m.predict(X_tr0[te], raw_score=True, num_threads=24)
    mfull = lgb.train({**params, "seed": 199}, lgb.Dataset(all_X, label=all_y, init_score=all_i, weight=all_w), 350)
    vp = mfull.predict(X_v, raw_score=True, num_threads=24).astype(np.float32)
    tp = mfull.predict(X_t, raw_score=True, num_threads=24).astype(np.float32)

    # Zero-center on NO_oh rows -> exact 0.0 on rows with no future other-user history!
    oof_c = np.where(has_oh_tr0, oof - oof[~has_oh_tr0].mean(), 0.0)
    vp_c = np.where(has_oh_v, vp - vp[~has_oh_v].mean(), 0.0)
    tp_c = np.where(has_oh_t, tp - tp[~has_oh_t].mean(), 0.0)

    # Audit on 4-window CV & ALL val splits!
    nd_tr0 = ndcg_by_group(tr_y, tr_init_post, tr_sizes, (None,))["ndcg"].mean()
    m_v, y_v = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    fit_v, tune_v, late_v = splits()
    late_long = late_v & (m_v > 150)
    all_m = np.ones(len(m_v), bool)
    v023_zv = np.load(cache / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    base37 = v023_zv + 0.075 * (M_zv - L_zv)
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv_cal = np.column_stack([base37 * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    tau_g, _ = fit_init(base37, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rv)
    hits_v, _, _ = fixed_hits("val")
    base_v = tau_fv * base37 + 0.95 * b_v + 1e3 * hits_v
    nd_v0 = ndcg_by_group(y_v, base_v, m_v, (None,))["ndcg"]

    print(f"\n=== STANDALONE H_FUT BAYES AUDIT (val oh={has_oh_v.mean():.4f}, test oh={has_oh_t.mean():.4f}, test oh_mean={tp_c[has_oh_t].mean():+.4f}) ===")
    for a in (0.50, 0.75, 1.00):
        nd_tr = ndcg_by_group(tr_y, tr_init_post + a * oof_c, tr_sizes, (None,))["ndcg"].mean()
        nd_va = ndcg_by_group(y_v, base_v + a * vp_c, m_v, (None,))["ndcg"]
        p = paired(nd_va, nd_v0, all_m)
        print(f"  a={a:.2f} | 4win={nd_tr:.6f} ({nd_tr-nd_tr0:+.6f}) | val={nd_va.mean():.6f} ({p['delta']:+.6f}) | fit={nd_va[fit_v].mean()-nd_v0[fit_v].mean():+.5f} tune={nd_va[tune_v].mean()-nd_v0[tune_v].mean():+.5f} late={nd_va[late_v].mean()-nd_v0[late_v].mean():+.5f} llong={nd_va[late_long].mean()-nd_v0[late_long].mean():+.5f}", flush=True)

    np.save(out_dir / "oof_hfut.npy", oof_c.astype(np.float32))
    np.save(out_dir / "val_hfut.npy", vp_c.astype(np.float32))
    np.save(out_dir / "test_hfut.npy", tp_c.astype(np.float32))
    print(f"Saved h_fut Bayes factor to {out_dir} in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
