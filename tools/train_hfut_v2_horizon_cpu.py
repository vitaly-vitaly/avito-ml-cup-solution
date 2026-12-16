"""Strictly Horizon-Matched, Observer-Density-Normalized Other-User Future History Model (hfut-v2) on CPU!

Fixes ALL distribution-shift flaws of hfut-v1:
  1. Strictly caps lookahead horizons to [<=6h, <=18h, <=36h] identically on train, val, and test
     (completely eliminating the 48h-val vs 96h-test horizon shift!).
  2. Normalizes every future count by the exact count of observer feeds in (t_c, t_c + H] so split-end
     rows (like val late / test Day-3) have zero downward count bias!
  3. Separates recent-slot appearances (hpos < 10, hpos < 32), high-intent event types (et >= 2),
     and past baseline (t_h in [t_c - 36h, t_c)) -> true post-impression demand surge!
  4. Clamps rows with zero future other-user history (fut_36h == 0) to exact 0.0 -> zero noise!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.f5_future import DAY, NETS, NN as NN_STR, OBSERVER_SHARE, SOURCES, raw_column

NN = Path(NN_STR)
OUT = Path("/data/avito_v049_cpu/hfut_v2")


def extract_horizon_hfut(
    q_item: np.ndarray,
    q_ts: np.ndarray,
    q_uid: np.ndarray,
    obs_feed_ts: np.ndarray,
    h_item: np.ndarray,
    h_ts: np.ndarray,
    h_uid: np.ndarray,
    h_pos: np.ndarray,
    h_et: np.ndarray,
) -> np.ndarray:
    """Fast vectorized horizon-matched other-user future history extractor (16 cols)."""
    n_q = len(q_item)
    out = np.zeros((n_q, 16), dtype=np.float32)

    # Sort observer feed timestamps once for exact O(log N) observer-density normalization!
    ots_sorted = np.sort(obs_feed_ts.astype(np.int64))
    n_obs_6 = np.maximum(1.0, (np.searchsorted(ots_sorted, q_ts + 6 * 3600, side="right") - np.searchsorted(ots_sorted, q_ts, side="right")).astype(np.float64))
    n_obs_18 = np.maximum(1.0, (np.searchsorted(ots_sorted, q_ts + 18 * 3600, side="right") - np.searchsorted(ots_sorted, q_ts, side="right")).astype(np.float64))
    n_obs_36 = np.maximum(1.0, (np.searchsorted(ots_sorted, q_ts + 36 * 3600, side="right") - np.searchsorted(ots_sorted, q_ts, side="right")).astype(np.float64))
    n_obs_p36 = np.maximum(1.0, (np.searchsorted(ots_sorted, q_ts, side="left") - np.searchsorted(ots_sorted, q_ts - 36 * 3600, side="left")).astype(np.float64))

    # Filter history events to items present in query set for blazing speed!
    q_uniq = np.unique(q_item[q_item > 0])
    keep = np.isin(h_item, q_uniq)
    hi = h_item[keep]
    ht = h_ts[keep].astype(np.int64)
    hu = h_uid[keep]
    hp = h_pos[keep]
    he = h_et[keep]

    # Sort filtered history by (item_id, ts)
    ord_h = np.lexsort((ht, hi))
    hi = hi[ord_h]; ht = ht[ord_h]; hu = hu[ord_h]; hp = hp[ord_h]; he = he[ord_h]
    u_hi, beg_h, cnt_h = np.unique(hi, return_index=True, return_counts=True)

    # Map each query item to its slice in u_hi
    pos_q = np.searchsorted(u_hi, q_item)
    found = (pos_q < len(u_hi)) & (u_hi[np.minimum(pos_q, len(u_hi) - 1)] == q_item) & (q_item > 0)
    f_idx = np.flatnonzero(found)

    # Process matched queries (only ~8-15% of rows!)
    for idx in f_idx:
        g = int(pos_q[idx])
        a = int(beg_h[g])
        b = a + int(cnt_h[g])
        qt = int(q_ts[idx])
        qu = int(q_uid[idx])

        ts_s = ht[a:b]
        # Slice window [qt - 36h, qt + 36h] via binary search
        lo = int(np.searchsorted(ts_s, qt - 36 * 3600, side="left"))
        hi_i = int(np.searchsorted(ts_s, qt + 36 * 3600, side="right"))
        if lo >= hi_i:
            continue
        ts_w = ts_s[lo:hi_i]
        u_w = hu[a + lo : a + hi_i]
        p_w = hp[a + lo : a + hi_i]
        e_w = he[a + lo : a + hi_i]

        # Strictly OTHER user (if qu > 0, require u_w != qu; if qu == 0, require ts != qt)
        other = (u_w != qu) if qu > 0 else (ts_w != qt)
        dt = ts_w - qt
        fut = other & (dt > 0)
        if not fut.any():
            continue
        pst = other & (dt < 0)

        f6 = fut & (dt <= 6 * 3600)
        f18 = fut & (dt <= 18 * 3600)
        f36 = fut
        rec10 = p_w < 10
        rec32 = p_w < 32
        tx = e_w >= 2

        c6 = float(f6.sum())
        c18 = float(f18.sum())
        c36 = float(f36.sum())
        c18_r10 = float((f18 & rec10).sum())
        c36_r10 = float((f36 & rec10).sum())
        c36_r32 = float((f36 & rec32).sum())
        c18_tx = float((f18 & tx).sum())
        c36_tx = float((f36 & tx).sum())
        p36 = float(pst.sum())
        p36_r10 = float((pst & rec10).sum())

        # Density-normalized rates (per 10,000 observer feeds — immune to val day-20719 gap & split-end tapering!)
        r6 = c6 * 1e4 / n_obs_6[idx]
        r18 = c18 * 1e4 / n_obs_18[idx]
        r36 = c36 * 1e4 / n_obs_36[idx]
        rp36 = p36 * 1e4 / n_obs_p36[idx]
        r18_r10 = c18_r10 * 1e4 / n_obs_18[idx]
        r36_r10 = c36_r10 * 1e4 / n_obs_36[idx]
        r36_r32 = c36_r32 * 1e4 / n_obs_36[idx]
        rp36_r10 = p36_r10 * 1e4 / n_obs_p36[idx]
        r18_tx = c18_tx * 1e4 / n_obs_18[idx]
        r36_tx = c36_tx * 1e4 / n_obs_36[idx]

        # Min positive dt (hours) & min recency slot in future!
        min_dt_h = float(dt[fut].min()) / 3600.0
        min_hpos = float(p_w[fut].min())

        out[idx, 0] = np.log1p(r36)
        out[idx, 1] = np.log1p(r18)
        out[idx, 2] = np.log1p(r6)
        out[idx, 3] = np.log1p(r36_r10)
        out[idx, 4] = np.log1p(r18_r10)
        out[idx, 5] = np.log1p(r36_r32)
        out[idx, 6] = np.log1p(r36_tx)
        out[idx, 7] = np.log1p(r18_tx)
        out[idx, 8] = np.log1p(rp36)
        out[idx, 9] = np.log1p(rp36_r10)
        out[idx, 10] = float(c36_r10) / max(c36, 1.0)                 # share of future events in top-10 recency!
        out[idx, 11] = float(c36_tx) / max(c36, 1.0)                  # share of future events that are high-intent!
        out[idx, 12] = np.log((r36 + 0.25) / (rp36 + 0.25))           # density-normalized surge!
        out[idx, 13] = np.log((r36_r10 + 0.15) / (rp36_r10 + 0.15))   # recent-slot surge!
        out[idx, 14] = np.log1p(min_dt_h)
        out[idx, 15] = np.log1p(min_hpos)
    return out


def load_split_hist_arrays(split: str):
    sd = NN / split
    h = np.load(sd / "h.npy")
    ts_f = np.load(sd / "timestamp.npy").astype(np.int64)
    u_f = np.load(sd / "user_id.npy")
    hi = np.load(sd / "history__item_id.npy")
    he = np.load(sd / "history__event_type.npy")
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    hp = (np.arange(len(hi), dtype=np.int64) - np.repeat(ho[:-1], h)).astype(np.int32)
    return ts_f, hi, np.repeat(ts_f, h), np.repeat(u_f, h), hp, he


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cache = Path("artifacts/future_counter/v1")
    has_tr = ~np.isnan(np.load(cache / "train_x.npy", mmap_mode="r")[:, 0])
    has_v = ~np.isnan(np.load(cache / "val_x.npy")[:, 0])
    has_t = ~np.isnan(np.load(cache / "test_x.npy")[:, 0])

    # 1. Extract horizon-matched val & test features
    def build_vt(sp: str, has_f5: np.ndarray):
        m = np.load(NN / sp / "m.npy")
        ts_f = np.load(NN / sp / "timestamp.npy").astype(np.int64)
        u_f = np.load(NN / sp / "user_id.npy")
        qi = np.load(NN / sp / "item_id.npy")
        qt = np.repeat(ts_f, m)
        qu = np.repeat(u_f, m)
        ots_f, hi, ht, hu, hp, he = load_split_hist_arrays(sp)
        x16 = extract_horizon_hfut(qi, qt, qu, ots_f, hi, ht, hu, hp, he)
        f5 = raw_column(sp, "f5").astype(np.float32)
        f4 = raw_column(sp, "f4").astype(np.float32)
        X = np.column_stack([x16, has_f5.astype(np.float32), f5, f4]).astype(np.float32)
        return X, (x16[:, 0] > 0.0)

    X_v, oh_v = build_vt("val", has_v)
    X_t, oh_t = build_vt("test", has_t)
    ts_t = np.load(NN / "test/timestamp.npy")
    m_t = np.load(NN / "test/m.npy")
    pub_r = np.repeat(ts_t <= np.quantile(ts_t, 0.30), m_t)
    print(
        f"[hfut-v2] val oh={oh_v.mean():.4f} (nfut={(oh_v & ~has_v).mean():.4f}) | "
        f"test pub oh={(oh_t & pub_r).mean()/pub_r.mean():.4f}, priv oh={(oh_t & ~pub_r).mean()/(~pub_r).mean():.4f} "
        f"| surge mean v/t_pub/t_priv={X_v[oh_v,12].mean():.3f}/{X_t[oh_t&pub_r,12].mean():.3f}/{X_t[oh_t&~pub_r,12].mean():.3f} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # 2. Build 4-window train pools with exact same horizon-matched extractor!
    def lzc(p, hm):
        x = np.load(p)
        return np.where(hm, x - x[~hm].mean(), 0.0)

    specs = [
        (0.200, Path("runs/mega-counter-v2"), "b1"), (0.050, Path("runs/mega-counter-v2"), "b2"),
        (0.125, Path("runs/mega-counter-v4"), "v4_b1"), (0.125, Path("runs/mega-counter-v4"), "v4_b2"),
        (0.200, Path("runs/mega-counter-v5"), "v5_b1"), (0.200, Path("runs/mega-counter-v5"), "v5_b2"),
        (0.100, Path("runs/mega-counter-v5"), "v5_b3"),
    ]
    b_tr = sum(w * lzc(d / f"oof_{p}.npy", has_tr) for w, d, p in specs)
    tr_y = np.load(cache / "train_y.npy")
    tr_win = np.load(cache / "train_window.npy")
    tr_sizes = np.load(cache / "train_sizes.npy")
    raw_parts = [np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0) for name, n_l in SOURCES]
    tr_init = 1.040436 * np.concatenate(raw_parts) + 0.055641 * np.log(np.repeat(tr_sizes, tr_sizes).astype(np.float64)) - 0.070620 + 0.95 * b_tr

    m_all = np.load(NN / "train/m.npy")
    h_all = np.load(NN / "train/h.npy")
    ts_all = np.load(NN / "train/timestamp.npy").astype(np.int64)
    u_all = np.load(NN / "train/user_id.npy")
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    ho_all = np.r_[0, np.cumsum(h_all, dtype=np.int64)]
    iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    hi_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    he_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    f5_all = raw_column("train", "f5").astype(np.float32)
    f4_all = raw_column("train", "f4").astype(np.float32)

    q_rows_l, q_ts_l, q_u_l = [], [], []
    for name, _ in SOURCES:
        feeds = np.load(f"{NETS}/feeds_{name}.npy")
        q_rows_l.append(np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds]))
        mf = m_all[feeds]
        q_ts_l.append(np.repeat(ts_all[feeds], mf))
        q_u_l.append(np.repeat(u_all[feeds], mf))
    q_rows = np.concatenate(q_rows_l)
    q_ts = np.concatenate(q_ts_l)
    q_uid = np.concatenate(q_u_l)
    q_item = np.asarray(iid_mm[q_rows], dtype=np.int32)
    q_f5 = f5_all[q_rows]
    q_f4 = f4_all[q_rows]

    # Sample 3 disjoint observer pools of 85,000 random feeds across 12 active days (~7,083/day matching test 7,149/day!)
    adv = np.nan_to_num(np.load("artifacts/random_feeds/train_adv.npy").astype(np.float32), nan=0.0)
    rand_f = np.flatnonzero(adv > 0.5)
    rng = np.random.default_rng(20268)
    perm = rng.permutation(rand_f)
    pools = []
    for k in range(3):
        of = np.sort(perm[k * 85_000 : (k + 1) * 85_000])
        ots_f = ts_all[of]
        oh = h_all[of]
        hr = np.concatenate([np.arange(ho_all[f], ho_all[f + 1], dtype=np.int64) for f in of])
        hi = np.asarray(hi_mm[hr], dtype=np.int32)
        he = np.asarray(he_mm[hr], dtype=np.int8)
        hoff = np.r_[0, np.cumsum(oh, dtype=np.int64)]
        hp = (np.arange(len(hr), dtype=np.int64) - np.repeat(hoff[:-1], oh)).astype(np.int32)
        x16 = extract_horizon_hfut(q_item, q_ts, q_uid, ots_f, hi, np.repeat(ots_f, oh), np.repeat(u_all[of], oh), hp, he)
        ohk = x16[:, 0] > 0.0
        kk = ohk | (rng.random(len(tr_y)) < 0.08)
        Xk = np.column_stack([x16[kk], has_tr[kk].astype(np.float32), q_f5[kk], q_f4[kk]]).astype(np.float32)
        wk = np.where(ohk[kk], 1.0, 12.5).astype(np.float32)
        pools.append((Xk, tr_y[kk], tr_init[kk], wk))
        print(f"  pool {k+1}/3: oh={ohk.mean():.4f} surge_mean={x16[ohk,12].mean():.3f} ({time.time()-t0:.1f}s)", flush=True)

    all_X = np.concatenate([p[0] for p in pools], axis=0)
    all_y = np.concatenate([p[1] for p in pools], axis=0)
    all_i = np.concatenate([p[2] for p in pools], axis=0)
    all_w = np.concatenate([p[3] for p in pools], axis=0)

    params = dict(
        objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=500,
        feature_fraction=0.80, bagging_fraction=0.80, bagging_freq=1,
        lambda_l2=60.0, verbose=-1, num_threads=24, force_col_wise=True, seed=20268,
    )
    mod = lgb.train(params, lgb.Dataset(all_X, label=all_y, init_score=all_i, weight=all_w), num_boost_round=350)
    vp = mod.predict(X_v, raw_score=True, num_threads=24).astype(np.float32)
    tp = mod.predict(X_t, raw_score=True, num_threads=24).astype(np.float32)
    vp_c = np.where(oh_v, vp - vp[~oh_v].mean(), 0.0).astype(np.float32)
    tp_c = np.where(oh_t, tp - tp[~oh_t].mean(), 0.0).astype(np.float32)

    np.save(OUT / "val_hfut_v2.npy", vp_c)
    np.save(OUT / "test_hfut_v2.npy", tp_c)
    print(
        f"[hfut-v2] SAVED in {time.time()-t0:.1f}s | oh mean/std: val={vp_c[oh_v].mean():+.4f}/{vp_c[oh_v].std():.4f} "
        f"| test_pub={tp_c[oh_t&pub_r].mean():+.4f}/{tp_c[oh_t&pub_r].std():.4f} "
        f"| test_priv={tp_c[oh_t&~pub_r].mean():+.4f}/{tp_c[oh_t&~pub_r].std():.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
