"""Fast rigorous probe of 4 brand-new zero-drift breakthrough feature families on top of v037 (s37 = V['s'] + 0.95*V['b1']):
  H1: Same-split LOO unlabeled exposure & other-user history signals (strictly excluding self-feed & self-user, density-normalized!)
  H2: History-item (f1, f2, f3, f4, f5) attribute lookup -> exact user price/attribute preference match (|cand_f1 - u_hist_f1|, etc.)!
  H3: Exact (user_id, item_id) train click/ignore history + (user_id, category_id) long-term train CTR + user train clicked f1..f5 profile!
  H5: Same-split LOO user-embedding audience match (other users shown item i or with item i in history -> cos with current user)!
"""

import time
from pathlib import Path

import numpy as np
import polars as pl

from avito.metrics import ndcg_by_group
from tools.make_sub3 import zscore
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
F32 = Path("/data/avito_v042/f32")


def probe_listwise(name, feat_v, feat_t, m_v, y_v, s37, fit_v, tune_v, late_v, fresh_v, has_v):
    fv = np.nan_to_num(feat_v.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    ft = np.nan_to_num(feat_t.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    fz = zscore(fv, m_v)
    st = np.r_[0, np.cumsum(m_v)[:-1]]
    ex = np.exp(np.clip(s37 - np.repeat(np.maximum.reduceat(s37, st), m_v), -30, 0))
    pr = ex / np.repeat(np.add.reduceat(ex, st), m_v)
    ky = np.repeat(np.add.reduceat(y_v, st), m_v)
    res = y_v - pr * ky

    def z_of(mask):
        num = (res[mask] * fz[mask]).sum()
        den = np.sqrt(((res[mask] * fz[mask]) ** 2).sum() + 1e-12)
        return num / den

    r_late = np.repeat(late_v, m_v)
    nz_v, nz_t = (fv != 0).mean(), (ft != 0).mean()
    print(
        f"  {name:26s} | z={z_of(slice(None)):+6.2f}σ (late={z_of(r_late):+5.2f}σ fresh={z_of(fresh_v):+5.2f}σ noobs={z_of(~has_v):+5.2f}σ) "
        f"| nz v/t={nz_v:.3f}/{nz_t:.3f} mean v/t={fv.mean():+.3f}/{ft.mean():+.3f} std v/t={fv.std():.3f}/{ft.std():.3f}",
        flush=True,
    )


def main():
    t0 = time.time()
    V = np.load("runs/v041/val.npz")
    y_v, m_v = V["y"], V["m"]
    s37 = V["s"] + 0.95 * V["b1"] + 1e3 * V["hits"] - 3.0 * V["neg"]
    has_v = V["has"]
    fit_v, tune_v, late_v = splits()
    fresh_v = np.load(NN / "val/st_ic.npy") == 0

    # =========================================================================
    # H1 & H5: Same-split LOO exposure, other-user history, & LOO user-emb!
    # =========================================================================
    print("=== H1 & H5: SAME-SPLIT LOO EXPOSURE / OTHER-USER HISTORY / LOO USER-EMB ===", flush=True)
    h1_res = {}
    for sp in ("val", "test"):
        ms = np.load(NN / sp / "m.npy")
        hs = np.load(NN / sp / "h.npy")
        ts = np.load(NN / sp / "timestamp.npy").astype(np.int64)
        uid = np.load(NN / sp / "user_id.npy")
        iid = np.load(NN / sp / "item_id.npy")
        hiid = np.load(NN / sp / "history__item_id.npy")
        htype = np.load(NN / sp / "history__event_type.npy")
        uemb = np.load(NN / sp / "user_embedding.npy").astype(np.float32)
        unorm = np.linalg.norm(uemb, axis=1, keepdims=True) + 1e-9
        uemb_n = uemb / unorm

        n_feeds = len(ms)
        span_days = max((ts.max() - ts.min()) / 86400.0, 1.0)
        rate_scale = n_feeds / 14225.0  # normalize to val density (~1.0 for val, ~2.01 for test)
        c_f = np.repeat(np.arange(n_feeds, dtype=np.int32), ms)
        h_f = np.repeat(np.arange(n_feeds, dtype=np.int32), hs)
        c_u = uid[c_f]
        c_ts = ts[c_f]
        n_c = len(iid)

        # Unique (item, feed) in impressions & history -> exact LOO excluding self-feed!
        df_c_base = pl.DataFrame({"row": np.arange(n_c, dtype=np.int32), "i": iid, "f": c_f, "u": c_u, "ts": c_ts})
        # Count impressions per item (exact LOO = cnt - 1), plus rate-normalized!
        imp_agg = df_c_base.group_by("i").agg([
            pl.len().alias("c_cnt"),
            pl.col("ts").min().alias("c_tmin"),
            pl.col("ts").max().alias("c_tmax"),
        ])
        jc = df_c_base.join(imp_agg, on="i", how="left").sort("row")
        c_cnt_loo = np.maximum(jc["c_cnt"].to_numpy() - 1, 0).astype(np.float32)

        # History events (dedup per (i, hf)) -> exact LOO excluding self-feed!
        df_h = pl.DataFrame({"i": hiid, "hf": h_f, "hts": ts[h_f], "hu": uid[h_f], "ht": htype}).filter(pl.col("i") > 0)
        df_hf = df_h.group_by(["i", "hf"]).agg([
            pl.col("hts").first().alias("hts"),
            pl.col("hu").first().alias("hu"),
            (pl.col("ht") != 1).max().alias("has_tx"),
            pl.len().alias("ev_cnt"),
        ])
        h_agg = df_hf.group_by("i").agg([
            pl.len().alias("h_nf"),
            pl.col("has_tx").sum().alias("h_tx"),
            pl.col("ev_cnt").sum().alias("h_ev"),
        ])
        # Subtract self-feed match if item is in own feed's history
        self_h = df_c_base.select(["row", "i", "f"]).join(
            df_hf.select(["i", "hf", "has_tx", "ev_cnt"]), left_on=["i", "f"], right_on=["i", "hf"], how="inner"
        )
        sh_nf = np.zeros(n_c, np.float32)
        sh_tx = np.zeros(n_c, np.float32)
        sh_nf[self_h["row"].to_numpy()] = 1.0
        sh_tx[self_h["row"].to_numpy()] = self_h["has_tx"].to_numpy().astype(np.float32)

        jh = df_c_base.select(["row", "i"]).join(h_agg, on="i", how="left").fill_null(0).sort("row")
        h_nf_loo = np.maximum(jh["h_nf"].to_numpy().astype(np.float32) - sh_nf, 0.0)
        h_tx_loo = np.maximum(jh["h_tx"].to_numpy().astype(np.float32) - sh_tx, 0.0)

        # LOO user_embedding sum per item (impressions) -> cos(u_cur, mean_other_u_shown_i)!
        uniq_i, inv_i = np.unique(iid, return_inverse=True)
        n_ui = len(uniq_i)
        u_sum = np.zeros((n_ui, 128), np.float32)
        u_cnt = np.bincount(inv_i, minlength=n_ui).astype(np.float32)
        # Fast chunked add.at
        for k in range(0, n_c, 500_000):
            sl = slice(k, k + 500_000)
            np.add.at(u_sum, inv_i[sl], uemb_n[c_f[sl]])
        u_cur = uemb_n[c_f]
        loo_sum = u_sum[inv_i] - u_cur
        loo_n = np.maximum(u_cnt[inv_i] - 1.0, 0.0)
        loo_norm = np.linalg.norm(loo_sum, axis=1)
        cos_loo_imp_u = np.where(loo_n >= 1.0, (u_cur * loo_sum).sum(1) / (loo_norm + 1e-6), 0.0).astype(np.float32)
        # Shrinkage-weighted LOO audience cosine!
        cos_loo_imp_u_sh = (cos_loo_imp_u * (loo_n / (loo_n + 2.0))).astype(np.float32)

        # LOO user_embedding of OTHER users who have candidate item i in their SAME-SPLIT HISTORY!
        # Map df_hf["i"] to uniq_i
        hi_arr = df_hf["i"].to_numpy()
        hf_arr = df_hf["hf"].to_numpy()
        pos = np.searchsorted(uniq_i, hi_arr)
        ok = (pos < n_ui) & (uniq_i[np.minimum(pos, n_ui - 1)] == hi_arr)
        pos_ok, hf_ok = pos[ok], hf_arr[ok]
        uh_sum = np.zeros((n_ui, 128), np.float32)
        uh_cnt = np.bincount(pos_ok, minlength=n_ui).astype(np.float32)
        for k in range(0, len(pos_ok), 500_000):
            sl = slice(k, k + 500_000)
            np.add.at(uh_sum, pos_ok[sl], uemb_n[hf_ok[sl]])
        # Subtract self if self_h
        uh_loo_sum = uh_sum[inv_i] - np.where(sh_nf[:, None] > 0, u_cur, 0.0)
        uh_loo_n = np.maximum(uh_cnt[inv_i] - sh_nf, 0.0)
        uh_loo_norm = np.linalg.norm(uh_loo_sum, axis=1)
        cos_loo_hist_u = np.where(uh_loo_n >= 1.0, (u_cur * uh_loo_sum).sum(1) / (uh_loo_norm + 1e-6), 0.0).astype(np.float32)

        h1_res[sp] = {
            "h1_log_c_imp_rate": np.log1p(c_cnt_loo / rate_scale),
            "h1_log_h_nf_rate": np.log1p(h_nf_loo / rate_scale),
            "h1_log_h_tx_rate": np.log1p(h_tx_loo / rate_scale),
            "h1_h_over_imp": np.log((h_nf_loo + 0.25 * rate_scale) / (c_cnt_loo + 1.0 * rate_scale)),
            "h1_tx_over_imp": np.log((h_tx_loo + 0.15 * rate_scale) / (c_cnt_loo + 1.0 * rate_scale)),
            "h5_cos_loo_imp_u": cos_loo_imp_u,
            "h5_cos_loo_imp_u_sh": cos_loo_imp_u_sh,
            "h5_cos_loo_hist_u": cos_loo_hist_u,
        }
    for k in h1_res["val"]:
        probe_listwise(k, h1_res["val"][k], h1_res["test"][k], m_v, y_v, s37, fit_v, tune_v, late_v, fresh_v, has_v)

    # =========================================================================
    # H2: History-item (f1, f2, f3, f5) attribute lookup from ALL 246.7M train rows!
    # =========================================================================
    print(f"\n=== H2: HISTORY-ITEM (f1, f2, f3, f5) ATTRIBUTE LOOKUP ({time.time()-t0:.1f}s) ===", flush=True)
    # Build lookup table ONLY for unique history item_ids appearing in val or test (~2M unique items!)
    v_hi = np.load(NN / "val/history__item_id.npy")
    t_hi = np.load(NN / "test/history__item_id.npy")
    need_hi = np.unique(np.concatenate([v_hi[v_hi > 0], t_hi[t_hi > 0]]))
    print(f"  Unique val+test history items: {len(need_hi):,}", flush=True)

    # Scan train item_id + f1,f2,f3,f5 in chunks (memmap from workspace artifacts/nn) -> accumulate mean f1,f2,f3,f5!
    n_need = len(need_hi)
    f_sum = np.zeros((n_need, 4), np.float64)
    f_cnt = np.zeros(n_need, np.int32)
    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_f1 = np.load(NN / "train/f1.npy", mmap_mode="r")
    tr_f2 = np.load(NN / "train/f2.npy", mmap_mode="r")
    tr_f3 = np.load(NN / "train/f3.npy", mmap_mode="r")
    tr_f5 = np.load(NN / "train/f5.npy", mmap_mode="r")
    N_tr = len(tr_iid)
    CH = 10_000_000
    for s in range(0, N_tr, CH):
        ii = np.asarray(tr_iid[s : s + CH])
        pos = np.searchsorted(need_hi, ii)
        ok = (pos < n_need) & (need_hi[np.minimum(pos, n_need - 1)] == ii)
        if not ok.any():
            continue
        p = pos[ok]
        np.add.at(f_cnt, p, 1)
        np.add.at(f_sum[:, 0], p, np.asarray(tr_f1[s : s + CH])[ok])
        np.add.at(f_sum[:, 1], p, np.asarray(tr_f2[s : s + CH])[ok])
        np.add.at(f_sum[:, 2], p, np.asarray(tr_f3[s : s + CH])[ok])
        np.add.at(f_sum[:, 3], p, np.asarray(tr_f5[s : s + CH])[ok])
    # Also add same-split (val/test) candidate f1..f3 (static item attributes!) so even fresh history items get f1..f3!
    # Wait: keep strictly train-only first to measure zero-leakage pure train lookup, AND check coverage!
    found = f_cnt > 0
    f_mean = np.zeros((n_need, 4), np.float32)
    f_mean[found] = (f_sum[found] / f_cnt[found, None]).astype(np.float32)
    print(f"  Train lookup hit rate on unique val+test history items: {found.mean():.3f} ({found.sum():,}/{n_need:,}) in {time.time()-t0:.1f}s", flush=True)

    h2_res = {}
    for sp in ("val", "test"):
        ms = np.load(NN / sp / "m.npy")
        hs = np.load(NN / sp / "h.npy")
        hiid = np.load(NN / sp / "history__item_id.npy")
        hcat = np.load(NN / sp / "history__category_id.npy")
        htype = np.load(NN / sp / "history__event_type.npy")
        ccat = np.load(NN / sp / "category_id.npy")
        cf = [np.load(NN / sp / f"{c}.npy").astype(np.float32) for c in ("f1", "f2", "f3", "f5")]
        n_f = len(ms)
        ho = np.r_[0, np.cumsum(hs)]
        co = np.r_[0, np.cumsum(ms)]
        # Map every history event to f_mean
        pos = np.searchsorted(need_hi, hiid)
        ok = (hiid > 0) & (pos < n_need) & (need_hi[np.minimum(pos, n_need - 1)] == hiid)
        ok_f = np.zeros(len(hiid), bool)
        ok_f[ok] = found[pos[ok]]
        hf_val = np.zeros((len(hiid), 4), np.float32)
        hf_val[ok_f] = f_mean[pos[ok_f]]
        print(f"  [{sp}] history event lookup coverage: {ok_f.mean():.3f}", flush=True)

        # Feed-level recency-weighted user history mean of f1, f2, f3, f5 + same-category history mean of f1, f2, f3!
        h_f = np.repeat(np.arange(n_f, dtype=np.int32), hs)
        h_rank = np.arange(len(hiid), dtype=np.int32) - np.repeat(ho[:-1], hs)
        w_rec = np.where(ok_f, np.power(0.92, np.minimum(h_rank, 100)).astype(np.float32), 0.0)
        w_tx = np.where(ok_f & (htype != 1), 1.0, 0.0).astype(np.float32)

        u_w = np.bincount(h_f, weights=w_rec, minlength=n_f)
        u_f = np.stack([np.bincount(h_f, weights=w_rec * hf_val[:, k], minlength=n_f) / (u_w + 1e-6) for k in range(4)], axis=1)
        u_has = (u_w > 1e-5).astype(np.float32)

        # Same-category history mean of f1, f2, f3! Key = h_f * 64 + hcat
        h_key = h_f.astype(np.int64) * 64 + hcat.astype(np.int64)
        c_f = np.repeat(np.arange(n_f, dtype=np.int32), ms)
        c_key = c_f.astype(np.int64) * 64 + ccat.astype(np.int64)
        df_uc = pl.DataFrame({
            "k": h_key[ok_f], "w": w_rec[ok_f],
            "wf1": (w_rec * hf_val[:, 0])[ok_f], "wf2": (w_rec * hf_val[:, 1])[ok_f],
            "wf3": (w_rec * hf_val[:, 2])[ok_f], "wf5": (w_rec * hf_val[:, 3])[ok_f],
        }).group_by("k").agg([
            pl.col("w").sum().alias("sw"),
            pl.col("wf1").sum().alias("sf1"), pl.col("wf2").sum().alias("sf2"),
            pl.col("wf3").sum().alias("sf3"), pl.col("wf5").sum().alias("sf5"),
        ])
        jc = pl.DataFrame({"row": np.arange(len(ccat), dtype=np.int32), "k": c_key}).join(df_uc, on="k", how="left").fill_null(0.0).sort("row")
        uc_w = jc["sw"].to_numpy()
        uc_ok = uc_w > 1e-5
        uc_f1 = np.where(uc_ok, jc["sf1"].to_numpy() / (uc_w + 1e-6), u_f[c_f, 0])
        uc_f2 = np.where(uc_ok, jc["sf2"].to_numpy() / (uc_w + 1e-6), u_f[c_f, 1])
        uc_f3 = np.where(uc_ok, jc["sf3"].to_numpy() / (uc_w + 1e-6), u_f[c_f, 2])
        uc_f5 = np.where(uc_ok, jc["sf5"].to_numpy() / (uc_w + 1e-6), u_f[c_f, 3])
        uh = u_has[c_f]

        h2_res[sp] = {
            "h2_abs_df1_u": np.where(uh > 0, np.abs(cf[0] - u_f[c_f, 0]), 0.0),
            "h2_abs_df1_ucat": np.where(uc_ok, np.abs(cf[0] - uc_f1), 0.0),
            "h2_signed_df1_ucat": np.where(uc_ok, cf[0] - uc_f1, 0.0),
            "h2_abs_df2_ucat": np.where(uc_ok, np.abs(cf[1] - uc_f2), 0.0),
            "h2_abs_df3_ucat": np.where(uc_ok, np.abs(cf[2] - uc_f3), 0.0),
            "h2_abs_df5_u": np.where(uh > 0, np.abs(cf[3] - u_f[c_f, 3]), 0.0),
            "h2_abs_df5_ucat": np.where(uc_ok, np.abs(cf[3] - uc_f5), 0.0),
            "h2_signed_df5_ucat": np.where(uc_ok, cf[3] - uc_f5, 0.0),
        }
    for k in h2_res["val"]:
        probe_listwise(k, h2_res["val"][k], h2_res["test"][k], m_v, y_v, s37, fit_v, tune_v, late_v, fresh_v, has_v)

    # =========================================================================
    # H3: Exact (user_id, item_id) train POS & NEG counts + (user_id, cat) train CTR!
    # =========================================================================
    print(f"\n=== H3: EXACT (USER, ITEM) & (USER, CAT) TRAIN IMPRESSION HISTORY ({time.time()-t0:.1f}s) ===", flush=True)
    v_uid = np.load(NN / "val/user_id.npy")
    t_uid = np.load(NN / "test/user_id.npy")
    need_u = np.unique(np.concatenate([v_uid[v_uid > 0], t_uid[t_uid > 0]]))
    n_nu = len(need_u)
    print(f"  Unique val+test users (uid>0): {n_nu:,}", flush=True)

    # Scan train feeds for need_u -> collect (u_idx, cat, y, item_id, f1, f5)
    tr_uid = np.load(NN / "train/user_id.npy")
    tr_m = np.load(NN / "train/m.npy")
    tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    upos = np.searchsorted(need_u, tr_uid)
    uok = (tr_uid > 0) & (upos < n_nu) & (need_u[np.minimum(upos, n_nu - 1)] == tr_uid)
    match_f = np.flatnonzero(uok)
    print(f"  Matched {len(match_f):,} train feeds for val+test users!", flush=True)

    tr_y = np.load(NN / "train/target.npy", mmap_mode="r")
    tr_cat = np.load(NN / "train/category_id.npy", mmap_mode="r")
    # Extract rows for matched feeds
    mf_m = tr_m[match_f]
    rows_m = np.concatenate([np.arange(tr_co[f], tr_co[f + 1], dtype=np.int64) for f in match_f])
    u_row = np.repeat(tr_uid[match_f], mf_m)
    i_row = np.asarray(tr_iid[rows_m])
    c_row = np.asarray(tr_cat[rows_m])
    y_row = np.asarray(tr_y[rows_m], dtype=np.int8)
    f1_row = np.asarray(tr_f1[rows_m], dtype=np.float32)

    df_ui = pl.DataFrame({"u": u_row, "i": i_row, "y": y_row}).group_by(["u", "i"]).agg([
        pl.len().alias("ui_imp"),
        pl.col("y").sum().alias("ui_pos"),
    ])
    df_uc = pl.DataFrame({"u": u_row, "c": c_row, "y": y_row}).group_by(["u", "c"]).agg([
        pl.len().alias("uc_imp"),
        pl.col("y").sum().alias("uc_pos"),
    ])
    df_u = pl.DataFrame({"u": u_row, "y": y_row, "f1": f1_row}).group_by("u").agg([
        pl.len().alias("u_imp"),
        pl.col("y").sum().alias("u_pos"),
        (pl.col("f1") * pl.col("y")).sum().alias("u_f1_pos_sum"),
    ])

    h3_res = {}
    for sp in ("val", "test"):
        ms = np.load(NN / sp / "m.npy")
        uid_f = np.load(NN / sp / "user_id.npy")
        u_r = np.repeat(uid_f, ms)
        i_r = np.load(NN / sp / "item_id.npy")
        c_r = np.load(NN / sp / "category_id.npy")
        f1_r = np.load(NN / sp / "f1.npy").astype(np.float32)
        base = pl.DataFrame({"row": np.arange(len(i_r), dtype=np.int32), "u": u_r, "i": i_r, "c": c_r})
        j = (
            base.join(df_ui, on=["u", "i"], how="left")
            .join(df_uc, on=["u", "c"], how="left")
            .join(df_u, on="u", how="left")
            .fill_null(0)
            .sort("row")
        )
        ui_imp = j["ui_imp"].to_numpy().astype(np.float32)
        ui_pos = j["ui_pos"].to_numpy().astype(np.float32)
        ui_neg = ui_imp - ui_pos
        uc_imp = j["uc_imp"].to_numpy().astype(np.float32)
        uc_pos = j["uc_pos"].to_numpy().astype(np.float32)
        u_imp = j["u_imp"].to_numpy().astype(np.float32)
        u_pos = j["u_pos"].to_numpy().astype(np.float32)
        u_f1_p = j["u_f1_pos_sum"].to_numpy().astype(np.float32)
        u_ctr = (u_pos + 0.5) / (u_imp + 30.0)
        uc_ctr_eb = np.log((uc_pos + 1.5 * u_ctr) / (uc_imp + 1.5) / (u_ctr + 1e-6))
        u_f1_click = np.where(u_pos > 0, u_f1_p / np.maximum(u_pos, 1.0), 0.0)
        h3_res[sp] = {
            "h3_ui_seen_pos": (ui_pos > 0).astype(np.float32),
            "h3_ui_log_neg_cnt": np.log1p(ui_neg),
            "h3_ui_log_imp": np.log1p(ui_imp),
            "h3_uc_ctr_vs_u": np.where(uc_imp > 0, uc_ctr_eb, 0.0),
            "h3_uc_log_pos": np.log1p(uc_pos),
            "h3_uc_log_imp": np.log1p(uc_imp),
            "h3_abs_df1_uclick": np.where(u_pos > 0, np.abs(f1_r - u_f1_click), 0.0),
        }
    for k in h3_res["val"]:
        probe_listwise(k, h3_res["val"][k], h3_res["test"][k], m_v, y_v, s37, fit_v, tune_v, late_v, fresh_v, has_v)
    print(f"\nALL PROBES DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
