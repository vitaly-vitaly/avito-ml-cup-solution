"""Build Global Signals v4 (100% zero-drift val/test feature bank):
  - H1: Strictly LOO Same-Split Exposure & Other-User History Signals (rate-normalized to val density -> exact val/test parity!)
  - H2: History-Item (f1, f2, f3, f5) Attribute Lookup (train + static same-split f1..f3 for fresh history items -> ~65% coverage!)
        including recency-weighted user profile, same-category profile, high-intent tx profile, AND min|cand_f1 - hist_f1|!
  - H3: Exact (user_id, item_id) train click/ignore counts + (user_id, category_id) train impression/click history
        + user's train-CLICKED (f1, f2, f3) preference distance!
  - H5: Centered Same-Split LOO Audience User-Embedding Cosine!

Saves runs/v042/global_signals_v4/{val,test}_signals_v4.npy + feature_names.json!
"""

import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from tools.make_sub3 import zscore
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
OUT = Path("runs/v042/global_signals_v4")


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Part 1: Build static/train (f1, f2, f3, f5) lookup for all val+test history items!
    # =========================================================================
    v_hi = np.load(NN / "val/history__item_id.npy")
    t_hi = np.load(NN / "test/history__item_id.npy")
    need_hi = np.unique(np.concatenate([v_hi[v_hi > 0], t_hi[t_hi > 0]]))
    n_need = len(need_hi)
    print(f"Unique val+test history items: {n_need:,}", flush=True)

    f_sum = np.zeros((n_need, 4), np.float64)
    f_cnt = np.zeros(n_need, np.int32)
    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_f1 = np.load(NN / "train/f1.npy", mmap_mode="r")
    tr_f2 = np.load(NN / "train/f2.npy", mmap_mode="r")
    tr_f3 = np.load(NN / "train/f3.npy", mmap_mode="r")
    tr_f5 = np.load(NN / "train/f5.npy", mmap_mode="r")
    N_tr = len(tr_iid)
    CH = 12_000_000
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

    found_tr = f_cnt > 0
    f_mean_tr = np.zeros((n_need, 4), np.float32)
    f_mean_tr[found_tr] = (f_sum[found_tr] / f_cnt[found_tr, None]).astype(np.float32)
    print(f"  Train lookup hit rate: {found_tr.mean():.3f} in {time.time()-t0:.1f}s", flush=True)

    # =========================================================================
    # Part 2: Exact train (user_id, item_id) & (user_id, cat) & user clicked f1..f3!
    # =========================================================================
    v_uid = np.load(NN / "val/user_id.npy")
    t_uid = np.load(NN / "test/user_id.npy")
    need_u = np.unique(np.concatenate([v_uid[v_uid > 0], t_uid[t_uid > 0]]))
    n_nu = len(need_u)

    tr_uid = np.load(NN / "train/user_id.npy")
    tr_m = np.load(NN / "train/m.npy")
    tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    upos = np.searchsorted(need_u, tr_uid)
    uok = (tr_uid > 0) & (upos < n_nu) & (need_u[np.minimum(upos, n_nu - 1)] == tr_uid)
    match_f = np.flatnonzero(uok)
    mf_m = tr_m[match_f]
    rows_m = np.concatenate([np.arange(tr_co[f], tr_co[f + 1], dtype=np.int64) for f in match_f])
    u_row = np.repeat(tr_uid[match_f], mf_m)
    i_row = np.asarray(tr_iid[rows_m])
    c_row = np.asarray(np.load(NN / "train/category_id.npy", mmap_mode="r")[rows_m])
    y_row = np.asarray(np.load(NN / "train/target.npy", mmap_mode="r")[rows_m], dtype=np.int8)
    f1_row = np.asarray(tr_f1[rows_m], dtype=np.float32)
    f2_row = np.asarray(tr_f2[rows_m], dtype=np.float32)
    f3_row = np.asarray(tr_f3[rows_m], dtype=np.float32)

    df_ui = pl.DataFrame({"u": u_row, "i": i_row, "y": y_row}).group_by(["u", "i"]).agg([
        pl.len().alias("ui_imp"), pl.col("y").sum().alias("ui_pos"),
    ])
    df_uc = pl.DataFrame({"u": u_row, "c": c_row, "y": y_row}).group_by(["u", "c"]).agg([
        pl.len().alias("uc_imp"), pl.col("y").sum().alias("uc_pos"),
    ])
    df_u = pl.DataFrame({"u": u_row, "y": y_row, "f1": f1_row, "f2": f2_row, "f3": f3_row}).group_by("u").agg([
        pl.len().alias("u_imp"), pl.col("y").sum().alias("u_pos"),
        (pl.col("f1") * pl.col("y")).sum().alias("u_f1p"),
        (pl.col("f2") * pl.col("y")).sum().alias("u_f2p"),
        (pl.col("f3") * pl.col("y")).sum().alias("u_f3p"),
    ])
    print(f"  Built train user-item/cat/click tables in {time.time()-t0:.1f}s", flush=True)

    # =========================================================================
    # Part 3: Extract all v4 features cleanly per split (val & test)!
    # =========================================================================
    feat_names = [
        # H1: Same-split LOO exposure & other-user history (rate-normalized!)
        "v4_h1_log_c_imp_rate", "v4_h1_log_h_nf_rate", "v4_h1_log_h_tx_rate",
        "v4_h1_h_over_imp", "v4_h1_tx_over_imp",
        # H5: Same-split LOO user-emb audience cosine (raw + centered within loo_n>=1)
        "v4_h5_cos_loo_imp_u", "v4_h5_cos_loo_imp_centered", "v4_h5_cos_loo_hist_u",
        # H2: History-item (f1, f2, f3, f5) attribute matching (train + static same-split lookup!)
        "v4_h2_abs_df1_u", "v4_h2_signed_df1_u", "v4_h2_abs_df1_ucat", "v4_h2_signed_df1_ucat",
        "v4_h2_abs_df2_ucat", "v4_h2_signed_df2_ucat", "v4_h2_abs_df3_ucat", "v4_h2_abs_df5_u",
        "v4_h2_signed_df5_ucat", "v4_h2_abs_df1_tx", "v4_h2_min_df1_ucat",
        # H3: Exact (user, item), (user, cat), & user train-clicked (f1, f2, f3) preference!
        "v4_h3_ui_seen_pos", "v4_h3_ui_log_neg", "v4_h3_ui_log_imp",
        "v4_h3_uc_log_imp", "v4_h3_uc_log_pos",
        "v4_h3_abs_df1_uclick", "v4_h3_signed_df1_uclick", "v4_h3_abs_df2_uclick", "v4_h3_abs_df3_uclick",
    ]
    out_mats = {}

    for sp in ("val", "test"):
        ms = np.load(NN / sp / "m.npy")
        hs = np.load(NN / sp / "h.npy")
        ts = np.load(NN / sp / "timestamp.npy").astype(np.int64)
        uid = np.load(NN / sp / "user_id.npy")
        iid = np.load(NN / sp / "item_id.npy")
        ccat = np.load(NN / sp / "category_id.npy")
        hiid = np.load(NN / sp / "history__item_id.npy")
        hcat = np.load(NN / sp / "history__category_id.npy")
        htype = np.load(NN / sp / "history__event_type.npy")
        cf = [np.load(NN / sp / f"{c}.npy").astype(np.float32) for c in ("f1", "f2", "f3", "f5")]
        uemb = np.load(NN / sp / "user_embedding.npy").astype(np.float32)
        uemb_n = uemb / (np.linalg.norm(uemb, axis=1, keepdims=True) + 1e-9)

        n_f = len(ms)
        n_c = len(iid)
        rate_scale = n_f / 14225.0
        c_f = np.repeat(np.arange(n_f, dtype=np.int32), ms)
        h_f = np.repeat(np.arange(n_f, dtype=np.int32), hs)
        ho = np.r_[0, np.cumsum(hs)]

        # --- H1 & H5 ---
        df_cb = pl.DataFrame({"row": np.arange(n_c, dtype=np.int32), "i": iid, "f": c_f})
        imp_agg = df_cb.group_by("i").agg(pl.len().alias("c_cnt"))
        c_cnt_loo = np.maximum(df_cb.join(imp_agg, on="i", how="left").sort("row")["c_cnt"].to_numpy() - 1, 0).astype(np.float32)

        df_h = pl.DataFrame({"i": hiid, "hf": h_f, "ht": htype}).filter(pl.col("i") > 0)
        df_hf = df_h.group_by(["i", "hf"]).agg((pl.col("ht") != 1).max().alias("has_tx"))
        h_agg = df_hf.group_by("i").agg([pl.len().alias("h_nf"), pl.col("has_tx").sum().alias("h_tx")])
        self_h = df_cb.join(df_hf, left_on=["i", "f"], right_on=["i", "hf"], how="inner")
        sh_nf = np.zeros(n_c, np.float32); sh_tx = np.zeros(n_c, np.float32)
        sh_nf[self_h["row"].to_numpy()] = 1.0
        sh_tx[self_h["row"].to_numpy()] = self_h["has_tx"].to_numpy().astype(np.float32)
        jh = df_cb.select(["row", "i"]).join(h_agg, on="i", how="left").fill_null(0).sort("row")
        h_nf_loo = np.maximum(jh["h_nf"].to_numpy().astype(np.float32) - sh_nf, 0.0)
        h_tx_loo = np.maximum(jh["h_tx"].to_numpy().astype(np.float32) - sh_tx, 0.0)

        uniq_i, inv_i = np.unique(iid, return_inverse=True)
        n_ui = len(uniq_i)
        u_sum = np.zeros((n_ui, 128), np.float32)
        u_cnt = np.bincount(inv_i, minlength=n_ui).astype(np.float32)
        for k in range(0, n_c, 500_000):
            sl = slice(k, k + 500_000)
            np.add.at(u_sum, inv_i[sl], uemb_n[c_f[sl]])
        u_cur = uemb_n[c_f]
        loo_sum = u_sum[inv_i] - u_cur
        loo_n = np.maximum(u_cnt[inv_i] - 1.0, 0.0)
        cos_loo_imp = np.where(loo_n >= 1.0, (u_cur * loo_sum).sum(1) / (np.linalg.norm(loo_sum, axis=1) + 1e-6), 0.0).astype(np.float32)
        cos_loo_imp_mean = float(cos_loo_imp[loo_n >= 1.0].mean()) if (loo_n >= 1.0).any() else 0.5
        cos_loo_imp_cent = np.where(loo_n >= 1.0, cos_loo_imp - cos_loo_imp_mean, 0.0).astype(np.float32)

        hi_arr, hf_arr = df_hf["i"].to_numpy(), df_hf["hf"].to_numpy()
        p_uh = np.searchsorted(uniq_i, hi_arr)
        ok_uh = (p_uh < n_ui) & (uniq_i[np.minimum(p_uh, n_ui - 1)] == hi_arr)
        uh_sum = np.zeros((n_ui, 128), np.float32)
        uh_cnt = np.bincount(p_uh[ok_uh], minlength=n_ui).astype(np.float32)
        for k in range(0, int(ok_uh.sum()), 500_000):
            sl = slice(k, k + 500_000)
            np.add.at(uh_sum, p_uh[ok_uh][sl], uemb_n[hf_arr[ok_uh][sl]])
        uh_loo_sum = uh_sum[inv_i] - np.where(sh_nf[:, None] > 0, u_cur, 0.0)
        uh_loo_n = np.maximum(uh_cnt[inv_i] - sh_nf, 0.0)
        cos_loo_hist = np.where(uh_loo_n >= 1.0, (u_cur * uh_loo_sum).sum(1) / (np.linalg.norm(uh_loo_sum, axis=1) + 1e-6), 0.0).astype(np.float32)

        # --- H2 (augment train lookup with same-split static f1..f3 for fresh history items!) ---
        f_mean = f_mean_tr.copy()
        found = found_tr.copy()
        sp_pos = np.searchsorted(need_hi, iid)
        sp_ok = (sp_pos < n_need) & (need_hi[np.minimum(sp_pos, n_need - 1)] == iid) & (~found[np.minimum(sp_pos, n_need - 1)])
        if sp_ok.any():
            p_sp = sp_pos[sp_ok]
            # Fill static attributes f1..f3 + initial f5 for fresh items not in train
            f_mean[p_sp, 0] = cf[0][sp_ok]
            f_mean[p_sp, 1] = cf[1][sp_ok]
            f_mean[p_sp, 2] = cf[2][sp_ok]
            f_mean[p_sp, 3] = cf[3][sp_ok]
            found[p_sp] = True

        pos_h = np.searchsorted(need_hi, hiid)
        ok_h = (hiid > 0) & (pos_h < n_need) & (need_hi[np.minimum(pos_h, n_need - 1)] == hiid)
        ok_f = np.zeros(len(hiid), bool)
        ok_f[ok_h] = found[pos_h[ok_h]]
        hf_val = np.zeros((len(hiid), 4), np.float32)
        hf_val[ok_f] = f_mean[pos_h[ok_f]]

        h_rank = np.arange(len(hiid), dtype=np.int32) - np.repeat(ho[:-1], hs)
        w_rec = np.where(ok_f, np.power(0.92, np.minimum(h_rank, 100)).astype(np.float32), 0.0)
        w_tx = np.where(ok_f & (htype != 1), np.power(0.95, np.minimum(h_rank, 100)).astype(np.float32), 0.0)

        u_w = np.bincount(h_f, weights=w_rec, minlength=n_f)
        u_f = np.stack([np.bincount(h_f, weights=w_rec * hf_val[:, k], minlength=n_f) / (u_w + 1e-6) for k in range(4)], axis=1)
        u_has = u_w[c_f] > 1e-5
        utx_w = np.bincount(h_f, weights=w_tx, minlength=n_f)
        utx_f1 = np.bincount(h_f, weights=w_tx * hf_val[:, 0], minlength=n_f) / (utx_w + 1e-6)
        utx_has = utx_w[c_f] > 1e-5

        h_key = h_f.astype(np.int64) * 64 + hcat.astype(np.int64)
        c_key = c_f.astype(np.int64) * 64 + ccat.astype(np.int64)
        df_uc_h = pl.DataFrame({
            "k": h_key[ok_f], "w": w_rec[ok_f],
            "f1": hf_val[ok_f, 0],
            "wf1": (w_rec * hf_val[:, 0])[ok_f], "wf2": (w_rec * hf_val[:, 1])[ok_f],
            "wf3": (w_rec * hf_val[:, 2])[ok_f], "wf5": (w_rec * hf_val[:, 3])[ok_f],
        }).group_by("k").agg([
            pl.col("w").sum().alias("sw"),
            pl.col("wf1").sum().alias("sf1"), pl.col("wf2").sum().alias("sf2"),
            pl.col("wf3").sum().alias("sf3"), pl.col("wf5").sum().alias("sf5"),
            pl.col("f1").min().alias("min_f1"), pl.col("f1").max().alias("max_f1"),
        ])
        jc = pl.DataFrame({"row": np.arange(n_c, dtype=np.int32), "k": c_key}).join(df_uc_h, on="k", how="left").fill_null(0.0).sort("row")
        uc_w = jc["sw"].to_numpy()
        uc_ok = uc_w > 1e-5
        uc_f1 = np.where(uc_ok, jc["sf1"].to_numpy() / (uc_w + 1e-6), u_f[c_f, 0])
        uc_f2 = np.where(uc_ok, jc["sf2"].to_numpy() / (uc_w + 1e-6), u_f[c_f, 1])
        uc_f3 = np.where(uc_ok, jc["sf3"].to_numpy() / (uc_w + 1e-6), u_f[c_f, 2])
        uc_f5 = np.where(uc_ok, jc["sf5"].to_numpy() / (uc_w + 1e-6), u_f[c_f, 3])
        # Distance outside [min_f1, max_f1] range of user's same-cat history!
        uc_f1_lo = jc["min_f1"].to_numpy()
        uc_f1_hi = jc["max_f1"].to_numpy()
        uc_f1_out_range = np.where(uc_ok, np.maximum(0.0, np.maximum(uc_f1_lo - cf[0], cf[0] - uc_f1_hi)), 0.0)

        # --- H3 ---
        u_r = np.repeat(uid, ms)
        base3 = pl.DataFrame({"row": np.arange(n_c, dtype=np.int32), "u": u_r, "i": iid, "c": ccat})
        j3 = base3.join(df_ui, on=["u", "i"], how="left").join(df_uc, on=["u", "c"], how="left").join(df_u, on="u", how="left").fill_null(0).sort("row")
        ui_imp = j3["ui_imp"].to_numpy().astype(np.float32)
        ui_pos = j3["ui_pos"].to_numpy().astype(np.float32)
        ui_neg = np.maximum(ui_imp - ui_pos, 0.0)
        uc_imp = j3["uc_imp"].to_numpy().astype(np.float32)
        uc_pos = j3["uc_pos"].to_numpy().astype(np.float32)
        u_pos = j3["u_pos"].to_numpy().astype(np.float32)
        up_ok = u_pos > 0
        u_f1c = np.where(up_ok, j3["u_f1p"].to_numpy() / np.maximum(u_pos, 1.0), 0.0)
        u_f2c = np.where(up_ok, j3["u_f2p"].to_numpy() / np.maximum(u_pos, 1.0), 0.0)
        u_f3c = np.where(up_ok, j3["u_f3p"].to_numpy() / np.maximum(u_pos, 1.0), 0.0)

        mat = np.column_stack([
            np.log1p(c_cnt_loo / rate_scale),
            np.log1p(h_nf_loo / rate_scale),
            np.log1p(h_tx_loo / rate_scale),
            np.log((h_nf_loo + 0.25 * rate_scale) / (c_cnt_loo + 1.0 * rate_scale)),
            np.log((h_tx_loo + 0.15 * rate_scale) / (c_cnt_loo + 1.0 * rate_scale)),
            cos_loo_imp, cos_loo_imp_cent, cos_loo_hist,
            np.where(u_has, np.abs(cf[0] - u_f[c_f, 0]), 0.0),
            np.where(u_has, cf[0] - u_f[c_f, 0], 0.0),
            np.where(uc_ok, np.abs(cf[0] - uc_f1), 0.0),
            np.where(uc_ok, cf[0] - uc_f1, 0.0),
            np.where(uc_ok, np.abs(cf[1] - uc_f2), 0.0),
            np.where(uc_ok, cf[1] - uc_f2, 0.0),
            np.where(uc_ok, np.abs(cf[2] - uc_f3), 0.0),
            np.where(u_has, np.abs(cf[3] - u_f[c_f, 3]), 0.0),
            np.where(uc_ok, cf[3] - uc_f5, 0.0),
            np.where(utx_has, np.abs(cf[0] - utx_f1[c_f]), 0.0),
            uc_f1_out_range,
            (ui_pos > 0).astype(np.float32),
            np.log1p(ui_neg),
            np.log1p(ui_imp),
            np.log1p(uc_imp),
            np.log1p(uc_pos),
            np.where(up_ok, np.abs(cf[0] - u_f1c), 0.0),
            np.where(up_ok, cf[0] - u_f1c, 0.0),
            np.where(up_ok, np.abs(cf[1] - u_f2c), 0.0),
            np.where(up_ok, np.abs(cf[2] - u_f3c), 0.0),
        ]).astype(np.float32)
        assert mat.shape[1] == len(feat_names)
        out_mats[sp] = mat
        np.save(OUT / f"{sp}_signals_v4.npy", mat)
        print(f"  Saved {sp}_signals_v4.npy {mat.shape} (hist cov={ok_f.mean():.3f}) in {time.time()-t0:.1f}s", flush=True)

    (OUT / "feature_names.json").write_text(json.dumps(feat_names, indent=2))
    print(f"Global Signals v4 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
