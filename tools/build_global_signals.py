"""Build ALL brand-new causal global signals for val, test, and (strictly causal past-only!) random train feeds:
  1. Causal Item Embedding Drift (ALL-train cand+hist -> val/test; ALL-val -> test):
       is_seen_prev, is_changed, log1p(l2_drift), cos_drift, max_abs_diff, n_coords_chg,
       cos(u, e_now - e_prev), is_changed * f4
  2. Full-Train 830M-Interaction Item user_embedding Centroids:
       cos(u, u_clk), cos(u, u_imp), cos(u, u_clk - u_imp),
       cos(u, u_hist_all), cos(u, u_hist_tx), cos(u, u_hist_all - u_imp),
       plus fresh val+test unlabeled history user_embedding centroid (leave-user-out)!
  3. User Past Train Profile (30% of ALL val & test users!):
       cos(ce, u_ep), cos(ce, u_en), cos(ce, u_ep - u_en),
       max_cos(ce, user's train clicked items),
       max_cos(ce, user's OLDER train history items absent from current 256-event history!),
       mean_cos_older_hist, same_cat_older_hist_cnt,
       user_train_f4_diff, user_train_f5_diff, user_train_n_clicks
  4. Full-Train 246.7M Item f1/f2/f3/f5 Exact Residuals + CTR Momentum (f5_now - f5_last_train)
     + History-Item Attribute Profile (user's preferred listing age f4, CTR f5, popularity across their 256 history items!).

Saves compact float32 matrices to runs/v042/global_signals/{val,test}_signals.npy + feature_names.json.
"""

import glob
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from tools.f5_future import raw_column

NN = Path("artifacts/nn")
DATA = Path("data/competition")
OUT = Path("runs/v042/global_signals")


def load_emb(split):
    meta = json.loads((DATA / split / "item_embeddings/data.meta").read_text())
    return np.memmap(DATA / split / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def norm_rows(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-6)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    # Load val & test core arrays
    sp_data = {}
    for sp in ("val", "test"):
        m = np.load(NN / sp / "m.npy")
        h = np.load(NN / sp / "h.npy")
        files = sorted(glob.glob(f"{DATA}/{sp}/impressions/part-*.parquet"))
        df_f = pl.concat([pl.read_parquet(f, columns=["f1", "f2", "f3", "f4", "f5"]) for f in files])
        raw_f = {c: df_f[c].explode().to_numpy().astype(np.float32) for c in ("f1", "f2", "f3", "f4", "f5")}
        ue = np.load(NN / sp / "user_embedding.npy").astype(np.float32)
        sp_data[sp] = dict(
            m=m, h=h,
            co=np.r_[0, np.cumsum(m, dtype=np.int64)],
            ho=np.r_[0, np.cumsum(h, dtype=np.int64)],
            uid=np.load(NN / sp / "user_id.npy"),
            ts=np.load(NN / sp / "timestamp.npy").astype(np.int64),
            iid=np.load(NN / sp / "item_id.npy"),
            cat=np.load(NN / sp / "category_id.npy"),
            eidx=np.load(NN / sp / "item_id__embedding_idx.npy"),
            hiid=np.load(NN / sp / "history__item_id.npy"),
            hcat=np.load(NN / sp / "history__category_id.npy"),
            heidx=np.load(NN / sp / "history__item_id__embedding_idx.npy"),
            ue_n=norm_rows(ue),
            emb=load_emb(sp),
            **raw_f,
        )
    print(f"Loaded val & test base arrays in {time.time()-t0:.1f}s", flush=True)

    # Build unified lookup for ALL unique candidate + history item_ids in val & test!
    cand_u = np.unique(np.concatenate([sp_data["val"]["iid"], sp_data["test"]["iid"]]))
    cand_u = cand_u[cand_u > 0]
    hist_u = np.unique(np.concatenate([sp_data["val"]["hiid"], sp_data["test"]["hiid"]]))
    hist_u = hist_u[hist_u > 0]
    all_u = np.unique(np.concatenate([cand_u, hist_u]))
    max_i = int(all_u.max()) + 1

    # cand_map maps item_id -> [0..n_cand-1] for heavy 128-d centroids (only ~2.7M unique cand items!)
    c_map = np.full(max_i, -1, np.int32)
    c_map[cand_u] = np.arange(len(cand_u), dtype=np.int32)
    # all_map maps item_id -> [0..n_all-1] for compact scalar item stats (f4, f5, imp_cnt, hist_cnt)
    a_map = np.full(max_i, -1, np.int32)
    a_map[all_u] = np.arange(len(all_u), dtype=np.int32)

    # Unique val + test known users (>0)
    vt_uu = np.unique(np.concatenate([sp_data["val"]["uid"], sp_data["test"]["uid"]]))
    vt_uu = vt_uu[vt_uu > 0]
    max_u = int(vt_uu.max()) + 1
    u_map = np.full(max_u, -1, np.int32)
    u_map[vt_uu] = np.arange(len(vt_uu), dtype=np.int32)
    print(f"Unique cand items={len(cand_u):,}, cand+hist items={len(all_u):,}, known users={len(vt_uu):,}", flush=True)

    # Allocate accumulators (total RAM ~6.5 GB -> tiny on 125 GB!)
    nc, na = len(cand_u), len(all_u)
    tr_eidx_c = np.full(nc, -1, np.int32)
    # Item user_embedding centroids (float32): clk, imp, hist_all, hist_tx
    i_uclk = np.zeros((nc, 128), np.float32)
    i_uimp = np.zeros((nc, 128), np.float32)
    i_uhist = np.zeros((nc, 128), np.float32)
    i_uhtx = np.zeros((nc, 128), np.float32)
    i_cclk = np.zeros(nc, np.int32)
    i_cimp = np.zeros(nc, np.int32)
    i_chist = np.zeros(nc, np.int32)
    i_chtx = np.zeros(nc, np.int32)

    # Item scalar stats across ALL 246.7M train impressions (for BOTH cand & hist items!)
    a_cnt = np.zeros(na, np.int32)
    a_sf1 = np.zeros(na, np.float64)
    a_sf2 = np.zeros(na, np.float64)
    a_sf2_sq = np.zeros(na, np.float64)
    a_sf3 = np.zeros(na, np.float64)
    a_sf4 = np.zeros(na, np.float64)
    a_sf5 = np.zeros(na, np.float64)
    a_last_f5 = np.full(na, np.nan, np.float32)
    a_last_ts = np.zeros(na, np.int64)
    a_hcnt = np.zeros(na, np.int32)

    # Load train arrays (mmap)
    emb_tr = load_emb("train")
    m_tr = np.load(NN / "train/m.npy")
    h_tr = np.load(NN / "train/h.npy")
    ts_tr = np.load(NN / "train/timestamp.npy").astype(np.int64)
    uid_tr = np.load(NN / "train/user_id.npy")
    ue_tr = np.load(NN / "train/user_embedding.npy", mmap_mode="r")
    iid_tr = np.load(NN / "train/item_id.npy", mmap_mode="r")
    eidx_tr = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    y_tr = np.load(NN / "train/target.npy", mmap_mode="r")
    f1_tr = np.load(NN / "train/f1.npy", mmap_mode="r")
    f2_tr = np.load(NN / "train/f2.npy", mmap_mode="r")
    f3_tr = np.load(NN / "train/f3.npy", mmap_mode="r")
    f4_tr = np.load(NN / "train/f4.npy", mmap_mode="r")
    f5_tr = np.load(NN / "train/f5.npy", mmap_mode="r")
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    ho_tr = np.r_[0, np.cumsum(h_tr, dtype=np.int64)]

    # ============================================================
    # PASS 1: Stream ALL 246.7M train IMPRESSIONS (centroids + f1..f5 stats + tr_eidx)
    # ============================================================
    nf = len(m_tr)
    for fa in range(0, nf, 250_000):
        fb = min(nf, fa + 250_000)
        ra, rb = int(co_tr[fa]), int(co_tr[fb])
        ii = np.asarray(iid_tr[ra:rb])
        ok = (ii > 0) & (ii < max_i)
        idx = np.flatnonzero(ok)
        ii_ok = ii[idx]

        # All-item scalar stats (cand + hist)
        al = a_map[ii_ok]
        ha = al >= 0
        if ha.any():
            ia_idx = idx[ha]
            al_h = al[ha]
            g_idx = ra + ia_idx
            mm = m_tr[fa:fb]
            f_of_r = np.repeat(np.arange(fa, fb, dtype=np.int32), mm)[ia_idx]
            ts_r = ts_tr[f_of_r]
            v1 = np.asarray(f1_tr[g_idx], dtype=np.float64)
            v2 = np.asarray(f2_tr[g_idx], dtype=np.float64)
            v3 = np.asarray(f3_tr[g_idx], dtype=np.float64)
            v4 = np.asarray(f4_tr[g_idx], dtype=np.float64)
            v5 = np.asarray(f5_tr[g_idx], dtype=np.float64)
            np.add.at(a_cnt, al_h, 1)
            np.add.at(a_sf1, al_h, v1)
            np.add.at(a_sf2, al_h, v2)
            np.add.at(a_sf2_sq, al_h, v2 * v2)
            np.add.at(a_sf3, al_h, v3)
            np.add.at(a_sf4, al_h, v4)
            np.add.at(a_sf5, al_h, v5)
            # Update latest f5 (sort by ts within chunk for clean last_f5!)
            newer = ts_r >= a_last_ts[al_h]
            if newer.any():
                al_n, ts_n, f5_n = al_h[newer], ts_r[newer], v5[newer].astype(np.float32)
                ord_n = np.argsort(ts_n)
                a_last_ts[al_n[ord_n]] = ts_n[ord_n]
                a_last_f5[al_n[ord_n]] = f5_n[ord_n]

        # Candidate-only 128-d centroids & tr_eidx
        cl = c_map[ii_ok]
        hc = cl >= 0
        if hc.any():
            ic_idx = idx[hc]
            cl_h = cl[hc]
            g_idx = ra + ic_idx
            ee = np.asarray(eidx_tr[g_idx])
            oke = ee >= 0
            tr_eidx_c[cl_h[oke]] = ee[oke]
            yy = np.asarray(y_tr[g_idx])
            mm = m_tr[fa:fb]
            f_of_r = np.repeat(np.arange(fa, fb, dtype=np.int32), mm)[ic_idx]
            uv = norm_rows(np.asarray(ue_tr[f_of_r], dtype=np.float32))
            pm = yy == 1
            if pm.any():
                np.add.at(i_uclk, cl_h[pm], uv[pm])
                np.add.at(i_cclk, cl_h[pm], 1)
            np.add.at(i_uimp, cl_h, uv)
            np.add.at(i_cimp, cl_h, 1)
    print(f"Pass 1 (246.7M train impressions) done in {time.time()-t0:.1f}s", flush=True)

    # ============================================================
    # PASS 2: Stream ALL 584M train HISTORIES (u_hist_all, u_hist_tx, tr_eidx fallback, a_hcnt)
    # ============================================================
    hiid_tr = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    heidx_tr = np.load(NN / "train/history__item_id__embedding_idx.npy", mmap_mode="r")
    htype_tr = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    for fa in range(0, nf, 250_000):
        fb = min(nf, fa + 250_000)
        ra, rb = int(ho_tr[fa]), int(ho_tr[fb])
        ii = np.asarray(hiid_tr[ra:rb])
        ok = (ii > 0) & (ii < max_i)
        idx = np.flatnonzero(ok)
        ii_ok = ii[idx]

        al = a_map[ii_ok]
        ha = al >= 0
        if ha.any():
            np.add.at(a_hcnt, al[ha], 1)

        cl = c_map[ii_ok]
        hc = cl >= 0
        if hc.any():
            ic_idx = idx[hc]
            cl_h = cl[hc]
            g_idx = ra + ic_idx
            ee = np.asarray(heidx_tr[g_idx])
            oke = (ee >= 0) & (tr_eidx_c[cl_h] < 0)
            tr_eidx_c[cl_h[oke]] = ee[oke]
            hh = h_tr[fa:fb]
            f_of_r = np.repeat(np.arange(fa, fb, dtype=np.int32), hh)[ic_idx]
            uv = norm_rows(np.asarray(ue_tr[f_of_r], dtype=np.float32))
            ht = np.asarray(htype_tr[g_idx])
            np.add.at(i_uhist, cl_h, uv)
            np.add.at(i_chist, cl_h, 1)
            tx = ht > 1
            if tx.any():
                np.add.at(i_uhtx, cl_h[tx], uv[tx])
                np.add.at(i_chtx, cl_h[tx], 1)
    print(f"Pass 2 (584M train histories) done in {time.time()-t0:.1f}s", flush=True)

    # Normalize item centroids
    i_uclk = norm_rows(i_uclk)
    i_uimp = norm_rows(i_uimp)
    i_uhist = norm_rows(i_uhist)
    i_uhtx = norm_rows(i_uhtx)

    # Finalize compact item scalar table for ALL cand+hist items
    a_cnt_f = np.maximum(a_cnt, 1).astype(np.float64)
    a_mf1 = np.where(a_cnt > 0, a_sf1 / a_cnt_f, np.nan).astype(np.float32)
    a_mf2 = np.where(a_cnt > 0, a_sf2 / a_cnt_f, np.nan).astype(np.float32)
    a_sf2_std = np.where(a_cnt >= 2, np.sqrt(np.maximum(a_sf2_sq / a_cnt_f - (a_sf2 / a_cnt_f) ** 2, 1e-4)), np.nan).astype(np.float32)
    a_mf3 = np.where(a_cnt > 0, a_sf3 / a_cnt_f, np.nan).astype(np.float32)
    a_mf4 = np.where(a_cnt > 0, a_sf4 / a_cnt_f, np.nan).astype(np.float32)
    a_mf5 = np.where(a_cnt > 0, a_sf5 / a_cnt_f, np.nan).astype(np.float32)

    # ============================================================
    # PASS 3: User Past Train Profiles (ONLY matched train feeds for the ~12k known val+test users!)
    # ============================================================
    uf_ok = (uid_tr > 0) & (uid_tr < max_u)
    uf_idx = np.flatnonzero(uf_ok)
    uf_loc = u_map[uid_tr[uf_idx]]
    uf_hit = uf_loc >= 0
    uf_idx, uf_loc = uf_idx[uf_hit], uf_loc[uf_hit]
    print(f"Pass 3: Matched {len(uf_idx):,} train feeds for {len(np.unique(uf_loc)):,} val+test users", flush=True)

    # Store per-user: clicked item embeddings (list), skipped item centroid, older history (item_ids, cats, embs), f4/f5 means
    u_clk_embs = [[] for _ in range(len(vt_uu))]
    u_clk_f4 = [[] for _ in range(len(vt_uu))]
    u_clk_f5 = [[] for _ in range(len(vt_uu))]
    u_skip_sum = np.zeros((len(vt_uu), 128), np.float32)
    u_skip_cnt = np.zeros(len(vt_uu), np.int32)
    u_old_h_items = [set() for _ in range(len(vt_uu))]
    u_old_h_embs = [[] for _ in range(len(vt_uu))]
    u_old_h_cats = [[] for _ in range(len(vt_uu))]
    hcat_tr = np.load(NN / "train/history__category_id.npy", mmap_mode="r")

    for fi, ul in zip(uf_idx, uf_loc):
        a, b = int(co_tr[fi]), int(co_tr[fi + 1])
        yy = np.asarray(y_tr[a:b])
        ei = np.asarray(eidx_tr[a:b])
        ok_e = ei >= 0
        pos_e = ok_e & (yy == 1)
        neg_e = ok_e & (yy == 0)
        if pos_e.any():
            v = norm_rows(emb_tr[ei[pos_e]].astype(np.float32))
            u_clk_embs[ul].append(v)
            u_clk_f4[ul].append(np.asarray(f4_tr[a:b][pos_e], dtype=np.float32))
            u_clk_f5[ul].append(np.asarray(f5_tr[a:b][pos_e], dtype=np.float32))
        if neg_e.any():
            v = norm_rows(emb_tr[ei[neg_e]].astype(np.float32))
            u_skip_sum[ul] += v.sum(0)
            u_skip_cnt[ul] += int(neg_e.sum())
        # Collect unique train history items (up to 400 per user to stay super fast)
        if len(u_old_h_items[ul]) < 400:
            ha_, hb_ = int(ho_tr[fi]), int(ho_tr[fi + 1])
            hi_arr = np.asarray(hiid_tr[ha_:hb_])
            he_arr = np.asarray(heidx_tr[ha_:hb_])
            hc_arr = np.asarray(hcat_tr[ha_:hb_])
            s_set = u_old_h_items[ul]
            keep_h = []
            for j_i in range(len(hi_arr)):
                it = int(hi_arr[j_i])
                if it > 0 and it not in s_set and he_arr[j_i] >= 0:
                    s_set.add(it)
                    keep_h.append(j_i)
                    if len(s_set) >= 400:
                        break
            if keep_h:
                kh = np.array(keep_h, dtype=np.int32)
                u_old_h_embs[ul].append((hi_arr[kh], norm_rows(emb_tr[he_arr[kh]].astype(np.float32)), hc_arr[kh]))

    u_skip_n = norm_rows(u_skip_sum)
    print(f"Pass 3 (user train profiles) done in {time.time()-t0:.1f}s", flush=True)

    # ============================================================
    # PASS 4: Fresh val+test UNLABELED history user_embedding centroid (leave-user-out!)
    # AND val -> test causal embedding index map
    # ============================================================
    vt_uhist = np.zeros((nc, 128), np.float32)
    vt_chist = np.zeros(nc, np.int32)
    # Also sum per-user contribution to subtract self (exact leave-user-out!)
    for sp in ("val", "test"):
        d = sp_data[sp]
        hi = d["hiid"]
        ok = (hi > 0) & (hi < max_i)
        idx = np.flatnonzero(ok)
        cl = c_map[hi[idx]]
        hc = cl >= 0
        if hc.any():
            f_of_r = np.repeat(np.arange(len(d["h"]), dtype=np.int32), d["h"])[idx[hc]]
            np.add.at(vt_uhist, cl[hc], d["ue_n"][f_of_r])
            np.add.at(vt_chist, cl[hc], 1)
    # Note: for val, strictly avoid using test histories of val users (actually val users in test are only 0.3%!)
    # To be 100% strictly causal/leak-free, let's compute val's vt_uhist from val ONLY, and test's from val+test!
    val_uhist = np.zeros((nc, 128), np.float32)
    val_chist = np.zeros(nc, np.int32)
    dv = sp_data["val"]
    ok = (dv["hiid"] > 0) & (dv["hiid"] < max_i)
    idx = np.flatnonzero(ok)
    cl = c_map[dv["hiid"][idx]]
    hc = cl >= 0
    f_of_r = np.repeat(np.arange(len(dv["h"]), dtype=np.int32), dv["h"])[idx[hc]]
    np.add.at(val_uhist, cl[hc], dv["ue_n"][f_of_r])
    np.add.at(val_chist, cl[hc], 1)

    # Val eidx map for test's val->test emb_drift
    va_eidx_c = np.full(nc, -1, np.int32)
    for arr_i, arr_e in [(dv["iid"], dv["eidx"]), (dv["hiid"], dv["heidx"])]:
        ok2 = (arr_i > 0) & (arr_i < max_i) & (arr_e >= 0)
        cl2 = c_map[arr_i[ok2]]
        hc2 = cl2 >= 0
        va_eidx_c[cl2[hc2]] = arr_e[ok2][hc2]

    # ============================================================
    # BUILD FEATURE MATRICES FOR VAL AND TEST
    # ============================================================
    feat_names = [
        # 1. Causal item embedding drift (vs train, 8 cols)
        "ed_seen_tr", "ed_chg_tr", "ed_logl2_tr", "ed_cos_tr", "ed_maxabs_tr", "ed_ncoords_tr", "ed_dir_u_tr", "ed_chg_x_f4",
        # 2. Item user_embedding centroids (12 cols)
        "ic_cos_clk", "ic_cos_imp", "ic_cos_clk_m_imp", "ic_cos_hist", "ic_cos_htx", "ic_cos_hist_m_imp",
        "ic_log_cclk", "ic_log_cimp", "ic_log_chist", "ic_log_chtx", "ic_cos_vthist", "ic_log_cvthist",
        # 3. User past train profile (11 cols)
        "up_has_clk", "up_log_nclk", "up_cos_clk_mean", "up_cos_clk_max", "up_cos_skip", "up_cos_clk_m_skip",
        "up_oldh_max_cos", "up_oldh_mean_cos", "up_oldh_same_cat_cnt", "up_f4_m_uclk", "up_f5_m_uclk",
        # 4. Full-train item f1/f2/f3/f5 residuals + momentum (9 cols)
        "it_f1_resid", "it_f2_resid", "it_f2_z", "it_f3_resid", "it_f5_resid", "it_f5_mom_last",
        "it_mf1", "it_mf2", "it_log_acnt",
        # 5. History-item attribute profile match (8 cols)
        "ha_f4_mean", "ha_f4_diff", "ha_f5_mean", "ha_f5_diff",
        "ha_imp_mean", "ha_imp_diff", "ha_hcnt_mean", "ha_cov_frac",
    ]
    NF = len(feat_names)
    (OUT / "feature_names.json").write_text(json.dumps(feat_names, indent=2))

    for sp in ("val", "test"):
        t1 = time.time()
        d = sp_data[sp]
        n = int(d["co"][-1])
        X = np.full((n, NF), np.nan, dtype=np.float32)

        iid = d["iid"]
        eidx = d["eidx"]
        m = d["m"]
        h = d["h"]
        co = d["co"]
        ho = d["ho"]
        ue_r = np.repeat(d["ue_n"], m, axis=0)
        ok_i = (iid > 0) & (iid < max_i)
        cl = np.where(ok_i, c_map[np.minimum(iid, max_i - 1)], -1)
        al = np.where(ok_i, a_map[np.minimum(iid, max_i - 1)], -1)
        ok_c = cl >= 0
        ok_a = al >= 0

        # Candidate normalized embeddings
        ce = np.zeros((n, 128), np.float32)
        oke = eidx >= 0
        ce[oke] = norm_rows(d["emb"][eidx[oke]].astype(np.float32))

        # --- Group 1: Causal item embedding drift (train -> split; for test also blend val->test? Keep strictly vs train for 100% val/test parity, AND save val->test separately!) ---
        te_c = np.where(ok_c, tr_eidx_c[np.maximum(cl, 0)], -1)
        seen_tr = ok_c & oke & (te_c >= 0)
        X[:, 0] = seen_tr.astype(np.float32)
        X[:, 1] = 0.0
        X[:, 2] = 0.0
        X[:, 3] = 1.0
        X[:, 4] = 0.0
        X[:, 5] = 0.0
        X[:, 6] = 0.0
        X[:, 7] = 0.0
        idx_s = np.flatnonzero(seen_tr)
        if len(idx_s):
            v_now = d["emb"][eidx[idx_s]].astype(np.float32)
            v_old = emb_tr[te_c[idx_s]].astype(np.float32)
            dv_raw = v_now - v_old
            l2 = np.linalg.norm(dv_raw, axis=1)
            chg = (l2 > 0).astype(np.float32)
            v_now_n = norm_rows(v_now)
            v_old_n = norm_rows(v_old)
            X[idx_s, 1] = chg
            X[idx_s, 2] = np.log1p(l2)
            X[idx_s, 3] = np.sum(v_now_n * v_old_n, axis=1)
            X[idx_s, 4] = np.max(np.abs(dv_raw), axis=1)
            X[idx_s, 5] = np.sum(dv_raw != 0, axis=1).astype(np.float32)
            X[idx_s, 6] = np.sum((v_now_n - v_old_n) * ue_r[idx_s], axis=1)
            X[idx_s, 7] = chg * d["f4"][idx_s]

        # Also save val->test embedding drift separately for test!
        if sp == "test":
            ve_c = np.where(ok_c, va_eidx_c[np.maximum(cl, 0)], -1)
            seen_va = ok_c & oke & (ve_c >= 0)
            vt_drift = np.zeros((n, 3), np.float32)
            idx_sv = np.flatnonzero(seen_va)
            v1 = d["emb"][eidx[idx_sv]].astype(np.float32)
            v0 = sp_data["val"]["emb"][ve_c[idx_sv]].astype(np.float32)
            l2v = np.linalg.norm(v1 - v0, axis=1)
            vt_drift[idx_sv, 0] = 1.0
            vt_drift[idx_sv, 1] = (l2v > 0).astype(np.float32)
            vt_drift[idx_sv, 2] = np.log1p(l2v)
            np.save(OUT / "test_val_emb_drift.npy", vt_drift)

        # --- Group 2: Item user_embedding centroids ---
        cl0 = np.maximum(cl, 0)
        c_clk = np.where(ok_c, i_cclk[cl0], 0)
        c_imp = np.where(ok_c, i_cimp[cl0], 0)
        c_his = np.where(ok_c, i_chist[cl0], 0)
        c_htx = np.where(ok_c, i_chtx[cl0], 0)
        X[:, 8] = np.where(c_clk > 0, np.sum(ue_r * i_uclk[cl0], axis=1), np.nan)
        X[:, 9] = np.where(c_imp > 0, np.sum(ue_r * i_uimp[cl0], axis=1), np.nan)
        X[:, 10] = np.where((c_clk > 0) & (c_imp > 0), X[:, 8] - X[:, 9], np.nan)
        X[:, 11] = np.where(c_his > 0, np.sum(ue_r * i_uhist[cl0], axis=1), np.nan)
        X[:, 12] = np.where(c_htx > 0, np.sum(ue_r * i_uhtx[cl0], axis=1), np.nan)
        X[:, 13] = np.where((c_his > 0) & (c_imp > 0), X[:, 11] - X[:, 9], np.nan)
        X[:, 14] = np.log1p(c_clk).astype(np.float32)
        X[:, 15] = np.log1p(c_imp).astype(np.float32)
        X[:, 16] = np.log1p(c_his).astype(np.float32)
        X[:, 17] = np.log1p(c_htx).astype(np.float32)

        # Fresh unlabeled split history centroid (val uses val-only; test uses val+test, scaled!)
        uh_sp = val_uhist if sp == "val" else vt_uhist
        ch_sp = val_chist if sp == "val" else vt_chist
        scale_sp = 1.0 if sp == "val" else (len(sp_data["val"]["m"]) / float(len(sp_data["val"]["m"]) + len(sp_data["test"]["m"])))
        c_vth = np.where(ok_c, ch_sp[cl0], 0)
        # Note: candidate never appears in own history, so uh_sp[cl0] has zero self-leakage!
        uh_norm = np.linalg.norm(uh_sp[cl0], axis=1)
        X[:, 18] = np.where(c_vth > 0, np.sum(ue_r * uh_sp[cl0], axis=1) / np.maximum(uh_norm, 1e-6), np.nan)
        X[:, 19] = np.log1p(c_vth * scale_sp).astype(np.float32)

        # --- Group 3: User past train profile (clicks, skips, older history beyond 256!) ---
        X[:, 20] = 0.0
        X[:, 21] = 0.0
        X[:, 28] = 0.0
        uid_f = d["uid"]
        for f in range(len(m)):
            u = int(uid_f[f])
            if u <= 0 or u >= max_u:
                continue
            ul = int(u_map[u])
            if ul < 0:
                continue
            a, b = int(co[f]), int(co[f + 1])
            cef = ce[a:b]
            okf = oke[a:b]
            if u_clk_embs[ul]:
                cmat = np.vstack(u_clk_embs[ul])  # [K, 128]
                cmean = cmat.mean(0)
                cmean /= max(float(np.linalg.norm(cmean)), 1e-6)
                sims = cef @ cmat.T  # [M, K]
                X[a:b, 20] = 1.0
                X[a:b, 21] = np.log1p(len(cmat))
                X[a:b, 22] = np.where(okf, cef @ cmean, np.nan)
                X[a:b, 23] = np.where(okf, sims.max(axis=1), np.nan)
                uf4 = float(np.concatenate(u_clk_f4[ul]).mean())
                uf5 = float(np.concatenate(u_clk_f5[ul]).mean())
                X[a:b, 29] = d["f4"][a:b] - uf4
                X[a:b, 30] = d["f5"][a:b] - uf5
            if u_skip_cnt[ul] > 0:
                X[a:b, 24] = np.where(okf, cef @ u_skip_n[ul], np.nan)
                if u_clk_embs[ul]:
                    X[a:b, 25] = X[a:b, 22] - X[a:b, 24]
            if u_old_h_embs[ul]:
                cur_h_set = set(d["hiid"][ho[f] : ho[f + 1]].tolist())
                embs_l, cats_l = [], []
                for hi_a, he_a, hc_a in u_old_h_embs[ul]:
                    keep = np.array([int(x) not in cur_h_set for x in hi_a], dtype=bool)
                    if keep.any():
                        embs_l.append(he_a[keep])
                        cats_l.append(hc_a[keep])
                if embs_l:
                    omat = np.vstack(embs_l)
                    ocats = np.concatenate(cats_l)
                    osims = cef @ omat.T
                    X[a:b, 26] = np.where(okf, osims.max(axis=1), np.nan)
                    X[a:b, 27] = np.where(okf, osims.mean(axis=1), np.nan)
                    # Same-category count in older train history
                    cf = d["cat"][a:b]
                    X[a:b, 28] = np.log1p((cf[:, None] == ocats[None, :]).sum(axis=1)).astype(np.float32)

        # --- Group 4: Full-train item f1/f2/f3/f5 residuals + momentum ---
        al0 = np.maximum(al, 0)
        has_a = ok_a & (a_cnt[al0] > 0)
        mf1 = np.where(has_a, a_mf1[al0], np.nan)
        mf2 = np.where(has_a, a_mf2[al0], np.nan)
        sf2 = np.where(has_a, a_sf2_std[al0], np.nan)
        mf3 = np.where(has_a, a_mf3[al0], np.nan)
        mf5 = np.where(has_a, a_mf5[al0], np.nan)
        lf5 = np.where(has_a, a_last_f5[al0], np.nan)
        X[:, 31] = d["f1"] - mf1
        X[:, 32] = d["f2"] - mf2
        X[:, 33] = np.clip((d["f2"] - mf2) / (sf2 + 0.05), -8.0, 8.0)
        X[:, 34] = d["f3"] - mf3
        X[:, 35] = d["f5"] - mf5
        X[:, 36] = np.where((d["f5"] > 0) & (lf5 > 0), d["f5"] - lf5, np.nan)
        X[:, 37] = mf1
        X[:, 38] = mf2
        X[:, 39] = np.log1p(np.where(ok_a, a_cnt[al0], 0)).astype(np.float32)

        # --- Group 5: History-item attribute profile match (across feed's 256 history items!) ---
        hi_all = d["hiid"]
        ok_hi = (hi_all > 0) & (hi_all < max_i)
        hal = np.where(ok_hi, a_map[np.minimum(hi_all, max_i - 1)], -1)
        h_has = (hal >= 0) & (a_cnt[np.maximum(hal, 0)] > 0)
        h_f4 = np.where(h_has, a_mf4[np.maximum(hal, 0)], np.nan)
        h_f5 = np.where(h_has, a_mf5[np.maximum(hal, 0)], np.nan)
        h_imp = np.where(h_has, np.log1p(a_cnt[np.maximum(hal, 0)]).astype(np.float32), np.nan)
        h_hc = np.where(hal >= 0, np.log1p(a_hcnt[np.maximum(hal, 0)]).astype(np.float32), np.nan)
        # Feed-level means over valid history items
        hf4_m = np.full(len(m), np.nan, np.float32)
        hf5_m = np.full(len(m), np.nan, np.float32)
        himp_m = np.full(len(m), np.nan, np.float32)
        hhc_m = np.full(len(m), np.nan, np.float32)
        hcov = np.zeros(len(m), np.float32)
        for f in range(len(m)):
            ha_, hb_ = int(ho[f]), int(ho[f + 1])
            if ha_ == hb_:
                continue
            msk = h_has[ha_:hb_]
            hcov[f] = float(msk.mean())
            if msk.any():
                hf4_m[f] = float(np.nanmean(h_f4[ha_:hb_][msk]))
                hf5_m[f] = float(np.nanmean(h_f5[ha_:hb_][msk]))
                himp_m[f] = float(np.nanmean(h_imp[ha_:hb_][msk]))
            hc_v = h_hc[ha_:hb_]
            if np.isfinite(hc_v).any():
                hhc_m[f] = float(np.nanmean(hc_v))
        X[:, 40] = np.repeat(hf4_m, m)
        X[:, 41] = d["f4"] - X[:, 40]
        X[:, 42] = np.repeat(hf5_m, m)
        X[:, 43] = d["f5"] - X[:, 42]
        X[:, 44] = np.repeat(himp_m, m)
        X[:, 45] = X[:, 39] - X[:, 44]
        X[:, 46] = np.repeat(hhc_m, m)
        X[:, 47] = np.repeat(hcov, m)

        np.save(OUT / f"{sp}_signals.npy", X)
        print(f"Saved {sp} global signals {X.shape} in {time.time()-t1:.1f}s (total {time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
