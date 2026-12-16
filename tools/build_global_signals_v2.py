"""Build Global Signals v2 (strictly causal, zero leakage, exact val/test parity!):
  1. C++ OpenMP 830M-Interaction Engine (tools/global_signals_v2.so):
       - Exact Hubness Correction: it_mucos, it_sducos, ucos_resid, ucos_z, it_mpos_ucos
       - Position-Bias-Free Randomized Train Item CTR (533k random feeds only!): it_rand_ic, it_rand_ctr5, it_rand_ctr30
       - Exact f1_z, f3_z, f5_range, f5_slope over train
       - Item-Space Co-Interaction Collaborative Filtering (584M histories + 246.7M impressions!):
           ic2_co_hist = cos(h_dec90_user, i_co_hist[item])
           ic2_co_imp  = cos(h_dec90_user, i_co_imp[item])
           ic2_co_diff = ic2_co_hist - ic2_co_imp
           ic2_co_ce   = cos(ce_item, i_co_hist[item])
       - Audience Concentration & Divergence: i_uhist_norm, i_uimp_norm, i_cos_uh_ui
  2. Fixed Most-Recent-First Older User History (cap 1500, reversing v1's Sep-5-first cap bug!)
     + high-intent htype>1 + same-category + time-decayed + LSE + top-3 + cnt06/075 + exact repeat neg/item!
  3. Embedding Drift Direction vs Recent History (ed2_dir_h90, ed2_norm_diff)!

Saves to runs/v042/global_signals_v2/{val,test}_signals_v2.npy + feature_names.json and immediately audits
every signal's feed-zscored z-stat over calibrated v037!
"""

import ctypes
import glob
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from tools.make_sub3 import zscore
from tools.make_sub_v037 import raw_ens_stats

NN = Path("artifacts/nn")
DATA = Path("data/competition")
OUT = Path("runs/v042/global_signals_v2")


def load_emb(split):
    meta = json.loads((DATA / split / "item_embeddings/data.meta").read_text())
    return np.memmap(DATA / split / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def norm_rows(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-6)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    nth = args.threads

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    lib = ctypes.CDLL(str(Path("tools/global_signals_v2.so").resolve()))
    lib.build_feed_hdec32.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int,
    ]
    lib.accum_train_impressions_v2.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_uint16),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
    ]
    lib.accum_train_histories_v2.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]

    # Load val & test core arrays
    sp_data = {}
    for sp in ("val", "test"):
        m = np.load(NN / sp / "m.npy")
        h = np.load(NN / sp / "h.npy")
        files = sorted(glob.glob(f"{DATA}/{sp}/impressions/part-*.parquet"))
        df_f = pl.concat([pl.read_parquet(f, columns=["f1", "f3", "f5"]) for f in files])
        raw_f = {c: df_f[c].explode().to_numpy().astype(np.float32) for c in ("f1", "f3", "f5")}
        ue = np.load(NN / sp / "user_embedding.npy").astype(np.float32)
        emb = load_emb(sp)
        ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
        heidx = np.ascontiguousarray(np.load(NN / sp / "history__item_id__embedding_idx.npy"), dtype=np.int32)
        hdec_i8 = np.empty((len(h), 128), dtype=np.int8)
        lib.build_feed_hdec32(
            len(h),
            np.ascontiguousarray(h, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            heidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            emb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            hdec_i8.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            nth,
        )
        sp_data[sp] = dict(
            m=m, h=h,
            co=np.r_[0, np.cumsum(m, dtype=np.int64)],
            ho=ho,
            uid=np.load(NN / sp / "user_id.npy"),
            ts=np.load(NN / sp / "timestamp.npy").astype(np.int64),
            iid=np.load(NN / sp / "item_id.npy"),
            cat=np.load(NN / sp / "category_id.npy"),
            eidx=np.load(NN / sp / "item_id__embedding_idx.npy"),
            hiid=np.load(NN / sp / "history__item_id.npy"),
            ue_n=norm_rows(ue),
            hdec_n=norm_rows(hdec_i8.astype(np.float32)),
            emb=emb,
            **raw_f,
        )
    print(f"Loaded val & test + hdec32 in {time.time()-t0:.1f}s", flush=True)

    cand_u = np.unique(np.concatenate([sp_data["val"]["iid"], sp_data["test"]["iid"]]))
    cand_u = cand_u[cand_u > 0]
    max_i = int(cand_u.max()) + 1
    c_map = np.full(max_i, -1, np.int32)
    c_map[cand_u] = np.arange(len(cand_u), dtype=np.int32)
    nc = len(cand_u)

    vt_uu = np.unique(np.concatenate([sp_data["val"]["uid"], sp_data["test"]["uid"]]))
    vt_uu = vt_uu[vt_uu > 0]
    max_u = int(vt_uu.max()) + 1
    u_map = np.full(max_u, -1, np.int32)
    u_map[vt_uu] = np.arange(len(vt_uu), dtype=np.int32)
    print(f"Unique cand items={nc:,}, known users={len(vt_uu):,}", flush=True)

    # Train mmap arrays
    emb_tr = load_emb("train")
    m_tr = np.ascontiguousarray(np.load(NN / "train/m.npy"), dtype=np.int32)
    h_tr = np.ascontiguousarray(np.load(NN / "train/h.npy"), dtype=np.int32)
    co_tr = np.ascontiguousarray(np.r_[0, np.cumsum(m_tr, dtype=np.int64)], dtype=np.int64)
    ho_tr = np.ascontiguousarray(np.r_[0, np.cumsum(h_tr, dtype=np.int64)], dtype=np.int64)
    ts_tr = np.ascontiguousarray(np.load(NN / "train/timestamp.npy"), dtype=np.int64)
    adv_tr = np.load("artifacts/random_feeds/train_adv.npy")
    is_rand_f = np.ascontiguousarray((adv_tr > 0.5).astype(np.uint8))
    ue_tr = np.load(NN / "train/user_embedding.npy", mmap_mode="r")
    iid_tr = np.load(NN / "train/item_id.npy", mmap_mode="r")
    eidx_tr = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    y_tr = np.load(NN / "train/target.npy", mmap_mode="r")
    f1_tr = np.load(NN / "train/f1.npy", mmap_mode="r").view(np.uint16)
    f3_tr = np.load(NN / "train/f3.npy", mmap_mode="r").view(np.uint16)
    f5_tr = np.load(NN / "train/f5.npy", mmap_mode="r").view(np.uint16)
    hiid_tr = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    heidx_tr = np.load(NN / "train/history__item_id__embedding_idx.npy", mmap_mode="r")
    htype_tr = np.load(NN / "train/history__event_type.npy", mmap_mode="r")

    # Step 1: Build train feed hdec32 [2.54M, 128] int8 (~325 MB)
    nf = len(m_tr)
    feed_hdec = np.empty((nf, 128), dtype=np.int8)
    lib.build_feed_hdec32(
        nf,
        h_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ho_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        heidx_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        emb_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        feed_hdec.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        nth,
    )
    print(f"Step 1 (2.54M train hdec32) done in {time.time()-t0:.1f}s", flush=True)

    # Step 2: Stream 246.7M train impressions
    co_imp = np.zeros((nc, 128), dtype=np.float32)
    uimp = np.zeros((nc, 128), dtype=np.float32)
    cimp = np.zeros(nc, dtype=np.int32)
    scal = np.zeros((nc, 14), dtype=np.float64)
    scal[:, 12] = 10.0  # f5_min init
    scal[:, 13] = -1.0  # f5_max init
    f5_first = np.full(nc, np.nan, dtype=np.float32)
    f5_last = np.full(nc, np.nan, dtype=np.float32)
    ts_first = np.full(nc, (1 << 62), dtype=np.int64)
    ts_last = np.zeros(nc, dtype=np.int64)

    lib.accum_train_impressions_v2(
        nf,
        m_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        co_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ts_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        is_rand_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ue_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        feed_hdec.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        iid_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        eidx_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        y_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        f1_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        f3_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        f5_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        emb_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        max_i,
        c_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nc,
        co_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        uimp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cimp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        scal.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f5_first.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        f5_last.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ts_first.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ts_last.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        nth,
    )
    print(f"Step 2 (246.7M train impressions C++) done in {time.time()-t0:.1f}s", flush=True)

    # Step 3: Stream 584M train histories
    co_hist = np.zeros((nc, 128), dtype=np.float32)
    uhist = np.zeros((nc, 128), dtype=np.float32)
    chist = np.zeros(nc, dtype=np.int32)
    co_chist = np.zeros(nc, dtype=np.int32)
    lib.accum_train_histories_v2(
        nf,
        ho_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ue_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        feed_hdec.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        hiid_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        htype_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        max_i,
        c_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nc,
        co_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        uhist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        chist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        co_chist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nth,
    )
    del feed_hdec
    print(f"Step 3 (584M train histories C++) done in {time.time()-t0:.1f}s", flush=True)

    # Audience concentration norms + cos(uhist, uimp)
    uhist_norm_raw = np.linalg.norm(uhist, axis=1)
    uimp_norm_raw = np.linalg.norm(uimp, axis=1)
    uhist_conc = np.where(chist >= 2, uhist_norm_raw / np.maximum(chist, 1), np.nan).astype(np.float32)
    uimp_conc = np.where(cimp >= 2, uimp_norm_raw / np.maximum(cimp, 1), np.nan).astype(np.float32)
    uhist_n = norm_rows(uhist)
    uimp_n = norm_rows(uimp)
    cos_uh_ui = np.where((chist > 0) & (cimp > 0), np.sum(uhist_n * uimp_n, axis=1), np.nan).astype(np.float32)
    del uhist, uimp, uhist_n, uimp_n

    co_hist_has = np.linalg.norm(co_hist, axis=1) > 1e-6
    co_imp_has = np.linalg.norm(co_imp, axis=1) > 1e-6
    co_hist_n = norm_rows(co_hist)
    co_imp_n = norm_rows(co_imp)
    del co_hist, co_imp

    # Scalar item tables
    cnt_u = scal[:, 3]
    mucos = np.where(cnt_u > 0, scal[:, 1] / np.maximum(cnt_u, 1), np.nan).astype(np.float32)
    sducos = np.where(cnt_u >= 2, np.sqrt(np.maximum(scal[:, 2] / np.maximum(cnt_u, 1) - (scal[:, 1] / np.maximum(cnt_u, 1)) ** 2, 1e-4)), np.nan).astype(np.float32)
    mpos_ucos = np.where(scal[:, 5] > 0, scal[:, 4] / np.maximum(scal[:, 5], 1), np.nan).astype(np.float32)
    rand_ic = scal[:, 6].astype(np.float32)
    rand_ip = scal[:, 7].astype(np.float32)
    rand_ctr5 = np.where(rand_ic > 0, (rand_ip + 0.08) / (rand_ic + 5.0), np.nan).astype(np.float32)
    rand_ctr30 = np.where(rand_ic > 0, (rand_ip + 0.48) / (rand_ic + 30.0), np.nan).astype(np.float32)
    cnt_all = scal[:, 0]
    mf1 = np.where(cnt_all > 0, scal[:, 8] / np.maximum(cnt_all, 1), np.nan).astype(np.float32)
    sdf1 = np.where(cnt_all >= 2, np.sqrt(np.maximum(scal[:, 9] / np.maximum(cnt_all, 1) - (scal[:, 8] / np.maximum(cnt_all, 1)) ** 2, 1e-4)), np.nan).astype(np.float32)
    mf3 = np.where(cnt_all > 0, scal[:, 10] / np.maximum(cnt_all, 1), np.nan).astype(np.float32)
    sdf3 = np.where(cnt_all >= 2, np.sqrt(np.maximum(scal[:, 11] / np.maximum(cnt_all, 1) - (scal[:, 10] / np.maximum(cnt_all, 1)) ** 2, 1e-4)), np.nan).astype(np.float32)
    f5_rng = np.where(scal[:, 13] >= scal[:, 12], scal[:, 13] - scal[:, 12], np.nan).astype(np.float32)
    dt_days = np.maximum((ts_last - ts_first).astype(np.float64) / 86400.0, 0.25)
    f5_slope = np.where(np.isfinite(f5_first) & np.isfinite(f5_last) & (ts_last > ts_first), (f5_last - f5_first) / dt_days, np.nan).astype(np.float32)

    # Also build tr_eidx_c for ed2_dir_h90 & ed2_norm_diff
    tr_eidx_c = np.full(nc, -1, np.int32)
    # Grab last seen eidx from impressions quickly via chunked scan
    for fa in range(0, nf, 500_000):
        fb = min(nf, fa + 500_000)
        ra, rb = int(co_tr[fa]), int(co_tr[fb])
        ii = np.asarray(iid_tr[ra:rb])
        ok = (ii > 0) & (ii < max_i)
        idx = np.flatnonzero(ok)
        cl = c_map[ii[idx]]
        hc = cl >= 0
        if hc.any():
            ee = np.asarray(eidx_tr[ra + idx[hc]])
            oke = ee >= 0
            tr_eidx_c[cl[hc][oke]] = ee[oke]

    # Step 4: FIXED Most-Recent-First Older User History (cap 1500!) + Train Repeat Exposure Fatigue!
    uid_tr = np.load(NN / "train/user_id.npy")
    hcat_tr = np.load(NN / "train/history__category_id.npy", mmap_mode="r")
    uf_ok = (uid_tr > 0) & (uid_tr < max_u)
    uf_idx = np.flatnonzero(uf_ok)
    uf_loc = u_map[uid_tr[uf_idx]]
    uf_hit = uf_loc >= 0
    uf_idx, uf_loc = uf_idx[uf_hit], uf_loc[uf_hit]
    # Sort descending by timestamp so MOST RECENT older history items come FIRST!
    ord_desc = np.argsort(-ts_tr[uf_idx])
    uf_idx, uf_loc = uf_idx[ord_desc], uf_loc[ord_desc]

    u_old_items = [set() for _ in range(len(vt_uu))]
    u_old_data = [[] for _ in range(len(vt_uu))]  # list of (hi_arr, emb_n, hcat, htype, ts_f)
    u_neg_items = [set() for _ in range(len(vt_uu))]
    u_neg_embs = [[] for _ in range(len(vt_uu))]
    u_neg_cnt = np.zeros(len(vt_uu), dtype=np.int32)

    for fi, ul in zip(uf_idx, uf_loc):
        # Collect exact skipped train items + most recent 200 skipped embeddings
        a, b = int(co_tr[fi]), int(co_tr[fi + 1])
        yy = np.asarray(y_tr[a:b])
        ii_f = np.asarray(iid_tr[a:b])
        ei_f = np.asarray(eidx_tr[a:b])
        neg_m = (yy == 0) & (ii_f > 0)
        if neg_m.any():
            u_neg_items[ul].update(ii_f[neg_m].tolist())
            if u_neg_cnt[ul] < 200:
                ne = ei_f[neg_m]
                ne = ne[ne >= 0][: 200 - u_neg_cnt[ul]]
                if len(ne):
                    u_neg_embs[ul].append(norm_rows(emb_tr[ne].astype(np.float32)))
                    u_neg_cnt[ul] += len(ne)

        # Collect MOST RECENT 1500 unique older history items!
        if len(u_old_items[ul]) < 1500:
            ha_, hb_ = int(ho_tr[fi]), int(ho_tr[fi + 1])
            hi_a = np.asarray(hiid_tr[ha_:hb_])
            he_a = np.asarray(heidx_tr[ha_:hb_])
            hc_a = np.asarray(hcat_tr[ha_:hb_])
            ht_a = np.asarray(htype_tr[ha_:hb_])
            s_set = u_old_items[ul]
            keep = []
            for j in range(len(hi_a)):
                it = int(hi_a[j])
                if it > 0 and it not in s_set and he_a[j] >= 0:
                    s_set.add(it)
                    keep.append(j)
                    if len(s_set) >= 1500:
                        break
            if keep:
                kh = np.array(keep, dtype=np.int32)
                u_old_data[ul].append((
                    hi_a[kh],
                    norm_rows(emb_tr[he_a[kh]].astype(np.float32)),
                    hc_a[kh],
                    ht_a[kh],
                    np.full(len(kh), ts_tr[fi], dtype=np.int64),
                ))
    print(f"Step 4 (most-recent-first 1500-cap older histories + repeat negs) done in {time.time()-t0:.1f}s", flush=True)

    feat_names = [
        # Hubness & Item-Space CF & Rand CTR & f1/f3/f5 (19 cols)
        "it2_mucos", "it2_ucos_resid", "it2_ucos_z", "it2_mpos_ucos", "it2_pos_ucos_diff",
        "it2_rand_log_ic", "it2_rand_ctr5", "it2_rand_ctr30",
        "it2_f1_z", "it2_f3_z", "it2_f5_range", "it2_f5_slope",
        "ic2_co_hist", "ic2_co_imp", "ic2_co_diff", "ic2_co_ce",
        "ic2_uhist_conc", "ic2_uimp_conc", "ic2_cos_uh_ui",
        # Embedding drift vs history & norm (2 cols)
        "ed2_dir_h90", "ed2_norm_diff",
        # Upgraded Most-Recent-First Older User History + Repeat Fatigue (14 cols)
        "up2_oldh_max1", "up2_oldh_max2", "up2_oldh_top3", "up2_oldh_lse", "up2_oldh_mean",
        "up2_oldh_tx_max", "up2_oldh_sc_max", "up2_oldh_rec_max",
        "up2_oldh_cnt06", "up2_oldh_cnt075", "up2_oldh_exact", "up2_oldh_nitems",
        "up2_seen_neg_exact", "up2_seen_neg_maxcos",
    ]
    NF = len(feat_names)
    (OUT / "feature_names.json").write_text(json.dumps(feat_names, indent=2))

    for sp in ("val", "test"):
        t1 = time.time()
        d = sp_data[sp]
        n = int(d["co"][-1])
        X = np.full((n, NF), np.nan, dtype=np.float32)

        iid, eidx, m, co, ho = d["iid"], d["eidx"], d["m"], d["co"], d["ho"]
        ue_r = np.repeat(d["ue_n"], m, axis=0)
        hdec_r = np.repeat(d["hdec_n"], m, axis=0)
        ok_i = (iid > 0) & (iid < max_i)
        cl = np.where(ok_i, c_map[np.minimum(iid, max_i - 1)], -1)
        ok_c = cl >= 0
        cl0 = np.maximum(cl, 0)

        ce = np.zeros((n, 128), np.float32)
        ce_norm = np.zeros(n, np.float32)
        oke = eidx >= 0
        raw_e = d["emb"][eidx[oke]].astype(np.float32)
        en = np.linalg.norm(raw_e, axis=1)
        ce_norm[oke] = en
        ce[oke] = raw_e / np.maximum(en[:, None], 1e-6)
        ucos = np.where(oke, np.sum(ce * ue_r, axis=1), np.nan)

        # Group 1 (0..18)
        mu_c = np.where(ok_c, mucos[cl0], np.nan)
        sd_c = np.where(ok_c, sducos[cl0], np.nan)
        mp_c = np.where(ok_c, mpos_ucos[cl0], np.nan)
        X[:, 0] = mu_c
        X[:, 1] = ucos - mu_c
        X[:, 2] = np.clip((ucos - mu_c) / (sd_c + 0.05), -8.0, 8.0)
        X[:, 3] = mp_c
        X[:, 4] = ucos - mp_c
        X[:, 5] = np.log1p(np.where(ok_c, rand_ic[cl0], 0.0)).astype(np.float32)
        X[:, 6] = np.where(ok_c, rand_ctr5[cl0], np.nan)
        X[:, 7] = np.where(ok_c, rand_ctr30[cl0], np.nan)
        X[:, 8] = np.clip((d["f1"] - np.where(ok_c, mf1[cl0], np.nan)) / (np.where(ok_c, sdf1[cl0], np.nan) + 0.05), -8.0, 8.0)
        X[:, 9] = np.clip((d["f3"] - np.where(ok_c, mf3[cl0], np.nan)) / (np.where(ok_c, sdf3[cl0], np.nan) + 0.05), -8.0, 8.0)
        X[:, 10] = np.where(ok_c, f5_rng[cl0], np.nan)
        X[:, 11] = np.clip(np.where(ok_c, f5_slope[cl0], np.nan), -0.5, 0.5)

        has_ch = ok_c & co_hist_has[cl0]
        has_ci = ok_c & co_imp_has[cl0]
        X[:, 12] = np.where(has_ch, np.sum(hdec_r * co_hist_n[cl0], axis=1), np.nan)
        X[:, 13] = np.where(has_ci, np.sum(hdec_r * co_imp_n[cl0], axis=1), np.nan)
        X[:, 14] = np.where(has_ch & has_ci, X[:, 12] - X[:, 13], np.nan)
        X[:, 15] = np.where(has_ch & oke, np.sum(ce * co_hist_n[cl0], axis=1), np.nan)
        X[:, 16] = np.where(ok_c, uhist_conc[cl0], np.nan)
        X[:, 17] = np.where(ok_c, uimp_conc[cl0], np.nan)
        X[:, 18] = np.where(ok_c, cos_uh_ui[cl0], np.nan)

        # Group 2: Emb drift direction vs h90 & norm diff (19..20)
        te_c = np.where(ok_c, tr_eidx_c[cl0], -1)
        seen = ok_c & oke & (te_c >= 0)
        X[:, 19] = 0.0
        X[:, 20] = 0.0
        idx_s = np.flatnonzero(seen)
        if len(idx_s):
            v_old = emb_tr[te_c[idx_s]].astype(np.float32)
            old_n = np.linalg.norm(v_old, axis=1)
            v_old_u = v_old / np.maximum(old_n[:, None], 1e-6)
            X[idx_s, 19] = np.sum((ce[idx_s] - v_old_u) * hdec_r[idx_s], axis=1)
            X[idx_s, 20] = (ce_norm[idx_s] - old_n) / 256.0

        # Group 3: Upgraded Most-Recent-First Older History + Repeat Fatigue (21..34)
        X[:, 29] = 0.0
        X[:, 30] = 0.0
        X[:, 31] = 0.0
        X[:, 32] = 0.0
        X[:, 33] = 0.0
        uid_f, ts_f = d["uid"], d["ts"]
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
            iif = iid[a:b]
            cf = d["cat"][a:b]

            if u_neg_items[ul]:
                ns = u_neg_items[ul]
                X[a:b, 33] = np.array([1.0 if int(it) in ns else 0.0 for it in iif], dtype=np.float32)
            if u_neg_embs[ul]:
                nmat = np.vstack(u_neg_embs[ul])
                nsims = cef @ nmat.T
                X[a:b, 34] = np.where(okf, nsims.max(axis=1), np.nan)

            if u_old_data[ul]:
                cur_h_set = set(d["hiid"][ho[f] : ho[f + 1]].tolist())
                hi_l, he_l, hc_l, ht_l, ts_l = [], [], [], [], []
                for hi_a, he_a, hc_a, ht_a, t_a in u_old_data[ul]:
                    keep = np.array([int(x) not in cur_h_set for x in hi_a], dtype=bool)
                    if keep.any():
                        hi_l.append(hi_a[keep])
                        he_l.append(he_a[keep])
                        hc_l.append(hc_a[keep])
                        ht_l.append(ht_a[keep])
                        ts_l.append(t_a[keep])
                if he_l:
                    ohi = np.concatenate(hi_l)
                    omat = np.vstack(he_l)
                    ocats = np.concatenate(hc_l)
                    oht = np.concatenate(ht_l)
                    ots = np.concatenate(ts_l)
                    osims = cef @ omat.T  # [M, K]
                    K = osims.shape[1]
                    # Top-3 & LSE
                    part = np.sort(osims, axis=1)
                    max1 = part[:, -1]
                    max2 = part[:, -2] if K >= 2 else max1
                    top3 = part[:, -min(3, K) :].mean(axis=1)
                    lse = max1 + np.log(np.exp(8.0 * (osims - max1[:, None])).sum(axis=1)) / 8.0
                    X[a:b, 21] = np.where(okf, max1, np.nan)
                    X[a:b, 22] = np.where(okf, max2, np.nan)
                    X[a:b, 23] = np.where(okf, top3, np.nan)
                    X[a:b, 24] = np.where(okf, lse, np.nan)
                    X[a:b, 25] = np.where(okf, osims.mean(axis=1), np.nan)
                    # High-intent htype > 1 max
                    tx_m = oht > 1
                    if tx_m.any():
                        X[a:b, 26] = np.where(okf, osims[:, tx_m].max(axis=1), np.nan)
                    # Same-category max
                    sc_mask = (cf[:, None] > 0) & (cf[:, None] == ocats[None, :])
                    sc_any = sc_mask.any(axis=1) & okf
                    if sc_any.any():
                        sc_s = np.where(sc_mask, osims, -2.0).max(axis=1)
                        X[a:b, 27] = np.where(sc_any, sc_s, np.nan)
                    # Time-decayed max (7-day half-life)
                    dt_d = np.maximum((ts_f[f] - ots).astype(np.float32) / 86400.0, 0.0)
                    dec = np.exp(-dt_d / 7.0)[None, :]
                    X[a:b, 28] = np.where(okf, (osims * dec).max(axis=1), np.nan)
                    X[a:b, 29] = np.log1p((osims > 0.60).sum(axis=1)).astype(np.float32)
                    X[a:b, 30] = np.log1p((osims > 0.75).sum(axis=1)).astype(np.float32)
                    oset = set(ohi.tolist())
                    X[a:b, 31] = np.array([1.0 if int(it) in oset else 0.0 for it in iif], dtype=np.float32)
                    X[a:b, 32] = np.log1p(float(K))

        np.save(OUT / f"{sp}_signals_v2.npy", X)
        print(f"Saved {sp} signals_v2 {X.shape} in {time.time()-t1:.1f}s (total {time.time()-t0:.1f}s)", flush=True)

    # Immediately audit ALL 35 v2 signals (feed-zscored) vs calibrated v037 residual on val!
    V = np.load("runs/v041/val.npz")
    m_v, y_v = sp_data["val"]["m"], np.load(NN / "val/target.npy")
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xc = np.column_stack([V["z"] * sd_rv, mu_rv, V["b1"], np.ones(len(y_v))])
    w0 = minimize(lambda w: np.mean(np.logaddexp(0, Xc @ w) - y_v * (Xc @ w)), [1, 1, 1, 0], method="BFGS").x
    p0 = expit(Xc @ w0)
    r0 = y_v - p0

    Xv = np.load(OUT / "val_signals_v2.npy")
    Xt = np.load(OUT / "test_signals_v2.npy")
    print("\n=== GLOBAL SIGNALS v2 AUDIT (feed-zscored vs calibrated v037 residual) ===", flush=True)
    rows = []
    for j, nm in enumerate(feat_names):
        x, xt = Xv[:, j], Xt[:, j]
        ok, okt = np.isfinite(x), np.isfinite(xt)
        if ok.mean() < 0.005:
            continue
        x_fill = np.where(ok, x, np.nanmedian(x[ok]))
        xz = zscore(x_fill, m_v)
        num = np.sum(xz[ok] * r0[ok])
        den = np.sqrt(np.sum((xz[ok] ** 2) * p0[ok] * (1 - p0[ok]))) + 1e-9
        zs = num / den
        rows.append((abs(zs), zs, nm, ok.mean(), okt.mean(), float(np.nanmean(x[ok])), float(np.nanmean(xt[okt]))))
    for _, zs, nm, cv, ct, mv, mt in sorted(rows, reverse=True):
        print(f"  {nm:22s}: z={zs:+6.2f}σ | cov v/t={cv:.3f}/{ct:.3f} | mean v/t={mv:+.4f}/{mt:+.4f}", flush=True)


if __name__ == "__main__":
    main()
