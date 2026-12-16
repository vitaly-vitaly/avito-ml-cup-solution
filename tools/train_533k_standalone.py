"""100% Standalone Multi-Paradigm 220k-Randomized-Feed Ranker Suite (ZERO L1..L6 leakage, ZERO production bias!):
  - Extracts 170 drift-free rich slate features via tools/extract_slate_features.so (C++ OpenMP + AVX2)
    on 220,000 highest-randomization train feeds (adv > 0.55, sdays >= 5, ~21M rows) + val + test.
  - 100% scale-invariant stats (sdays & pq_win daily-rate normalization!), Softmax-Attention History Readouts,
    Category-Aggregated Slate Quality, Candidate-Candidate Embedding Graph Diffusion, and exact float32 f1..f5.
  - Also saves val/test X170 + compact [n_feeds, 3, 128] int8 pooled history vectors for DeepSlateNet & Stage-2!
  - Trains 3 completely diverse standalone tree rankers on 220k randomized feeds:
      S1: LightGBM Soft-NDCG CrossEntropy (leaves=127, 1600 trees, native category_id)
      S2: LightGBM rank_xendcg (direct listwise NDCG optimization on 220k full slates!)
      S3: CatBoost QuerySoftMax (oblivious trees depth=7, 1400 trees, native category_id)
"""

import ctypes
import glob
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostRanker, FeaturesData, Pool

from avito.metrics import ndcg_by_group
from avito.seqrank import STAT_CUTOFFS
from avito.valstack import soft_target
from tools.f5_future import raw_column
from tools.make_sub3 import blend as ms_blend, zscore
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
DATA = Path("data/competition")
OUT = Path("runs/v042/standalone_533k")
NF = 170

FEAT_NAMES = (
    ["f1", "f2", "f3", "f4", "f5", "q_phi", "is_f5_zero", "is_f5_cold", "is_f5_cap", "is_f2_zero",
     "log_m", "log_h", "cmiss", "ce_norm"]
    + ["ucos", "ucos_x_f1", "ucos_x_f3", "ucos_x_f5", "cos_hm_all", "cos_hm_r8", "cos_hm_r32",
       "cos_hdec90", "cos_hdec97", "cos_uorth", "cos_htx", "cos_hsrc1", "cos_hcat"]
    + ["h_max1", "h_max2", "h_max3", "h_top5", "h_top10", "h_mean", "h_std",
       "h_max4", "h_max8", "h_max16", "h_max32", "h_max64", "h_max128",
       "h_mean4", "h_mean16", "h_mean64", "h_sim0", "h_sim1", "h_sim2", "h_tr4", "h_tr16",
       "h_best_pos", "h_best_lpos", "h_f06_lpos", "h_f075_lpos", "h_cnt05", "h_cnt07", "h_cnt085", "h_wsum06"]
    + [f"ht_max_{t}" for t in range(1, 11)]
    + ["ht_tx_max", "ht_tx_cnt06",
       "hc_cnt_l", "hc_share", "hc_first_l", "hc_rec90", "hc_rec97", "hc_max1", "hc_top3",
       "hc_tx_l", "hc_src1_l", "hc_last3", "hc_is_last0"]
    + ["h_att_lse", "h_att_logpos", "h_att_tx", "h_att_t1", "h_att_samecat", "h_att_ent"]
    + ["st_ic_r", "st_ip_r", "st_uc_r", "st_up_r", "ictr5", "ictr50", "uctr5", "uctr50",
       "has_ic", "has_uc", "pq_u_r", "pq_t1_r", "pq_tx_r", "pq_r1", "pq_rx", "pq_share"]
    + ["cc_max1", "cc_max2", "cc_max3", "cc_mean", "cc_c05", "cc_c07", "cc_c085",
       "cc_sc_max", "cc_sc_mean", "cc_dc_max",
       "cc_df1", "cc_df3", "cc_df5", "cc_ducos", "cc_dhmax", "cc_dpqu", "cc_dhatt"]
    + ["cat_cnt_l", "cat_share", "f2g_cnt_l", "f2g_share", "f1g_cnt_l", "n_cats_f"]
    + [f"{nm}_{st}" for nm in ("f1", "f3", "f4", "f5", "ucos", "hmax1", "hatt", "pqur") for st in ("dm", "dx", "rp")]
    + ["cat_mf1", "cat_xf1", "cat_mf5", "cat_mucos", "cat_xucos", "cat_mhmax1", "cat_xhmax1",
       "cat_mhatt", "cat_xhatt", "cat_xhttx", "cat_xhmax1_dfmax", "cat_mucos_dfmean"]
    + ["c_df1", "c_df4", "c_df5", "c_ducos", "c_dhmax1", "c_f1_dm", "c_hmax1_dm", "f2_df1", "f2_dhmax1", "category_id"]
)
assert len(FEAT_NAMES) == NF, len(FEAT_NAMES)

_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(str(Path("tools/extract_slate_features.so").resolve()))
        _LIB.extract_slate_features.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_int,
        ]
        _LIB.extract_slate_features.restype = None
    return _LIB


def extract_split(split, feeds=None, phi_knots=None, threads=24, return_hvecs=True):
    t0 = time.time()
    d = NN / split
    m = np.ascontiguousarray(np.load(d / "m.npy"), dtype=np.int32)
    h = np.ascontiguousarray(np.load(d / "h.npy"), dtype=np.int32)
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
    ts = np.asarray(np.load(d / "timestamp.npy"))
    stage = np.searchsorted(STAT_CUTOFFS, ts, side="right")
    sdays = np.ascontiguousarray(np.array([0.0, 5.0, 10.0, 14.0], np.float32)[stage], dtype=np.float32)
    pq_win = np.ascontiguousarray(np.load(d / "pq_win.npy"), dtype=np.float32)

    if feeds is None:
        feeds = np.arange(len(m), dtype=np.int64)
    else:
        feeds = np.ascontiguousarray(feeds, dtype=np.int64)

    out_m = m[feeds]
    out_co = np.ascontiguousarray(np.r_[0, np.cumsum(out_m, dtype=np.int64)], dtype=np.int64)
    n_out = int(out_co[-1])
    out_hvecs = np.empty((len(feeds), 3, 128), dtype=np.int8) if return_hvecs else None
    hv_ptr = out_hvecs.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)) if return_hvecs else ctypes.POINTER(ctypes.c_int8)()

    if split in ("val", "test"):
        files = sorted(glob.glob(f"{DATA}/{split}/impressions/part-*.parquet"))
        df_f = pl.concat([pl.read_parquet(f, columns=["f1", "f2", "f3", "f4", "f5"]) for f in files])
        f_cols = [np.ascontiguousarray(df_f[c].explode().to_numpy(), dtype=np.float32) for c in ("f1", "f2", "f3", "f4", "f5")]
        del df_f
        user_emb = np.ascontiguousarray(np.load(d / "user_embedding.npy"), dtype=np.int8)
        cat = np.ascontiguousarray(np.load(d / "category_id.npy"), dtype=np.int8)
        eidx = np.ascontiguousarray(np.load(d / "item_id__embedding_idx.npy"), dtype=np.int32)
        st = [np.ascontiguousarray(np.load(d / f"{k}.npy"), dtype=np.float32) for k in ("st_ic", "st_ip", "st_ucc", "st_ucp")]
        pq = [np.ascontiguousarray(np.load(d / f"{k}.npy"), dtype=np.float32) for k in ("pq_u", "pq_t1", "pq_tx")]
        heidx = np.ascontiguousarray(np.load(d / "history__item_id__embedding_idx.npy"), dtype=np.int32)
        hcat = np.ascontiguousarray(np.load(d / "history__category_id.npy"), dtype=np.int8)
        htype = np.ascontiguousarray(np.load(d / "history__event_type.npy"), dtype=np.int8)
        hsrc = np.ascontiguousarray(np.load(d / "history__event_source.npy"), dtype=np.int8)
        meta = json.loads((DATA / split / "item_embeddings/data.meta").read_text())
        emb = np.memmap(DATA / split / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
        out = np.empty((n_out, NF), dtype=np.float32)
        _get_lib().extract_slate_features(
            len(feeds), feeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            out_co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            user_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            sdays.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pq_win.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in f_cols),
            cat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), eidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in st),
            *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in pq),
            heidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), hcat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            htype.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), hsrc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            emb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), phi_knots.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hv_ptr, int(threads),
        )
        print(f"Extracted {split}: {out.shape} in {time.time()-t0:.1f}s", flush=True)
        return (out, out_m, out_hvecs) if return_hvecs else (out, out_m)

    rows_c = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in feeds])
    out_h = h[feeds]
    out_ho = np.ascontiguousarray(np.r_[0, np.cumsum(out_h, dtype=np.int64)], dtype=np.int64)
    rows_h = np.concatenate([np.arange(ho[f], ho[f + 1], dtype=np.int64) for f in feeds])
    print(f"Gathered {len(feeds):,} train feeds ({len(rows_c):,} cand, {len(rows_h):,} hist) in {time.time()-t0:.1f}s", flush=True)

    f_cols = []
    for col in ("f1", "f2", "f3", "f4", "f5"):
        full_c = raw_column("train", col)
        f_cols.append(np.ascontiguousarray(full_c[rows_c], dtype=np.float32))
        del full_c
    print(f"Loaded exact float32 f1..f5 for train subset in {time.time()-t0:.1f}s", flush=True)

    user_emb = np.ascontiguousarray(np.load(d / "user_embedding.npy", mmap_mode="r")[feeds], dtype=np.int8)
    sdays_s = np.ascontiguousarray(sdays[feeds], dtype=np.float32)
    pq_win_s = np.ascontiguousarray(pq_win[feeds], dtype=np.float32)
    cat = np.ascontiguousarray(np.load(d / "category_id.npy", mmap_mode="r")[rows_c], dtype=np.int8)
    eidx = np.ascontiguousarray(np.load(d / "item_id__embedding_idx.npy", mmap_mode="r")[rows_c], dtype=np.int32)
    st = [np.ascontiguousarray(np.load(d / f"{k}.npy", mmap_mode="r")[rows_c], dtype=np.float32) for k in ("st_ic", "st_ip", "st_ucc", "st_ucp")]
    pq = [np.ascontiguousarray(np.load(d / f"{k}.npy", mmap_mode="r")[rows_c], dtype=np.float32) for k in ("pq_u", "pq_t1", "pq_tx")]
    heidx = np.ascontiguousarray(np.load(d / "history__item_id__embedding_idx.npy", mmap_mode="r")[rows_h], dtype=np.int32)
    hcat = np.ascontiguousarray(np.load(d / "history__category_id.npy", mmap_mode="r")[rows_h], dtype=np.int8)
    htype = np.ascontiguousarray(np.load(d / "history__event_type.npy", mmap_mode="r")[rows_h], dtype=np.int8)
    hsrc = np.ascontiguousarray(np.load(d / "history__event_source.npy", mmap_mode="r")[rows_h], dtype=np.int8)
    y_sub = np.ascontiguousarray(np.load(d / "target.npy", mmap_mode="r")[rows_c], dtype=np.int8)
    meta = json.loads((DATA / "train/item_embeddings/data.meta").read_text())
    emb = np.memmap(DATA / "train/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))

    local_feeds = np.arange(len(feeds), dtype=np.int64)
    out = np.empty((n_out, NF), dtype=np.float32)
    _get_lib().extract_slate_features(
        len(feeds), local_feeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), out_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), out_ho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        out_co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        user_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        sdays_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        pq_win_s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in f_cols),
        cat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), eidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in st),
        *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in pq),
        heidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), hcat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        htype.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), hsrc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        emb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), phi_knots.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), hv_ptr, int(threads),
    )
    print(f"Extracted train subset: {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return (out, out_m, y_sub, out_hvecs) if return_hvecs else (out, out_m, y_sub)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "feature_names.json").write_text(json.dumps(FEAT_NAMES, indent=2))
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    if (OUT / "val_X170.npy").exists() and (OUT / "test_X170.npy").exists():
        X_v = np.load(OUT / "val_X170.npy")
        X_t = np.load(OUT / "test_X170.npy")
        m_v = np.load(NN / "val/m.npy")
        m_t = np.load(NN / "test/m.npy")
        print(f"Loaded cached val_X170 {X_v.shape} & test_X170 {X_t.shape}", flush=True)
    else:
        X_v, m_v, hv_v = extract_split("val", None, phi_knots, threads=24, return_hvecs=True)
        X_t, m_t, hv_t = extract_split("test", None, phi_knots, threads=24, return_hvecs=True)
        np.save(OUT / "val_X170.npy", X_v)
        np.save(OUT / "test_X170.npy", X_t)
        np.save(OUT / "val_hvecs.npy", hv_v)
        np.save(OUT / "test_hvecs.npy", hv_t)

    adv = np.load("artifacts/random_feeds/train_adv.npy")
    ts_tr = np.load(NN / "train/timestamp.npy")
    cand_feeds = np.flatnonzero((adv > 0.55) & (ts_tr >= STAT_CUTOFFS[0]))
    if len(cand_feeds) > 220_000:
        order = np.argsort(-adv[cand_feeds])[:220_000]
        sel_feeds = np.sort(cand_feeds[order])
    else:
        sel_feeds = cand_feeds
    print(f"Selected {len(sel_feeds):,} randomized train feeds (min_adv={adv[sel_feeds].min():.3f}, ts>={STAT_CUTOFFS[0]})", flush=True)

    X_tr, m_tr, y_tr = extract_split("train", sel_feeds, phi_knots, threads=24, return_hvecs=False)
    y_soft_tr = soft_target(y_tr, m_tr)
    y_v = np.load(NN / "val/target.npy")
    cat_idx = NF - 1

    V = np.load("runs/v041/val.npz")
    s_v37, z_v37, tau_v37, b1_v37, hits_v, neg_v = V["s"], V["z"], V["tau"], V["b1"], V["hits"], V["neg"]
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)
    nd37 = ndcg_by_group(y_v, s_v37 + 0.95 * b1_v37 + 1e3 * hits_v - 3.0 * neg_v, m_v, (None,))["ndcg"]
    z6L, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])

    def audit(tag, vp, tp):
        vz = zscore(vp, m_v)
        nd = ndcg_by_group(y_v, vp, m_v, (None,))["ndcg"]
        corr_6L = float(np.corrcoef(vz, z6L)[0, 1])
        print(f"\n=== {tag} STANDALONE | val={nd.mean():.6f} fit={nd[fit_v].mean():.5f} tune={nd[tune_v].mean():.5f} late={nd[late_v].mean():.5f} llong={nd[llong_v].mean():.5f} | corr(6L)={corr_6L:.4f} ===", flush=True)
        for w in (0.05, 0.10, 0.15, 0.20):
            sc = tau_v37 * ((1.0 - w) * z_v37 + w * vz) + 0.95 * b1_v37 + 1e3 * hits_v - 3.0 * neg_v
            ndb = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
            p = paired(ndb, nd37, m_v > 0)
            print(f"    blend w={w:.2f} on v037: all={ndb.mean():.6f} ({p['delta']:+.6f}) fit={ndb[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={ndb[tune_v].mean()-nd37[tune_v].mean():+.5f} late={ndb[late_v].mean()-nd37[late_v].mean():+.5f} llong={ndb[llong_v].mean()-nd37[llong_v].mean():+.5f}", flush=True)
        np.save(OUT / f"val_{tag}.npy", vp.astype(np.float32))
        np.save(OUT / f"test_{tag}.npy", tp.astype(np.float32))

    # --- S1: LightGBM Soft-NDCG CrossEntropy (leaves=127, 1600 trees) ---
    t1 = time.time()
    dtr_s1 = lgb.Dataset(X_tr, label=y_soft_tr, categorical_feature=[cat_idx], free_raw_data=False)
    p_s1 = dict(
        objective="cross_entropy", learning_rate=0.04, num_leaves=127, min_data_in_leaf=500,
        feature_fraction=0.60, bagging_fraction=0.80, bagging_freq=1, lambda_l2=40.0,
        max_bin=255, verbose=-1, num_threads=24, force_col_wise=True, seed=101,
    )
    m_s1 = lgb.train(p_s1, dtr_s1, 1600)
    vp_s1 = m_s1.predict(X_v, raw_score=True, num_threads=24)
    tp_s1 = m_s1.predict(X_t, raw_score=True, num_threads=24)
    print(f"S1 trained in {time.time()-t1:.0f}s", flush=True)
    imp = m_s1.feature_importance(importance_type="gain")
    tot = imp.sum() + 1e-9
    print("  S1 Top-15 gain:", ", ".join(f"{FEAT_NAMES[i]}:{100*imp[i]/tot:.1f}%" for i in np.argsort(-imp)[:15]), flush=True)
    audit("S1_lgb_soft127", vp_s1, tp_s1)
    del dtr_s1

    # --- S2: LightGBM rank_xendcg (direct listwise NDCG on 220k full randomized slates!) ---
    t1 = time.time()
    dtr_s2 = lgb.Dataset(X_tr, label=y_tr.astype(np.float32), group=m_tr, categorical_feature=[cat_idx], free_raw_data=False)
    p_s2 = dict(
        objective="rank_xendcg", learning_rate=0.04, num_leaves=95, min_data_in_leaf=500,
        feature_fraction=0.60, bagging_fraction=0.80, bagging_freq=1, lambda_l2=40.0,
        max_bin=255, verbose=-1, num_threads=24, force_col_wise=True, seed=202,
    )
    m_s2 = lgb.train(p_s2, dtr_s2, 1200)
    vp_s2 = m_s2.predict(X_v, raw_score=True, num_threads=24)
    tp_s2 = m_s2.predict(X_t, raw_score=True, num_threads=24)
    print(f"S2 trained in {time.time()-t1:.0f}s", flush=True)
    audit("S2_lgb_xendcg95", vp_s2, tp_s2)
    del dtr_s2

    # --- S3: CatBoost QuerySoftMax (oblivious depth=7 on 140k full randomized slates!) ---
    t1 = time.time()
    n_cb_f = min(140_000, len(m_tr))
    n_cb_r = int(m_tr[:n_cb_f].sum())
    gid_tr = np.repeat(np.arange(n_cb_f, dtype=np.int32), m_tr[:n_cb_f])
    gid_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
    gid_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)
    num_c = list(range(NF - 1))

    def mk_pool(mat, y_=None, gid=None):
        c_int = mat[:, cat_idx].astype(np.int32)
        lut = np.array([str(u) for u in range(64)], dtype=object)
        c_obj = lut[np.clip(c_int, 0, 63)][:, None]
        return Pool(FeaturesData(num_feature_data=np.ascontiguousarray(mat[:, num_c], dtype=np.float32), cat_feature_data=c_obj),
                    label=y_, group_id=gid)

    cb = CatBoostRanker(
        iterations=1400, learning_rate=0.06, depth=7, l2_leaf_reg=30.0,
        rsm=0.60, border_count=128, thread_count=24, random_seed=303, verbose=200,
        loss_function="QuerySoftMax",
    )
    cb.fit(mk_pool(X_tr[:n_cb_r], y_tr[:n_cb_r].astype(np.float32), gid_tr))
    vp_s3 = cb.predict(mk_pool(X_v, gid=gid_v))
    tp_s3 = cb.predict(mk_pool(X_t, gid=gid_t))
    print(f"S3 trained in {time.time()-t1:.0f}s", flush=True)
    audit("S3_cb_qsm7", vp_s3, tp_s3)

    ve = 0.40 * zscore(vp_s1, m_v) + 0.30 * zscore(vp_s2, m_v) + 0.30 * zscore(vp_s3, m_v)
    te = 0.40 * zscore(tp_s1, m_t) + 0.30 * zscore(tp_s2, m_t) + 0.30 * zscore(tp_s3, m_t)
    audit("S_GBDT_ENS3", ve, te)
    print(f"\nALL STANDALONE 220k GBDTs COMPLETE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
