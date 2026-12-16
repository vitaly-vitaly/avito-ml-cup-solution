"""Build STRICTLY CAUSAL 26-Dim Graph KNN v4 (RP3beta + Recency + Search-s2 + TX2TX + Click-Contrast) + ev10 (584M Event-Type/Source)
for ALL 292,794 RANDOMIZED TRAIN FEEDS (sdays >= 5, ~25M rows = 20.3x more randomized feeds than val!) + exact matching val & test!

Exact STAT_CUTOFFS causal stages (100% zero leakage, 100% rate-normalized parity across Stage 1 / Stage 2 / val / test!):
  - Stage 1 (1789074048 < ts <= 1789506048, sdays=5):  past graph & ev10 built STRICTLY from train feeds with ts <= 1789074048
  - Stage 2 (ts > 1789506048, sdays=10):               past graph & ev10 built STRICTLY from train feeds with ts <= 1789506048
  - val & test (sdays=14):                             past graph & ev10 built STRICTLY from ALL train feeds!

Saves compact float16 (~1.3 GB total) to runs/v042/causal_292k_graph_ev/ for:
  1. MegaGraft v3 (GRAPH-INJECTED Set-Transformer over 25M randomized rows!)
  2. 292k-Feed GPU Listwise GBDT Stackers (CatBoost QuerySoftMax + XGBoost rank:ndcg + LightGBM Soft-NDCG, ZERO val labels used!)
"""

import ctypes
import json
import time
from pathlib import Path

import numpy as np

from avito.seqrank import STAT_CUTOFFS
from tools.build_graph_knn_v4 import KNN4_NAMES, dedup, load_lib
from tools.build_item_knn_graph import build_csr_from_pairs, map_ids

NN = Path("artifacts/nn")
OUT = Path("runs/v042/causal_292k_graph_ev")

EV10_NAMES = [
    "ev_rat_t3", "ev_rat_t7",
    "ev_log_s2_rate", "ev_rat_s2",
    "ev_log_s3_rate", "ev_rat_s3",
    "ev_log_s9_rate", "ev_rat_s9",
    "ev_log_s12_rate", "ev_rat_s12",
]
ALL_26_NAMES = KNN4_NAMES + EV10_NAMES


def compute_stage(
    lib,
    past_mask,
    cutoff_ts,
    sdays,
    q_ho, q_hid_raw, q_hcat, q_htype, q_hsrc,
    q_co, q_cid_raw, q_ccat,
    tr_h, tr_m, tr_ts, ho, co, hi_mm, ht_mm, hs_mm, ci_mm, y_mm,
    threads=24,
):
    t1 = time.time()
    n_tf = len(tr_h)
    n_past = int(past_mask.sum())
    H_vocab = np.unique(q_hid_raw[q_hid_raw > 0])
    C_vocab = np.unique(q_cid_raw[q_cid_raw > 0])
    n_H, n_C = len(H_vocab), len(C_vocab)

    h_len_norm = (1.0 / np.sqrt(tr_h.astype(np.float32) + 12.0)).astype(np.float32)
    days_ago = np.maximum(0.0, (float(cutoff_ts) - tr_ts) / 86400.0).astype(np.float32)
    tf_rec_w = np.ascontiguousarray(np.exp(-0.20 * days_ago), dtype=np.float32)

    at_k, at_f, bh_k, bh_f = [], [], [], []
    as2_k, as2_f, bs2_k, bs2_f = [], [], [], []
    atx_k, atx_f, btx_k, btx_f = [], [], [], []

    # Strictly causal ev10 accumulators over C_vocab!
    ev_tot = np.zeros(n_C, dtype=np.float32)
    ev_t3  = np.zeros(n_C, dtype=np.float32)
    ev_t7  = np.zeros(n_C, dtype=np.float32)
    ev_s2  = np.zeros(n_C, dtype=np.float32)
    ev_s3  = np.zeros(n_C, dtype=np.float32)
    ev_s9  = np.zeros(n_C, dtype=np.float32)
    ev_s12 = np.zeros(n_C, dtype=np.float32)

    CHUNK_F = 120_000
    for f0 in range(0, n_tf, CHUNK_F):
        f1 = min(n_tf, f0 + CHUNK_F)
        pm_c = past_mask[f0:f1]
        if not pm_c.any():
            continue
        hs, he = int(ho[f0]), int(ho[f1])
        if hs == he:
            continue
        hi = np.asarray(hi_mm[hs:he])
        ht = np.asarray(ht_mm[hs:he])
        src = np.asarray(hs_mm[hs:he])
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_h[f0:f1])
        is_p = np.repeat(pm_c, tr_h[f0:f1])
        is_s2 = is_p & (src == 2)
        is_tx = is_p & (ht != 1)

        mh = map_ids(hi, H_vocab)
        ok = is_p & (mh >= 0)
        if ok.any():
            at_k.append(mh[ok]); at_f.append(fl[ok])
            ok2 = ok & is_s2
            if ok2.any(): as2_k.append(mh[ok2]); as2_f.append(fl[ok2])
            okx = ok & is_tx
            if okx.any(): atx_k.append(mh[okx]); atx_f.append(fl[okx])

        mc = map_ids(hi, C_vocab)
        ok = is_p & (mc >= 0)
        if ok.any():
            mc_ok = mc[ok]
            ht_ok = ht[ok]
            sr_ok = src[ok]
            ev_tot += np.bincount(mc_ok, minlength=n_C)
            ev_t3  += np.bincount(mc_ok, weights=(ht_ok == 3).astype(np.float32), minlength=n_C)
            ev_t7  += np.bincount(mc_ok, weights=(ht_ok == 7).astype(np.float32), minlength=n_C)
            ev_s2  += np.bincount(mc_ok, weights=(sr_ok == 2).astype(np.float32), minlength=n_C)
            ev_s3  += np.bincount(mc_ok, weights=(sr_ok == 3).astype(np.float32), minlength=n_C)
            ev_s9  += np.bincount(mc_ok, weights=(sr_ok == 9).astype(np.float32), minlength=n_C)
            ev_s12 += np.bincount(mc_ok, weights=(sr_ok == 12).astype(np.float32), minlength=n_C)

            bh_k.append(mc_ok); bh_f.append(fl[ok])
            ok2 = ok & is_s2
            if ok2.any(): bs2_k.append(mc[ok2]); bs2_f.append(fl[ok2])
            okx = ok & is_tx
            if okx.any(): btx_k.append(mc[okx]); btx_f.append(fl[okx])

    def build_wcsr(kl, fl, n_keys, max_df):
        if not kl:
            return np.zeros(n_keys + 1, np.int64), np.zeros(0, np.int32), np.zeros(0, np.float32)
        k, f = dedup(np.concatenate(kl), np.concatenate(fl))
        ptr, tf = build_csr_from_pairs(k, f, n_keys, max_df=max_df)
        df = np.diff(ptr).astype(np.float32)
        idf = np.where(df > 0, 1.0 / np.log(2.0 + df), 0.0).astype(np.float32)
        tw = np.ascontiguousarray(np.repeat(idf, np.diff(ptr)) * h_len_norm[tf], dtype=np.float32)
        return ptr, tf, tw

    at_ptr, at_tf, at_tw = build_wcsr(at_k, at_f, n_H, 10000); del at_k, at_f
    as2_ptr, as2_tf, as2_tw = build_wcsr(as2_k, as2_f, n_H, 8000); del as2_k, as2_f
    atx_ptr, atx_tf, atx_tw = build_wcsr(atx_k, atx_f, n_H, 8000); del atx_k, atx_f

    def build_bcsr(kl, fl, n_keys, max_df):
        if not kl:
            return np.zeros(n_keys + 1, np.int64), np.zeros(0, np.int32)
        k, f = dedup(np.concatenate(kl), np.concatenate(fl))
        return build_csr_from_pairs(k, f, n_keys, max_df=max_df)

    bh_ptr, bh_tf = build_bcsr(bh_k, bh_f, n_C, 15000); del bh_k, bh_f
    bs2_ptr, bs2_tf = build_bcsr(bs2_k, bs2_f, n_C, 12000); del bs2_k, bs2_f
    btx_ptr, btx_tf = build_bcsr(btx_k, btx_f, n_C, 12000); del btx_k, btx_f

    # Click & Impression CSRs strictly from past_mask
    bc_k, bc_f, bi_k, bi_f = [], [], [], []
    for f0 in range(0, n_tf, CHUNK_F):
        f1 = min(n_tf, f0 + CHUNK_F)
        pm_c = past_mask[f0:f1]
        if not pm_c.any():
            continue
        cs, ce = int(co[f0]), int(co[f1])
        mc = map_ids(np.asarray(ci_mm[cs:ce]), C_vocab)
        is_p = np.repeat(pm_c, tr_m[f0:f1])
        ok = is_p & (mc >= 0)
        if not ok.any():
            continue
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_m[f0:f1])
        bi_k.append(mc[ok]); bi_f.append(fl[ok])
        oky = ok & (np.asarray(y_mm[cs:ce]) > 0)
        if oky.any():
            bc_k.append(mc[oky]); bc_f.append(fl[oky])
    bclk_ptr, bclk_tf = build_bcsr(bc_k, bc_f, n_C, 10000); del bc_k, bc_f
    bimp_ptr, bimp_tf = build_bcsr(bi_k, bi_f, n_C, 20000); del bi_k, bi_f

    q_hid = map_ids(q_hid_raw, H_vocab)
    q_cid = map_ids(q_cid_raw, C_vocab)
    n_q_feeds = len(q_co) - 1
    out_gk = np.empty((len(q_cid), 16), dtype=np.float32)

    p64 = ctypes.POINTER(ctypes.c_int64); p32 = ctypes.POINTER(ctypes.c_int32)
    p8  = ctypes.POINTER(ctypes.c_int8);  pf  = ctypes.POINTER(ctypes.c_float)
    lib.compute_graph_knn_v4(
        n_q_feeds, n_tf,
        q_ho.ctypes.data_as(p64), q_hid.ctypes.data_as(p32), q_hcat.ctypes.data_as(p8), q_htype.ctypes.data_as(p8), q_hsrc.ctypes.data_as(p8),
        q_co.ctypes.data_as(p64), q_cid.ctypes.data_as(p32), q_ccat.ctypes.data_as(p8),
        tf_rec_w.ctypes.data_as(pf),
        at_ptr.ctypes.data_as(p64), at_tf.ctypes.data_as(p32), at_tw.ctypes.data_as(pf),
        bh_ptr.ctypes.data_as(p64), bh_tf.ctypes.data_as(p32),
        as2_ptr.ctypes.data_as(p64), as2_tf.ctypes.data_as(p32), as2_tw.ctypes.data_as(pf),
        bs2_ptr.ctypes.data_as(p64), bs2_tf.ctypes.data_as(p32),
        atx_ptr.ctypes.data_as(p64), atx_tf.ctypes.data_as(p32), atx_tw.ctypes.data_as(pf),
        btx_ptr.ctypes.data_as(p64), btx_tf.ctypes.data_as(p32),
        bclk_ptr.ctypes.data_as(p64), bclk_tf.ctypes.data_as(p32),
        bimp_ptr.ctypes.data_as(p64), bimp_tf.ctypes.data_as(p32),
        out_gk.ctypes.data_as(pf), threads,
    )

    # Rate-normalized ev10 per-item lookup (exact parity across sdays=5, 10, 14!)
    day_scale = float(sdays) / 5.0
    denom = ev_tot + 5.0
    ev_tbl = np.column_stack([
        ev_t3 / denom,
        ev_t7 / denom,
        np.log1p(ev_s2 / day_scale),  ev_s2 / denom,
        np.log1p(ev_s3 / day_scale),  ev_s3 / denom,
        np.log1p(ev_s9 / day_scale),  ev_s9 / denom,
        np.log1p(ev_s12 / day_scale), ev_s12 / denom,
    ]).astype(np.float32)
    out_ev = np.zeros((len(q_cid), 10), dtype=np.float32)
    ok_c = q_cid >= 0
    out_ev[ok_c] = ev_tbl[q_cid[ok_c]]

    out = np.hstack([out_gk, out_ev]).astype(np.float16)
    print(f"  Stage (past_f={n_past:,}, sdays={sdays:2.0f}, q_feeds={n_q_feeds:,}, q_rows={len(q_cid):,}) done in {time.time()-t1:.1f}s | b90 nz={(out_gk[:,1]!=0).mean():.3f} mean={out_gk[:,1].mean():.3f}", flush=True)
    return out


def gather_train_subset(feeds, tr_h, tr_m, ho, co, hi_mm, hc_mm, ht_mm, hs_mm, ci_mm, cc_mm):
    q_m = tr_m[feeds]
    q_h = tr_h[feeds]
    q_co = np.ascontiguousarray(np.r_[0, np.cumsum(q_m, dtype=np.int64)], dtype=np.int64)
    q_ho = np.ascontiguousarray(np.r_[0, np.cumsum(q_h, dtype=np.int64)], dtype=np.int64)
    c_rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in feeds])
    h_rows = np.concatenate([np.arange(ho[f], ho[f + 1], dtype=np.int64) for f in feeds])
    q_hid = np.asarray(hi_mm[h_rows], dtype=np.int32)
    q_hcat = np.ascontiguousarray(hc_mm[h_rows], dtype=np.int8)
    q_htype = np.ascontiguousarray(ht_mm[h_rows], dtype=np.int8)
    q_hsrc = np.ascontiguousarray(hs_mm[h_rows], dtype=np.int8)
    q_cid = np.asarray(ci_mm[c_rows], dtype=np.int32)
    q_ccat = np.ascontiguousarray(cc_mm[c_rows], dtype=np.int8)
    return q_ho, q_hid, q_hcat, q_htype, q_hsrc, q_co, q_cid, q_ccat


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    lib = load_lib()

    tr_h = np.load(NN / "train/h.npy")
    tr_m = np.load(NN / "train/m.npy")
    tr_ts = np.load(NN / "train/timestamp.npy").astype(np.int64)
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    ho = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]
    co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    hi_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    hc_mm = np.load(NN / "train/history__category_id.npy", mmap_mode="r")
    ht_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    hs_mm = np.load(NN / "train/history__event_source.npy", mmap_mode="r")
    ci_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    cc_mm = np.load(NN / "train/category_id.npy", mmap_mode="r")
    y_mm  = np.load(NN / "train/target.npy", mmap_mode="r")

    c0, c1 = STAT_CUTOFFS[0], STAT_CUTOFFS[1]
    pm0 = tr_ts <= c0
    pm1 = tr_ts <= c1
    pm_all = np.ones(len(tr_m), dtype=bool)

    f_s1 = np.flatnonzero((adv >= 0.50) & (tr_ts > c0) & (tr_ts <= c1)).astype(np.int32)
    f_s2 = np.flatnonzero((adv >= 0.50) & (tr_ts > c1)).astype(np.int32)
    feeds_292k = np.concatenate([f_s1, f_s2]).astype(np.int32)
    print(f"292k randomized feeds: total={len(feeds_292k):,} (Stage1={len(f_s1):,} from {pm0.sum():,} past, Stage2={len(f_s2):,} from {pm1.sum():,} past)", flush=True)
    np.save(OUT / "feeds_292k.npy", feeds_292k)

    # Stage 1: Sep 11..15 from Sep 5..10
    q1 = gather_train_subset(f_s1, tr_h, tr_m, ho, co, hi_mm, hc_mm, ht_mm, hs_mm, ci_mm, cc_mm)
    out_s1 = compute_stage(lib, pm0, c0, 5.0, *q1, tr_h, tr_m, tr_ts, ho, co, hi_mm, ht_mm, hs_mm, ci_mm, y_mm, threads=24)
    del q1

    # Stage 2: Sep 16..19 from Sep 5..15
    q2 = gather_train_subset(f_s2, tr_h, tr_m, ho, co, hi_mm, hc_mm, ht_mm, hs_mm, ci_mm, cc_mm)
    out_s2 = compute_stage(lib, pm1, c1, 10.0, *q2, tr_h, tr_m, tr_ts, ho, co, hi_mm, ht_mm, hs_mm, ci_mm, y_mm, threads=24)
    del q2

    out_tr = np.concatenate([out_s1, out_s2], axis=0)
    del out_s1, out_s2
    np.save(OUT / "train_292k_gk_ev.npy", out_tr)
    print(f"Saved train_292k_gk_ev.npy {out_tr.shape} ({out_tr.nbytes/1e9:.2f} GB)", flush=True)
    del out_tr

    # Exact matching val & test (sdays=14.0, past = ALL train feeds!)
    for sp in ("val", "test"):
        ms = np.load(NN / sp / "m.npy")
        hs = np.load(NN / sp / "h.npy")
        q_co = np.ascontiguousarray(np.r_[0, np.cumsum(ms, dtype=np.int64)], dtype=np.int64)
        q_ho = np.ascontiguousarray(np.r_[0, np.cumsum(hs, dtype=np.int64)], dtype=np.int64)
        q_hid = np.load(NN / sp / "history__item_id.npy")
        q_hcat = np.ascontiguousarray(np.load(NN / sp / "history__category_id.npy"), dtype=np.int8)
        q_htype = np.ascontiguousarray(np.load(NN / sp / "history__event_type.npy"), dtype=np.int8)
        q_hsrc = np.ascontiguousarray(np.load(NN / sp / "history__event_source.npy"), dtype=np.int8)
        q_cid = np.load(NN / sp / "item_id.npy")
        q_ccat = np.ascontiguousarray(np.load(NN / sp / "category_id.npy"), dtype=np.int8)
        out_sp = compute_stage(
            lib, pm_all, int(tr_ts.max()), 14.0,
            q_ho, q_hid, q_hcat, q_htype, q_hsrc, q_co, q_cid, q_ccat,
            tr_h, tr_m, tr_ts, ho, co, hi_mm, ht_mm, hs_mm, ci_mm, y_mm, threads=24,
        )
        np.save(OUT / f"{sp}_gk_ev.npy", out_sp)

    (OUT / "feature_names.json").write_text(json.dumps(ALL_26_NAMES, indent=2))
    print(f"ALL 292K CAUSAL GRAPH-KNN v4 + EV10 COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
