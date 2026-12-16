"""Build & Audit Graph KNN v4: RP3beta Popularity-Damped (beta=0.75, 0.90) + Time-Recency Exponential Decay
+ Search-Source (s2) Co-History + TX-to-TX Co-Intent + RP3beta Click-vs-Imp Contrast + Same-Cat RP3beta!
Saves runs/v042/graph_knn_v4/{val,test}_graph_knn_v4.npy (16 features) + immediate listwise audit over v037!
"""

import ctypes
import json
import time
from pathlib import Path

import numpy as np

from tools.build_item_knn_graph import build_csr_from_pairs, map_ids
from tools.make_sub3 import zscore
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
OUT = Path("runs/v042/graph_knn_v4")

KNN4_NAMES = [
    "g4_rp3_b75_log", "g4_rp3_b90_log", "g4_rp3_pow135_b75",
    "g4_rec_logcos", "g4_rec_rp3_b75", "g4_rec_pow_b75", "g4_rec_maxsim",
    "g4_s2_rp3_log", "g4_s2_maxsim",
    "g4_tx2tx_rp3_log", "g4_tx2tx_maxsim",
    "g4_clk_rp3_b75", "g4_clk_rec_rp3",
    "g4_rp3_hist_m_imp", "g4_rp3_clk_m_imp",
    "g4_samecat_rp3_rec",
]


def load_lib():
    lib = ctypes.CDLL(str(Path("tools/lib_item_knn_rp3_rec.so").resolve()))
    p64 = ctypes.POINTER(ctypes.c_int64)
    p32 = ctypes.POINTER(ctypes.c_int32)
    p8  = ctypes.POINTER(ctypes.c_int8)
    pf  = ctypes.POINTER(ctypes.c_float)
    lib.compute_graph_knn_v4.argtypes = [
        ctypes.c_int64, ctypes.c_int64,
        p64, p32, p8, p8, p8,
        p64, p32, p8,
        pf,
        p64, p32, pf,
        p64, p32,
        p64, p32, pf,
        p64, p32,
        p64, p32, pf,
        p64, p32,
        p64, p32,
        p64, p32,
        pf, ctypes.c_int,
    ]
    lib.compute_graph_knn_v4.restype = None
    return lib


def dedup(k, f):
    if len(k) == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32)
    u = np.unique((k.astype(np.uint64) << 24) | f.astype(np.uint64))
    return (u >> 24).astype(np.int32), (u & 0xFFFFFF).astype(np.int32)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    lib = load_lib()

    v_hi, t_hi = np.load(NN / "val/history__item_id.npy"), np.load(NN / "test/history__item_id.npy")
    v_ci, t_ci = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    H_vocab = np.unique(np.concatenate([v_hi[v_hi > 0], t_hi[t_hi > 0]]))
    C_vocab = np.unique(np.concatenate([v_ci[v_ci > 0], t_ci[t_ci > 0]]))
    n_H, n_C = len(H_vocab), len(C_vocab)

    tr_h = np.load(NN / "train/h.npy")
    tr_m = np.load(NN / "train/m.npy")
    tr_ts = np.load(NN / "train/timestamp.npy").astype(np.int64)
    n_tf = len(tr_h)
    ho = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]
    co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    h_len_norm = (1.0 / np.sqrt(tr_h.astype(np.float32) + 12.0)).astype(np.float32)
    # Exponential time-recency decay relative to end of train (Sep 19 23:59)
    days_ago = np.maximum(0.0, (tr_ts.max() - tr_ts) / 86400.0).astype(np.float32)
    tf_rec_w = np.ascontiguousarray(np.exp(-0.20 * days_ago), dtype=np.float32)

    hi_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    ht_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    hs_mm = np.load(NN / "train/history__event_source.npy", mmap_mode="r")
    at_k, at_f, bh_k, bh_f = [], [], [], []
    as2_k, as2_f, bs2_k, bs2_f = [], [], [], []
    atx_k, atx_f, btx_k, btx_f = [], [], [], []

    CHUNK_F = 120_000
    for f0 in range(0, n_tf, CHUNK_F):
        f1 = min(n_tf, f0 + CHUNK_F)
        hs, he = int(ho[f0]), int(ho[f1])
        if hs == he: continue
        hi = np.asarray(hi_mm[hs:he])
        ht = np.asarray(ht_mm[hs:he])
        src = np.asarray(hs_mm[hs:he])
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_h[f0:f1])
        is_s2 = (src == 2)
        is_tx = (ht != 1)

        mh = map_ids(hi, H_vocab)
        ok = mh >= 0
        if ok.any():
            at_k.append(mh[ok]); at_f.append(fl[ok])
            ok_s2 = ok & is_s2
            if ok_s2.any(): as2_k.append(mh[ok_s2]); as2_f.append(fl[ok_s2])
            ok_tx = ok & is_tx
            if ok_tx.any(): atx_k.append(mh[ok_tx]); atx_f.append(fl[ok_tx])

        mc = map_ids(hi, C_vocab)
        ok = mc >= 0
        if ok.any():
            bh_k.append(mc[ok]); bh_f.append(fl[ok])
            ok_s2 = ok & is_s2
            if ok_s2.any(): bs2_k.append(mc[ok_s2]); bs2_f.append(fl[ok_s2])
            ok_tx = ok & is_tx
            if ok_tx.any(): btx_k.append(mc[ok_tx]); btx_f.append(fl[ok_tx])

    def build_weighted_csr(kl, fl, n_keys, max_df):
        k, f = dedup(np.concatenate(kl), np.concatenate(fl))
        ptr, tf = build_csr_from_pairs(k, f, n_keys, max_df=max_df)
        df = np.diff(ptr).astype(np.float32)
        idf = np.where(df > 0, 1.0 / np.log(2.0 + df), 0.0).astype(np.float32)
        tw = np.ascontiguousarray(np.repeat(idf, np.diff(ptr)) * h_len_norm[tf], dtype=np.float32)
        return ptr, tf, tw

    at_ptr, at_tf, at_tw = build_weighted_csr(at_k, at_f, n_H, 10000); del at_k, at_f
    as2_ptr, as2_tf, as2_tw = build_weighted_csr(as2_k, as2_f, n_H, 8000); del as2_k, as2_f
    atx_ptr, atx_tf, atx_tw = build_weighted_csr(atx_k, atx_f, n_H, 8000); del atx_k, atx_f

    k, f = dedup(np.concatenate(bh_k), np.concatenate(bh_f)); del bh_k, bh_f
    bh_ptr, bh_tf = build_csr_from_pairs(k, f, n_C, max_df=15000); del k, f
    k, f = dedup(np.concatenate(bs2_k), np.concatenate(bs2_f)); del bs2_k, bs2_f
    bs2_ptr, bs2_tf = build_csr_from_pairs(k, f, n_C, max_df=12000); del k, f
    k, f = dedup(np.concatenate(btx_k), np.concatenate(btx_f)); del btx_k, btx_f
    btx_ptr, btx_tf = build_csr_from_pairs(k, f, n_C, max_df=12000); del k, f
    print(f"Built 6 history CSRs in {time.time()-t0:.1f}s (A_s2={len(as2_tf):,}, A_tx={len(atx_tf):,})", flush=True)

    # Stream train impressions -> B_clk (target==1) & B_imp!
    ci_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    bc_k, bc_f, bi_k, bi_f = [], [], [], []
    for f0 in range(0, n_tf, CHUNK_F):
        f1 = min(n_tf, f0 + CHUNK_F)
        cs, ce = int(co[f0]), int(co[f1])
        mc = map_ids(np.asarray(ci_mm[cs:ce]), C_vocab)
        ok = mc >= 0
        if not ok.any(): continue
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_m[f0:f1])
        bi_k.append(mc[ok]); bi_f.append(fl[ok])
        ok_y = ok & (np.asarray(y_mm[cs:ce]) > 0)
        if ok_y.any():
            bc_k.append(mc[ok_y]); bc_f.append(fl[ok_y])
    k, f = dedup(np.concatenate(bc_k), np.concatenate(bc_f)); del bc_k, bc_f
    bclk_ptr, bclk_tf = build_csr_from_pairs(k, f, n_C, max_df=10000); del k, f
    k, f = dedup(np.concatenate(bi_k), np.concatenate(bi_f)); del bi_k, bi_f
    bimp_ptr, bimp_tf = build_csr_from_pairs(k, f, n_C, max_df=20000); del k, f
    print(f"Built click & imp CSRs in {time.time()-t0:.1f}s (clk={len(bclk_tf):,}, imp={len(bimp_tf):,})", flush=True)

    res = {}
    p64 = ctypes.POINTER(ctypes.c_int64); p32 = ctypes.POINTER(ctypes.c_int32)
    p8  = ctypes.POINTER(ctypes.c_int8);  pf  = ctypes.POINTER(ctypes.c_float)
    for sp in ("val", "test"):
        t1 = time.time()
        ms = np.load(NN / sp / "m.npy")
        hs = np.load(NN / sp / "h.npy")
        q_co = np.ascontiguousarray(np.r_[0, np.cumsum(ms, dtype=np.int64)], dtype=np.int64)
        q_ho = np.ascontiguousarray(np.r_[0, np.cumsum(hs, dtype=np.int64)], dtype=np.int64)
        q_hid = map_ids(np.load(NN / sp / "history__item_id.npy"), H_vocab)
        q_hcat = np.ascontiguousarray(np.load(NN / sp / "history__category_id.npy"), dtype=np.int8)
        q_htype = np.ascontiguousarray(np.load(NN / sp / "history__event_type.npy"), dtype=np.int8)
        q_hsrc = np.ascontiguousarray(np.load(NN / sp / "history__event_source.npy"), dtype=np.int8)
        q_cid = map_ids(np.load(NN / sp / "item_id.npy"), C_vocab)
        q_ccat = np.ascontiguousarray(np.load(NN / sp / "category_id.npy"), dtype=np.int8)
        out = np.empty((len(q_cid), 16), dtype=np.float32)
        lib.compute_graph_knn_v4(
            len(ms), n_tf,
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
            out.ctypes.data_as(pf), 24,
        )
        res[sp] = out
        np.save(OUT / f"{sp}_graph_knn_v4.npy", out)
        print(f"  [{sp}] Computed Graph KNN v4 {out.shape} in {time.time()-t1:.1f}s!", flush=True)

    (OUT / "feature_names.json").write_text(json.dumps(KNN4_NAMES, indent=2))

    # Immediate listwise audit over v037!
    V = np.load("runs/v041/val.npz")
    y_v, m_v = V["y"], V["m"]
    s37 = V["s"] + 0.95 * V["b1"] + 1e3 * V["hits"] - 3.0 * V["neg"]
    fit_v, tune_v, late_v = splits()
    fresh_v = np.load(NN / "val/st_ic.npy") == 0
    r_late = np.repeat(late_v, m_v)
    st = np.r_[0, np.cumsum(m_v)[:-1]]
    ex = np.exp(np.clip(s37 - np.repeat(np.maximum.reduceat(s37, st), m_v), -30, 0))
    pr = ex / np.repeat(np.add.reduceat(ex, st), m_v)
    ky = np.repeat(np.add.reduceat(y_v, st), m_v)
    resid = y_v - pr * ky
    print("\n=== GRAPH KNN v4 (RP3beta + RECENCY + SEARCH-s2 + TX2TX + CLK-CONTRAST) AUDIT OVER v037 ===")
    for j, nm in enumerate(KNN4_NAMES):
        fv, ft = res["val"][:, j].astype(np.float64), res["test"][:, j].astype(np.float64)
        fz = zscore(fv, m_v)
        za = (resid * fz).sum() / np.sqrt(((resid * fz) ** 2).sum() + 1e-12)
        zl = (resid[r_late] * fz[r_late]).sum() / np.sqrt(((resid[r_late] * fz[r_late]) ** 2).sum() + 1e-12)
        zf = (resid[fresh_v] * fz[fresh_v]).sum() / np.sqrt(((resid[fresh_v] * fz[fresh_v]) ** 2).sum() + 1e-12)
        print(f"  {nm:20s} | z={za:+6.2f}σ (late={zl:+5.2f}σ fresh={zf:+5.2f}σ) | nz v/t={(fv!=0).mean():.3f}/{(ft!=0).mean():.3f} mean v/t={fv.mean():+.3f}/{ft.mean():+.3f} std v/t={fv.std():.3f}/{ft.std():.3f}")
    print(f"TOTAL GRAPH KNN v4 RUNTIME: {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
