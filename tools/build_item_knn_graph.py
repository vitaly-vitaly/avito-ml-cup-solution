"""Build & audit Exact Sparse User-User / Item-Item Graph KNN + Nonlinear Swing + Local-Neighborhood CTR
over ALL 584 MILLION train history events + 246.7 MILLION train impressions + 3.7M train clicks
AND Same-Split LOO Graph KNN (for brand-new fresh test items!).

Saves zero-leakage 24-dim feature banks to runs/v042/graph_knn/{val,test}_graph_knn.npy!
"""

import ctypes
import json
import time
from pathlib import Path

import numpy as np

from tools.make_sub3 import zscore
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
OUT = Path("runs/v042/graph_knn")

KNN_NAMES_12 = [
    "knn_cohist_lin", "knn_cohist_sq", "knn_cohist_tx", "knn_cohist_cos",
    "knn_coclick_lin", "knn_coclick_sq", "knn_coimp_lin", "knn_coimp_sq",
    "knn_coimp_cos", "knn_local_ctr_eb", "knn_cohist_maxsim", "knn_coimp_maxsim",
]


def load_lib():
    lib = ctypes.CDLL(str(Path("tools/lib_item_knn_graph.so").resolve()))
    lib.compute_graph_knn.argtypes = [
        ctypes.c_int64, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]
    lib.compute_graph_knn.restype = None
    return lib


def build_csr_from_pairs(keys, vals, n_keys, max_df=None):
    """Build CSR (ptr, idx) from parallel int32 arrays (keys in [0, n_keys), vals = feed_id)."""
    if len(keys) == 0:
        return np.zeros(n_keys + 1, dtype=np.int64), np.zeros(0, dtype=np.int32)
    order = np.argsort(keys, kind="mergesort")
    ks = keys[order]
    vs = vals[order].astype(np.int32, copy=False)
    cnt = np.bincount(ks, minlength=n_keys).astype(np.int64)
    if max_df is not None:
        # Drop stopword items with df > max_df (zero out their slice cleanly)
        keep_k = cnt <= max_df
        if not keep_k.all():
            mask = keep_k[ks]
            ks, vs = ks[mask], vs[mask]
            cnt = np.where(keep_k, cnt, 0)
    ptr = np.empty(n_keys + 1, dtype=np.int64)
    ptr[0] = 0
    np.cumsum(cnt, out=ptr[1:])
    return ptr, np.ascontiguousarray(vs, dtype=np.int32)


def map_ids(arr, vocab):
    """Map int32/int64 item_id array to dense indices [0, len(vocab)) or -1 if absent."""
    n = len(vocab)
    pos = np.searchsorted(vocab, arr)
    ok = (arr > 0) & (pos < n) & (vocab[np.minimum(pos, n - 1)] == arr)
    out = np.full(len(arr), -1, dtype=np.int32)
    out[ok] = pos[ok].astype(np.int32)
    return out


def build_query_hist_weights(hs, htype, max_h=96):
    """Recency * event_type weight per query history event (keep most recent max_h + all tx!)."""
    n_f = len(hs)
    ho = np.r_[0, np.cumsum(hs, dtype=np.int64)]
    total = int(ho[-1])
    rank = np.arange(total, dtype=np.int32) - np.repeat(ho[:-1], hs).astype(np.int32)
    is_tx = (htype != 1)
    w = np.power(0.95, np.minimum(rank, 120)).astype(np.float32) * np.where(is_tx, 2.0, 1.0).astype(np.float32)
    w = np.where((rank < max_h) | is_tx, w, 0.0).astype(np.float32)
    return ho, w


def build_train_index(H_vocab, C_vocab, max_h_df=10000, max_c_df=20000):
    """Stream all 3.15M train feeds once to build A^T (hist->feeds) and B^T (cand->hist/tx/click/imp feeds)."""
    t0 = time.time()
    n_H, n_C = len(H_vocab), len(C_vocab)
    tr_m = np.load(NN / "train/m.npy")
    tr_h = np.load(NN / "train/h.npy")
    n_tf = len(tr_m)
    co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]
    h_len_norm = (1.0 / np.sqrt(tr_h.astype(np.float32) + 12.0)).astype(np.float32)

    # 1. Stream train HISTORY (584M events) in feed chunks -> collect (hid, tf) for A^T and (cid, tf, is_tx) for B_hist/B_tx!
    hiid_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    htype_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    at_k, at_f = [], []
    bh_k, bh_f = [], []
    bx_k, bx_f = [], []
    CHUNK_F = 100_000
    for f0 in range(0, n_tf, CHUNK_F):
        f1 = min(n_tf, f0 + CHUNK_F)
        hs, he = int(ho[f0]), int(ho[f1])
        if hs == he:
            continue
        hi = np.asarray(hiid_mm[hs:he])
        ht = np.asarray(htype_mm[hs:he])
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_h[f0:f1])
        # Map to H_vocab
        mh = map_ids(hi, H_vocab)
        ok_h = mh >= 0
        if ok_h.any():
            at_k.append(mh[ok_h])
            at_f.append(fl[ok_h])
        # Map to C_vocab
        mc = map_ids(hi, C_vocab)
        ok_c = mc >= 0
        if ok_c.any():
            bh_k.append(mc[ok_c])
            bh_f.append(fl[ok_c])
            ok_x = ok_c & (ht != 1)
            if ok_x.any():
                bx_k.append(mc[ok_x])
                bx_f.append(fl[ok_x])
    at_k = np.concatenate(at_k); at_f = np.concatenate(at_f)
    bh_k = np.concatenate(bh_k); bh_f = np.concatenate(bh_f)
    bx_k = np.concatenate(bx_k); bx_f = np.concatenate(bx_f)
    print(f"  Streamed 584M train hist -> A^T:{len(at_k):,} B_h:{len(bh_k):,} B_x:{len(bx_k):,} in {time.time()-t0:.1f}s", flush=True)

    # Deduplicate (key, feed) cleanly via uint64 sort? Fast enough to keep or dedup via unique on uint64!
    def dedup_pairs(k, f):
        u = (k.astype(np.uint64) << 24) | f.astype(np.uint64)
        u = np.unique(u)
        return (u >> 24).astype(np.int32), (u & 0xFFFFFF).astype(np.int32)

    at_k, at_f = dedup_pairs(at_k, at_f)
    bh_k, bh_f = dedup_pairs(bh_k, bh_f)
    bx_k, bx_f = dedup_pairs(bx_k, bx_f)
    at_ptr, at_tf = build_csr_from_pairs(at_k, at_f, n_H, max_df=max_h_df)
    del at_k, at_f
    # Precompute IDF * feed_len_norm weights for A^T!
    at_df = np.diff(at_ptr).astype(np.float32)
    idf_h = np.where(at_df > 0, 1.0 / np.log(2.0 + at_df), 0.0).astype(np.float32)
    at_tw = np.repeat(idf_h, np.diff(at_ptr)) * h_len_norm[at_tf]
    at_tw = np.ascontiguousarray(at_tw, dtype=np.float32)

    bh_ptr, bh_tf = build_csr_from_pairs(bh_k, bh_f, n_C, max_df=max_c_df)
    bx_ptr, bx_tf = build_csr_from_pairs(bx_k, bx_f, n_C, max_df=max_c_df)
    del bh_k, bh_f, bx_k, bx_f
    print(f"  Built history CSRs in {time.time()-t0:.1f}s (A^T nnz={len(at_tf):,}, B_h nnz={len(bh_tf):,})", flush=True)

    # 2. Stream train IMPRESSIONS & CLICKS (246.7M rows) -> B_click & B_imp!
    iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    bc_k, bc_f = [], []
    bi_k, bi_f = [], []
    for f0 in range(0, n_tf, CHUNK_F):
        f1 = min(n_tf, f0 + CHUNK_F)
        cs, ce = int(co[f0]), int(co[f1])
        ii = np.asarray(iid_mm[cs:ce])
        mc = map_ids(ii, C_vocab)
        ok_c = mc >= 0
        if not ok_c.any():
            continue
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_m[f0:f1])
        bi_k.append(mc[ok_c])
        bi_f.append(fl[ok_c])
        yy = np.asarray(y_mm[cs:ce])
        ok_y = ok_c & (yy == 1)
        if ok_y.any():
            bc_k.append(mc[ok_y])
            bc_f.append(fl[ok_y])
    bc_k, bc_f = dedup_pairs(np.concatenate(bc_k), np.concatenate(bc_f))
    bi_k, bi_f = dedup_pairs(np.concatenate(bi_k), np.concatenate(bi_f))
    bc_ptr, bc_tf = build_csr_from_pairs(bc_k, bc_f, n_C, max_df=max_c_df)
    bi_ptr, bi_tf = build_csr_from_pairs(bi_k, bi_f, n_C, max_df=max_c_df)
    del bc_k, bc_f, bi_k, bi_f
    print(f"  Built imp/click CSRs in {time.time()-t0:.1f}s (B_click nnz={len(bc_tf):,}, B_imp nnz={len(bi_tf):,})", flush=True)

    return n_tf, (at_ptr, at_tf, at_tw), (bh_ptr, bh_tf), (bx_ptr, bx_tf), (bc_ptr, bc_tf), (bi_ptr, bi_tf)


def run_split_same_loo(lib, sp, threads=24):
    """Strictly LOO (excluding self-feed AND same user_id) Same-Split Graph KNN -> works on BRAND-NEW fresh items!"""
    ms = np.load(NN / sp / "m.npy")
    hs = np.load(NN / sp / "h.npy")
    uid = np.load(NN / sp / "user_id.npy").astype(np.int64)
    iid = np.load(NN / sp / "item_id.npy")
    hiid = np.load(NN / sp / "history__item_id.npy")
    htype = np.load(NN / sp / "history__event_type.npy")
    n_f = len(ms)
    co = np.ascontiguousarray(np.r_[0, np.cumsum(ms, dtype=np.int64)], dtype=np.int64)
    ho, q_hw = build_query_hist_weights(hs, htype, max_h=128)
    h_len_norm = (1.0 / np.sqrt(hs.astype(np.float32) + 12.0)).astype(np.float32)

    H_v = np.unique(hiid[hiid > 0])
    C_v = np.unique(iid[iid > 0])
    q_hid = map_ids(hiid, H_v)
    q_cid = map_ids(iid, C_v)
    hf = np.repeat(np.arange(n_f, dtype=np.int32), hs)
    cf = np.repeat(np.arange(n_f, dtype=np.int32), ms)

    ok_h = q_hid >= 0
    at_ptr, at_tf = build_csr_from_pairs(q_hid[ok_h], hf[ok_h], len(H_v), max_df=2000)
    at_df = np.diff(at_ptr).astype(np.float32)
    idf_h = np.where(at_df > 0, 1.0 / np.log(2.0 + at_df), 0.0).astype(np.float32)
    rate_scale = n_f / 14225.0
    # Divide edge weight by rate_scale so LOO sim magnitudes match across val (14k feeds) and test (28.6k feeds)!
    at_tw = np.ascontiguousarray(np.repeat(idf_h, np.diff(at_ptr)) * h_len_norm[at_tf] / np.sqrt(rate_scale), dtype=np.float32)

    mc_h = map_ids(hiid, C_v)
    ok_ch = mc_h >= 0
    bh_ptr, bh_tf = build_csr_from_pairs(mc_h[ok_ch], hf[ok_ch], len(C_v), max_df=2000)
    ok_cx = ok_ch & (htype != 1)
    bx_ptr, bx_tf = build_csr_from_pairs(mc_h[ok_cx], hf[ok_cx], len(C_v), max_df=2000)
    empty_ptr = np.zeros(len(C_v) + 1, dtype=np.int64)
    empty_tf = np.zeros(0, dtype=np.int32)
    ok_ci = q_cid >= 0
    bi_ptr, bi_tf = build_csr_from_pairs(q_cid[ok_ci], cf[ok_ci], len(C_v), max_df=2000)

    out = np.empty((len(iid), 12), dtype=np.float32)
    lib.compute_graph_knn(
        n_f, n_f,
        ho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        q_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        q_hw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        uid.ctypes.data_as(ctypes.c_void_p),
        uid.ctypes.data_as(ctypes.c_void_p),
        1,
        at_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        at_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        at_tw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        q_cid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bh_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), bh_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bx_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), bx_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        empty_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), empty_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bi_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), bi_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), int(threads),
    )
    # Keep non-click 9 useful cols: 0,1,2,3 (cohist), 6,7,8 (coimp), 10,11 (maxsim)
    return out[:, [0, 1, 2, 3, 6, 7, 8, 10, 11]]


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    lib = load_lib()

    v_hi, t_hi = np.load(NN / "val/history__item_id.npy"), np.load(NN / "test/history__item_id.npy")
    v_ci, t_ci = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    H_vocab = np.unique(np.concatenate([v_hi[v_hi > 0], t_hi[t_hi > 0]]))
    C_vocab = np.unique(np.concatenate([v_ci[v_ci > 0], t_ci[t_ci > 0]]))
    print(f"Vocabs: |H_val+test|={len(H_vocab):,}, |C_val+test|={len(C_vocab):,}", flush=True)

    n_tf, (at_ptr, at_tf, at_tw), (bh_ptr, bh_tf), (bx_ptr, bx_tf), (bc_ptr, bc_tf), (bi_ptr, bi_tf) = build_train_index(H_vocab, C_vocab)

    res = {}
    for sp in ("val", "test"):
        t1 = time.time()
        ms = np.load(NN / sp / "m.npy")
        hs = np.load(NN / sp / "h.npy")
        iid = np.load(NN / sp / "item_id.npy")
        hiid = np.load(NN / sp / "history__item_id.npy")
        htype = np.load(NN / sp / "history__event_type.npy")
        co = np.ascontiguousarray(np.r_[0, np.cumsum(ms, dtype=np.int64)], dtype=np.int64)
        ho, q_hw = build_query_hist_weights(hs, htype, max_h=96)
        q_hid = map_ids(hiid, H_vocab)
        q_cid = map_ids(iid, C_vocab)
        out_tr = np.empty((len(iid), 12), dtype=np.float32)
        lib.compute_graph_knn(
            len(ms), n_tf,
            ho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            q_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            q_hw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            None, None, 0,
            at_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            at_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            at_tw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            q_cid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bh_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), bh_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bx_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), bx_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bc_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), bc_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bi_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), bi_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 24,
        )
        out_loo = run_split_same_loo(lib, sp, threads=24)
        res[sp] = np.hstack([out_tr, out_loo]).astype(np.float32)
        np.save(OUT / f"{sp}_graph_knn.npy", res[sp])
        print(f"  [{sp}] Computed 21 Graph KNN features {res[sp].shape} in {time.time()-t1:.1f}s!", flush=True)

    names = KNN_NAMES_12 + [f"loo_{KNN_NAMES_12[i]}" for i in (0, 1, 2, 3, 6, 7, 8, 10, 11)]
    (OUT / "feature_names.json").write_text(json.dumps(names, indent=2))

    # Immediate rigorous listwise audit over v037!
    V = np.load("runs/v041/val.npz")
    y_v, m_v = V["y"], V["m"]
    s37 = V["s"] + 0.95 * V["b1"] + 1e3 * V["hits"] - 3.0 * V["neg"]
    has_v = V["has"]
    fit_v, tune_v, late_v = splits()
    fresh_v = np.load(NN / "val/st_ic.npy") == 0
    r_late = np.repeat(late_v, m_v)
    st = np.r_[0, np.cumsum(m_v)[:-1]]
    ex = np.exp(np.clip(s37 - np.repeat(np.maximum.reduceat(s37, st), m_v), -30, 0))
    pr = ex / np.repeat(np.add.reduceat(ex, st), m_v)
    ky = np.repeat(np.add.reduceat(y_v, st), m_v)
    resid = y_v - pr * ky

    print("\n=== EXACT SPARSE GRAPH KNN (830M EVENTS + LOO) LISTWISE AUDIT OVER v037 ===", flush=True)
    for j, nm in enumerate(names):
        fv, ft = res["val"][:, j].astype(np.float64), res["test"][:, j].astype(np.float64)
        fz = zscore(fv, m_v)
        z_all = (resid * fz).sum() / np.sqrt(((resid * fz) ** 2).sum() + 1e-12)
        z_lt = (resid[r_late] * fz[r_late]).sum() / np.sqrt(((resid[r_late] * fz[r_late]) ** 2).sum() + 1e-12)
        z_fr = (resid[fresh_v] * fz[fresh_v]).sum() / np.sqrt(((resid[fresh_v] * fz[fresh_v]) ** 2).sum() + 1e-12)
        print(f"  {nm:22s} | z={z_all:+6.2f}σ (late={z_lt:+5.2f}σ fresh={z_fr:+5.2f}σ) | nz v/t={(fv!=0).mean():.3f}/{(ft!=0).mean():.3f} mean v/t={fv.mean():+.3f}/{ft.mean():+.3f} std v/t={fv.std():.3f}/{ft.std():.3f}", flush=True)
    print(f"TOTAL GRAPH KNN RUNTIME: {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
