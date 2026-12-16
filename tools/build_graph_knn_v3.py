"""Build & Audit Graph KNN v3: Older-User-History (1500-cap!) Graph KNN + Exact Sparse Top-48 2-Hop Expansion!
Saves runs/v042/graph_knn_v3/{val,test}_graph_knn_v3.npy (10 features) + immediate listwise audit over v042a!
"""

import ctypes
import json
import time
from pathlib import Path

import numpy as np

from tools.build_item_knn_graph import build_csr_from_pairs, build_query_hist_weights, map_ids
from tools.make_sub3 import zscore
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
OUT = Path("runs/v042/graph_knn_v3")

KNN3_NAMES = [
    "g3_oldh_lin", "g3_oldh_sq", "g3_oldh_logcos", "g3_oldh_maxsim", "g3_oldh_coimp_lcos",
    "g3_hop2_lin", "g3_hop2_logcos", "g3_hop2_maxsim", "g3_hop2_coimp_lcos", "g3_hop2_contrast",
]


def load_lib():
    lib = ctypes.CDLL(str(Path("tools/lib_item_knn_2hop_oldh.so").resolve()))
    lib.compute_graph_knn_v3.argtypes = [
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]
    lib.compute_graph_knn_v3.restype = None
    return lib


def build_older_user_histories(vocab):
    """Collect up to 512 most-recent OLDER train history items for every val+test user_id > 0!"""
    t0 = time.time()
    v_uid, t_uid = np.load(NN / "val/user_id.npy"), np.load(NN / "test/user_id.npy")
    need_u = np.unique(np.concatenate([v_uid[v_uid > 0], t_uid[t_uid > 0]]))
    n_nu = len(need_u)

    tr_uid = np.load(NN / "train/user_id.npy")
    tr_ts = np.load(NN / "train/timestamp.npy")
    tr_h = np.load(NN / "train/h.npy")
    tr_ho = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]
    upos = np.searchsorted(need_u, tr_uid)
    uok = (tr_uid > 0) & (upos < n_nu) & (need_u[np.minimum(upos, n_nu - 1)] == tr_uid)
    mf = np.flatnonzero(uok)
    # Sort matched train feeds by (user_id, -timestamp) -> most recent first!
    ord_f = mf[np.lexsort((-tr_ts[mf], tr_uid[mf]))]
    hi_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    ht_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")

    # Map user_id -> (list of dense vocab ids, weights) capped at 400 unique items per user!
    u_items = {}
    for f in ord_f:
        u = int(tr_uid[f])
        lst = u_items.get(u)
        if lst is None:
            lst = []
            u_items[u] = lst
        if len(lst) >= 400:
            continue
        hs, he = int(tr_ho[f]), int(tr_ho[f + 1])
        if hs == he:
            continue
        hi = np.asarray(hi_mm[hs:he])
        ht = np.asarray(ht_mm[hs:he])
        mv = map_ids(hi, vocab)
        for v, t in zip(mv, ht):
            if v >= 0:
                lst.append((int(v), 1.6 if t != 1 else 1.0))
                if len(lst) >= 400:
                    break
    print(f"Collected older train histories for {len(u_items):,}/{n_nu:,} users in {time.time()-t0:.1f}s", flush=True)
    return u_items


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    lib = load_lib()

    v_hi, t_hi = np.load(NN / "val/history__item_id.npy"), np.load(NN / "test/history__item_id.npy")
    v_ci, t_ci = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    vocab = np.unique(np.concatenate([v_hi[v_hi > 0], t_hi[t_hi > 0], v_ci[v_ci > 0], t_ci[t_ci > 0]]))
    n_V = len(vocab)
    print(f"Unified Graph KNN v3 vocab: {n_V:,}", flush=True)

    u_oldh = build_older_user_histories(vocab)

    # Stream train histories -> A^T (vocab -> tf) AND A_row (tf -> recent-32 vocab items)!
    tr_h = np.load(NN / "train/h.npy")
    tr_m = np.load(NN / "train/m.npy")
    n_tf = len(tr_h)
    ho = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]
    co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    h_len_norm = (1.0 / np.sqrt(tr_h.astype(np.float32) + 12.0)).astype(np.float32)

    hi_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    at_k, at_f, ar_f, ar_v = [], [], [], []
    CHUNK_F = 150_000
    for f0 in range(0, n_tf, CHUNK_F):
        f1 = min(n_tf, f0 + CHUNK_F)
        hs, he = int(ho[f0]), int(ho[f1])
        if hs == he:
            continue
        hi = np.asarray(hi_mm[hs:he])
        mv = map_ids(hi, vocab)
        ok = mv >= 0
        if not ok.any():
            continue
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_h[f0:f1])
        pos_in_f = np.arange(hs, he, dtype=np.int64) - np.repeat(ho[f0:f1], tr_h[f0:f1])
        at_k.append(mv[ok]); at_f.append(fl[ok])
        ok32 = ok & (pos_in_f < 32)
        if ok32.any():
            ar_f.append(fl[ok32]); ar_v.append(mv[ok32])

    def dedup(k, f):
        u = np.unique((k.astype(np.uint64) << 24) | f.astype(np.uint64))
        return (u >> 24).astype(np.int32), (u & 0xFFFFFF).astype(np.int32)

    ak, af = dedup(np.concatenate(at_k), np.concatenate(at_f))
    del at_k, at_f
    at_ptr, at_tf = build_csr_from_pairs(ak, af, n_V, max_df=10000)
    del ak, af
    at_df = np.diff(at_ptr).astype(np.float32)
    vid_idf = np.where((at_df >= 2) & (at_df <= 10000), 1.0 / np.log(2.0 + at_df), 0.0).astype(np.float32)
    at_tw = np.ascontiguousarray(np.repeat(vid_idf, np.diff(at_ptr)) * h_len_norm[at_tf], dtype=np.float32)

    # A_row CSR (tf -> recent-32 items with active idf > 0)
    rf = np.concatenate(ar_f); rv = np.concatenate(ar_v)
    del ar_f, ar_v
    ok_r = vid_idf[rv] > 0
    rf, rv = rf[ok_r], rv[ok_r]
    ar_ptr, ar_vid = build_csr_from_pairs(rf, rv, n_tf, max_df=None)
    del rf, rv
    print(f"Built A^T (nnz={len(at_tf):,}) & A_row32 (nnz={len(ar_vid):,}) in {time.time()-t0:.1f}s", flush=True)

    # B_i^T (impressions for contrast!)
    iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    bi_k, bi_f = [], []
    for f0 in range(0, n_tf, CHUNK_F):
        f1 = min(n_tf, f0 + CHUNK_F)
        cs, ce = int(co[f0]), int(co[f1])
        mc = map_ids(np.asarray(iid_mm[cs:ce]), vocab)
        ok = mc >= 0
        if ok.any():
            fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_m[f0:f1])
            bi_k.append(mc[ok]); bi_f.append(fl[ok])
    bk, bf = dedup(np.concatenate(bi_k), np.concatenate(bi_f))
    del bi_k, bi_f
    bi_ptr, bi_tf = build_csr_from_pairs(bk, bf, n_V, max_df=20000)
    del bk, bf
    print(f"Built B_imp (nnz={len(bi_tf):,}) in {time.time()-t0:.1f}s", flush=True)

    res = {}
    for sp in ("val", "test"):
        t1 = time.time()
        ms = np.load(NN / sp / "m.npy")
        hs = np.load(NN / sp / "h.npy")
        uid = np.load(NN / sp / "user_id.npy")
        iid = np.load(NN / sp / "item_id.npy")
        hiid = np.load(NN / sp / "history__item_id.npy")
        htype = np.load(NN / sp / "history__event_type.npy")
        q_co = np.ascontiguousarray(np.r_[0, np.cumsum(ms, dtype=np.int64)], dtype=np.int64)
        q_ho, q_hw = build_query_hist_weights(hs, htype, max_h=96)
        q_hid = map_ids(hiid, vocab)
        q_cid = map_ids(iid, vocab)

        # Build older-history flat arrays for each feed (strictly excluding items already in current feed's history!)
        q_oo = np.zeros(len(ms) + 1, dtype=np.int64)
        oid_l, ow_l = [], []
        for f in range(len(ms)):
            u = int(uid[f])
            lst = u_oldh.get(u)
            if lst:
                cur_set = set(q_hid[q_ho[f] : q_ho[f + 1]].tolist())
                seen = set()
                k_rank = 0
                for v, wt in lst:
                    if v in cur_set or v in seen:
                        continue
                    seen.add(v)
                    oid_l.append(v)
                    ow_l.append(wt * (0.985 ** min(k_rank, 250)))
                    k_rank += 1
                    if k_rank >= 160:
                        break
            q_oo[f + 1] = len(oid_l)
        q_oid = np.ascontiguousarray(oid_l, dtype=np.int32)
        q_ow = np.ascontiguousarray(ow_l, dtype=np.float32)

        out = np.empty((len(iid), 10), dtype=np.float32)
        lib.compute_graph_knn_v3(
            len(ms), n_tf, n_V,
            q_ho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), q_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), q_hw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            q_oo.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), q_oid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), q_ow.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            q_co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), q_cid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            at_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), at_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), at_tw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ar_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ar_vid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), vid_idf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            bi_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), bi_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 24,
        )
        res[sp] = out
        np.save(OUT / f"{sp}_graph_knn_v3.npy", out)
        print(f"  [{sp}] Computed Graph KNN v3 {out.shape} (oldh_entries={len(q_oid):,}) in {time.time()-t1:.1f}s!", flush=True)

    (OUT / "feature_names.json").write_text(json.dumps(KNN3_NAMES, indent=2))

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

    print("\n=== GRAPH KNN v3 (OLDER-HISTORY + EXACT SPARSE 2-HOP) AUDIT OVER v037 ===")
    for j, nm in enumerate(KNN3_NAMES):
        fv, ft = res["val"][:, j].astype(np.float64), res["test"][:, j].astype(np.float64)
        fz = zscore(fv, m_v)
        z_a = (resid * fz).sum() / np.sqrt(((resid * fz) ** 2).sum() + 1e-12)
        z_l = (resid[r_late] * fz[r_late]).sum() / np.sqrt(((resid[r_late] * fz[r_late]) ** 2).sum() + 1e-12)
        z_f = (resid[fresh_v] * fz[fresh_v]).sum() / np.sqrt(((resid[fresh_v] * fz[fresh_v]) ** 2).sum() + 1e-12)
        print("  %-20s | z=%+6.2fσ (late=%+5.2fσ fresh=%+5.2fσ) | nz v/t=%.3f/%.3f mean v/t=%+.3f/%+.3f std v/t=%.3f/%.3f" % (
            nm, z_a, z_l, z_f, (fv != 0).mean(), (ft != 0).mean(), fv.mean(), ft.mean(), fv.std(), ft.std()
        ))
    print(f"TOTAL GRAPH KNN v3 RUNTIME: {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
