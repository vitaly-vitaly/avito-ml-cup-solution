"""Build & Audit 64-Dim Collaborative Graph-SVD Embeddings over ALL 584M Train History Events!
Extends our +6.22σ 1-hop Exact Sparse Graph KNN (19% coverage) to MULTI-HOP SPECTRAL COLLABORATIVE EMBEDDINGS
(~55-65% coverage!), capturing hyper-local city/district/seller/query clusters across all 3.15M train feeds!

Runs in ~3-4 minutes via OpenMP C++ Randomized Power-Iteration SVD (D=64, oversampling=16, q=2)!
Saves runs/v042/graph_svd64/{val,test}_graph_svd64.npy (10 features) + immediate listwise audit over v037!
"""

import ctypes
import json
import time
from pathlib import Path

import numpy as np

from tools.build_item_knn_graph import map_ids
from tools.make_sub3 import zscore
from tools.score_global_choices import splits

NN = Path("artifacts/nn")
OUT = Path("runs/v042/graph_svd64")

GSVD_NAMES = [
    "gsvd_cos_h90", "gsvd_cos_h97", "gsvd_cos_htx",
    "gsvd_max1", "gsvd_top3", "gsvd_max16",
    "gsvd_samecat_cos", "gsvd_samecat_max1",
    "gsvd_slate_cos", "gsvd_item_norm",
]


def load_lib():
    lib = ctypes.CDLL(str(Path("tools/lib_graph_svd.so").resolve()))
    lib.spmm_csr_f32.argtypes = [
        ctypes.c_int64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]
    lib.spmm_csr_f32.restype = None
    lib.extract_graph_svd_features.argtypes = [
        ctypes.c_int64, ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]
    lib.extract_graph_svd_features.restype = None
    return lib


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    lib = load_lib()
    D = 64
    K = 80  # D + 16 oversampling
    THREADS = 24

    # 1. Unified vocab = ALL unique item_ids in val+test candidates OR val+test histories!
    v_hi, t_hi = np.load(NN / "val/history__item_id.npy"), np.load(NN / "test/history__item_id.npy")
    v_ci, t_ci = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    vocab = np.unique(np.concatenate([v_hi[v_hi > 0], t_hi[t_hi > 0], v_ci[v_ci > 0], t_ci[t_ci > 0]]))
    n_V = len(vocab)
    print(f"Unified val+test item vocab: {n_V:,}", flush=True)

    # 2. Stream ALL 584M train history events -> build feed-major CSR (A) AND item-major CSR (A^T)!
    tr_h = np.load(NN / "train/h.npy")
    n_tf = len(tr_h)
    ho = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]
    hiid_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")

    rows_l, cols_l = [], []
    CHUNK_F = 150_000
    for f0 in range(0, n_tf, CHUNK_F):
        f1 = min(n_tf, f0 + CHUNK_F)
        hs, he = int(ho[f0]), int(ho[f1])
        if hs == he:
            continue
        hi = np.asarray(hiid_mm[hs:he])
        mv = map_ids(hi, vocab)
        ok = mv >= 0
        if ok.any():
            fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_h[f0:f1])
            rows_l.append(fl[ok])
            cols_l.append(mv[ok])

    rr = np.concatenate(rows_l); cc = np.concatenate(cols_l)
    del rows_l, cols_l
    # Deduplicate (feed, item) pairs cleanly!
    code = (rr.astype(np.uint64) << 24) | cc.astype(np.uint64)
    del rr, cc
    code = np.unique(code)
    rr = (code >> 24).astype(np.int32)
    cc = (code & 0xFFFFFF).astype(np.int32)
    del code
    print(f"Streamed & deduped train history graph: nnz={len(rr):,} in {time.time()-t0:.1f}s", flush=True)

    # Filter items with df >= 2 (singletons have 0 collaborative neighbors -> pure noise!)
    df = np.bincount(cc, minlength=n_V).astype(np.int32)
    keep_edge = (df[cc] >= 2) & (df[cc] <= 30000)
    rr, cc = rr[keep_edge], cc[keep_edge]
    df = np.bincount(cc, minlength=n_V).astype(np.int32)
    fdeg = np.bincount(rr, minlength=n_tf).astype(np.int32)
    # Symmetric normalized PMI-like edge weight: 1 / (sqrt(fdeg + 5) * (df + 5)^0.45)!
    ew = (1.0 / (np.sqrt(fdeg[rr].astype(np.float32) + 5.0) * np.power(df[cc].astype(np.float32) + 5.0, 0.45))).astype(np.float32)
    print(f"Filtered collaborative graph (2<=df<=30k): nnz={len(rr):,}, active_items={(df>=2).sum():,} ({time.time()-t0:.1f}s)", flush=True)

    # Build A (row=feed, col=item) CSR — rr is already sorted!
    a_ptr = np.empty(n_tf + 1, dtype=np.int64); a_ptr[0] = 0
    np.cumsum(fdeg, out=a_ptr[1:])
    a_idx = np.ascontiguousarray(cc, dtype=np.int32)
    a_dat = np.ascontiguousarray(ew, dtype=np.float32)

    # Build A^T (row=item, col=feed) CSR
    ord_c = np.argsort(cc, kind="mergesort")
    at_ptr = np.empty(n_V + 1, dtype=np.int64); at_ptr[0] = 0
    np.cumsum(df, out=at_ptr[1:])
    at_idx = np.ascontiguousarray(rr[ord_c], dtype=np.int32)
    at_dat = np.ascontiguousarray(ew[ord_c], dtype=np.float32)
    del rr, cc, ew, ord_c
    print(f"Built A & A^T CSRs in {time.time()-t0:.1f}s", flush=True)

    # 3. Randomized Power-Iteration SVD (q=2 power steps -> ultra-accurate top-64 right singular vectors V!)
    rng = np.random.default_rng(42)
    Q = rng.standard_normal((n_V, K), dtype=np.float32)
    Q[df < 2] = 0.0
    Q, _ = np.linalg.qr(Q, mode="reduced")
    Q = np.ascontiguousarray(Q, dtype=np.float32)
    Y = np.empty((n_tf, K), dtype=np.float32)
    Z = np.empty((n_V, K), dtype=np.float32)

    for it in range(3):
        t1 = time.time()
        lib.spmm_csr_f32(n_tf, K, a_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), a_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), a_dat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), THREADS)
        lib.spmm_csr_f32(n_V, K, at_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), at_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), at_dat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Z.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), THREADS)
        Q, _ = np.linalg.qr(Z, mode="reduced")
        Q = np.ascontiguousarray(Q, dtype=np.float32)
        print(f"  Power iter {it+1}/3 done in {time.time()-t1:.1f}s", flush=True)

    # Final projection B = A * Q -> small Gram matrix B^T B = (K x K) -> exact top-D singular values & vectors!
    lib.spmm_csr_f32(n_tf, K, a_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), a_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), a_dat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Q.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), Y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), THREADS)
    gram = (Y.T @ Y).astype(np.float64)
    eigvals, eigvecs = np.linalg.eigh(gram)
    order = np.argsort(-eigvals)[:D]
    svals = np.sqrt(np.maximum(eigvals[order], 1e-12))
    # Use singular-value power alpha=0.5 (ProNE / spectral sweet spot balancing head & niche clusters!)
    W = (eigvecs[:, order] * np.power(svals, 0.5)[None, :]).astype(np.float32)
    V_emb = np.ascontiguousarray(Q @ W, dtype=np.float32)
    V_mag = np.linalg.norm(V_emb, axis=1).astype(np.float32)
    V_norm = np.ascontiguousarray(V_emb / np.maximum(V_mag[:, None], 1e-6), dtype=np.float32)
    del Q, Y, Z, a_ptr, a_idx, a_dat, at_ptr, at_idx, at_dat, V_emb
    print(f"Computed 64-dim Graph-SVD embeddings (top5 svals={svals[:5].round(2)}, s[63]={svals[-1]:.2f}) in {time.time()-t0:.1f}s!", flush=True)

    # 4. Extract 10 Graph-SVD features for BOTH val and test!
    active_mask = (df >= 2) & (V_mag > 1e-5)
    res = {}
    for sp in ("val", "test"):
        t1 = time.time()
        ms = np.load(NN / sp / "m.npy")
        hs = np.load(NN / sp / "h.npy")
        iid = np.load(NN / sp / "item_id.npy")
        ccat = np.ascontiguousarray(np.load(NN / sp / "category_id.npy"), dtype=np.int8)
        hiid = np.load(NN / sp / "history__item_id.npy")
        hcat = np.ascontiguousarray(np.load(NN / sp / "history__category_id.npy"), dtype=np.int8)
        htype = np.ascontiguousarray(np.load(NN / sp / "history__event_type.npy"), dtype=np.int8)
        co = np.ascontiguousarray(np.r_[0, np.cumsum(ms, dtype=np.int64)], dtype=np.int64)
        qho = np.ascontiguousarray(np.r_[0, np.cumsum(hs, dtype=np.int64)], dtype=np.int64)
        cid = map_ids(iid, vocab); cid[(cid >= 0) & (~active_mask[np.maximum(cid, 0)])] = -1
        hid = map_ids(hiid, vocab); hid[(hid >= 0) & (~active_mask[np.maximum(hid, 0)])] = -1
        out = np.empty((len(iid), 10), dtype=np.float32)
        lib.extract_graph_svd_features(
            len(ms), D,
            co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), cid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ccat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            qho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), hid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), hcat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), htype.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            V_norm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), V_mag.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), THREADS,
        )
        res[sp] = out
        np.save(OUT / f"{sp}_graph_svd64.npy", out)
        print(f"  [{sp}] Extracted Graph-SVD-64 features {out.shape} (cand cov={(cid>=0).mean():.3f}, hist cov={(hid>=0).mean():.3f}) in {time.time()-t1:.1f}s!", flush=True)

    (OUT / "feature_names.json").write_text(json.dumps(GSVD_NAMES, indent=2))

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

    print("\n=== 64-DIM COLLABORATIVE GRAPH-SVD LISTWISE AUDIT OVER v037 ===", flush=True)
    for j, nm in enumerate(GSVD_NAMES):
        fv, ft = res["val"][:, j].astype(np.float64), res["test"][:, j].astype(np.float64)
        fz = zscore(fv, m_v)
        z_all = (resid * fz).sum() / np.sqrt(((resid * fz) ** 2).sum() + 1e-12)
        z_lt = (resid[r_late] * fz[r_late]).sum() / np.sqrt(((resid[r_late] * fz[r_late]) ** 2).sum() + 1e-12)
        z_fr = (resid[fresh_v] * fz[fresh_v]).sum() / np.sqrt(((resid[fresh_v] * fz[fresh_v]) ** 2).sum() + 1e-12)
        print(f"  {nm:20s} | z={z_all:+6.2f}σ (late={z_lt:+5.2f}σ fresh={z_fr:+5.2f}σ) | nz v/t={(fv!=0).mean():.3f}/{(ft!=0).mean():.3f} mean v/t={fv.mean():+.3f}/{ft.mean():+.3f} std v/t={fv.std():.3f}/{ft.std():.3f}", flush=True)
    print(f"TOTAL GRAPH-SVD-64 RUNTIME: {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
