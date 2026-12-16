"""Build & audit Graph KNN v2 (16 ultra-sharp collaborative graph features over ALL 584M train histories):
  - Recent-16 active-intent query (decay=0.82) -> Full train hist (lin, sq, logcos, maxsim)
  - High-intent TX-only query (event_type != 1) -> Full train hist (lin, logcos, maxsim)
  - Same-category restricted query (hcat == ccat) -> Full train hist (lin, logcos, maxsim)
  - Session-Windowed (train recent-24 ONLY!) -> exact same-session co-occurrence (lin, logcos, maxsim)
  - Directional Next-Item Transition (h happened BEFORE c in train user's history -> lin, logcos)
  - Slate-Coherence Graph KNN (other candidates in same slate -> train hist -> cand c, logcos)

Saves runs/v042/graph_knn_v2/{val,test}_graph_knn_v2.npy + feature_names.json!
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
OUT = Path("runs/v042/graph_knn_v2")

KNN_V2_NAMES = [
    "g2_rec16_lin", "g2_rec16_sq", "g2_rec16_logcos", "g2_rec16_maxsim",
    "g2_txq_lin", "g2_txq_logcos", "g2_txq_maxsim",
    "g2_samecat_lin", "g2_samecat_logcos", "g2_samecat_maxsim",
    "g2_sess24_lin", "g2_sess24_logcos", "g2_sess24_maxsim",
    "g2_dir_lin", "g2_dir_logcos",
    "g2_slate_coh_logcos",
]


def load_lib():
    lib = ctypes.CDLL(str(Path("tools/lib_item_knn_graph_v2.so").resolve()))
    lib.compute_graph_knn_v2.argtypes = [
        ctypes.c_int64, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]
    lib.compute_graph_knn_v2.restype = None
    return lib


def build_csr_with_pos(keys, feeds, pos, n_keys, max_df, keep_max_pos=True):
    """Deduplicate (key, feed) keeping max (oldest) or min (most-recent) pos, then build CSR."""
    if len(keys) == 0:
        return np.zeros(n_keys + 1, np.int64), np.zeros(0, np.int32), np.zeros(0, np.uint8)
    # Pack: (key << 32) | (feed << 8) | pos_key
    pk = (255 - pos.astype(np.uint64)) if keep_max_pos else pos.astype(np.uint64)
    code = (keys.astype(np.uint64) << 32) | (feeds.astype(np.uint64) << 8) | pk
    code.sort()
    kf = code >> 8
    first = np.empty(len(code), dtype=bool)
    first[0] = True
    first[1:] = kf[1:] != kf[:-1]
    u = code[first]
    ks = (u >> 32).astype(np.int32)
    fs = ((u >> 8) & 0xFFFFFF).astype(np.int32)
    ps = ((255 - (u & 0xFF)) if keep_max_pos else (u & 0xFF)).astype(np.uint8)

    cnt = np.bincount(ks, minlength=n_keys).astype(np.int64)
    keep_k = cnt <= max_df
    if not keep_k.all():
        m = keep_k[ks]
        ks, fs, ps = ks[m], fs[m], ps[m]
        cnt = np.where(keep_k, cnt, 0)
    ptr = np.empty(n_keys + 1, dtype=np.int64)
    ptr[0] = 0
    np.cumsum(cnt, out=ptr[1:])
    return ptr, np.ascontiguousarray(fs, np.int32), np.ascontiguousarray(ps, np.uint8)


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
    n_tf = len(tr_h)
    ho = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]
    h_len_norm = (1.0 / np.sqrt(tr_h.astype(np.float32) + 12.0)).astype(np.float32)
    h24_norm = (1.0 / np.sqrt(np.minimum(tr_h, 24).astype(np.float32) + 6.0)).astype(np.float32)

    hiid_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    at_k, at_f, at_p = [], [], []
    bh_k, bh_f, bh_p = [], [], []
    a24_k, a24_f, a24_p = [], [], []
    b24_k, b24_f, b24_p = [], [], []

    CHUNK_F = 100_000
    for f0 in range(0, n_tf, CHUNK_F):
        f1 = min(n_tf, f0 + CHUNK_F)
        hs, he = int(ho[f0]), int(ho[f1])
        if hs == he:
            continue
        hi = np.asarray(hiid_mm[hs:he])
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_h[f0:f1])
        pos_in_f = np.minimum(np.arange(hs, he, dtype=np.int64) - np.repeat(ho[f0:f1], tr_h[f0:f1]), 255).astype(np.uint8)

        mh = map_ids(hi, H_vocab)
        ok_h = mh >= 0
        if ok_h.any():
            at_k.append(mh[ok_h]); at_f.append(fl[ok_h]); at_p.append(pos_in_f[ok_h])
            ok_h24 = ok_h & (pos_in_f < 24)
            if ok_h24.any():
                a24_k.append(mh[ok_h24]); a24_f.append(fl[ok_h24]); a24_p.append(pos_in_f[ok_h24])

        mc = map_ids(hi, C_vocab)
        ok_c = mc >= 0
        if ok_c.any():
            bh_k.append(mc[ok_c]); bh_f.append(fl[ok_c]); bh_p.append(pos_in_f[ok_c])
            ok_c24 = ok_c & (pos_in_f < 24)
            if ok_c24.any():
                b24_k.append(mc[ok_c24]); b24_f.append(fl[ok_c24]); b24_p.append(pos_in_f[ok_c24])

    print(f"Streamed 584M train hist for Graph KNN v2 in {time.time()-t0:.1f}s", flush=True)
    # A^T keeps MAX pos (oldest appearance of h), B_h^T keeps MIN pos (most-recent appearance of c) -> max sensitivity to h -> c!
    at_ptr, at_tf, at_pos = build_csr_with_pos(np.concatenate(at_k), np.concatenate(at_f), np.concatenate(at_p), n_H, max_df=10000, keep_max_pos=True)
    del at_k, at_f, at_p
    at_df = np.diff(at_ptr).astype(np.float32)
    at_tw = np.ascontiguousarray(np.repeat(np.where(at_df > 0, 1.0 / np.log(2.0 + at_df), 0.0).astype(np.float32), np.diff(at_ptr)) * h_len_norm[at_tf], np.float32)

    bh_ptr, bh_tf, bh_pos = build_csr_with_pos(np.concatenate(bh_k), np.concatenate(bh_f), np.concatenate(bh_p), n_C, max_df=15000, keep_max_pos=False)
    del bh_k, bh_f, bh_p
    bh_df = np.diff(bh_ptr).astype(np.float32)
    bh_tw = np.ascontiguousarray(np.repeat(np.where(bh_df > 0, 1.0 / np.log(2.0 + bh_df), 0.0).astype(np.float32), np.diff(bh_ptr)) * h_len_norm[bh_tf], np.float32)

    a24_ptr, a24_tf, _ = build_csr_with_pos(np.concatenate(a24_k), np.concatenate(a24_f), np.concatenate(a24_p), n_H, max_df=5000, keep_max_pos=False)
    del a24_k, a24_f, a24_p
    a24_df = np.diff(a24_ptr).astype(np.float32)
    a24_tw = np.ascontiguousarray(np.repeat(np.where(a24_df > 0, 1.0 / np.log(2.0 + a24_df), 0.0).astype(np.float32), np.diff(a24_ptr)) * h24_norm[a24_tf], np.float32)

    b24_ptr, b24_tf, _ = build_csr_with_pos(np.concatenate(b24_k), np.concatenate(b24_f), np.concatenate(b24_p), n_C, max_df=8000, keep_max_pos=False)
    del b24_k, b24_f, b24_p
    print(f"Built all 4 Graph KNN v2 CSRs in {time.time()-t0:.1f}s (A24 nnz={len(a24_tf):,}, B24 nnz={len(b24_tf):,})", flush=True)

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
        q_hid = map_ids(hiid, H_vocab)
        q_cid = map_ids(iid, C_vocab)
        out = np.empty((len(iid), 16), dtype=np.float32)
        lib.compute_graph_knn_v2(
            len(ms), n_tf,
            qho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            q_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            hcat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            htype.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            q_cid.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ccat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            at_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), at_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            at_tw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), at_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bh_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), bh_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bh_pos.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            a24_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), a24_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            a24_tw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b24_ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), b24_tf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            bh_tw.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), 24,
        )
        res[sp] = out
        np.save(OUT / f"{sp}_graph_knn_v2.npy", out)
        print(f"  [{sp}] Computed Graph KNN v2 {out.shape} in {time.time()-t1:.1f}s!", flush=True)

    (OUT / "feature_names.json").write_text(json.dumps(KNN_V2_NAMES, indent=2))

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

    print("\n=== GRAPH KNN v2 (SESSION-24 / REC-16 / TX / SAME-CAT / DIRECTIONAL / SLATE-COH) AUDIT ===", flush=True)
    for j, nm in enumerate(KNN_V2_NAMES):
        fv, ft = res["val"][:, j].astype(np.float64), res["test"][:, j].astype(np.float64)
        fz = zscore(fv, m_v)
        z_all = (resid * fz).sum() / np.sqrt(((resid * fz) ** 2).sum() + 1e-12)
        z_lt = (resid[r_late] * fz[r_late]).sum() / np.sqrt(((resid[r_late] * fz[r_late]) ** 2).sum() + 1e-12)
        z_fr = (resid[fresh_v] * fz[fresh_v]).sum() / np.sqrt(((resid[fresh_v] * fz[fresh_v]) ** 2).sum() + 1e-12)
        print(f"  {nm:22s} | z={z_all:+6.2f}σ (late={z_lt:+5.2f}σ fresh={z_fr:+5.2f}σ) | nz v/t={(fv!=0).mean():.3f}/{(ft!=0).mean():.3f} mean v/t={fv.mean():+.3f}/{ft.mean():+.3f} std v/t={fv.std():.3f}/{ft.std():.3f}", flush=True)
    print(f"TOTAL GRAPH KNN v2 RUNTIME: {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
