#!/usr/bin/env python3
"""100.000% STRICTLY CAUSAL (ZERO val/test future-history leak!) High-Res SVD-192 Ablation & Builder.

Tests TWO strictly past-only + ONE strictly symmetric same-split unlabeled co-feed graphs:
  1. tr_hist_svd192:      STRICTLY train histories ONLY (583.6M, recency + es1/et1 weighted, D=192 vs old D=64!)
  2. tr_hist_prod_svd192: STRICTLY train histories + train prod feeds (830.3M, ZERO val/test rows at all!)
  3. sym_cofeed_svd192:   tr_hist + tr_prod + SAME-SPLIT unlabeled feeds ONLY (val sees val feeds only,
                          test sees test feeds only, ZERO val/test histories, ZERO self-feed slate_cos!)

Every column is immediately audited with exact unbiased yp-Rao ON TOP OF exact v053d!
"""
from __future__ import annotations

import ctypes
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.build_item_knn_graph import map_ids
from avito.megaranker_v2 import val_splits

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
OUT = SCRATCH / "strict_svd192"
V053D_REF = SCRATCH / "v053d_ref"
THREADS = 30
MAX_IID = 111_320_000
FEAT_NAMES = ["cos_h90", "cos_h97", "cos_htx", "max1", "top3", "max16", "samecat_cos", "samecat_max1", "slate_cos", "item_norm"]


def load_lib():
    lib = ctypes.CDLL(str((SCRATCH / "lib_graph_svd_512.so").resolve()))
    p64, p32, p8, pf = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float)
    lib.spmm_csr_f32.argtypes = [ctypes.c_int64, ctypes.c_int, p64, p32, pf, pf, pf, ctypes.c_int]
    lib.extract_graph_svd_features.argtypes = [ctypes.c_int64, ctypes.c_int, p64, p32, p8, p64, p32, p8, p8, pf, pf, pf, ctypes.c_int]
    return lib


def fast_orthonormalize(X: np.ndarray) -> np.ndarray:
    Q = np.ascontiguousarray(X, dtype=np.float32)
    K = Q.shape[1]
    for _ in range(2):
        G = np.zeros((K, K), dtype=np.float64)
        for i in range(0, len(Q), 500_000):
            blk = Q[i:i + 500_000]
            G += (blk.T @ blk).astype(np.float64)
        G[np.diag_indices(K)] += 1e-7 * max(1.0, float(np.trace(G)) / K)
        R_inv = np.linalg.inv(np.linalg.cholesky(G).T).astype(np.float32)
        for i in range(0, len(Q), 500_000):
            Q[i:i + 500_000] = Q[i:i + 500_000] @ R_inv
    return Q


def fit_svd_and_extract(lib, tag: str, rr: np.ndarray, cc: np.ndarray, raw_w: np.ndarray,
                        n_rows: int, vocab: np.ndarray, splits_to_extract: tuple[str, ...],
                        D: int = 192, K: int = 208, zero_slate: bool = False):
    t0 = time.time()
    n_V = len(vocab)
    code = (rr.astype(np.uint64) << 24) | cc.astype(np.uint64)
    ord_u = np.argsort(code, kind="mergesort")
    code = code[ord_u]; raw_w = raw_w[ord_u]
    del ord_u, rr, cc
    is_f = np.r_[True, code[1:] != code[:-1]]
    code = code[is_f]; raw_w = raw_w[is_f]
    del is_f
    rr = (code >> 24).astype(np.int32)
    cc = (code & 0xFFFFFF).astype(np.int32)
    del code

    df = np.bincount(cc, minlength=n_V).astype(np.int32)
    keep = (df[cc] >= 2) & (df[cc] <= 50000)
    rr, cc, raw_w = rr[keep], cc[keep], raw_w[keep]
    del keep
    df = np.bincount(cc, minlength=n_V).astype(np.int32)
    fdeg = np.bincount(rr, minlength=n_rows).astype(np.int32)
    ew = (raw_w / (np.sqrt(fdeg[rr].astype(np.float32) + 5.0) * np.power(df[cc].astype(np.float32) + 5.0, 0.45))).astype(np.float32)
    del raw_w

    a_ptr = np.empty(n_rows + 1, dtype=np.int64); a_ptr[0] = 0; np.cumsum(fdeg, out=a_ptr[1:])
    a_idx = np.ascontiguousarray(cc, dtype=np.int32); a_dat = np.ascontiguousarray(ew, dtype=np.float32)
    ord_c = np.argsort(cc, kind="mergesort")
    at_ptr = np.empty(n_V + 1, dtype=np.int64); at_ptr[0] = 0; np.cumsum(df, out=at_ptr[1:])
    at_idx = np.ascontiguousarray(rr[ord_c], dtype=np.int32); at_dat = np.ascontiguousarray(ew[ord_c], dtype=np.float32)
    del rr, cc, ew, ord_c

    rng = np.random.default_rng(77 + D)
    Q = rng.standard_normal((n_V, K), dtype=np.float32)
    Q[df < 2] = 0.0
    Q = fast_orthonormalize(Q)
    Y = np.empty((n_rows, K), dtype=np.float32)
    Z = np.empty((n_V, K), dtype=np.float32)
    p64, p32, p8, pf = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float)

    for it in range(3):
        lib.spmm_csr_f32(n_rows, K, a_ptr.ctypes.data_as(p64), a_idx.ctypes.data_as(p32), a_dat.ctypes.data_as(pf), Q.ctypes.data_as(pf), Y.ctypes.data_as(pf), THREADS)
        lib.spmm_csr_f32(n_V, K, at_ptr.ctypes.data_as(p64), at_idx.ctypes.data_as(p32), at_dat.ctypes.data_as(pf), Y.ctypes.data_as(pf), Z.ctypes.data_as(pf), THREADS)
        Q = fast_orthonormalize(Z)

    lib.spmm_csr_f32(n_rows, K, a_ptr.ctypes.data_as(p64), a_idx.ctypes.data_as(p32), a_dat.ctypes.data_as(pf), Q.ctypes.data_as(pf), Y.ctypes.data_as(pf), THREADS)
    gram = (Y.T @ Y).astype(np.float64)
    ev, evec = np.linalg.eigh(gram)
    ord_e = np.argsort(-ev)[:D]
    svals = np.sqrt(np.maximum(ev[ord_e], 1e-12))
    V_emb = np.ascontiguousarray(Q @ (evec[:, ord_e] * np.power(svals, 0.5)[None, :]).astype(np.float32), dtype=np.float32)
    V_mag = np.linalg.norm(V_emb, axis=1).astype(np.float32)
    V_norm = np.ascontiguousarray(V_emb / np.maximum(V_mag[:, None], 1e-6), dtype=np.float32)
    del Q, Y, Z, a_ptr, a_idx, a_dat, at_ptr, at_idx, at_dat, V_emb

    active = (df >= 2) & (V_mag > 1e-5)
    out_d = {}
    for sp in splits_to_extract:
        ms = np.load(NN / sp / "m.npy"); hs = np.load(NN / sp / "h.npy")
        iid = np.load(NN / sp / "item_id.npy"); ccat = np.ascontiguousarray(np.load(NN / sp / "category_id.npy"), dtype=np.int8)
        hiid = np.load(NN / sp / "history__item_id.npy"); hcat = np.ascontiguousarray(np.load(NN / sp / "history__category_id.npy"), dtype=np.int8)
        htype = np.ascontiguousarray(np.load(NN / sp / "history__event_type.npy"), dtype=np.int8)
        co = np.ascontiguousarray(np.r_[0, np.cumsum(ms, dtype=np.int64)], dtype=np.int64)
        qho = np.ascontiguousarray(np.r_[0, np.cumsum(hs, dtype=np.int64)], dtype=np.int64)
        cid = map_ids(iid, vocab); cid[(cid >= 0) & (~active[np.maximum(cid, 0)])] = -1
        hid = map_ids(hiid, vocab); hid[(hid >= 0) & (~active[np.maximum(hid, 0)])] = -1
        out = np.empty((len(iid), 10), dtype=np.float32)
        lib.extract_graph_svd_features(
            len(ms), D,
            co.ctypes.data_as(p64), cid.ctypes.data_as(p32), ccat.ctypes.data_as(p8),
            qho.ctypes.data_as(p64), hid.ctypes.data_as(p32), hcat.ctypes.data_as(p8), htype.ctypes.data_as(p8),
            V_norm.ctypes.data_as(pf), V_mag.ctypes.data_as(pf), out.ctypes.data_as(pf), THREADS,
        )
        if zero_slate:
            out[:, 8] = 0.0
        np.save(OUT / f"{sp}_{tag}.npy", out)
        out_d[sp] = out
        print(f"  [{tag:20s} {sp:4s}] cov_c={(cid>=0).mean():.4f} cov_h={(hid>=0).mean():.4f} ({time.time()-t0:.1f}s)", flush=True)
    return out_d


def exact_rao(x: np.ndarray, base: np.ndarray, y: np.ndarray, m: np.ndarray, late_m: np.ndarray, cold_row: np.ndarray):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    nf = len(m)
    ga = np.zeros(nf); va = np.zeros(nf); gc = np.zeros(nf); vc = np.zeros(nf)
    for f in range(nf):
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64); pf = yf.sum()
        if pf <= 0: continue
        bf = base[s:e].astype(np.float64); bf -= bf.max()
        p = np.exp(bf); p /= p.sum()
        xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        xf -= (p * xf).sum()
        r = yf / pf - p
        ga[f] = float((r * xf).sum()); va[f] = float((p * xf * xf).sum())
        cm = cold_row[s:e]
        if cm.any():
            xc = xf * cm; xc -= (p * xc).sum()
            gc[f] = float((r * xc).sum()); vc[f] = float((p * xc * xc).sum())
    def _z(g, v, mk=None):
        ok = (v > 1e-12) if mk is None else ((v > 1e-12) & mk)
        num = g[ok].sum(); se = np.sqrt((g[ok] ** 2).sum())
        return float(num / max(se, 1e-12)), float(-0.5 * (num ** 2) / max(v[ok].sum(), 1e-12) / max(1, int(ok.sum())))
    za, dqa = _z(ga, va); zl, _ = _z(ga, va, late_m); zc, _ = _z(gc, vc)
    return za, dqa, zl, zc


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    lib = load_lib()
    v_hi, t_hi = np.load(NN / "val/history__item_id.npy"), np.load(NN / "test/history__item_id.npy")
    v_ci, t_ci = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    vocab = np.unique(np.concatenate([v_hi[v_hi > 0], t_hi[t_hi > 0], v_ci[v_ci > 0], t_ci[t_ci > 0]]))
    lut = np.full(MAX_IID, -1, dtype=np.int32); lut[vocab] = np.arange(len(vocab), dtype=np.int32)

    # Stream strictly-past TRAIN histories (recency + es1/et1 weighted!)
    tr_h = np.load(NN / "train/h.npy"); n_tf = len(tr_h)
    tr_ts = np.load(NN / "train/timestamp.npy").astype(np.float64)
    tr_rec = np.maximum(0.25, np.exp(-(float(tr_ts.max()) - tr_ts) / (10.0 * 86400.0))).astype(np.float32)
    ho_tr = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]
    hi_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    hes_mm = np.load(NN / "train/history__event_source.npy", mmap_mode="r")
    het_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")

    hr_l, hc_l, hw_l = [], [], []
    for f0 in range(0, n_tf, 250_000):
        f1 = min(n_tf, f0 + 250_000)
        hs, he = int(ho_tr[f0]), int(ho_tr[f1])
        mv = lut[np.asarray(hi_mm[hs:he], dtype=np.int32)]
        ok = mv >= 0
        if not ok.any(): continue
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_h[f0:f1])[ok]
        es = np.asarray(hes_mm[hs:he], dtype=np.int8)[ok]
        et = np.asarray(het_mm[hs:he], dtype=np.int8)[ok]
        hr_l.append(fl); hc_l.append(mv[ok]); hw_l.append((tr_rec[fl] * (1.0 + 0.4 * (es == 1) + 0.4 * (et == 1))).astype(np.float32))
    hr, hc, hw = np.concatenate(hr_l), np.concatenate(hc_l), np.concatenate(hw_l)
    del hr_l, hc_l, hw_l

    # 1. STRICT TRAIN-HISTORY-ONLY SVD-192 (0% val/test data!)
    d1 = fit_svd_and_extract(lib, "tr_hist_svd192", hr.copy(), hc.copy(), hw.copy(), n_tf, vocab, ("val", "test"), D=192, K=208)

    # Stream strictly-past TRAIN prod feeds
    tr_m = np.load(NN / "train/m.npy"); co_tr = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    ci_mm = np.load(NN / "train/item_id.npy", mmap_mode="r"); pos_mm = np.load(NN / "train/pos.npy", mmap_mode="r")
    pr_l, pc_l, pw_l = [], [], []
    for f0 in range(0, n_tf, 250_000):
        f1 = min(n_tf, f0 + 250_000)
        cs, ce = int(co_tr[f0]), int(co_tr[f1])
        mv = lut[np.asarray(ci_mm[cs:ce], dtype=np.int32)]
        ok = mv >= 0
        if not ok.any(): continue
        fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_m[f0:f1])[ok]
        po = np.asarray(pos_mm[cs:ce], dtype=np.float32)[ok]
        pr_l.append(fl + n_tf); pc_l.append(mv[ok]); pw_l.append((0.75 / np.log2(np.maximum(po, 0.0) + 2.0)).astype(np.float32))
    pr, pc, pw = np.concatenate(pr_l), np.concatenate(pc_l), np.concatenate(pw_l)
    del pr_l, pc_l, pw_l

    # 2. STRICT TRAIN-HIST + TRAIN-PROD SVD-192 (0% val/test data!)
    r2 = np.concatenate([hr, pr]); c2 = np.concatenate([hc, pc]); w2 = np.concatenate([hw, pw])
    d2 = fit_svd_and_extract(lib, "tr_hist_prod_svd192", r2.copy(), c2.copy(), w2.copy(), 2 * n_tf, vocab, ("val", "test"), D=192, K=208)

    # 3. SYMMETRIC SAME-SPLIT CO-FEED SVD-192 (ZERO val/test histories! val only sees val feeds; test only sees test feeds!)
    d3 = {}
    for sp in ("val", "test"):
        sm = np.load(NN / sp / "m.npy"); ci = np.load(NN / sp / "item_id.npy")
        mv = lut[ci]; ok = mv >= 0
        fl = np.repeat(np.arange(len(sm), dtype=np.int32), sm)[ok] + 2 * n_tf
        rs = np.concatenate([r2, fl]); cs = np.concatenate([c2, mv[ok]]); ws = np.concatenate([w2, np.full(int(ok.sum()), 0.35, dtype=np.float32)])
        d3[sp] = fit_svd_and_extract(lib, "sym_cofeed_svd192", rs, cs, ws, 2 * n_tf + len(sm), vocab, (sp,), D=192, K=208, zero_slate=True)[sp]

    # Audit ALL THREE 100%-CAUSAL SVD-192 variants ON TOP OF EXACT v053d!
    base = np.load(V053D_REF / "val_v053d.npy").astype(np.float32)
    s1 = np.load(V053D_REF / "val_s1.npy").astype(np.float32)
    y = np.load(NN / "val/target.npy").astype(np.float32)
    m = np.load(NN / "val/m.npy").astype(np.int64)
    xp = np.load("/data/avito_v045/hivaze_feats/val/xp_imp_c50.npy").astype(np.float32)
    cold = (xp <= 0.01)
    _, _, late_m = val_splits(str(NN))

    for tag, Xv in (("1_tr_hist_svd192", d1["val"]), ("2_tr_hist_prod_svd192", d2["val"]), ("3_sym_cofeed_svd192", d3["val"])):
        print(f"\n=== 100% STRICT ZERO-FUTURE-LEAK yp-RAO: {tag} ON TOP OF v053d ===", flush=True)
        for j, nm in enumerate(FEAT_NAMES):
            if np.all(Xv[:, j] == 0): continue
            za, dqa, zl, zc = exact_rao(Xv[:, j], base, y, m, late_m, cold)
            zs1, _, _, _ = exact_rao(Xv[:, j], s1, y, m, late_m, cold)
            print(f"  {nm:14s} | vs_v053d z={za:+6.2f}σ (dQ≈{dqa:+.5f}) late={zl:+5.2f}σ cold={zc:+5.2f}σ | vs_S1 z={zs1:+6.2f}σ", flush=True)
    print(f"\n[STRICT CAUSAL SVD-192 DONE in {time.time()-t0:.1f}s -> {OUT}]", flush=True)


if __name__ == "__main__":
    main()
