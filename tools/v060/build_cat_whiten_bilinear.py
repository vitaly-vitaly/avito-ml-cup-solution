#!/usr/bin/env python3
"""100% Inductive, Zero-Leak Category-Conditional ZCA Whitening + Cross-Modal User-Item Bilinear Engine.

Works on 100% of COLD & PRIVATE items (ZERO item_id table!).
Fits strictly on TRAIN embeddings/histories:
  1. Per-category centroid mu_c [54, 128] & shrunk ZCA whitener W_c = (Cov_c + lam*I)^{-1/2} [54, 128, 128]
  2. Global whitener W_glob [128, 128] for cross-category comparisons
  3. Within-category Mahalanobis distance (listing typicality / outlier score!)
  4. Cross-modal Ridge bilinear maps from 128-d user_embedding -> raw & whitened clicked item_embedding
     (fit on millions of strictly-TRAIN history clicks!)
  5. 18 candidate features for val & test + exact unbiased yp-Rao audit on top of exact v053d (ALL/late/cold/S1)!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
DATA = Path(__file__).resolve().parents[2] / "data/competition"
BASE = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
OUT = BASE / "cat_whiten"
N_CATS = 54


def open_emb(split: str) -> np.ndarray:
    d = DATA / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def fit_train_whiteners_and_bilinear():
    t0 = time.time()
    emb_tr = open_emb("train")
    # Sample 4M train history events (strictly train!) to estimate per-category mean/cov & user->item bilinear map
    hiid_eidx = np.load(NN / "train/history__item_id__embedding_idx.npy", mmap_mode="r")
    hcat = np.load(NN / "train/history__category_id.npy", mmap_mode="r")
    h = np.load(NN / "train/h.npy").astype(np.int64)
    ho = np.r_[0, np.cumsum(h)]
    u_tr = np.load(NN / "train/user_embedding.npy", mmap_mode="r")

    rng = np.random.default_rng(2026)
    n_tot = len(hiid_eidx)
    n_samp = 4_000_000
    idx = rng.integers(0, n_tot, size=n_samp)
    ei = np.asarray(hiid_eidx[idx], dtype=np.int64)
    cat = np.asarray(hcat[idx], dtype=np.int32)
    ok = (ei >= 0) & (cat >= 0) & (cat < N_CATS)
    ei, cat = ei[ok], cat[ok]

    # Accumulate per-category sum and sum of outer products in chunks
    sum_c = np.zeros((N_CATS, 128), dtype=np.float64)
    cov_c = np.zeros((N_CATS, 128, 128), dtype=np.float64)
    cnt_c = np.zeros(N_CATS, dtype=np.float64)
    sum_g = np.zeros(128, dtype=np.float64)
    cov_g = np.zeros((128, 128), dtype=np.float64)
    cnt_g = 0.0

    bs = 200_000
    for s in range(0, len(ei), bs):
        e = min(len(ei), s + bs)
        X = np.asarray(emb_tr[ei[s:e]], dtype=np.float32) * (1.0 / 127.0)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / np.maximum(nrm, 1e-4)
        X64 = X.astype(np.float64)
        sum_g += X64.sum(0)
        cov_g += X64.T @ X64
        cnt_g += len(X64)
        cb = cat[s:e]
        for c in np.unique(cb):
            m = (cb == c)
            Xc = X64[m]
            cnt_c[c] += len(Xc)
            sum_c[c] += Xc.sum(0)
            cov_c[c] += Xc.T @ Xc

    mu_g = sum_g / max(1.0, cnt_g)
    Cg = cov_g / max(1.0, cnt_g) - np.outer(mu_g, mu_g)
    eg, Vg = np.linalg.eigh(Cg)
    eg = np.maximum(eg, 1e-5)
    # Regularized ZCA whitener: (Cov + lam I)^{-1/2}
    lam_g = 0.05 * float(np.mean(eg))
    W_g = (Vg * (1.0 / np.sqrt(eg + lam_g))) @ Vg.T

    mu_c = np.zeros((N_CATS, 128), dtype=np.float32)
    W_c = np.zeros((N_CATS, 128, 128), dtype=np.float32)
    invC_c = np.zeros((N_CATS, 128, 128), dtype=np.float32)
    for c in range(N_CATS):
        if cnt_c[c] < 500:
            mu_c[c] = mu_g.astype(np.float32)
            W_c[c] = W_g.astype(np.float32)
            invC_c[c] = (W_g @ W_g).astype(np.float32)
            continue
        mc = sum_c[c] / cnt_c[c]
        Cc = cov_c[c] / cnt_c[c] - np.outer(mc, mc)
        # Shrink toward global cov for small categories
        alpha = cnt_c[c] / (cnt_c[c] + 5000.0)
        Cc = alpha * Cc + (1.0 - alpha) * Cg
        ec, Vc = np.linalg.eigh(Cc)
        ec = np.maximum(ec, 1e-5)
        lam_c = 0.10 * float(np.mean(ec))
        Wc = (Vc * (1.0 / np.sqrt(ec + lam_c))) @ Vc.T
        mu_c[c] = mc.astype(np.float32)
        W_c[c] = Wc.astype(np.float32)
        invC_c[c] = ((Vc * (1.0 / (ec + lam_c))) @ Vc.T).astype(np.float32)

    print(f"[whiten] Fit 54 per-cat ZCA whiteners on {int(cnt_g):,} train events in {time.time()-t0:.1f}s", flush=True)

    # Fit cross-modal Ridge bilinear maps: user_emb -> (raw_item_unit, global_whitened_item, cat_whitened_item)
    # Sample 1.5M train feeds with H >= 1 and pair user_emb with newest 3 history items!
    t1 = time.time()
    n_f = len(h)
    valid_f = np.flatnonzero(h >= 1)
    f_sel = rng.choice(valid_f, size=min(1_000_000, len(valid_f)), replace=False)
    UtU = np.zeros((128, 128), dtype=np.float64)
    UtY_raw = np.zeros((128, 128), dtype=np.float64)
    UtY_wg = np.zeros((128, 128), dtype=np.float64)
    UtY_wc = np.zeros((128, 128), dtype=np.float64)
    n_pairs = 0
    for s in range(0, len(f_sel), 100_000):
        fb = f_sel[s:s + 100_000]
        # Take newest history event (slot 0)
        p0 = ho[fb]
        ei0 = np.asarray(hiid_eidx[p0], dtype=np.int64)
        cat0 = np.asarray(hcat[p0], dtype=np.int32)
        u0 = np.asarray(u_tr[fb], dtype=np.float32)
        un = np.linalg.norm(u0, axis=1, keepdims=True)
        ok0 = (ei0 >= 0) & (cat0 >= 0) & (cat0 < N_CATS) & (un[:, 0] > 1e-3)
        if ok0.sum() < 10:
            continue
        u0 = (u0[ok0] / un[ok0]).astype(np.float64)
        X0 = np.asarray(emb_tr[ei0[ok0]], dtype=np.float32) * (1.0 / 127.0)
        X0 /= np.maximum(np.linalg.norm(X0, axis=1, keepdims=True), 1e-4)
        c0 = cat0[ok0]
        Xg = (X0 - mu_g.astype(np.float32)) @ W_g.astype(np.float32)
        Xg /= np.maximum(np.linalg.norm(Xg, axis=1, keepdims=True), 1e-4)
        Xc = np.empty_like(X0)
        for c in np.unique(c0):
            m = (c0 == c)
            Xc[m] = (X0[m] - mu_c[c]) @ W_c[c]
        Xc /= np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-4)

        UtU += u0.T @ u0
        UtY_raw += u0.T @ X0.astype(np.float64)
        UtY_wg += u0.T @ Xg.astype(np.float64)
        UtY_wc += u0.T @ Xc.astype(np.float64)
        n_pairs += len(u0)

    reg = 50.0 * np.eye(128, dtype=np.float64)
    B_raw = np.linalg.solve(UtU + reg, UtY_raw).astype(np.float32)
    B_wg = np.linalg.solve(UtU + reg, UtY_wg).astype(np.float32)
    B_wc = np.linalg.solve(UtU + reg, UtY_wc).astype(np.float32)
    print(f"[bilinear] Fit 3 cross-modal user->item maps on {n_pairs:,} train pairs in {time.time()-t1:.1f}s", flush=True)
    return mu_g.astype(np.float32), W_g.astype(np.float32), mu_c, W_c, invC_c, B_raw, B_wg, B_wc


def transform_items(eidx: np.ndarray, cat: np.ndarray, emb: np.ndarray,
                    mu_g: np.ndarray, W_g: np.ndarray, mu_c: np.ndarray, W_c: np.ndarray, invC_c: np.ndarray):
    N = len(eidx)
    raw = np.zeros((N, 128), dtype=np.float32)
    wg = np.zeros((N, 128), dtype=np.float32)
    wc = np.zeros((N, 128), dtype=np.float32)
    mahal = np.zeros(N, dtype=np.float32)
    has = (eidx >= 0)

    bs = 200_000
    for s in range(0, N, bs):
        e = min(N, s + bs)
        ei = eidx[s:e]
        hb = (ei >= 0)
        if not hb.any():
            continue
        X = np.asarray(emb[np.maximum(ei, 0)], dtype=np.float32) * (1.0 / 127.0)
        nrm = np.linalg.norm(X, axis=1, keepdims=True)
        X = np.where(hb[:, None], X / np.maximum(nrm, 1e-4), 0.0)
        raw[s:e] = X

        G = (X - mu_g) @ W_g
        gn = np.linalg.norm(G, axis=1, keepdims=True)
        wg[s:e] = np.where(hb[:, None], G / np.maximum(gn, 1e-4), 0.0)

        cb = np.clip(cat[s:e], 0, N_CATS - 1)
        C = np.zeros_like(X)
        mh = np.zeros(e - s, dtype=np.float32)
        for c in np.unique(cb):
            m = (cb == c) & hb
            if not m.any():
                continue
            d = X[m] - mu_c[c]
            z = d @ W_c[c]
            mh[m] = np.log1p(np.maximum(0.0, (z * z).sum(axis=1)))
            C[m] = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-4)
        wc[s:e] = C
        mahal[s:e] = mh
    return raw, wg, wc, mahal, has


def extract_split(split: str, params) -> np.ndarray:
    t0 = time.time()
    mu_g, W_g, mu_c, W_c, invC_c, B_raw, B_wg, B_wc = params
    sd = NN / split
    emb = open_emb(split)
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    ceidx = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    ccat = np.load(sd / "category_id.npy").astype(np.int32)
    heidx = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)
    hcat = np.load(sd / "history__category_id.npy").astype(np.int32)
    het = np.load(sd / "history__event_type.npy").astype(np.int32)
    hes = np.load(sd / "history__event_source.npy").astype(np.int32)
    u_raw = np.load(sd / "user_embedding.npy").astype(np.float32)
    un = np.linalg.norm(u_raw, axis=1, keepdims=True)
    u_ok = (un[:, 0] > 1e-3)
    u_unit = np.where(u_ok[:, None], u_raw / np.maximum(un, 1e-3), 0.0)
    u_pred_raw = u_unit @ B_raw
    u_pred_raw /= np.maximum(np.linalg.norm(u_pred_raw, axis=1, keepdims=True), 1e-4)
    u_pred_wg = u_unit @ B_wg
    u_pred_wg /= np.maximum(np.linalg.norm(u_pred_wg, axis=1, keepdims=True), 1e-4)
    u_pred_wc = u_unit @ B_wc
    u_pred_wc /= np.maximum(np.linalg.norm(u_pred_wc, axis=1, keepdims=True), 1e-4)

    c_raw, c_wg, c_wc, c_mahal, c_has = transform_items(ceidx, ccat, emb, mu_g, W_g, mu_c, W_c, invC_c)
    h_raw, h_wg, h_wc, h_mahal, h_has = transform_items(heidx, hcat, emb, mu_g, W_g, mu_c, W_c, invC_c)

    out = np.zeros((int(co[-1]), 18), dtype=np.float32)
    for f in range(len(m)):
        cs, ce = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])
        M = ce - cs
        if M == 0:
            continue
        cr, cg, cc = c_raw[cs:ce], c_wg[cs:ce], c_wc[cs:ce]
        ch = c_has[cs:ce]

        # 0-2: Cross-modal user->item bilinear affinities (works even if H==0!)
        if u_ok[f]:
            out[cs:ce, 0] = (cr @ u_pred_raw[f]) * ch
            out[cs:ce, 1] = (cg @ u_pred_wg[f]) * ch
            out[cs:ce, 2] = (cc @ u_pred_wc[f]) * ch
        # 3: Within-category Mahalanobis outlier score
        out[cs:ce, 3] = c_mahal[cs:ce]
        # 4: Within-category whitened slate cosine (LOO duplicate / typicality inside candidate feed!)
        if M > 1:
            sc_sum = cg.sum(0)
            loo = sc_sum[None, :] - cg
            loo /= np.maximum(np.linalg.norm(loo, axis=1, keepdims=True), 1e-4)
            out[cs:ce, 4] = (cg * loo).sum(1) * ch
            # Same-category whitened max duplicate similarity inside feed
            S_ff = cc @ cc.T
            np.fill_diagonal(S_ff, -2.0)
            same_f = (ccat[cs:ce, None] == ccat[None, cs:ce])
            S_ff = np.where(same_f, S_ff, -2.0)
            mx = S_ff.max(1)
            out[cs:ce, 5] = np.where((mx > -1.5) & ch, mx, 0.0)

        K = he - hs
        if K == 0:
            continue
        hh = h_has[hs:he]
        if not hh.any():
            continue
        hr, hg, hc = h_raw[hs:he], h_wg[hs:he], h_wc[hs:he]
        rec = np.arange(K, dtype=np.float32)  # 0 = NEWEST!
        hf = hh.astype(np.float32)
        w3 = np.exp(-rec / 2.0) * hf; w3 /= max(1e-6, float(w3.sum()))
        w12 = np.exp(-rec / 6.0) * hf; w12 /= max(1e-6, float(w12.sum()))
        wall = hf / max(1e-6, float(hf.sum()))

        # Global whitened similarity S_g [M, K]
        Sg = cg @ hg.T
        first_ok = int(np.argmax(hh))
        out[cs:ce, 6] = Sg[:, first_ok]
        out[cs:ce, 7] = Sg @ w3
        out[cs:ce, 8] = Sg @ w12
        out[cs:ce, 9] = Sg @ wall
        Sg_v = np.where(hh[None, :], Sg, -2.0)
        out[cs:ce, 10] = np.where(ch, Sg_v.max(1), 0.0)
        if int(hh.sum()) >= 3:
            out[cs:ce, 11] = np.where(ch, np.partition(Sg_v, K - 3, axis=1)[:, -3:].mean(1), 0.0)
        else:
            out[cs:ce, 11] = out[cs:ce, 9]

        # Per-category ZCA-whitened similarity S_c [M, K] — ONLY meaningful within SAME category!
        same_c = (ccat[cs:ce, None] == hcat[None, hs:he]) & hh[None, :]
        if same_c.any():
            Sc = cc @ hc.T
            Sc_m = np.where(same_c, Sc, -2.0)
            has_sc = same_c.any(1) & ch
            out[cs:ce, 12] = np.where(has_sc, Sc_m.max(1), 0.0)
            # Recency-weighted same-category whitened mean
            w_sc = np.exp(-rec / 6.0)[None, :] * same_c.astype(np.float32)
            w_sc_sum = w_sc.sum(1)
            out[cs:ce, 13] = np.where(w_sc_sum > 1e-6, (Sc * w_sc).sum(1) / np.maximum(w_sc_sum, 1e-6), 0.0)
            # Contrast: whitened same-cat max MINUS raw same-cat max (pure fine-grained taste beyond category cone!)
            Sr = cr @ hr.T
            Sr_m = np.where(same_c, Sr, -2.0)
            out[cs:ce, 14] = np.where(has_sc, Sc_m.max(1) - Sr_m.max(1), 0.0)

        # Feed-click (es==1) and TX (et==1) global whitened similarity
        es_m = ((hes[hs:he] == 1) & hh).astype(np.float32)
        out[cs:ce, 15] = (Sg @ (es_m / es_m.sum())) if es_m.sum() > 0 else out[cs:ce, 9]
        et_m = ((het[hs:he] == 1) & hh).astype(np.float32)
        out[cs:ce, 16] = (Sg @ (et_m / et_m.sum())) if et_m.sum() > 0 else out[cs:ce, 9]

        # History Mahalanobis match: does this user prefer niche/outlier or mainstream items?
        u_mahal = float((h_mahal[hs:he] * w12).sum())
        out[cs:ce, 17] = np.where(ch, -np.abs(c_mahal[cs:ce] - u_mahal), 0.0)

    print(f"[cat_whiten] Extracted {split}: {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


def rao_audit(Xv: np.ndarray, names: list[str]):
    base = np.load(BASE / "v053d_ref/val_v053d.npy")
    s1 = np.load(BASE / "v053d_ref/val_s1.npy")
    y = np.load(NN / "val/target.npy")
    m = np.load(NN / "val/m.npy").astype(np.int64)
    _, _, late = val_splits(str(NN))
    # Cold feeds: >= 40% cold items (using st_ip == 0 proxy)
    stip = np.load(NN / "val/st_ip.npy")
    co = np.r_[0, np.cumsum(m)]
    cold = np.array([(stip[co[f]:co[f+1]] <= 0).mean() >= 0.40 for f in range(len(m))])

    def rz(x, sc, mask=None):
        g = np.zeros(len(m)); v = np.zeros(len(m))
        for f in range(len(m)):
            if mask is not None and not mask[f]:
                continue
            s, e = int(co[f]), int(co[f+1])
            yf = y[s:e].astype(np.float64); pf = yf.sum()
            if pf <= 0: continue
            bf = sc[s:e].astype(np.float64); bf -= bf.max()
            p = np.exp(bf); p /= p.sum()
            xf = np.nan_to_num(x[s:e].astype(np.float64))
            xf -= (p * xf).sum()
            g[f] = float(((yf / pf - p) * xf).sum())
            v[f] = float((p * xf * xf).sum())
        act = v > 1e-12
        if mask is not None: act &= mask
        num = g[act].sum(); se = np.sqrt((g[act]**2).sum())
        return num / max(se, 1e-12), -0.5 * (num**2) / max(v[act].sum(), 1e-12) / max(1, int(act.sum()))

    print("\n=== 100% INDUCTIVE ZERO-LEAK CAT-WHITEN + BILINEAR yp-RAO ON v053d ===", flush=True)
    for j, nm in enumerate(names):
        za, dqa = rz(Xv[:, j], base)
        zl, _ = rz(Xv[:, j], base, late)
        zc, dqc = rz(Xv[:, j], base, cold)
        zs1, _ = rz(Xv[:, j], s1)
        print(f"  {nm:18s} | vs_v053d z={za:+6.2f}σ (dQ≈{dqa:+.5f}) late={zl:+6.2f}σ cold={zc:+6.2f}σ (dQc≈{dqc:+.5f}) | vs_S1 z={zs1:+6.2f}σ", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    params = fit_train_whiteners_and_bilinear()
    Xv = extract_split("val", params)
    Xt = extract_split("test", params)
    np.save(OUT / "val_cwhiten18.npy", Xv)
    np.save(OUT / "test_cwhiten18.npy", Xt)
    names = [
        "u2i_raw", "u2i_wglob", "u2i_wcat", "c_mahal", "wg_slate_loo", "wc_feed_maxdup",
        "wg_last1", "wg_rec3", "wg_rec12", "wg_all", "wg_max1", "wg_top3",
        "wc_sc_max1", "wc_sc_rec12", "wc_minus_raw", "wg_es1", "wg_et1", "mahal_match",
    ]
    rao_audit(Xv, names)


if __name__ == "__main__":
    main()
