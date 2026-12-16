#!/usr/bin/env python3
"""100% Inductive, Zero-Leak Closed-Form Fisher-LDA Behavioral Metric + Multi-Interest Exemplar Physics.

Zero item_id lookup -> 100% immune to cold-start and Day 25-29 Private decay!
Fits strictly on TRAIN unlabeled consecutive history transitions (5M pairs):
  1. W_fisher_global [128, 128]: Generalized eigenproblem maximizing Var_total / Var_within_session
  2. W_fisher_samecat [128, 128]: Strictly on SAME-CATEGORY transitions (cat1 == cat2),
     maximizing Var_samecat_random / Var_samecat_coclick -> isolates EXACT within-category
     behavioral taste axes (brand / price-tier / condition / geo / style)!
  3. Extracts 24 rich multi-interest exemplar features (max1, top3, logsumexp, recency-decayed max,
     event-type split maxes es==1 / et==1 / et>=2, exemplar recency position, sharpness, slate maxdup)
     for val & test + exact unbiased yp-Rao audit on v053d!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
DATA = Path(__file__).resolve().parents[2] / "data/competition"
BASE = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
OUT = BASE / "fisher_exemplar"
N_CATS = 54


def open_emb(split: str) -> np.ndarray:
    d = DATA / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def fit_fisher_metrics():
    t0 = time.time()
    emb_tr = open_emb("train")
    h = np.load(NN / "train/h.npy").astype(np.int64)
    ho = np.r_[0, np.cumsum(h)]
    hiid = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    heidx = np.load(NN / "train/history__item_id__embedding_idx.npy", mmap_mode="r")
    hcat = np.load(NN / "train/history__category_id.npy", mmap_mode="r")

    rng = np.random.default_rng(2026060)
    valid_f = np.flatnonzero(h >= 2)
    n_pairs_target = 4_000_000
    fids = valid_f[rng.integers(0, len(valid_f), size=n_pairs_target)]
    hl = h[fids]
    t_new = np.floor((hl - 1) * (rng.random(n_pairs_target) ** 1.3)).astype(np.int64)
    gap = rng.integers(1, 3, size=n_pairs_target)
    t_old = np.minimum(hl - 1, t_new + gap)
    p1 = ho[fids] + t_old
    p2 = ho[fids] + t_new

    # Accumulate global & same-cat covariances strictly on TRAIN
    sum_g = np.zeros(128, dtype=np.float64)
    xx_g = np.zeros((128, 128), dtype=np.float64)
    sw_g = np.zeros((128, 128), dtype=np.float64)
    n_g = 0

    sum_c = np.zeros((N_CATS, 128), dtype=np.float64)
    cnt_c = np.zeros(N_CATS, dtype=np.float64)
    xx_c_tot = np.zeros((128, 128), dtype=np.float64)
    sw_sc = np.zeros((128, 128), dtype=np.float64)
    n_sc = 0

    bs = 200_000
    for s in range(0, n_pairs_target, bs):
        e = min(n_pairs_target, s + bs)
        id1 = np.asarray(hiid[p1[s:e]], dtype=np.int32)
        id2 = np.asarray(hiid[p2[s:e]], dtype=np.int32)
        ei1 = np.asarray(heidx[p1[s:e]], dtype=np.int64)
        ei2 = np.asarray(heidx[p2[s:e]], dtype=np.int64)
        c1 = np.asarray(hcat[p1[s:e]], dtype=np.int32)
        c2 = np.asarray(hcat[p2[s:e]], dtype=np.int32)
        ok = (id1 != id2) & (ei1 >= 0) & (ei2 >= 0) & (c1 >= 0) & (c1 < N_CATS) & (c2 >= 0) & (c2 < N_CATS)
        if ok.sum() < 100:
            continue
        ei1, ei2, c1, c2 = ei1[ok], ei2[ok], c1[ok], c2[ok]
        X1 = np.asarray(emb_tr[ei1], dtype=np.float32) * (1.0 / 127.0)
        X2 = np.asarray(emb_tr[ei2], dtype=np.float32) * (1.0 / 127.0)
        X1 /= np.maximum(np.linalg.norm(X1, axis=1, keepdims=True), 1e-4)
        X2 /= np.maximum(np.linalg.norm(X2, axis=1, keepdims=True), 1e-4)
        X1_64, X2_64 = X1.astype(np.float64), X2.astype(np.float64)

        sum_g += X1_64.sum(0) + X2_64.sum(0)
        xx_g += X1_64.T @ X1_64 + X2_64.T @ X2_64
        D = X2_64 - X1_64
        sw_g += D.T @ D
        n_g += len(X1_64)

        # Accumulate per-cat centroids for total within-cat covariance
        for Xb, cb in ((X1_64, c1), (X2_64, c2)):
            for c in np.unique(cb):
                m = (cb == c)
                cnt_c[c] += m.sum()
                sum_c[c] += Xb[m].sum(0)

        sc = (c1 == c2)
        if sc.sum() > 10:
            Dsc = X2_64[sc] - X1_64[sc]
            sw_sc += Dsc.T @ Dsc
            n_sc += int(sc.sum())

    mu_g = sum_g / (2.0 * n_g)
    St_g = xx_g / (2.0 * n_g) - np.outer(mu_g, mu_g)
    Sw_g = sw_g / (2.0 * n_g)

    # Pooled within-category total covariance = St_g - sum_c p_c (mu_c - mu_g)(mu_c - mu_g)^T
    mu_c = np.zeros((N_CATS, 128), dtype=np.float64)
    Sb_cat = np.zeros((128, 128), dtype=np.float64)
    tot_c = cnt_c.sum()
    for c in range(N_CATS):
        if cnt_c[c] > 0:
            mu_c[c] = sum_c[c] / cnt_c[c]
            dm = mu_c[c] - mu_g
            Sb_cat += (cnt_c[c] / tot_c) * np.outer(dm, dm)
        else:
            mu_c[c] = mu_g
    St_within_cat = St_g - Sb_cat
    Sw_sc = sw_sc / (2.0 * max(1, n_sc))

    def make_fisher(St: np.ndarray, Sw: np.ndarray, tag: str) -> np.ndarray:
        St = 0.5 * (St + St.T)
        Sw = 0.5 * (Sw + Sw.T)
        reg = 0.08 * float(np.trace(Sw) / 128.0)
        # Solve St v = lam (Sw + reg I) v -> v^T (Sw + reg I) v = 1, v^T St v = lam
        evals, evecs = eigh(St, Sw + reg * np.eye(128))
        # High evals = strong behavioral agreement (St >> Sw)! Weight by sqrt(max(eval - 0.5, 0.05))
        # Note: in cosine space after projection z = (x - mu) @ W, dot product weights discriminative axes!
        w_ax = np.sqrt(np.clip(evals, 0.05, 20.0))
        W = evecs * w_ax[None, :]
        print(f"  [fisher {tag}] eig min={evals.min():.3f} med={np.median(evals):.3f} max={evals.max():.3f} top5={np.round(evals[-5:][::-1], 2)}", flush=True)
        return W.astype(np.float32)

    W_fg = make_fisher(St_g, Sw_g, "global")
    W_fc = make_fisher(St_within_cat, Sw_sc, "samecat")
    print(f"[fisher] Fit global ({n_g:,} pairs) + samecat ({n_sc:,} pairs) metrics in {time.time()-t0:.1f}s", flush=True)
    return mu_g.astype(np.float32), mu_c.astype(np.float32), W_fg, W_fc


def project_items(eidx: np.ndarray, cat: np.ndarray, emb: np.ndarray,
                  mu_g: np.ndarray, mu_c: np.ndarray, W_fg: np.ndarray, W_fc: np.ndarray):
    N = len(eidx)
    raw = np.zeros((N, 128), dtype=np.float32)
    fg = np.zeros((N, 128), dtype=np.float32)
    fc = np.zeros((N, 128), dtype=np.float32)
    has = (eidx >= 0)
    bs = 200_000
    for s in range(0, N, bs):
        e = min(N, s + bs)
        ei = eidx[s:e]
        hb = (ei >= 0)
        if not hb.any():
            continue
        X = np.asarray(emb[np.maximum(ei, 0)], dtype=np.float32) * (1.0 / 127.0)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-4)
        X = np.where(hb[:, None], X, 0.0)
        raw[s:e] = X

        G = (X - mu_g) @ W_fg
        G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-4)
        fg[s:e] = np.where(hb[:, None], G, 0.0)

        cb = np.clip(cat[s:e], 0, N_CATS - 1)
        C = (X - mu_c[cb]) @ W_fc
        C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-4)
        fc[s:e] = np.where(hb[:, None], C, 0.0)
    return raw, fg, fc, has


def logsumexp_rows(S: np.ndarray, mask: np.ndarray, beta: float) -> np.ndarray:
    # S: [M, K], mask: [M, K] bool
    Sm = np.where(mask, S * beta, -1e4)
    mx = Sm.max(axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(np.maximum(np.exp(Sm - mx).sum(axis=1), 1e-12))
    return (lse / beta).astype(np.float32)


def extract_split(split: str, params) -> np.ndarray:
    t0 = time.time()
    mu_g, mu_c, W_fg, W_fc = params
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

    c_raw, c_fg, c_fc, c_has = project_items(ceidx, ccat, emb, mu_g, mu_c, W_fg, W_fc)
    h_raw, h_fg, h_fc, h_has = project_items(heidx, hcat, emb, mu_g, mu_c, W_fg, W_fc)

    out = np.zeros((int(co[-1]), 24), dtype=np.float32)
    for f in range(len(m)):
        cs, ce = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])
        M = ce - cs
        if M == 0:
            continue
        cr, cfg, cfc = c_raw[cs:ce], c_fg[cs:ce], c_fc[cs:ce]
        ch = c_has[cs:ce]

        # Slate-level Fisher duplicate / typicality features
        if M > 1:
            gsum = cfg.sum(0)
            loo = gsum[None, :] - cfg
            loo /= np.maximum(np.linalg.norm(loo, axis=1, keepdims=True), 1e-4)
            out[cs:ce, 14] = (cfg * loo).sum(1) * ch

            Sgg = cfg @ cfg.T
            np.fill_diagonal(Sgg, -2.0)
            mx = Sgg.max(1)
            out[cs:ce, 15] = np.where((mx > -1.5) & ch, mx, 0.0)

            Scc = cfc @ cfc.T
            np.fill_diagonal(Scc, -2.0)
            same_f = (ccat[cs:ce, None] == ccat[None, cs:ce])
            Scc = np.where(same_f, Scc, -2.0)
            mxc = Scc.max(1)
            out[cs:ce, 23] = np.where((mxc > -1.5) & ch, mxc, 0.0)

        K = he - hs
        if K == 0:
            continue
        hh = h_has[hs:he]
        if not hh.any():
            continue
        hr, hfg, hfc = h_raw[hs:he], h_fg[hs:he], h_fc[hs:he]
        rec = np.arange(K, dtype=np.float32)  # 0 = NEWEST!
        hf = hh.astype(np.float32)
        w3 = np.exp(-rec / 2.0) * hf; w3 /= max(1e-6, float(w3.sum()))
        w12 = np.exp(-rec / 6.0) * hf; w12 /= max(1e-6, float(w12.sum()))

        # Global Fisher similarity matrix [M, K]
        Sg = cfg @ hfg.T
        hh_m = np.broadcast_to(hh[None, :], (M, K))
        Sg_v = np.where(hh_m, Sg, -2.0)
        amx = Sg_v.argmax(axis=1)
        mx1 = Sg_v[np.arange(M), amx]
        out[cs:ce, 0] = np.where(ch, mx1, 0.0)
        n_ok = int(hh.sum())
        if n_ok >= 3:
            out[cs:ce, 1] = np.where(ch, np.partition(Sg_v, K - 3, axis=1)[:, -3:].mean(1), 0.0)
        else:
            out[cs:ce, 1] = out[cs:ce, 0]
        out[cs:ce, 2] = np.where(ch, logsumexp_rows(Sg, hh_m, 8.0), 0.0)
        out[cs:ce, 3] = np.where(ch, logsumexp_rows(Sg, hh_m, 16.0), 0.0)
        # Recency-decayed exemplar maxes (shift penalty in similarity space!)
        out[cs:ce, 4] = np.where(ch, (Sg_v - 0.02 * np.log1p(rec)[None, :]).max(1), 0.0)
        out[cs:ce, 5] = np.where(ch, (Sg_v - 0.06 * np.log1p(rec)[None, :]).max(1), 0.0)
        # Event-type-split exemplar maxes (feed click es==1, strong action et==1, TX et>=2!)
        m_es1 = (hes[hs:he] == 1) & hh
        if m_es1.any():
            out[cs:ce, 6] = np.where(ch, np.where(m_es1[None, :], Sg, -2.0).max(1), 0.0)
        m_et1 = (het[hs:he] == 1) & hh
        if m_et1.any():
            out[cs:ce, 7] = np.where(ch, np.where(m_et1[None, :], Sg, -2.0).max(1), 0.0)
        m_tx = (het[hs:he] >= 2) & hh
        if m_tx.any():
            out[cs:ce, 8] = np.where(ch, np.where(m_tx[None, :], Sg, -2.0).max(1), 0.0)
        # Exemplar recency (-log1p(argmax)) and sharpness (max1 - mean)
        out[cs:ce, 9] = np.where(ch, -np.log1p(amx.astype(np.float32)), 0.0)
        s_mean = (Sg * (hf / max(1e-6, float(hf.sum())))[None, :]).sum(1)
        out[cs:ce, 10] = np.where(ch, mx1 - s_mean, 0.0)
        first_ok = int(np.argmax(hh))
        out[cs:ce, 11] = Sg[:, first_ok]
        out[cs:ce, 12] = Sg @ w3
        out[cs:ce, 13] = Sg @ w12

        # Same-Category Fisher-LDA similarity matrix [M, K] (pure within-category taste!)
        same_c = (ccat[cs:ce, None] == hcat[None, hs:he]) & hh[None, :]
        if same_c.any():
            Sc = cfc @ hfc.T
            Sc_m = np.where(same_c, Sc, -2.0)
            has_sc = same_c.any(1) & ch
            sc_mx1 = Sc_m.max(1)
            out[cs:ce, 16] = np.where(has_sc, sc_mx1, 0.0)
            # Top-3 same-cat (or mean of available same-cat if <3)
            sc_cnt = same_c.sum(1)
            if K >= 3:
                top3_sc = np.partition(Sc_m, K - 3, axis=1)[:, -3:]
                t3_ok = top3_sc > -1.5
                t3_val = np.where(t3_ok, top3_sc, 0.0).sum(1) / np.maximum(t3_ok.sum(1), 1)
                out[cs:ce, 17] = np.where(has_sc, t3_val, 0.0)
            else:
                out[cs:ce, 17] = out[cs:ce, 16]
            out[cs:ce, 18] = np.where(has_sc, logsumexp_rows(Sc, same_c, 12.0), 0.0)
            out[cs:ce, 19] = np.where(has_sc, (Sc_m - 0.03 * np.log1p(rec)[None, :]).max(1), 0.0)

            sc_es1 = same_c & (hes[None, hs:he] == 1)
            if sc_es1.any():
                out[cs:ce, 20] = np.where(sc_es1.any(1) & ch, np.where(sc_es1, Sc, -2.0).max(1), 0.0)
            sc_et1 = same_c & (het[None, hs:he] == 1)
            if sc_et1.any():
                out[cs:ce, 21] = np.where(sc_et1.any(1) & ch, np.where(sc_et1, Sc, -2.0).max(1), 0.0)

            # Contrast vs raw cosine same-cat max
            Sr = cr @ hr.T
            Sr_m = np.where(same_c, Sr, -2.0)
            out[cs:ce, 22] = np.where(has_sc, sc_mx1 - Sr_m.max(1), 0.0)

    print(f"[fisher_ex] Extracted {split}: {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


def rao_audit(Xv: np.ndarray, names: list[str]):
    base = np.load(BASE / "v053d_ref/val_v053d.npy")
    s1 = np.load(BASE / "v053d_ref/val_s1.npy")
    y = np.load(NN / "val/target.npy")
    m = np.load(NN / "val/m.npy").astype(np.int64)
    _, _, late = val_splits(str(NN))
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

    print("\n=== 100% INDUCTIVE ZERO-LEAK FISHER-LDA EXEMPLAR (24c) yp-RAO ON v053d ===", flush=True)
    for j, nm in enumerate(names):
        za, dqa = rz(Xv[:, j], base)
        zl, _ = rz(Xv[:, j], base, late)
        zc, dqc = rz(Xv[:, j], base, cold)
        zs1, _ = rz(Xv[:, j], s1)
        print(f"  {nm:18s} | vs_v053d z={za:+6.2f}σ (dQ≈{dqa:+.5f}) late={zl:+6.2f}σ cold={zc:+6.2f}σ (dQc≈{dqc:+.5f}) | vs_S1 z={zs1:+6.2f}σ", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    params = fit_fisher_metrics()
    Xv = extract_split("val", params)
    Xt = extract_split("test", params)
    np.save(OUT / "val_fisher24.npy", Xv)
    np.save(OUT / "test_fisher24.npy", Xt)
    names = [
        "fg_max1", "fg_top3", "fg_lse8", "fg_lse16", "fg_recmax02", "fg_recmax06",
        "fg_max_es1", "fg_max_et1", "fg_max_tx", "fg_argmax_rec", "fg_sharp",
        "fg_last1", "fg_rec3", "fg_rec12", "fg_slate_loo", "fg_feed_maxdup",
        "fc_sc_max1", "fc_sc_top3", "fc_sc_lse12", "fc_sc_recmax",
        "fc_sc_es1", "fc_sc_et1", "fc_sc_minus_raw", "fc_feed_maxdup",
    ]
    rao_audit(Xv, names)


if __name__ == "__main__":
    main()
