#!/usr/bin/env python3
"""Scientific Probe for 100% Inductive Signal Engine #7:
  Part A: Per-Category Ridge Probe `item_emb[64] -> (f1, f2, f3, f4, f5, y_resid)` fit STRICTLY on train!
          Produces 100% inductive (ZERO item_id, ZERO Private Day 25-29 decay!):
            1) Visual/Semantic Attribute Surprise: cand_f{k} - f{k}_hat(cand_emb, cat)
            2) Inductive User-History Attribute Affinity: |cand_f{k} - hist_f{k}_hat_mean|, z-mismatch, recency-weighted!
            3) Pure Inductive Visual Click-Propensity Prior: y_emb_hat(cand_emb, cat)
  Part B: User-History Temporal Trajectory, Category-Cohesion & Personal Subspace Geometry:
            - cos_last1 (h[0] is NEWEST!), cos_last3_max, cos_last3_mean, traj_drift (recent_3 - older_hist)
            - cat_hist_max_cos, cat_hist_mean_cos, cat_hist_cohesion (mean pairwise cos within user's cat history)
            - user_subspace_proj (fraction of cand_emb energy in user's top-3 personal history SVD subspace!)
  Part C: Unbiased QSM-normalized yp-Rao audit on exact v053d (ALL, LATE, COLD, and vs_S1)!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits

SCRATCH = ROOT / "scratch/gpu_v060"
ROOT = Path(__file__).resolve().parents[2]


def open_emb(split_dir: Path) -> np.ndarray:
    d = split_dir / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def exact_rao_z(x: np.ndarray, base: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray | None = None) -> tuple[float, float]:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    g_f = np.zeros(len(m), dtype=np.float64)
    v_f = np.zeros(len(m), dtype=np.float64)
    for f in range(len(m)):
        if mask_f is not None and not mask_f[f]:
            continue
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        pf = yf.sum()
        if pf <= 0:
            continue
        bf = base[s:e].astype(np.float64)
        bf -= bf.max()
        p = np.exp(bf); p /= p.sum()
        xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        xf -= (p * xf).sum()
        g_f[f] = float(((yf / pf - p) * xf).sum())
        v_f[f] = float((p * xf * xf).sum())
    act = (v_f > 1e-12)
    if mask_f is not None:
        act &= mask_f
    num = g_f[act].sum()
    se = np.sqrt((g_f[act] ** 2).sum())
    return float(num / max(se, 1e-12)), float(-0.5 * (num ** 2) / max(v_f[act].sum(), 1e-12) / max(1, int(act.sum())))


def fit_train_per_cat_ridge(n_sample: int = 3_000_000, ridge_lam: float = 50.0):
    t0 = time.time()
    sd = ROOT / "artifacts/nn/train"
    tr_ei = np.load(sd / "item_id__embedding_idx.npy", mmap_mode="r")
    tr_cat = np.load(sd / "category_id.npy", mmap_mode="r")
    tr_y = np.load(sd / "target.npy", mmap_mode="r")
    tr_f = [np.load(f"/data/avito_v042/f32/train_f{k}.npy", mmap_mode="r") for k in (1, 2, 3, 4, 5)]
    tr_emb = open_emb(ROOT / "data/competition/train")

    N = len(tr_ei)
    rng = np.random.default_rng(42)
    idx = np.sort(rng.choice(N, size=min(n_sample, N), replace=False))

    ei = np.asarray(tr_ei[idx], dtype=np.int64)
    ok = (ei >= 0)
    idx = idx[ok]
    ei = ei[ok]
    cat = np.asarray(tr_cat[idx], dtype=np.int32)
    Y = np.column_stack([np.asarray(f[idx], dtype=np.float32) for f in tr_f] + [np.asarray(tr_y[idx], dtype=np.float32)])
    Y = np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)

    # Load embeddings in sorted order for fast sequential I/O
    em = np.asarray(tr_emb[ei], dtype=np.float32)
    em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
    D = em.shape[1]
    X1 = np.hstack([em, np.ones((len(em), 1), dtype=np.float32)])  # [N, 65]

    # Global ridge first
    G_xx = X1.T @ X1
    G_xy = X1.T @ Y
    reg = np.eye(D + 1, dtype=np.float64) * ridge_lam
    reg[D, D] = 1e-3
    W_glob = np.linalg.solve(G_xx.astype(np.float64) + reg, G_xy.astype(np.float64)).astype(np.float32)

    # Per-category ridge shrunk toward global W_glob!
    n_cats = int(cat.max()) + 1
    W_cat = np.repeat(W_glob[None, :, :], max(n_cats, 100), axis=0)
    order = np.argsort(cat, kind="mergesort")
    cat_s = cat[order]
    uniq_c, starts, counts = np.unique(cat_s, return_index=True, return_counts=True)
    for c, st, cnt in zip(uniq_c, starts, counts):
        if cnt < 200:
            continue
        sl = order[st:st + cnt]
        Xc = X1[sl]
        Yc = Y[sl]
        # Shrinkage toward W_glob: min ||Xc W - Yc||^2 + lam ||W - W_glob||^2
        A = (Xc.T @ Xc).astype(np.float64) + np.eye(D + 1) * (ridge_lam * 2.0)
        A[D, D] -= ridge_lam * 1.9
        B = (Xc.T @ Yc).astype(np.float64) + (ridge_lam * 2.0) * W_glob.astype(np.float64)
        B[D, :] -= (ridge_lam * 1.9) * W_glob[D, :].astype(np.float64)
        W_cat[int(c)] = np.linalg.solve(A, B).astype(np.float32)

    print(f"[fit_ridge] n={len(idx):,} cats={len(uniq_c)} ({time.time()-t0:.1f}s)", flush=True)
    return W_glob, W_cat


def predict_ridge(em: np.ndarray, cat: np.ndarray, W_cat: np.ndarray) -> np.ndarray:
    cc = np.clip(cat, 0, len(W_cat) - 1)
    N, D = em.shape
    out = np.empty((N, W_cat.shape[2]), dtype=np.float32)
    for s in range(0, N, 100_000):
        e = min(N, s + 100_000)
        Wc = W_cat[cc[s:e]]  # [B, D+1, 6]
        out[s:e] = np.einsum("bd,bdk->bk", em[s:e], Wc[:, :D, :]) + Wc[:, D, :]
    return out


def main():
    t0 = time.time()
    W_glob, W_cat = fit_train_per_cat_ridge(n_sample=2_500_000, ridge_lam=60.0)

    # Load val split
    sd = ROOT / "artifacts/nn/val"
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    y = np.load(sd / "target.npy").astype(np.float32)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    hei = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)
    hcat = np.load(sd / "history__category_id.npy").astype(np.int32)
    het = np.load(sd / "history__event_type.npy").astype(np.int32)
    emb = open_emb(ROOT / "data/competition/val")
    f5 = np.column_stack([np.load(f"/data/avito_v042/f32/val_f{k}.npy").astype(np.float32) for k in (1, 2, 3, 4, 5)])

    # Check out-of-sample R^2 on val candidates!
    has_e = (ei >= 0)
    em_c = np.asarray(emb[np.maximum(ei, 0)], dtype=np.float32)
    em_c /= np.maximum(np.linalg.norm(em_c, axis=1, keepdims=True), 1e-6)
    em_c *= has_e[:, None].astype(np.float32)
    pred_c = predict_ridge(em_c, cat, W_cat)
    print("\n[VAL OOS R^2 of per-cat Ridge item_emb -> (f1..f5, target)]:", flush=True)
    for k, nm in enumerate(["f1", "f2", "f3", "f4", "f5", "target"]):
        yt = f5[:, k] if k < 5 else y
        yp = pred_c[:, k]
        msk = has_e & np.isfinite(yt)
        r2 = 1.0 - ((yt[msk] - yp[msk]) ** 2).mean() / max(float(yt[msk].var()), 1e-8)
        corr = float(np.corrcoef(yt[msk], yp[msk])[0, 1])
        print(f"  {nm:8s}: R^2 = {r2:+.4f} | corr = {corr:+.4f}", flush=True)

    # Predict f1..f5, y_hat for ALL val history events!
    has_he = (hei >= 0)
    em_h = np.asarray(emb[np.maximum(hei, 0)], dtype=np.float32)
    em_h /= np.maximum(np.linalg.norm(em_h, axis=1, keepdims=True), 1e-6)
    em_h *= has_he[:, None].astype(np.float32)
    pred_h = predict_ridge(em_h, hcat, W_cat)

    # Build candidate feature matrix
    names = [
        "f1_surp", "f2_surp", "f3_surp", "f4_surp", "f5_surp", "y_emb_hat",
        "h_f4_diff", "h_f4_absdiff", "h_f4_zdiff", "h_f4_rec_absdiff",
        "h_f5_diff", "h_f5_absdiff", "h_f1_absdiff", "h_y_diff",
        "cos_last1", "cos_last3_max", "cos_last3_mean", "traj_drift_3v20",
        "cat_h_max_cos", "cat_h_mean_cos", "cat_h_cohesion", "cat_h_rec_cos",
        "user_sub3_proj", "user_sub3_res", "cat_h_f4_absdiff", "cat_h_f5_absdiff",
    ]
    N = len(cat)
    F = np.zeros((N, len(names)), dtype=np.float32)

    # Part A: Surprise features
    for k in range(5):
        F[:, k] = np.where(has_e, f5[:, k] - pred_c[:, k], 0.0)
    F[:, 5] = np.where(has_e, pred_c[:, 5], 0.0)

    # Part B: Per-feed inductive history affinity + trajectory + personal subspace
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    for f in range(len(m)):
        cs, ce = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])
        H = he - hs
        if H == 0:
            continue
        ok_h = has_he[hs:he]
        if not ok_h.any():
            continue
        Eh = em_h[hs:he][ok_h]         # [Hv, 64] (index 0 = NEWEST!)
        Ph = pred_h[hs:he][ok_h]       # [Hv, 6]
        Ch = hcat[hs:he][ok_h]         # [Hv]
        Hv = len(Eh)

        Ec = em_c[cs:ce]               # [M, 64]
        Cc = cat[cs:ce]                # [M]
        f4c, f5c, f1c = f5[cs:ce, 3], f5[cs:ce, 4], f5[cs:ce, 0]

        # Recency weights (index 0 = newest!)
        rw = np.exp(-np.arange(Hv, dtype=np.float32) / 5.0)
        rw /= rw.sum()

        # Global user history predicted attribute profile
        hf4_m = float(Ph[:, 3].mean())
        hf4_s = max(0.15, float(Ph[:, 3].std()))
        hf4_r = float((rw * Ph[:, 3]).sum())
        hf5_m = float(Ph[:, 4].mean())
        hf1_m = float(Ph[:, 0].mean())
        hy_m = float(Ph[:, 5].mean())

        F[cs:ce, 6] = f4c - hf4_m
        F[cs:ce, 7] = -np.abs(f4c - hf4_m)
        F[cs:ce, 8] = -np.abs(f4c - hf4_m) / hf4_s
        F[cs:ce, 9] = -np.abs(f4c - hf4_r)
        F[cs:ce, 10] = f5c - hf5_m
        F[cs:ce, 11] = -np.abs(f5c - hf5_m)
        F[cs:ce, 12] = -np.abs(f1c - hf1_m)
        F[cs:ce, 13] = pred_c[cs:ce, 5] - hy_m

        # Cosine matrix [M, Hv]
        S = Ec @ Eh.T
        F[cs:ce, 14] = S[:, 0]
        k3 = min(3, Hv)
        F[cs:ce, 15] = S[:, :k3].max(axis=1)
        F[cs:ce, 16] = S[:, :k3].mean(axis=1)
        if Hv > 3:
            k20 = min(20, Hv)
            F[cs:ce, 17] = S[:, :3].mean(axis=1) - S[:, 3:k20].mean(axis=1)

        # Personal SVD subspace (top-3 right singular vectors of recency-weighted recent 40 events!)
        Hsub = min(40, Hv)
        wsub = np.exp(-np.arange(Hsub, dtype=np.float32) / 12.0)[:, None]
        Esub = Eh[:Hsub] * wsub
        # Fast Gram or SVD on [Hsub, 64]
        if Hsub >= 3:
            _, _, Vt = np.linalg.svd(Esub, full_matrices=False)
            V3 = Vt[:min(3, len(Vt))]  # [r, 64]
            proj = Ec @ V3.T           # [M, r]
            pnorm = np.sqrt((proj ** 2).sum(axis=1))
            F[cs:ce, 22] = pnorm
            F[cs:ce, 23] = np.sqrt(np.maximum(1.0 - pnorm ** 2, 0.0))

        # Within-category user history geometry & attribute match!
        for c_u in np.unique(Cc):
            idx_h = np.where(Ch == c_u)[0]
            if len(idx_h) == 0:
                continue
            idx_c = np.where(Cc == c_u)[0]
            Sc = S[np.ix_(idx_c, idx_h)]
            F[cs + idx_c, 18] = Sc.max(axis=1)
            F[cs + idx_c, 19] = Sc.mean(axis=1)
            # Recency-weighted within-cat cos
            rw_c = np.exp(-idx_h.astype(np.float32) / 6.0)
            rw_c /= rw_c.sum()
            F[cs + idx_c, 21] = Sc @ rw_c
            # Category history cohesion (tightness of user's taste in this cat!)
            if len(idx_h) >= 2:
                Ech = Eh[idx_h[:20]]
                G = Ech @ Ech.T
                coh = (G.sum() - len(Ech)) / (len(Ech) * (len(Ech) - 1))
                F[cs + idx_c, 20] = float(coh)
            # Within-category predicted f4/f5 match!
            F[cs + idx_c, 24] = -np.abs(f4c[idx_c] - float(Ph[idx_h, 3].mean()))
            F[cs + idx_c, 25] = -np.abs(f5c[idx_c] - float(Ph[idx_h, 4].mean()))

    # Unbiased yp-Rao audit on exact v053d (ALL, LATE, COLD, and vs S1)!
    base = np.load(SCRATCH / "v053d_ref/val_v053d.npy")
    s1 = np.load(SCRATCH / "v053d_ref/val_s1.npy")
    _, _, late_v = val_splits("artifacts/nn")
    # Cold-item witness: items unseen in train item_id
    tr_ids = np.unique(np.load(ROOT / "artifacts/nn/train/item_id.npy", mmap_mode="r"))
    val_ids = np.load(sd / "item_id.npy")
    is_cold = ~np.isin(val_ids, tr_ids)
    # Feeds with >=50% cold candidates
    cold_f = np.zeros(len(m), dtype=bool)
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        if is_cold[s:e].mean() >= 0.5:
            cold_f[f] = True

    print(f"\n[UNBIASED yp-RAO AUDIT: Signal Engine #7 (100% INDUCTIVE, ZERO item_id)] cold_feeds={cold_f.sum()}/{len(m)} ({time.time()-t0:.1f}s):", flush=True)
    for j, nm in enumerate(names):
        za, dqa = exact_rao_z(F[:, j], base, y, m)
        zl, _ = exact_rao_z(F[:, j], base, y, m, late_v)
        zc, _ = exact_rao_z(F[:, j], base, y, m, cold_f)
        zs, _ = exact_rao_z(F[:, j], s1, y, m)
        star = " ***" if abs(za) >= 2.0 else (" *" if abs(za) >= 1.5 else "")
        print(f"  [{j:2d}] {nm:20s} | ALL={za:+6.2f}σ (dQ≈{dqa:+.5f}) | LATE={zl:+6.2f}σ | COLD={zc:+6.2f}σ | vsS1={zs:+6.2f}σ{star}", flush=True)


if __name__ == "__main__":
    main()
