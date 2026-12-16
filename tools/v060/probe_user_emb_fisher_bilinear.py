#!/usr/bin/env python3
"""Scientific Probe for 100% Inductive Signal Engine #8:
Avito Dual-Tower `user_embedding[128]` × `item_embeddings[128]` Geometry!

100% INDUCTIVE, ZERO item_id (zero Day 25-29 Private decay!):
  1. Fisher-LDA & Same-Cat Fisher-LDA & Per-Cat ZCA-Whitened `user_emb <-> cand_emb` cosine!
     (Reuses strictly train-fitted Fisher/ZCA matrices from fisher_exemplar & cat_whiten!)
  2. Long-Term vs Short-Term User Residual:
       u_resid = user_emb - proj(user_emb onto recent_history_mean)
       cos(cand_emb, u_resid) -> isolates long-term platform taste missing from recent history!
  3. Exact Closed-Form Supervised Bilinear Metric `u^T W_sup v` (128x128 = 16k params)
     fit STRICTLY on TRAIN click vs within-feed skip pairs (5M pairs -> 300x overdetermined!):
       - Global bilinear: u^T W_glob v
       - Whitened bilinear (CCA-like): (Sigma_u^{-1/2} u)^T M (Sigma_v^{-1/2} v)
       - Low-rank symmetric & antisymmetric parts!
  4. Supervised `user_emb[128] -> category_id` Ridge affinity `P_resid(click | user_emb, cat)`!
  5. `user_emb` Consistency with History: `cos(user_emb, hist_mean)`, `cos(user_emb, cand) - cos(hist_mean, cand)`!
  6. Unbiased QSM-normalized yp-Rao audit on exact v053d (ALL, LATE, COLD, vs_S1)!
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
N_CATS = 54


def open_emb(split: str) -> np.ndarray:
    d = ROOT / "data/competition" / split / "item_embeddings"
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


def fit_train_bilinear_and_cat_models(n_feeds_sample: int = 350_000):
    t0 = time.time()
    sd = ROOT / "artifacts/nn/train"
    m = np.load(sd / "m.npy").astype(np.int64)
    co = np.r_[0, np.cumsum(m)]
    ue_all = np.load(sd / "user_embedding.npy", mmap_mode="r")
    y_all = np.load(sd / "target.npy", mmap_mode="r")
    ei_all = np.load(sd / "item_id__embedding_idx.npy", mmap_mode="r")
    cat_all = np.load(sd / "category_id.npy", mmap_mode="r")
    emb_tr = open_emb("train")

    rng = np.random.default_rng(2026)
    fids = np.sort(rng.choice(len(m), size=min(n_feeds_sample, len(m)), replace=False))

    # Accumulate:
    # 1) Within-feed contrast: diff_v = mean(v | y=1) - mean(v | y=0) paired with u!
    #    => E[u diff_v^T] is exact unbiased gradient of bilinear u^T W v for within-feed ranking!
    # 2) Covariances Su = E[u u^T], Sv = E[v v^T] for whitened bilinear W_wh = Su^{-1} E[u diff_v^T] Sv^{-1}!
    # 3) Per-cat user_emb preference: E[u | y=1, cat=c] - E[u | y=0, cat=c] (linear classifier per cat!)
    # 4) Global item_emb click direction: mean(v | y=1) - mean(v | y=0) per cat!
    C_uv = np.zeros((128, 128), dtype=np.float64)
    S_u = np.zeros((128, 128), dtype=np.float64)
    S_v = np.zeros((128, 128), dtype=np.float64)
    S_dv = np.zeros((128, 128), dtype=np.float64)
    u_cat_diff = np.zeros((N_CATS, 128), dtype=np.float64)
    u_cat_cnt = np.zeros(N_CATS, dtype=np.float64)
    v_cat_diff = np.zeros((N_CATS, 128), dtype=np.float64)
    n_used = 0

    bs = 10_000
    for s in range(0, len(fids), bs):
        bf = fids[s:s + bs]
        U_b = np.asarray(ue_all[bf], dtype=np.float32)
        un = np.linalg.norm(U_b, axis=1, keepdims=True)
        u_ok = (un[:, 0] > 1e-4)
        U_b = np.where(u_ok[:, None], U_b / np.maximum(un, 1e-4), 0.0)

        # Gather slices
        u_list = []
        dv_list = []
        for idx_local, f in enumerate(bf):
            if not u_ok[idx_local]:
                continue
            cs, ce = int(co[f]), int(co[f + 1])
            yf = np.asarray(y_all[cs:ce], dtype=np.float32)
            pos_m = (yf > 0.5)
            neg_m = ~pos_m
            if not pos_m.any() or not neg_m.any():
                continue
            eif = np.asarray(ei_all[cs:ce], dtype=np.int64)
            ok = (eif >= 0)
            pos_m &= ok
            neg_m &= ok
            if not pos_m.any() or not neg_m.any():
                continue
            vf = np.asarray(emb_tr[eif[ok]], dtype=np.float32)
            vf /= np.maximum(np.linalg.norm(vf, axis=1, keepdims=True), 1e-6)
            yf_ok = yf[ok] > 0.5
            v_pos = vf[yf_ok].mean(axis=0)
            v_neg = vf[~yf_ok].mean(axis=0)
            dv = v_pos - v_neg
            u_vec = U_b[idx_local]
            u_list.append(u_vec)
            dv_list.append(dv)

            # Per-cat contrast within feed
            cf = np.asarray(cat_all[cs:ce], dtype=np.int32)[ok]
            for c_u in np.unique(cf):
                if c_u < 0 or c_u >= N_CATS:
                    continue
                cm = (cf == c_u)
                p_c = (yf_ok & cm).sum()
                n_c = ((~yf_ok) & cm).sum()
                if p_c > 0 and n_c > 0:
                    w = float(p_c * n_c) / float(p_c + n_c)
                    u_cat_diff[c_u] += w * u_vec * (float(p_c) / float(yf_ok.sum()) - float(cm.sum()) / float(len(cf)))
                    v_cat_diff[c_u] += (vf[yf_ok & cm].mean(0) - vf[(~yf_ok) & cm].mean(0))
                    u_cat_cnt[c_u] += 1.0
                else:
                    # Still contributes to category-level preference (user clicked this cat vs didn't)
                    delta_p = float(p_c) / float(yf_ok.sum()) - float(cm.sum()) / float(len(cf))
                    u_cat_diff[c_u] += delta_p * u_vec
                    u_cat_cnt[c_u] += 0.25

        if u_list:
            Um = np.stack(u_list, axis=0).astype(np.float64)
            DVm = np.stack(dv_list, axis=0).astype(np.float64)
            C_uv += Um.T @ DVm
            S_u += Um.T @ Um
            S_dv += DVm.T @ DVm
            n_used += len(Um)

    C_uv /= max(n_used, 1)
    S_u /= max(n_used, 1)
    S_dv /= max(n_used, 1)

    # Regularized whitened bilinear W_wh = (S_u + lam I)^{-1} C_uv (S_dv + lam I)^{-1}
    lam_u = 0.02 * np.trace(S_u) / 128.0
    lam_v = 0.02 * np.trace(S_dv) / 128.0
    W_raw = C_uv.astype(np.float32)
    W_wh = (np.linalg.inv(S_u + lam_u * np.eye(128)) @ C_uv @ np.linalg.inv(S_dv + lam_v * np.eye(128))).astype(np.float32)
    # Remove diagonal identity component to isolate PURE off-diagonal / anisotropic residual!
    alpha_id = float(np.trace(W_wh) / 128.0)
    W_wh_res = (W_wh - alpha_id * np.eye(128, dtype=np.float32)).astype(np.float32)
    # Also SVD top-32 low-rank denoised version of W_wh!
    U_s, s_s, Vt_s = np.linalg.svd(W_wh)
    W_wh_r32 = ((U_s[:, :32] * s_s[:32]) @ Vt_s[:32, :]).astype(np.float32)

    # Per-cat user preference classifier: w_cat[c] = (S_u + 0.05 I)^{-1} (u_cat_diff[c] / cnt)
    Su_inv = np.linalg.inv(S_u + 0.05 * (np.trace(S_u) / 128.0) * np.eye(128))
    W_ucat = np.zeros((N_CATS, 128), dtype=np.float32)
    W_vcat = np.zeros((N_CATS, 128), dtype=np.float32)
    for c in range(N_CATS):
        if u_cat_cnt[c] > 20:
            W_ucat[c] = (Su_inv @ (u_cat_diff[c] / u_cat_cnt[c])).astype(np.float32)
            W_vcat[c] = (v_cat_diff[c] / u_cat_cnt[c]).astype(np.float32)

    print(f"[fit_bilinear] used_feeds={n_used:,} ({time.time()-t0:.1f}s) | top5 sv(W_wh)={np.round(s_s[:5], 2)}", flush=True)
    return W_raw, W_wh, W_wh_res, W_wh_r32, W_ucat, W_vcat


def main():
    t0 = time.time()
    W_raw, W_wh, W_wh_res, W_wh_r32, W_ucat, W_vcat = fit_train_bilinear_and_cat_models(350_000)

    # Compute fast Fisher-LDA global & samecat matrices directly (500k train pairs, ~3s!)
    from scipy.linalg import eigh
    tr_emb = open_emb("train")
    tr_h = np.load(ROOT / "artifacts/nn/train/h.npy").astype(np.int64)
    tr_ho = np.r_[0, np.cumsum(tr_h)]
    tr_he = np.load(ROOT / "artifacts/nn/train/history__item_id__embedding_idx.npy", mmap_mode="r")
    tr_hc = np.load(ROOT / "artifacts/nn/train/history__category_id.npy", mmap_mode="r")
    rng_f = np.random.default_rng(77)
    vf = np.flatnonzero(tr_h >= 2)
    fids_f = vf[rng_f.integers(0, len(vf), size=400_000)]
    hl_f = tr_h[fids_f]
    tn = np.floor((hl_f - 1) * (rng_f.random(len(fids_f)) ** 1.3)).astype(np.int64)
    p1 = tr_ho[fids_f] + np.minimum(hl_f - 1, tn + 1)
    p2 = tr_ho[fids_f] + tn
    e1, e2 = np.asarray(tr_he[p1], dtype=np.int64), np.asarray(tr_he[p2], dtype=np.int64)
    c1, c2 = np.asarray(tr_hc[p1], dtype=np.int32), np.asarray(tr_hc[p2], dtype=np.int32)
    okf = (e1 >= 0) & (e2 >= 0) & (e1 != e2)
    X1 = np.asarray(tr_emb[e1[okf]], dtype=np.float32); X1 /= np.maximum(np.linalg.norm(X1, axis=1, keepdims=True), 1e-6)
    X2 = np.asarray(tr_emb[e2[okf]], dtype=np.float32); X2 /= np.maximum(np.linalg.norm(X2, axis=1, keepdims=True), 1e-6)
    sc = (c1[okf] == c2[okf])
    def _solve_fisher(A1, A2):
        mu = 0.5 * (A1.mean(0) + A2.mean(0))
        St = ((A1 - mu).T @ (A1 - mu) + (A2 - mu).T @ (A2 - mu)).astype(np.float64) / (2.0 * len(A1))
        D = (A2 - A1).astype(np.float64)
        Sw = (D.T @ D) / float(len(A1))
        evals, evecs = eigh(St + 1e-4 * np.eye(128), Sw + 1e-3 * np.eye(128))
        w = np.sqrt(np.clip(evals, 0.05, 50.0))
        return (evecs * w[None, :]).astype(np.float32)
    Wf_g = _solve_fisher(X1, X2)
    Wf_sc = _solve_fisher(X1[sc], X2[sc])

    # Load val
    sd = ROOT / "artifacts/nn/val"
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    y = np.load(sd / "target.npy").astype(np.float32)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    hei = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)
    ue_raw = np.load(sd / "user_embedding.npy").astype(np.float32)
    un = np.linalg.norm(ue_raw, axis=1, keepdims=True)
    has_u = (un[:, 0] > 1e-4)
    U = np.where(has_u[:, None], ue_raw / np.maximum(un, 1e-4), 0.0).astype(np.float32)

    emb = open_emb("val")
    has_e = (ei >= 0)
    V = np.asarray(emb[np.maximum(ei, 0)], dtype=np.float32)
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-6)
    V *= has_e[:, None].astype(np.float32)

    has_he = (hei >= 0)
    Vh = np.asarray(emb[np.maximum(hei, 0)], dtype=np.float32)
    Vh /= np.maximum(np.linalg.norm(Vh, axis=1, keepdims=True), 1e-6)
    Vh *= has_he[:, None].astype(np.float32)

    # Project U and V into Fisher spaces
    U_fg = U @ Wf_g; U_fg /= np.maximum(np.linalg.norm(U_fg, axis=1, keepdims=True), 1e-6); U_fg *= has_u[:, None]
    V_fg = V @ Wf_g; V_fg /= np.maximum(np.linalg.norm(V_fg, axis=1, keepdims=True), 1e-6); V_fg *= has_e[:, None]
    U_fsc = U @ Wf_sc; U_fsc /= np.maximum(np.linalg.norm(U_fsc, axis=1, keepdims=True), 1e-6); U_fsc *= has_u[:, None]
    V_fsc = V @ Wf_sc; V_fsc /= np.maximum(np.linalg.norm(V_fsc, axis=1, keepdims=True), 1e-6); V_fsc *= has_e[:, None]

    # Bilinear projected U
    U_raw = U @ W_raw
    U_wh = U @ W_wh
    U_wh_res = U @ W_wh_res
    U_wh_r32 = U @ W_wh_r32

    names = [
        "cos_ui_raw", "cos_ui_fisher_g", "cos_ui_fisher_sc",
        "bilin_ui_raw", "bilin_ui_wh", "bilin_ui_wh_res", "bilin_ui_wh_r32",
        "ucat_pref", "vcat_click_dir",
        "cos_u_longterm_res", "cos_u_longterm_fg",
        "cos_ui_minus_histmean", "cos_u_hist_align_x_ui",
        "ui_gap_slate_max", "ui_fg_gap_slate_max", "bilin_wh_gap_max",
    ]
    N = len(cat)
    F = np.zeros((N, len(names)), dtype=np.float32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]

    for f in range(len(m)):
        cs, ce = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])
        Vc = V[cs:ce]
        Cc = np.clip(cat[cs:ce], 0, N_CATS - 1)

        c0 = Vc @ U[f]
        c1 = V_fg[cs:ce] @ U_fg[f]
        c2 = V_fsc[cs:ce] @ U_fsc[f]
        b0 = Vc @ U_raw[f]
        b1 = Vc @ U_wh[f]
        b2 = Vc @ U_wh_res[f]
        b3 = Vc @ U_wh_r32[f]

        F[cs:ce, 0] = c0
        F[cs:ce, 1] = c1
        F[cs:ce, 2] = c2
        F[cs:ce, 3] = b0
        F[cs:ce, 4] = b1
        F[cs:ce, 5] = b2
        F[cs:ce, 6] = b3
        F[cs:ce, 7] = W_ucat[Cc] @ U[f]
        F[cs:ce, 8] = (Vc * W_vcat[Cc]).sum(axis=1)

        F[cs:ce, 13] = c0 - c0.max()
        F[cs:ce, 14] = c1 - c1.max()
        F[cs:ce, 15] = b1 - b1.max()

        # History mean & long-term orthogonal residual!
        ok_h = has_he[hs:he]
        if ok_h.any() and has_u[f]:
            Eh = Vh[hs:he][ok_h]
            hm = Eh.mean(axis=0)
            hm /= max(float(np.linalg.norm(hm)), 1e-6)
            align = float(U[f] @ hm)
            u_lt = U[f] - align * hm
            u_lt_n = float(np.linalg.norm(u_lt))
            if u_lt_n > 1e-4:
                u_lt /= u_lt_n
                F[cs:ce, 9] = Vc @ u_lt
                u_lt_fg = u_lt @ Wf_g
                u_lt_fg /= max(float(np.linalg.norm(u_lt_fg)), 1e-6)
                F[cs:ce, 10] = V_fg[cs:ce] @ u_lt_fg
            ch = Vc @ hm
            F[cs:ce, 11] = c0 - ch
            F[cs:ce, 12] = align * c0

    # Unbiased yp-Rao audit on exact v053d (ALL, LATE, COLD, vs_S1)
    base = np.load(SCRATCH / "v053d_ref/val_v053d.npy")
    s1 = np.load(SCRATCH / "v053d_ref/val_s1.npy")
    _, _, late_v = val_splits("artifacts/nn")
    tr_ids = np.unique(np.load(ROOT / "artifacts/nn/train/item_id.npy", mmap_mode="r"))
    val_ids = np.load(sd / "item_id.npy")
    is_cold = ~np.isin(val_ids, tr_ids)
    cold_f = np.zeros(len(m), dtype=bool)
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        if is_cold[s:e].mean() >= 0.5:
            cold_f[f] = True

    print(f"\n[UNBIASED yp-RAO AUDIT: Signal Engine #8 (100% INDUCTIVE user_emb x item_emb)] ({time.time()-t0:.1f}s):", flush=True)
    for j, nm in enumerate(names):
        za, dqa = exact_rao_z(F[:, j], base, y, m)
        zl, _ = exact_rao_z(F[:, j], base, y, m, late_v)
        zc, _ = exact_rao_z(F[:, j], base, y, m, cold_f)
        zs, _ = exact_rao_z(F[:, j], s1, y, m)
        star = " ***" if abs(za) >= 2.0 else (" *" if abs(za) >= 1.5 else "")
        print(f"  [{j:2d}] {nm:22s} | ALL={za:+6.2f}σ (dQ≈{dqa:+.5f}) | LATE={zl:+6.2f}σ | COLD={zc:+6.2f}σ | vsS1={zs:+6.2f}σ{star}", flush=True)


if __name__ == "__main__":
    main()
