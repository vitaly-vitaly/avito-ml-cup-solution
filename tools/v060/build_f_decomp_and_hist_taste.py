#!/usr/bin/env python3
"""Three Zero-Leak, Unexplored f1..f5 Structural Signals:
  A. Same-Split Unlabeled LOO + Train Item Decomposition of f1..f5:
       - Covers BRAND-NEW Day 22-29 items appearing across >=2 users' feeds (zero targets touched!)
       - pers_f1/f2/f3 = cand_fk - E_other_users[fk | item_id] (pure user-specific personalization surplus!)
       - item_loo_mean_f1..f5 & item_loo_std_f1..f3 (global popularity & polarization!)
  B. User History f1..f5 Taste Profile Matching (ZERO models have ever seen history f1..f5!):
       - Looks up static item_mean(f1..f5) for every history__item_id (train + same-split LOO + Ridge-imputed from item_emb+cat!)
       - Computes |cand_fk - user_hist_fk|, (cand_fk - user_hist_fk), and (cand_fk * user_hist_fk_centered)
       - Same-category history f4/f5 match!
  C. 100% Inductive Embedding-to-f1..f5 Surprise / Bargain Residual:
       - Ridge(item_emb, cat_onehot) -> f_hat_1..5 fit strictly on TRAIN items
       - resid_fk = cand_fk - f_hat_k (works on 100% of COLD & Day 25-29 Private items!)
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
OUT = BASE / "f_decomp"
MAX_IID = 111_320_000
N_CATS = 54


def open_emb(split: str) -> np.ndarray:
    d = DATA / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def fit_train_item_f_table_and_ridge():
    t0 = time.time()
    # 1. Exact train item_id -> (cnt, sum_f1..f5) for ALL items appearing in val/test (cand or hist)
    eval_mask = np.zeros(MAX_IID, dtype=np.bool_)
    for sp in ("val", "test"):
        for fn in ("item_id.npy", "history__item_id.npy"):
            eval_mask[np.load(NN / sp / fn, mmap_mode="r")] = True
    eval_iids = np.flatnonzero(eval_mask)
    lut = np.zeros(MAX_IID, dtype=np.int32)
    lut[eval_iids] = np.arange(1, len(eval_iids) + 1, dtype=np.int32)
    n_v = len(eval_iids) + 1
    del eval_mask

    tr_cnt = np.zeros(n_v, dtype=np.float32)
    tr_sum = np.zeros((n_v, 5), dtype=np.float64)
    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_fs = [np.load(NN / f"train/f{k}.npy", mmap_mode="r") for k in (1, 2, 3, 4, 5)]

    N_tr = len(tr_iid)
    bs = 15_000_000
    for s in range(0, N_tr, bs):
        e = min(N_tr, s + bs)
        vid = lut[np.asarray(tr_iid[s:e], dtype=np.int32)]
        m = vid > 0
        if not m.any():
            continue
        vm = vid[m]
        tr_cnt += np.bincount(vm, minlength=n_v).astype(np.float32)
        for k in range(5):
            fk = np.nan_to_num(np.asarray(tr_fs[k][s:e][m], dtype=np.float64), nan=0.0)
            tr_sum[:, k] += np.bincount(vm, weights=fk, minlength=n_v)
    print(f"[f_decomp] Built train item_f table for {int((tr_cnt[1:]>0).sum()):,}/{len(eval_iids):,} eval items in {time.time()-t0:.1f}s", flush=True)

    # 2. Fit 100% inductive Ridge(item_emb_unit [128] + cat_onehot [54] + bias [1]) -> f1..f5 on 1.5M train items
    t1 = time.time()
    rng = np.random.default_rng(2026)
    idx = rng.integers(0, N_tr, size=1_500_000)
    tr_ei = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    tr_cat = np.load(NN / "train/category_id.npy", mmap_mode="r")
    emb_tr = open_emb("train")

    ei = np.asarray(tr_ei[idx], dtype=np.int64)
    cat = np.asarray(tr_cat[idx], dtype=np.int32)
    ok = (ei >= 0) & (cat >= 0) & (cat < N_CATS)
    idx, ei, cat = idx[ok], ei[ok], cat[ok]
    D = 128 + N_CATS + 1
    XtX = np.zeros((D, D), dtype=np.float64)
    XtY = np.zeros((D, 5), dtype=np.float64)
    y_var = np.zeros(5, dtype=np.float64)
    y_mu = np.zeros(5, dtype=np.float64)
    n_tot = len(idx)
    for s in range(0, n_tot, 150_000):
        e = min(n_tot, s + 150_000)
        X = np.zeros((e - s, D), dtype=np.float64)
        E = np.asarray(emb_tr[ei[s:e]], dtype=np.float32)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-4)
        X[:, :128] = E
        X[np.arange(e - s), 128 + cat[s:e]] = 1.0
        X[:, -1] = 1.0
        Y = np.column_stack([np.nan_to_num(np.asarray(tr_fs[k][idx[s:e]], dtype=np.float64)) for k in range(5)])
        XtX += X.T @ X
        XtY += X.T @ Y
        y_mu += Y.sum(0)
        y_var += (Y * Y).sum(0)
    W_ridge = np.linalg.solve(XtX + 100.0 * np.eye(D), XtY).astype(np.float32)
    # Check train R^2 of embedding+cat -> f1..f5
    y_mu /= n_tot
    tot_ss = y_var - n_tot * y_mu * y_mu
    # Quick approx R^2 on last batch
    pred_last = (X @ W_ridge)
    r2 = 1.0 - ((Y - pred_last) ** 2).mean(0) / np.maximum(Y.var(0), 1e-8)
    print(f"[f_decomp] Fit emb+cat->f1..5 Ridge in {time.time()-t1:.1f}s | R2(f1..5)={np.round(r2, 3)}", flush=True)
    return lut, n_v, tr_cnt, tr_sum, W_ridge


def predict_ridge_f(eidx: np.ndarray, cat: np.ndarray, emb: np.ndarray, W: np.ndarray) -> np.ndarray:
    N = len(eidx)
    out = np.zeros((N, 5), dtype=np.float32)
    W_e = W[:128]
    W_c = W[128:128 + N_CATS]
    W_b = W[-1]
    bs = 250_000
    for s in range(0, N, bs):
        e = min(N, s + bs)
        ei = eidx[s:e]
        hb = ei >= 0
        cb = np.clip(cat[s:e], 0, N_CATS - 1)
        E = np.asarray(emb[np.maximum(ei, 0)], dtype=np.float32)
        E /= np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-4)
        E *= hb[:, None].astype(np.float32)
        out[s:e] = E @ W_e + W_c[cb] + W_b
    return out


def extract_split(split: str, lut: np.ndarray, n_v: int, tr_cnt: np.ndarray, tr_sum: np.ndarray, W_ridge: np.ndarray) -> np.ndarray:
    t0 = time.time()
    sd = NN / split
    emb = open_emb(split)
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    N = int(co[-1])

    ciid = np.load(sd / "item_id.npy").astype(np.int32)
    ccat = np.load(sd / "category_id.npy").astype(np.int32)
    cei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    F_c = np.column_stack([np.nan_to_num(np.load(sd / f"f{k}.npy").astype(np.float32)) for k in (1, 2, 3, 4, 5)])

    hiid = np.load(sd / "history__item_id.npy").astype(np.int32)
    hcat = np.load(sd / "history__category_id.npy").astype(np.int32)
    hei = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)

    # 1. Same-split unlabeled LOO item_mean(f1..5) + item_std(f1..3) (strictly excluding THIS row!)
    cvid = lut[ciid]
    sp_cnt = np.bincount(cvid, minlength=n_v).astype(np.float32)
    sp_sum = np.zeros((n_v, 5), dtype=np.float64)
    sp_sq = np.zeros((n_v, 3), dtype=np.float64)
    for k in range(5):
        sp_sum[:, k] = np.bincount(cvid, weights=F_c[:, k].astype(np.float64), minlength=n_v)
    for k in range(3):
        sp_sq[:, k] = np.bincount(cvid, weights=(F_c[:, k].astype(np.float64) ** 2), minlength=n_v)

    # Prior from Ridge(emb, cat) for shrinkage + cold items
    F_hat_c = predict_ridge_f(cei, ccat, emb, W_ridge)

    # Combined strictly-LOO item mean: (train_sum + sp_sum - self + prior_w * F_hat) / (train_cnt + sp_cnt - 1 + prior_w)
    # Also compute PURE same-split LOO (for fresh Day 22-29 items!)
    c_other_sp = np.maximum(0.0, sp_cnt[cvid] - 1.0)
    c_other_tot = tr_cnt[cvid] + c_other_sp
    prior_w = 2.0
    loo_mean = np.empty((N, 5), dtype=np.float32)
    for k in range(5):
        s_other = tr_sum[cvid, k] + (sp_sum[cvid, k] - F_c[:, k])
        loo_mean[:, k] = ((s_other + prior_w * F_hat_c[:, k]) / (c_other_tot + prior_w)).astype(np.float32)

    # Pure LOO std across other users in same split for f1..3 (polarization!)
    loo_std = np.zeros((N, 3), dtype=np.float32)
    ok_std = c_other_sp >= 2.0
    for k in range(3):
        m_sp = (sp_sum[cvid, k] - F_c[:, k]) / np.maximum(c_other_sp, 1.0)
        sq_sp = (sp_sq[cvid, k] - F_c[:, k].astype(np.float64) ** 2) / np.maximum(c_other_sp, 1.0)
        v_sp = np.maximum(0.0, sq_sp - m_sp * m_sp)
        loo_std[:, k] = np.where(ok_std, np.sqrt(v_sp), 0.0).astype(np.float32)

    # 2. User History f1..f5 Profile (train + same-split unlabeled item means + Ridge imputed for 100% coverage!)
    # Note: strictly zero labels used anywhere!
    hvid = lut[hiid]
    F_hat_h = predict_ridge_f(hei, hcat, emb, W_ridge)
    tot_cnt_all = tr_cnt + sp_cnt
    tot_sum_all = tr_sum + sp_sum
    hc = tot_cnt_all[hvid]
    H_f = np.empty((len(hiid), 5), dtype=np.float32)
    for k in range(5):
        H_f[:, k] = ((tot_sum_all[hvid, k] + 1.0 * F_hat_h[:, k]) / (hc + 1.0)).astype(np.float32)
    cov_h_exact = float((hc > 0).mean())
    cov_c_loo = float((c_other_tot > 0).mean())

    out = np.zeros((N, 26), dtype=np.float32)
    # Cols 0..4: Pure Personalization Surplus (cand_fk - loo_mean_fk) for f1..f5!
    out[:, 0:5] = F_c - loo_mean
    # Cols 5..9: Embedding-to-f Bargain / Surprise Residual (cand_fk - Ridge(emb, cat)) — 100% INDUCTIVE COLD!
    out[:, 5:10] = F_c - F_hat_c
    # Cols 10..12: Same-split user-polarization std for f1..f3
    out[:, 10:13] = loo_std
    # Col 13: log1p(c_other_sp) — same-split live exposure count (unlabeled!)
    out[:, 13] = np.log1p(c_other_sp)
    # Col 14: Combined LOO mean of f3 & f4 (not in global16!)
    out[:, 14] = loo_mean[:, 2]
    out[:, 15] = loo_mean[:, 3]

    # Cols 16..25: User History f1..f5 Taste Matching!
    for f in range(len(m)):
        cs, ce = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])
        if cs == ce or hs == he:
            continue
        K = he - hs
        rec = np.arange(K, dtype=np.float32)  # 0 = NEWEST
        w = np.exp(-rec / 8.0); w /= w.sum()
        hf = H_f[hs:he]  # [K, 5]
        u_mean = w @ hf  # [5]
        u_sd = np.maximum(np.sqrt(w @ ((hf - u_mean[None, :]) ** 2)), 0.05)  # [5]
        fc = F_c[cs:ce]  # [M, 5]
        # 16..20: Negative absolute distance -|cand_fk - user_hist_fk| / u_sd_k (taste match!)
        out[cs:ce, 16:21] = -np.abs(fc - u_mean[None, :]) / u_sd[None, :]
        # 21..22: Signed preference interaction for static f4 & f5: (cand - u_mean) and cand * (u_mean - 0.5)
        out[cs:ce, 21] = fc[:, 3] * (u_mean[3] - 0.5)
        out[cs:ce, 22] = fc[:, 4] * (u_mean[4] - 0.5)
        # 23: Same-category history f4 match (exact price/tier match inside this category!)
        # 24: Same-category history f5 match (freshness taste inside this category!)
        same_c = (ccat[cs:ce, None] == hcat[None, hs:he])
        if same_c.any():
            w_sc = w[None, :] * same_c.astype(np.float32)
            ws = w_sc.sum(1)
            ok_sc = ws > 1e-6
            u_sc_f4 = (w_sc @ hf[:, 3]) / np.maximum(ws, 1e-6)
            u_sc_f5 = (w_sc @ hf[:, 4]) / np.maximum(ws, 1e-6)
            out[cs:ce, 23] = np.where(ok_sc, -np.abs(fc[:, 3] - u_sc_f4), out[cs:ce, 19])
            out[cs:ce, 24] = np.where(ok_sc, -np.abs(fc[:, 4] - u_sc_f5), out[cs:ce, 20])
        # 25: Combined L2 taste match across all 5 f-features
        out[cs:ce, 25] = out[cs:ce, 16:21].mean(axis=1)

    print(f"[f_decomp] {split:4s}: shape={out.shape} cov_c_loo={cov_c_loo:.3f} cov_h_exact={cov_h_exact:.3f} in {time.time()-t0:.1f}s", flush=True)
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

    print("\n=== ZERO-LEAK f1..5 PERSONALIZATION DECOMP + HIST TASTE + BARGAIN RESID (26c) ON v053d ===", flush=True)
    for j, nm in enumerate(names):
        za, dqa = rz(Xv[:, j], base)
        zl, _ = rz(Xv[:, j], base, late)
        zc, dqc = rz(Xv[:, j], base, cold)
        zs1, _ = rz(Xv[:, j], s1)
        print(f"  {nm:18s} | vs_v053d z={za:+6.2f}σ (dQ≈{dqa:+.5f}) late={zl:+6.2f}σ cold={zc:+6.2f}σ (dQc≈{dqc:+.5f}) | vs_S1 z={zs1:+6.2f}σ", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lut, n_v, tr_cnt, tr_sum, W_ridge = fit_train_item_f_table_and_ridge()
    Xv = extract_split("val", lut, n_v, tr_cnt, tr_sum, W_ridge)
    Xt = extract_split("test", lut, n_v, tr_cnt, tr_sum, W_ridge)
    np.save(OUT / "val_fdecomp26.npy", Xv)
    np.save(OUT / "test_fdecomp26.npy", Xt)
    names = [
        "pers_f1_loo", "pers_f2_loo", "pers_f3_loo", "pers_f4_loo", "pers_f5_loo",
        "bargain_f1", "bargain_f2", "bargain_f3", "bargain_f4", "bargain_f5",
        "polar_std_f1", "polar_std_f2", "polar_std_f3", "sp_other_cnt", "loo_mean_f3", "loo_mean_f4",
        "htaste_f1", "htaste_f2", "htaste_f3", "htaste_f4", "htaste_f5",
        "f4_x_uhist4", "f5_x_uhist5", "htaste_sc_f4", "htaste_sc_f5", "htaste_all5",
    ]
    rao_audit(Xv, names)


if __name__ == "__main__":
    main()
