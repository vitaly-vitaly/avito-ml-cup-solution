#!/usr/bin/env python3
"""Unbiased QSM-Normalized yp-Rao Screen of 30+ Radical 0.41+ Signal Hypotheses ON TOP OF Exact v053d!

Tests 5 brand-new physical/structural hypotheses (ZERO overfit — pure 1-DOF exact Rao score test!):
  1. Near-Duplicate Cannibalization & Cluster-Winner Physics (cos(i,j) > 0.85/0.92 inside feed!)
  2. Category-Share Saturation & Within-Category Margin Competition
  3. Feed-Entropy / Temperature / Length / Anon / Multi-Click Calibration Interactions
  4. Fine-Grained Multi-Interest History Exemplar Matching (es==1, et==1, last1, last3, max-mean gap!)
  5. Seller / Template Cluster Recovery via Exact (cat, f2), (cat, f3), (cat, f2, f3) — incl. COLD ITEMS!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits

V053D_REF = Path(__file__).resolve().parents[2] / "scratch/gpu_v060/v053d_ref"


def exact_rao(x: np.ndarray, base: np.ndarray, y: np.ndarray, m: np.ndarray,
              late_m: np.ndarray, cold_row: np.ndarray) -> dict:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    nf = len(m)
    g_all = np.zeros(nf); v_all = np.zeros(nf)
    g_cold = np.zeros(nf); v_cold = np.zeros(nf)
    for f in range(nf):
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
        yp = yf / pf
        r = yp - p
        g_all[f] = float((r * xf).sum())
        v_all[f] = float((p * xf * xf).sum())
        cm = cold_row[s:e]
        if cm.any():
            xc = xf * cm
            xc -= (p * xc).sum()
            g_cold[f] = float((r * xc).sum())
            v_cold[f] = float((p * xc * xc).sum())

    def _stat(g, v, mask=None):
        ok = (v > 1e-12) if mask is None else ((v > 1e-12) & mask)
        num = g[ok].sum()
        se = np.sqrt((g[ok] ** 2).sum())
        z = num / max(se, 1e-12)
        dq = -0.5 * (num ** 2) / max(v[ok].sum(), 1e-12) / max(1, int(ok.sum()))
        return float(z), float(dq)

    z_a, dq_a = _stat(g_all, v_all)
    z_l, dq_l = _stat(g_all, v_all, late_m)
    z_c, dq_c = _stat(g_cold, v_cold)
    return dict(z=z_a, dq=dq_a, zl=z_l, dql=dq_l, zc=z_c, dqc=dq_c)


def main():
    t0 = time.time()
    base = np.load(V053D_REF / "val_v053d.npy").astype(np.float32)
    s1 = np.load(V053D_REF / "val_s1.npy").astype(np.float32)
    wcp = np.load(V053D_REF / "val_wcp.npy").astype(np.float32)
    y = np.load("artifacts/nn/val/target.npy").astype(np.float32)
    m = np.load("artifacts/nn/val/m.npy").astype(np.int64)
    h = np.load("artifacts/nn/val/h.npy").astype(np.int64)
    uid = np.load("artifacts/nn/val/user_id.npy").astype(np.int64)
    cat = np.load("artifacts/nn/val/category_id.npy").astype(np.int32)
    iid = np.load("artifacts/nn/val/item_id.npy").astype(np.int32)
    ceidx = np.load("artifacts/nn/val/item_id__embedding_idx.npy").astype(np.int64)
    heidx = np.load("artifacts/nn/val/history__item_id__embedding_idx.npy").astype(np.int64)
    hcat = np.load("artifacts/nn/val/history__category_id.npy").astype(np.int32)
    het = np.load("artifacts/nn/val/history__event_type.npy").astype(np.int32)
    hes = np.load("artifacts/nn/val/history__event_source.npy").astype(np.int32)
    uemb = np.load("artifacts/nn/val/user_embedding.npy").astype(np.float32)
    uemb /= np.maximum(np.linalg.norm(uemb, axis=1, keepdims=True), 1e-6)

    f1 = np.load("/data/avito_v042/f32/val_f1.npy").astype(np.float32)
    f2 = np.load("/data/avito_v042/f32/val_f2.npy").astype(np.float32)
    f3 = np.load("/data/avito_v042/f32/val_f3.npy").astype(np.float32)
    f4 = np.load("/data/avito_v042/f32/val_f4.npy").astype(np.float32)
    f5 = np.load("/data/avito_v042/f32/val_f5.npy").astype(np.float32)
    xp = np.load("/data/avito_v045/hivaze_feats/val/xp_imp_c50.npy").astype(np.float32)
    cold_row = (xp <= 0.01)

    meta = json.loads(Path("data/competition/val/item_embeddings/data.meta").read_text())
    emb_mm = np.memmap("data/competition/val/item_embeddings/data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))
    c_emb = np.asarray(emb_mm[ceidx], dtype=np.float32)
    c_n = np.linalg.norm(c_emb, axis=1, keepdims=True)
    c_has = (c_n[:, 0] > 1e-3)
    c_emb = np.where(c_n > 1e-3, c_emb / np.maximum(c_n, 1e-3), 0.0).astype(np.float32)

    h_emb = np.asarray(emb_mm[heidx], dtype=np.float32)
    h_n = np.linalg.norm(h_emb, axis=1, keepdims=True)
    h_emb = np.where(h_n > 1e-3, h_emb / np.maximum(h_n, 1e-3), 0.0).astype(np.float32)

    _, _, late_m = val_splits("artifacts/nn")
    N = len(base)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    feats = {}

    # === 1. Near-Duplicate Cannibalization & Cluster-Winner Physics ===
    dup_max_cos = np.zeros(N, dtype=np.float32)
    dup_cnt85 = np.zeros(N, dtype=np.float32)
    dup_cnt92 = np.zeros(N, dtype=np.float32)
    dup_s_gap85 = np.zeros(N, dtype=np.float32)  # base_i - max_{j!=i, cos>0.85} base_j
    dup_f5_gap85 = np.zeros(N, dtype=np.float32)
    dup_is_winner85 = np.zeros(N, dtype=np.float32)
    dup_is_loser85 = np.zeros(N, dtype=np.float32)
    dup_top1_cos = np.zeros(N, dtype=np.float32)  # cos with feed's predicted #1 item!

    # === 2. Category Competition & Saturation ===
    cat_share = np.zeros(N, dtype=np.float32)
    cat_gap_best = np.zeros(N, dtype=np.float32)
    cat_gap_2nd = np.zeros(N, dtype=np.float32)
    cat_is_best = np.zeros(N, dtype=np.float32)

    # === 3. Feed-Entropy / Non-Linear Calibration Interactions ===
    cal_s_x_logM = np.zeros(N, dtype=np.float32)
    cal_s_x_ent = np.zeros(N, dtype=np.float32)
    cal_s_x_pmax = np.zeros(N, dtype=np.float32)
    cal_s_x_logh = np.zeros(N, dtype=np.float32)
    cal_s_x_anon = np.zeros(N, dtype=np.float32)
    cal_s_sq_signed = np.zeros(N, dtype=np.float32)
    cal_wcp_x_s1 = np.zeros(N, dtype=np.float32)
    cal_wcp_x_logM = np.zeros(N, dtype=np.float32)
    cal_f5_x_anon = np.zeros(N, dtype=np.float32)

    # === 4. Multi-Interest History Exemplars ===
    mi_last1 = np.zeros(N, dtype=np.float32)
    mi_last3 = np.zeros(N, dtype=np.float32)
    mi_max = np.zeros(N, dtype=np.float32)
    mi_top3 = np.zeros(N, dtype=np.float32)
    mi_gap_max_u = np.zeros(N, dtype=np.float32)
    mi_es1_max = np.zeros(N, dtype=np.float32)
    mi_et1_max = np.zeros(N, dtype=np.float32)
    mi_sc_max = np.zeros(N, dtype=np.float32)
    mi_std_hist = np.zeros(N, dtype=np.float32)  # user history diversity * max_cos

    # === 5. Exact (cat, f2) / (cat, f3) Seller/Template Clusters INSIDE feed ===
    same_cf2_cnt = np.zeros(N, dtype=np.float32)
    same_cf2_sgap = np.zeros(N, dtype=np.float32)
    same_cf3_cnt = np.zeros(N, dtype=np.float32)
    same_cf3_sgap = np.zeros(N, dtype=np.float32)

    print("[probe] Computing per-feed pairwise, multi-interest, calibration, and cluster features...", flush=True)
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        M = e - s
        if M <= 1:
            continue
        bf = base[s:e]
        s1f = s1[s:e]
        wcpf = wcp[s:e]
        cf = cat[s:e]
        f5f = f5[s:e]
        ef = c_emb[s:e]

        # Softmax probs & entropy
        bm = bf - bf.max()
        pf = np.exp(bm); pf /= pf.sum()
        ent = float(-(pf * np.log(np.maximum(pf, 1e-12))).sum())
        pmax = float(pf.max())
        logM = float(np.log1p(M))
        logh = float(np.log1p(h[f]))
        anon = float(uid[f] == 0)

        b_rel = bf - bf.mean()
        cal_s_x_logM[s:e] = b_rel * logM
        cal_s_x_ent[s:e] = b_rel * ent
        cal_s_x_pmax[s:e] = b_rel * pmax
        cal_s_x_logh[s:e] = b_rel * logh
        cal_s_x_anon[s:e] = b_rel * anon
        cal_s_sq_signed[s:e] = np.sign(b_rel) * (b_rel ** 2)
        cal_wcp_x_s1[s:e] = wcpf * (s1f - s1f.mean())
        cal_wcp_x_logM[s:e] = wcpf * logM
        cal_f5_x_anon[s:e] = f5f * anon

        # Pairwise cosine matrix [M, M]
        C = ef @ ef.T
        np.fill_diagonal(C, -2.0)
        dup_max_cos[s:e] = C.max(axis=1)
        m85 = C > 0.85
        m92 = C > 0.92
        dup_cnt85[s:e] = np.log1p(m85.sum(axis=1))
        dup_cnt92[s:e] = np.log1p(m92.sum(axis=1))
        has85 = m85.any(axis=1)
        if has85.any():
            max_b85 = np.where(m85, bf[None, :], -1e9).max(axis=1)
            max_f585 = np.where(m85, f5f[None, :], -1e9).max(axis=1)
            dup_s_gap85[s:e] = np.where(has85, bf - max_b85, 0.0)
            dup_f5_gap85[s:e] = np.where(has85, f5f - max_f585, 0.0)
            dup_is_winner85[s:e] = (has85 & (bf > max_b85)).astype(np.float32)
            dup_is_loser85[s:e] = (has85 & (bf < max_b85)).astype(np.float32)
        top1_i = int(np.argmax(bf))
        c_top1 = ef @ ef[top1_i]
        c_top1[top1_i] = 0.0
        dup_top1_cos[s:e] = c_top1

        # Category saturation & within-cat gap
        sc = (cf[:, None] == cf[None, :])
        cat_share[s:e] = sc.sum(axis=1) / float(M)
        sc_no_self = sc.copy(); np.fill_diagonal(sc_no_self, False)
        has_sc = sc_no_self.any(axis=1)
        best_sc = np.where(sc, bf[None, :], -1e9).max(axis=1)
        other_sc = np.where(sc_no_self, bf[None, :], -1e9).max(axis=1)
        cat_gap_best[s:e] = bf - best_sc
        cat_gap_2nd[s:e] = np.where(has_sc, bf - other_sc, 0.0)
        cat_is_best[s:e] = (has_sc & (bf > other_sc)).astype(np.float32)

        # Exact (cat, f2) and (cat, f3) clusters inside feed
        f2f = f2[s:e]; f3f = f3[s:e]
        sf2 = sc_no_self & (np.abs(f2f[:, None] - f2f[None, :]) < 1e-6)
        sf3 = sc_no_self & (np.abs(f3f[:, None] - f3f[None, :]) < 1e-6)
        same_cf2_cnt[s:e] = np.log1p(sf2.sum(axis=1))
        same_cf3_cnt[s:e] = np.log1p(sf3.sum(axis=1))
        hf2 = sf2.any(axis=1); hf3 = sf3.any(axis=1)
        if hf2.any():
            same_cf2_sgap[s:e] = np.where(hf2, bf - np.where(sf2, bf[None, :], -1e9).max(axis=1), 0.0)
        if hf3.any():
            same_cf3_sgap[s:e] = np.where(hf3, bf - np.where(sf3, bf[None, :], -1e9).max(axis=1), 0.0)

        # Multi-interest history exemplars (remember storage is newest=0 .. oldest=K-1!)
        hs, he = int(ho[f]), int(ho[f + 1])
        K = he - hs
        if K > 0:
            hf = h_emb[hs:he]
            S = ef @ hf.T  # [M, K]
            mi_last1[s:e] = S[:, 0]
            mi_last3[s:e] = S[:, :min(3, K)].mean(axis=1)
            mx = S.max(axis=1)
            mi_max[s:e] = mx
            mi_top3[s:e] = np.partition(S, K - 3, axis=1)[:, -3:].mean(axis=1) if K >= 3 else S.mean(axis=1)
            cu = ef @ uemb[f]
            mi_gap_max_u[s:e] = mx - cu
            es1 = (hes[hs:he] == 1)
            if es1.any():
                mi_es1_max[s:e] = S[:, es1].max(axis=1)
            et1 = (het[hs:he] == 1)
            if et1.any():
                mi_et1_max[s:e] = S[:, et1].max(axis=1)
            h_sc = (cf[:, None] == hcat[None, hs:he])
            if h_sc.any():
                mi_sc_max[s:e] = np.where(h_sc.any(axis=1), np.where(h_sc, S, -2.0).max(axis=1), 0.0)
            mi_std_hist[s:e] = S.std(axis=1)

    # === 5B. Cross-Feed Exact (cat, f2, f3) Template / Seller Proxy (LOO out-of-feed f5 & count!) ===
    # Quantize f2, f3 to 1e-4 to form exact seller/template keys across val+test!
    t_cat = np.load("artifacts/nn/test/category_id.npy").astype(np.int64)
    t_f2 = np.load("/data/avito_v042/f32/test_f2.npy").astype(np.float64)
    t_f3 = np.load("/data/avito_v042/f32/test_f3.npy").astype(np.float64)
    t_f5 = np.load("/data/avito_v042/f32/test_f5.npy").astype(np.float64)
    all_cat = np.concatenate([cat.astype(np.int64), t_cat])
    all_q2 = np.round(np.concatenate([f2.astype(np.float64), t_f2]) * 1e5).astype(np.int64)
    all_q3 = np.round(np.concatenate([f3.astype(np.float64), t_f3]) * 1e5).astype(np.int64)
    all_f5 = np.concatenate([f5.astype(np.float64), t_f5])
    all_iid = np.concatenate([iid.astype(np.int64), np.load("artifacts/nn/test/item_id.npy").astype(np.int64)])

    def build_loo_group(keys: np.ndarray, val_f5_arr: np.ndarray, n_val: int):
        # LOO excluding SAME item_id so we measure DIFFERENT items sharing the exact seller/template key!
        _, inv = np.unique(keys, return_inverse=True)
        n_g = int(inv.max()) + 1
        g_cnt = np.bincount(inv, minlength=n_g).astype(np.float64)
        g_sum = np.bincount(inv, weights=val_f5_arr, minlength=n_g)
        # Subtract exact same-item rows!
        _, i_inv = np.unique(all_iid, return_inverse=True)
        n_i = int(i_inv.max()) + 1
        i_cnt = np.bincount(i_inv, minlength=n_i).astype(np.float64)
        i_sum = np.bincount(i_inv, weights=val_f5_arr, minlength=n_i)
        other_cnt = np.maximum(0.0, g_cnt[inv[:n_val]] - i_cnt[i_inv[:n_val]])
        other_sum = g_sum[inv[:n_val]] - i_sum[i_inv[:n_val]]
        # Shrinkage mean toward global f5 mean
        mu0 = float(val_f5_arr.mean())
        other_mean = np.where(other_cnt > 0, (other_sum + 5.0 * mu0) / (other_cnt + 5.0), mu0)
        return np.log1p(other_cnt).astype(np.float32), (other_mean - mu0).astype(np.float32)

    k_cf2 = all_cat * 10_000_000_003 + all_q2
    k_cf3 = all_cat * 10_000_000_003 + all_q3
    k_cf23 = (all_cat * 1_000_003 + all_q2) * 1_000_003 + all_q3
    cf2_ocnt, cf2_of5 = build_loo_group(k_cf2, all_f5, N)
    cf3_ocnt, cf3_of5 = build_loo_group(k_cf3, all_f5, N)
    cf23_ocnt, cf23_of5 = build_loo_group(k_cf23, all_f5, N)

    feats = {
        "1_dup_max_cos": dup_max_cos, "1_dup_cnt85": dup_cnt85, "1_dup_cnt92": dup_cnt92,
        "1_dup_s_gap85": dup_s_gap85, "1_dup_f5_gap85": dup_f5_gap85,
        "1_dup_winner85": dup_is_winner85, "1_dup_loser85": dup_is_loser85, "1_dup_top1_cos": dup_top1_cos,
        "2_cat_share": cat_share, "2_cat_gap_best": cat_gap_best, "2_cat_gap_2nd": cat_gap_2nd, "2_cat_is_best": cat_is_best,
        "3_cal_s_x_logM": cal_s_x_logM, "3_cal_s_x_ent": cal_s_x_ent, "3_cal_s_x_pmax": cal_s_x_pmax,
        "3_cal_s_x_logh": cal_s_x_logh, "3_cal_s_x_anon": cal_s_x_anon, "3_cal_s_sq_sgn": cal_s_sq_signed,
        "3_cal_wcp_x_s1": cal_wcp_x_s1, "3_cal_wcp_x_logM": cal_wcp_x_logM, "3_cal_f5_x_anon": cal_f5_x_anon,
        "4_mi_last1": mi_last1, "4_mi_last3": mi_last3, "4_mi_max": mi_max, "4_mi_top3": mi_top3,
        "4_mi_gap_max_u": mi_gap_max_u, "4_mi_es1_max": mi_es1_max, "4_mi_et1_max": mi_et1_max,
        "4_mi_sc_max": mi_sc_max, "4_mi_std_hist": mi_std_hist,
        "5_infeed_cf2_cnt": same_cf2_cnt, "5_infeed_cf2_sgap": same_cf2_sgap,
        "5_infeed_cf3_cnt": same_cf3_cnt, "5_infeed_cf3_sgap": same_cf3_sgap,
        "5_xfeed_cf2_ocnt": cf2_ocnt, "5_xfeed_cf2_of5": cf2_of5,
        "5_xfeed_cf3_ocnt": cf3_ocnt, "5_xfeed_cf3_of5": cf3_of5,
        "5_xfeed_cf23_ocnt": cf23_ocnt, "5_xfeed_cf23_of5": cf23_of5,
    }

    print(f"\n{'Feature':22s} | {'z_ALL':>8s} {'est_dQ':>10s} | {'z_LATE':>8s} | {'z_COLD':>8s} {'dQ_COLD':>10s}", flush=True)
    print("-" * 80, flush=True)
    for name, arr in feats.items():
        st = exact_rao(arr, base, y, m, late_m, cold_row)
        flag = "  <-- HIT!!" if (abs(st["z"]) >= 3.0 and (st["z"] * st["zl"] > 0)) else ""
        print(f"{name:22s} | {st['z']:+8.2f} {st['dq']:+10.6f} | {st['zl']:+8.2f} | {st['zc']:+8.2f} {st['dqc']:+10.6f}{flag}", flush=True)
    print(f"\n[DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
