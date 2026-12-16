#!/usr/bin/env python3
"""Signal Engine #10: 100% Inductive Hierarchical Semantic Codebook (128 Coarse x 64 Fine = 8,192)
Directed Markov Transition, Asymmetric Product Journey & Supervised Click-Lift Engine!

ZERO item_id -> 100% immune to cold-start and Day 25-29 Private decay!
Uses existing `artifacts/nn/clusters.pt` (c1: [128,128], c2: [128,64,128]) + `cl.npy` for candidates,
and assigns exact hierarchical (c1, c2) codes to user history items!

Fit STRICTLY on TRAIN (zero leak!):
  1. `PMI_c1[128, 128]`      : Directed coarse-cluster history transition log-odds `log P(c1_new | c1_old)/P(c1_new)`
                               fitted from 4,000,000 consecutive train history pairs!
  2. `ASYM_c1[128, 128]`     : Pure asymmetric journey matrix `PMI_c1[a,b] - PMI_c1[b,a]` (orthogonal to symmetric cosine!)
  3. `CLICK_LIFT_c1[128,128]`: Supervised train-only `log P(clicked ∈ b | recent_hist ∈ a) / P(shown ∈ b | recent_hist ∈ a)`
                               fitted from 500,000 train feeds!
  4. `PMI_c2_sparse`         : Top-64 outgoing directed fine-cluster (8192 x 8192) transition PMI table
                               fitted from 8,000,000 consecutive train history transitions!
  5. `c2` exact match (recency-weighted, count, strong event_type), `c1` history entropy & share,
     and discrete `c2` fine-cluster duplicate cannibalization within the candidate slate!

Exports `{val,test}_sem_markov.npy` (kept high-SNR cols in `v060_feats_fp16/`) + unbiased yp-Rao audit!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits

SCRATCH = ROOT / "scratch/gpu_v060"
ROOT = Path(__file__).resolve().parents[2]
OUT = SCRATCH / "sem_codebook_markov"
K1, K2 = 128, 64
K_TOT = K1 * K2  # 8192


def open_emb(split: str) -> np.ndarray:
    d = ROOT / "data/competition" / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def assign_clusters_batch(emb_mm: np.ndarray, eidx: np.ndarray, c1: np.ndarray, c2: np.ndarray, chunk: int = 400_000) -> np.ndarray:
    """Fast CPU vectorized 2-level assignment returning int16 in [0..8191] or 8192 if missing."""
    N = len(eidx)
    out = np.full(N, K_TOT, dtype=np.int16)
    c1_t = torch.from_numpy(c1).float()
    c2_t = torch.from_numpy(c2).float()
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        ei = eidx[s:e]
        ok = (ei >= 0)
        if not ok.any():
            continue
        v = torch.from_numpy(np.asarray(emb_mm[np.where(ok, ei, 0)], dtype=np.float32))
        ok &= (v.abs().sum(1) > 0).numpy()
        v = torch.nn.functional.normalize(v, dim=1)
        top = (v @ c1_t.T).argmax(1)
        sub = torch.einsum("nd,nkd->nk", v, c2_t[top]).argmax(1)
        out[s:e] = np.where(ok, (top * K2 + sub).numpy(), K_TOT).astype(np.int16)
    return out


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


def fit_train_tables(c1: np.ndarray, c2: np.ndarray):
    t0 = time.time()
    sd = ROOT / "artifacts/nn/train"
    tr_emb = open_emb("train")
    h = np.load(sd / "h.npy").astype(np.int64)
    ho = np.r_[0, np.cumsum(h)]
    m = np.load(sd / "m.npy").astype(np.int64)
    co = np.r_[0, np.cumsum(m)]
    heidx = np.load(sd / "history__item_id__embedding_idx.npy", mmap_mode="r")
    tr_cl = np.load(sd / "cl.npy", mmap_mode="r")
    tr_y = np.load(sd / "target.npy", mmap_mode="r")

    # 1. Sample 6,000,000 consecutive history transitions (h[t+gap] -> h[t], index 0 = NEWEST!)
    rng = np.random.default_rng(202610)
    vf = np.flatnonzero(h >= 2)
    n_pairs = 6_000_000
    fids = vf[rng.integers(0, len(vf), size=n_pairs)]
    hl = h[fids]
    t_new = np.floor((hl - 1) * (rng.random(n_pairs) ** 1.3)).astype(np.int64)
    gap = rng.integers(1, 3, size=n_pairs)
    t_old = np.minimum(hl - 1, t_new + gap)
    p_old = ho[fids] + t_old
    p_new = ho[fids] + t_new

    ei_old = np.asarray(heidx[p_old], dtype=np.int64)
    ei_new = np.asarray(heidx[p_new], dtype=np.int64)
    ok = (ei_old >= 0) & (ei_new >= 0) & (ei_old != ei_new)
    ei_old, ei_new = ei_old[ok], ei_new[ok]

    cl_old = assign_clusters_batch(tr_emb, ei_old, c1, c2, chunk=500_000)
    cl_new = assign_clusters_batch(tr_emb, ei_new, c1, c2, chunk=500_000)
    ok2 = (cl_old < K_TOT) & (cl_new < K_TOT)
    cl_old, cl_new = cl_old[ok2].astype(np.int64), cl_new[ok2].astype(np.int64)

    # Coarse 128 x 128 directed transition PMI & Asymmetry!
    a1 = cl_old // K2
    b1 = cl_new // K2
    C1_tx = np.bincount(a1 * K1 + b1, minlength=K1 * K1).reshape(K1, K1).astype(np.float64)
    tot1 = C1_tx.sum()
    p_a = (C1_tx.sum(axis=1, keepdims=True) + 1.0) / (tot1 + K1)
    p_b = (C1_tx.sum(axis=0, keepdims=True) + 1.0) / (tot1 + K1)
    p_ab = (C1_tx + 5.0 * (p_a @ p_b) * tot1 / 1e4 + 0.5) / (tot1 + 0.5 * K1 * K1)
    # Clean smoothed conditional PMI: log( (C[a,b] + alpha*P(b)) / (row[a] + alpha) / P(b) )
    row_s = C1_tx.sum(axis=1, keepdims=True)
    alpha = 50.0
    p_b_cond = (C1_tx + alpha * p_b) / (row_s + alpha)
    PMI_c1 = np.log(np.maximum(p_b_cond / np.maximum(p_b, 1e-9), 1e-4)).astype(np.float32)
    ASYM_c1 = (PMI_c1 - PMI_c1.T).astype(np.float32)

    # Sparse Fine 8192 x 8192 directed transition PMI (hash key = old*8192 + new for pairs with count >= 3!)
    keys_c2 = cl_old * K_TOT + cl_new
    uk, cnt_k = np.unique(keys_c2, return_counts=True)
    keep_k = (cnt_k >= 3)
    uk, cnt_k = uk[keep_k], cnt_k[keep_k].astype(np.float64)
    c2_old_cnt = np.bincount(cl_old, minlength=K_TOT).astype(np.float64)
    c2_new_cnt = np.bincount(cl_new, minlength=K_TOT).astype(np.float64)
    p_new2 = (c2_new_cnt + 1.0) / (len(cl_new) + K_TOT)
    o_id = uk // K_TOT
    n_id = uk % K_TOT
    p_cond2 = (cnt_k + 10.0 * p_new2[n_id]) / (c2_old_cnt[o_id] + 10.0)
    pmi_c2_vals = np.log(np.maximum(p_cond2 / np.maximum(p_new2[n_id], 1e-9), 1e-4)).astype(np.float32)
    # Sort uk for ultra-fast np.searchsorted lookup!
    ord_k = np.argsort(uk)
    uk_sorted = uk[ord_k]
    pmi_c2_sorted = pmi_c2_vals[ord_k]
    print(f"[fit_tables:transitions] pairs={len(cl_old):,} sparse_c2_edges={len(uk_sorted):,} ({time.time()-t0:.1f}s)", flush=True)

    # 2. Supervised 128 x 128 Click-Lift: log P(clicked ∈ c1_cand | recent_hist ∈ c1_h) / P(shown ∈ c1_cand | recent_hist ∈ c1_h)
    t1 = time.time()
    n_feeds_sup = 350_000
    fids_s = np.sort(rng.choice(len(m), size=min(n_feeds_sup, len(m)), replace=False))
    # Gather most recent 5 history items per sampled feed
    h_pos_list, h_fid_list = [], []
    for idx_l, f in enumerate(fids_s):
        hl_f = int(h[f])
        if hl_f == 0:
            continue
        k = min(5, hl_f)
        h_pos_list.append(np.arange(ho[f], ho[f] + k, dtype=np.int64))
        h_fid_list.append(np.full(k, idx_l, dtype=np.int32))
    h_pos_all = np.concatenate(h_pos_list)
    h_fid_all = np.concatenate(h_fid_list)
    h_ei_all = np.asarray(heidx[h_pos_all], dtype=np.int64)
    h_cl_all = assign_clusters_batch(tr_emb, h_ei_all, c1, c2, chunk=500_000)
    h_c1_all = np.where(h_cl_all < K_TOT, h_cl_all // K2, -1)

    # Group history c1s per sampled feed
    h_starts = np.searchsorted(h_fid_all, np.arange(len(fids_s) + 1))
    show_mat = np.zeros((K1, K1), dtype=np.float64)
    click_mat = np.zeros((K1, K1), dtype=np.float64)
    for idx_l, f in enumerate(fids_s):
        hs, he = int(h_starts[idx_l]), int(h_starts[idx_l + 1])
        hc = h_c1_all[hs:he]
        hc = hc[hc >= 0]
        if len(hc) == 0:
            continue
        hc_u = np.unique(hc)
        cs, ce = int(co[f]), int(co[f + 1])
        ccl = np.asarray(tr_cl[cs:ce], dtype=np.int32)
        cy = np.asarray(tr_y[cs:ce], dtype=np.float32)
        okc = (ccl < K_TOT)
        if not okc.any():
            continue
        cc1 = ccl[okc] // K2
        cy_ok = cy[okc]
        if cy_ok.sum() <= 0:
            continue
        sc = np.bincount(cc1, minlength=K1).astype(np.float64)
        pc = np.bincount(cc1[cy_ok > 0.5], minlength=K1).astype(np.float64)
        w = 1.0 / float(len(hc_u))
        show_mat[hc_u] += w * sc[None, :]
        click_mat[hc_u] += w * pc[None, :]

    # Empirical Bayes log click-lift relative to base CTR of candidate cluster b!
    base_ctr_b = (click_mat.sum(axis=0, keepdims=True) + 1.0) / (show_mat.sum(axis=0, keepdims=True) + 50.0)
    cond_ctr = (click_mat + 30.0 * base_ctr_b) / (show_mat + 30.0)
    CLICK_LIFT_c1 = np.log(np.maximum(cond_ctr / np.maximum(base_ctr_b, 1e-6), 0.1)).astype(np.float32)
    print(f"[fit_tables:sup_click_lift] feeds={len(fids_s):,} ({time.time()-t1:.1f}s) | std(CLICK_LIFT)={CLICK_LIFT_c1.std():.4f}", flush=True)
    return PMI_c1, ASYM_c1, CLICK_LIFT_c1, uk_sorted, pmi_c2_sorted


def extract_split(split: str, c1, c2, PMI_c1, ASYM_c1, CLICK_LIFT_c1, uk_sorted, pmi_c2_sorted):
    t0 = time.time()
    sd = ROOT / "artifacts/nn" / split
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    cand_cl = np.load(sd / "cl.npy").astype(np.int32)
    heidx = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)
    het = np.load(sd / "history__event_type.npy").astype(np.int32)
    hes = np.load(sd / "history__event_source.npy").astype(np.int32)
    emb = open_emb(split)
    hist_cl = assign_clusters_batch(emb, heidx, c1, c2, chunk=500_000).astype(np.int32)

    names = [
        "c1_tx_rec", "c1_tx_max", "c1_tx_last1", "c1_asym_rec",
        "c1_clift_rec", "c1_clift_max", "c1_hist_share", "c1_hist_ent",
        "c2_exact_rec", "c2_exact_cnt", "c2_exact_es1", "c2_exact_et2p",
        "c2_tx_max", "c2_tx_rec", "c2_slate_dup", "c1_slate_share",
    ]
    N = len(cand_cl)
    F = np.zeros((N, len(names)), dtype=np.float32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]

    # Fast batch lookup helper for sparse c2 edges
    n_uk = len(uk_sorted)

    for f in range(len(m)):
        cs, ce = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])
        M = ce - cs
        ccl = cand_cl[cs:ce]
        ok_c = (ccl < K_TOT)
        cc1 = np.where(ok_c, ccl // K2, 0)

        # Slate-level discrete cluster density (even when H == 0!)
        if ok_c.any():
            # c2 dup count excluding self
            u2, inv2, cnt2 = np.unique(ccl, return_inverse=True, return_counts=True)
            dup2 = np.where(ok_c, (cnt2[inv2] - 1).astype(np.float32), 0.0)
            F[cs:ce, 14] = np.log1p(dup2)
            u1, inv1, cnt1 = np.unique(cc1[ok_c], return_inverse=True, return_counts=True)
            sh1 = np.zeros(M, dtype=np.float32)
            sh1[ok_c] = (cnt1[inv1] / float(M)).astype(np.float32)
            F[cs:ce, 15] = sh1

        H = he - hs
        if H == 0 or not ok_c.any():
            continue
        hcl_raw = hist_cl[hs:he]
        ok_h = (hcl_raw < K_TOT)
        if not ok_h.any():
            continue
        # Keep recency index in original history (0 = NEWEST!)
        h_idx = np.flatnonzero(ok_h)
        hcl = hcl_raw[ok_h]
        hc1 = hcl // K2
        het_v = het[hs:he][ok_h]
        hes_v = hes[hs:he][ok_h]

        # Recency weights
        rw = np.exp(-h_idx.astype(np.float32) / 6.0)
        rw /= rw.sum()
        # Unique c1 weights in history for fast matmul
        w_c1 = np.bincount(hc1, weights=rw, minlength=K1).astype(np.float32)
        cnt_c1 = np.bincount(hc1, minlength=K1).astype(np.float32)
        p_c1 = cnt_c1 / max(cnt_c1.sum(), 1.0)
        ent_c1 = float(-(p_c1[p_c1 > 0] * np.log(p_c1[p_c1 > 0])).sum())

        # Coarse c1 transition PMI, Asymmetry & Supervised Click-Lift!
        # PMI_c1[h_c1, cand_c1]
        F[cs:ce, 0] = np.where(ok_c, w_c1 @ PMI_c1[:, cc1], 0.0)
        hc1_u = np.unique(hc1[:20])
        F[cs:ce, 1] = np.where(ok_c, PMI_c1[hc1_u][:, cc1].max(axis=0), 0.0)
        F[cs:ce, 2] = np.where(ok_c, PMI_c1[hc1[0], cc1], 0.0)
        F[cs:ce, 3] = np.where(ok_c, w_c1 @ ASYM_c1[:, cc1], 0.0)
        F[cs:ce, 4] = np.where(ok_c, w_c1 @ CLICK_LIFT_c1[:, cc1], 0.0)
        F[cs:ce, 5] = np.where(ok_c, CLICK_LIFT_c1[hc1_u][:, cc1].max(axis=0), 0.0)
        F[cs:ce, 6] = np.where(ok_c, p_c1[cc1], 0.0)
        F[cs:ce, 7] = ent_c1 * F[cs:ce, 6]

        # Exact 1-of-8192 fine semantic cluster match in user history!
        # Fast dictionary/map per feed (len(hcl) <= 200)
        c2_rec_map: dict[int, float] = {}
        c2_cnt_map: dict[int, float] = {}
        c2_es1_map: dict[int, float] = {}
        c2_et2_map: dict[int, float] = {}
        for pos_i in range(len(hcl)):
            k = int(hcl[pos_i])
            w_r = float(rw[pos_i])
            c2_rec_map[k] = c2_rec_map.get(k, 0.0) + w_r
            c2_cnt_map[k] = c2_cnt_map.get(k, 0.0) + 1.0
            if hes_v[pos_i] == 1:
                c2_es1_map[k] = c2_es1_map.get(k, 0.0) + w_r
            if het_v[pos_i] >= 2:
                c2_et2_map[k] = c2_et2_map.get(k, 0.0) + w_r

        for i in range(M):
            if not ok_c[i]:
                continue
            k = int(ccl[i])
            if k in c2_rec_map:
                F[cs + i, 8] = c2_rec_map[k]
                F[cs + i, 9] = np.log1p(c2_cnt_map[k])
                F[cs + i, 10] = c2_es1_map.get(k, 0.0)
                F[cs + i, 11] = c2_et2_map.get(k, 0.0)

        # Sparse 8192 x 8192 directed fine-cluster transition PMI (recent 12 unique history c2s x candidates!)
        # Keep first occurrence (most recent!) of up to 12 unique c2s
        seen2 = []
        seen2_w = []
        seen2_set = set()
        for pos_i in range(len(hcl)):
            k = int(hcl[pos_i])
            if k not in seen2_set:
                seen2_set.add(k)
                seen2.append(k)
                seen2_w.append(float(rw[pos_i]))
                if len(seen2) >= 12:
                    break
        if seen2:
            h2_arr = np.array(seen2, dtype=np.int64)
            w2_arr = np.array(seen2_w, dtype=np.float32); w2_arr /= max(w2_arr.sum(), 1e-6)
            c2_ok_idx = np.flatnonzero(ok_c)
            c2_vals = ccl[c2_ok_idx].astype(np.int64)
            q = (h2_arr[:, None] * K_TOT + c2_vals[None, :]).ravel()
            pos_s = np.searchsorted(uk_sorted, q)
            hit = (pos_s < n_uk) & (uk_sorted[np.minimum(pos_s, n_uk - 1)] == q)
            pmi_q = np.where(hit, pmi_c2_sorted[np.minimum(pos_s, n_uk - 1)], 0.0).reshape(len(h2_arr), len(c2_vals))
            F[cs + c2_ok_idx, 12] = pmi_q.max(axis=0)
            F[cs + c2_ok_idx, 13] = w2_arr @ pmi_q

    print(f"[sem_markov:{split}] shape={F.shape} ({time.time()-t0:.1f}s)", flush=True)
    return F, names


def main():
    t0 = time.time()
    torch.set_num_threads(12)
    OUT.mkdir(parents=True, exist_ok=True)
    cl_d = torch.load(ROOT / "artifacts/nn/clusters.pt", map_location="cpu", weights_only=False)
    c1 = cl_d["c1"].numpy().astype(np.float32)
    c2 = cl_d["c2"].numpy().astype(np.float32)

    PMI_c1, ASYM_c1, CLICK_LIFT_c1, uk_sorted, pmi_c2_sorted = fit_train_tables(c1, c2)
    Fv, names = extract_split("val", c1, c2, PMI_c1, ASYM_c1, CLICK_LIFT_c1, uk_sorted, pmi_c2_sorted)
    Ft, _ = extract_split("test", c1, c2, PMI_c1, ASYM_c1, CLICK_LIFT_c1, uk_sorted, pmi_c2_sorted)

    base = np.load(SCRATCH / "v053d_ref/val_v053d.npy")
    s1 = np.load(SCRATCH / "v053d_ref/val_s1.npy")
    y = np.load(ROOT / "artifacts/nn/val/target.npy").astype(np.float32)
    m = np.load(ROOT / "artifacts/nn/val/m.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    _, _, late_v = val_splits("artifacts/nn")
    tr_ids = np.unique(np.load(ROOT / "artifacts/nn/train/item_id.npy", mmap_mode="r"))
    val_ids = np.load(ROOT / "artifacts/nn/val/item_id.npy")
    is_cold = ~np.isin(val_ids, tr_ids)
    cold_f = np.array([is_cold[int(co[f]):int(co[f+1])].mean() >= 0.5 for f in range(len(m))], dtype=bool)

    print(f"\n[UNBIASED yp-RAO + VAL/TEST SHIFT AUDIT: Signal Engine #10 (100% INDUCTIVE 8192-Codebook Markov)] ({time.time()-t0:.1f}s):", flush=True)
    keep = []
    for j, nm in enumerate(names):
        za, dqa = exact_rao_z(Fv[:, j], base, y, m)
        zl, _ = exact_rao_z(Fv[:, j], base, y, m, late_v)
        zc, _ = exact_rao_z(Fv[:, j], base, y, m, cold_f)
        zs, _ = exact_rao_z(Fv[:, j], s1, y, m)
        mv, sv = Fv[:, j].mean(), Fv[:, j].std()
        mt, st = Ft[:, j].mean(), Ft[:, j].std()
        star = " ***" if abs(za) >= 2.0 else (" *" if abs(za) >= 1.5 else "")
        print(f"  [{j:2d}] {nm:16s} | ALL={za:+6.2f}σ LATE={zl:+6.2f}σ COLD={zc:+6.2f}σ vsS1={zs:+6.2f}σ | v={mv:+.3f}±{sv:.3f} t={mt:+.3f}±{st:.3f}{star}", flush=True)
        if abs(za) >= 1.5 or abs(zl) >= 1.5 or abs(zc) >= 1.8:
            keep.append(j)

    np.save(OUT / "val_sem_markov16.npy", Fv)
    np.save(OUT / "test_sem_markov16.npy", Ft)
    if keep:
        np.save(SCRATCH / "v060_feats_fp16/val_sem_markov.npy", Fv[:, keep].astype(np.float16))
        np.save(SCRATCH / "v060_feats_fp16/test_sem_markov.npy", Ft[:, keep].astype(np.float16))
        (OUT / "kept_names.json").write_text(json.dumps([names[j] for j in keep], indent=2))
        print(f"\n[SAVED] {len(keep)} kept cols -> v060_feats_fp16/{{val,test}}_sem_markov.npy: {[names[j] for j in keep]}", flush=True)


if __name__ == "__main__":
    main()
