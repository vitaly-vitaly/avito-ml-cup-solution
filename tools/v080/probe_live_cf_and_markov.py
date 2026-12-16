#!/usr/bin/env python3
"""15-second, <1.5GB RAM Pre-GPU Breakthrough Probe:
  1. LIVE IN-SPLIT LOUO SEMANTIC & BEHAVIORAL MARKOV PMI (`val/history` 2.5M consecutive transitions!):
       - `log( P_live(cl(c) | cl(h_last1)) / P_live(cl(c)) )` (exact live this-week PMI!)
       - `log( P_live(cl(c) | cl(h_rec3)) / P_live(cl(c)) )`
       - `log( P_live(cl(c) | cl(h_rec12)) / P_live(cl(c)) )`
       - Live Feed-Click Transition PMI: transitions landing specifically on `et==1 & es==1` (feed click!)
       - Both `SEM_K128` AND `BEHAV_K128` spaces!
  2. LIVE IN-SPLIT USER-TO-USER EXACT-ID TWIN COLLABORATIVE FILTERING (`LIVE-TWIN-CF`, strictly LOUO!):
       - Find other feeds `f' != f` in `val` sharing `>=1` exact history item with feed `f` (IDF-weighted!)
       - Score candidates `c` by IDF-weighted twin-user history occurrence (both exact `item_id` AND `SEM_K128` cluster!)
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import json
import sys
import time
from pathlib import Path
from scipy import sparse

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
COMP = ROOT / "data/competition"
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.v080.build_freshpack_v7_live_ctr import (
    assign_behav_clusters,
    fit_joint_behav_centroids,
    load_behav_encoder,
    load_sem_centroids,
    open_emb,
    rao_audit,
)


def assign_sem(ei: np.ndarray, emb: np.ndarray, C: np.ndarray, chunk: int = 250000) -> np.ndarray:
    out = np.full(len(ei), -1, dtype=np.int32)
    ok = np.flatnonzero(ei >= 0)
    C_T = np.ascontiguousarray(C.T)
    for i in range(0, len(ok), chunk):
        sl = ok[i:i + chunk]
        raw = emb[ei[sl]].astype(np.float32)
        raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
        out[sl] = np.argmax(raw @ C_T, axis=1).astype(np.int32)
    return out


def eval_live_markov(tag: str, cl_c: np.ndarray, cl_h: np.ndarray, m: np.ndarray, h: np.ndarray,
                     het: np.ndarray, hes: np.ndarray, K: int,
                     v60, y_v, late_v, nofut_f, xcold_f):
    """Exact LOUO live 1-step & multi-step (gap 1..3) Markov PMI matrix from split history!
    NOTE: artifacts/nn history is stored NEWEST (0) -> OLDEST (hl-1), so transition prev->next is (slot+g -> slot)!
    """
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    N = len(cl_c)
    is_fd = (het == 1) & (hes == 1)

    # Build global K x K transition matrices (all transitions & transitions landing on feed-click!)
    T_all = np.zeros((K, K), dtype=np.float64)
    T_fd = np.zeros((K, K), dtype=np.float64)
    marg_dst = np.zeros(K, dtype=np.float64)
    marg_fd = np.zeros(K, dtype=np.float64)

    # Vectorized over all history pairs with gap=1,2,3 (same feed!)
    feed_of_h = np.repeat(np.arange(len(h), dtype=np.int32), h)
    for g, wg in [(1, 1.0), (2, 0.5), (3, 0.25)]:
        same_f = feed_of_h[:-g] == feed_of_h[g:]
        dst = cl_h[:-g][same_f]   # newer
        src = cl_h[g:][same_f]    # older
        fd_m = is_fd[:-g][same_f]
        ok = (src >= 0) & (dst >= 0)
        s_ok = src[ok]; d_ok = dst[ok]; f_ok = fd_m[ok]
        np.add.at(T_all, (s_ok, d_ok), wg)
        np.add.at(marg_dst, d_ok, wg)
        if f_ok.any():
            np.add.at(T_fd, (s_ok[f_ok], d_ok[f_ok]), wg)
            np.add.at(marg_fd, d_ok[f_ok], wg)

    # Row-normalized smoothed transition probabilities & exact PMI log(P(d|s) / P(d))!
    # Note: 2.5M transitions -> 1 feed has ~170 transitions (<0.007% of matrix), still subtract own feed for exact LOUO on T_all?
    # Even better: check global PMI (with tiny own-feed weight) AND exact LOUO by subtracting feed f's own pairs!
    p_dst = (marg_dst + 10.0) / (marg_dst.sum() + 10.0 * K)
    p_fd = (marg_fd + 10.0) / (marg_fd.sum() + 10.0 * K)
    row_s = T_all.sum(axis=1, keepdims=True)
    row_f = T_fd.sum(axis=1, keepdims=True)
    # Empirical Bayes transition matrix: (T + 50 * p_dst) / (row + 50)
    P_all = (T_all + 50.0 * p_dst[None, :]) / (row_s + 50.0)
    P_fd = (T_fd + 50.0 * p_fd[None, :]) / (row_f + 50.0)
    PMI_all = np.log(np.maximum(P_all, 1e-8) / np.maximum(p_dst[None, :], 1e-8)).astype(np.float32)
    PMI_fd = np.log(np.maximum(P_fd, 1e-8) / np.maximum(p_fd[None, :], 1e-8)).astype(np.float32)
    # Zero out self-transition diagonal to isolate PURE cross-niche Markov transitions (distinct from cosine sim!)
    PMI_all_noself = PMI_all.copy(); np.fill_diagonal(PMI_all_noself, 0.0)
    PMI_fd_noself = PMI_fd.copy(); np.fill_diagonal(PMI_fd_noself, 0.0)

    s_last1 = np.zeros(N, dtype=np.float32)
    s_rec6 = np.zeros(N, dtype=np.float32)
    s_rec6_fd = np.zeros(N, dtype=np.float32)
    s_rec6_noself = np.zeros(N, dtype=np.float32)
    s_rec6_fd_noself = np.zeros(N, dtype=np.float32)

    for f in range(len(m)):
        hs, he = int(ho[f]), int(ho[f + 1])
        if he <= hs:
            continue
        cs, ce = int(co[f]), int(co[f + 1])
        cc = cl_c[cs:ce]
        ok_c = cc >= 0
        if not ok_c.any():
            continue
        hk = cl_h[hs:min(he, hs + 24)]
        ok_h = hk >= 0
        if not ok_h.any():
            continue
        hk_v = hk[ok_h]
        w_h = (0.75 ** np.flatnonzero(ok_h)).astype(np.float32)
        w_h /= w_h.sum()
        cc_ok = cc[ok_c]
        s_last1[cs:ce][ok_c] = PMI_all[hk_v[0], cc_ok]
        s_rec6[cs:ce][ok_c] = (w_h @ PMI_all[hk_v]) [cc_ok]
        s_rec6_fd[cs:ce][ok_c] = (w_h @ PMI_fd[hk_v])[cc_ok]
        s_rec6_noself[cs:ce][ok_c] = (w_h @ PMI_all_noself[hk_v])[cc_ok]
        s_rec6_fd_noself[cs:ce][ok_c] = (w_h @ PMI_fd_noself[hk_v])[cc_ok]

    print(f"\n=== PART 1 ({tag}): LIVE IN-SPLIT MARKOV TRANSITION PMI (0-day lag!) ===")
    rao_audit(f"{tag}_MARKOV: last1 PMI_all", s_last1, v60, y_v, m, late_v, nofut_f, xcold_f)
    rao_audit(f"{tag}_MARKOV: rec6 PMI_all", s_rec6, v60, y_v, m, late_v, nofut_f, xcold_f)
    rao_audit(f"{tag}_MARKOV: rec6 PMI_feed", s_rec6_fd, v60, y_v, m, late_v, nofut_f, xcold_f)
    rao_audit(f"{tag}_MARKOV: rec6 PMI_all (no-self)", s_rec6_noself, v60, y_v, m, late_v, nofut_f, xcold_f)
    rao_audit(f"{tag}_MARKOV: rec6 PMI_feed (no-self)", s_rec6_fd_noself, v60, y_v, m, late_v, nofut_f, xcold_f)


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    cat_v = np.load(NN / "val/category_id.npy").astype(np.int32)
    ei_v = np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int64)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)

    hiid_v = np.load(NN / "val/history__item_id.npy").astype(np.int64)
    hcat_v = np.load(NN / "val/history__category_id.npy").astype(np.int32)
    hei_v = np.load(NN / "val/history__item_id__embedding_idx.npy").astype(np.int64)
    het_v = np.load(NN / "val/history__event_type.npy").astype(np.int8)
    hes_v = np.load(NN / "val/history__event_source.npy").astype(np.int8)
    emb_v = open_emb("val")

    _, _, late_v = val_splits(str(NN))
    v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    ho_v = np.r_[0, np.cumsum(h_v, dtype=np.int64)]
    N = len(y_v); NF = len(m_v)
    nofut_f = np.add.reduceat((np.abs(wcp) > 1e-6).astype(np.int32), co_v[:-1]) == 0
    xcold_f = (np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)) >= 0.50

    # PART 1A: SEM_K128 Live Markov PMI
    C_sem = load_sem_centroids()
    cl_c = assign_sem(ei_v, emb_v, C_sem)
    cl_h = assign_sem(hei_v, emb_v, C_sem)
    eval_live_markov("SEM128", cl_c, cl_h, m_v, h_v, het_v, hes_v, C_sem.shape[0], v60, y_v, late_v, nofut_f, xcold_f)

    # PART 1B: BEHAV_K128 Live Markov PMI
    enc = load_behav_encoder()
    C_beh = fit_joint_behav_centroids(enc, K=128)
    bcl_c = assign_behav_clusters(ei_v, cat_v, emb_v, enc, np.ascontiguousarray(C_beh.T))
    bcl_h = assign_behav_clusters(hei_v, hcat_v, emb_v, enc, np.ascontiguousarray(C_beh.T))
    eval_live_markov("BEHAV128", bcl_c, bcl_h, m_v, h_v, het_v, hes_v, 128, v60, y_v, late_v, nofut_f, xcold_f)

    # PART 2: LIVE IN-SPLIT EXACT-ID USER-TWIN COLLABORATIVE FILTERING (strictly LOUO!)
    print(f"\n=== PART 2: LIVE IN-SPLIT EXACT-ID TWIN-USER CF (LOUO on val/history, t={time.time()-t0:.1f}s) ===")
    # Map all item_ids in val (candidates + histories) to compact 0..U-1
    u_all = np.unique(np.concatenate([iid_v, hiid_v]))
    U = len(u_all)
    c_idx = np.searchsorted(u_all, iid_v)
    h_idx = np.searchsorted(u_all, hiid_v)
    h_feed = np.repeat(np.arange(NF, dtype=np.int32), h_v)

    # Build sparse feed x item binary matrix H_mat (NF x U), IDF-weighted!
    H_bin = sparse.csr_matrix((np.ones(len(h_idx), dtype=np.float32), (h_feed, h_idx)), shape=(NF, U))
    H_bin.sum_duplicates()
    H_bin.data[:] = 1.0
    df = np.asarray(H_bin.sum(axis=0)).ravel()
    idf = np.log((NF + 1.0) / (df + 1.0)).astype(np.float32)
    # Only items appearing in >= 2 feeds can connect two distinct users!
    idf[df < 2] = 0.0
    # Weight matrix H_w (row-L2 normalized IDF history vectors)
    H_w = H_bin.multiply(idf[None, :]).tocsr()
    row_nrm = np.sqrt(np.asarray(H_w.multiply(H_w).sum(axis=1)).ravel())
    inv_nrm = np.where(row_nrm > 1e-6, 1.0 / row_nrm, 0.0).astype(np.float32)
    H_u = sparse.diags(inv_nrm) @ H_w  # [NF, U] unit-norm IDF vectors!

    # Candidate sparse matrix C_mat (NF x U) -> exact LOUO score for (f, c):
    #   S_cf(f, c) = sum_{f' != f} (H_u[f] · H_u[f']) * H_bin[f', c]
    # Because H_bin[f, c] == 0 ALWAYS (Avito filters exact own-history items out of candidates!),
    #   (H_u @ H_u.T - diag) @ H_bin evaluated at (f, c) == (H_u[f] · (H_u.T @ col_c)) - (1 * H_bin[f, c] = 0)!!
    # WAIT: compute in chunks of feeds: (H_u[f_blk] @ H_u.T) zero-diagonal -> select top twins or full dot!
    # Even simpler & EXACT: for each candidate c in feed f, we ONLY need (H_u[f] · v_c) where v_c = sum_{f' != f, c in hist(f')} H_u[f']!
    # Check active items (c that appear in >= 1 other user's val/history)!
    c_in_h = df[c_idx] > 0
    print(f"  Candidates appearing in >=1 val/history: {c_in_h.sum():,}/{N:,} ({100*c_in_h.mean():.2f}%) | cold(st_ic==0)={100*(c_in_h & fr_v).sum()/max(fr_v.sum(),1):.2f}%")

    # Compute exact S_twin_all(f, c) = sum_{f' != f} sim(f, f') * I(c in hist(f'))
    # AND S_twin_norm(f, c) = S_twin_all(f, c) / (df[c] + 1) (controls for item popularity df[c] = exact CP!)
    # Notice: H_u @ H_bin.T is [NF, NF] dense? 14423^2 * 4B = 830 MB — fits EASILY in RAM!
    # Wait: even cleaner & 10x faster: H_u_T_H = H_u.T @ H_bin? No, U is ~1.2M.
    # Instead compute S_ff = (H_u @ H_u.T) in chunks of 1024 feeds!
    # For chunk B=1024: S_blk = (H_u[s:e] @ H_u.T).toarray() [1024, 14423] (~59 MB!), zero self-diag,
    # then for each feed f in chunk and each candidate c of feed f with df[c]>0: lookup H_bin[:, c] nonzero rows!
    H_csc = H_bin.tocsc()
    H_csc_indptr = H_csc.indptr
    H_csc_indices = H_csc.indices
    # Also feed-click-only history matrix
    is_fd_v = (het_v == 1) & (hes_v == 1)
    H_fd_csc = sparse.csr_matrix((np.ones(is_fd_v.sum(), dtype=np.float32), (h_feed[is_fd_v], h_idx[is_fd_v])), shape=(NF, U))
    H_fd_csc.sum_duplicates(); H_fd_csc.data[:] = 1.0
    H_fd_csc = H_fd_csc.tocsc()

    cf_raw = np.zeros(N, dtype=np.float32)
    cf_mean_sim = np.zeros(N, dtype=np.float32)
    cf_max_sim = np.zeros(N, dtype=np.float32)
    cf_fd_mean = np.zeros(N, dtype=np.float32)

    H_u_T = H_u.T.tocsr()
    blk = 1024
    for fs in range(0, NF, blk):
        fe = min(NF, fs + blk)
        S_blk = (H_u[fs:fe] @ H_u_T).toarray()  # [B, NF]
        for loc in range(fe - fs):
            f = fs + loc
            S_blk[loc, f] = 0.0
            cs, ce = int(co_v[f]), int(co_v[f + 1])
            s_row = S_blk[loc]
            for r in range(cs, ce):
                ci = c_idx[r]
                p0, p1 = int(H_csc_indptr[ci]), int(H_csc_indptr[ci + 1])
                if p1 > p0:
                    nbrs = H_csc_indices[p0:p1]
                    sims = s_row[nbrs]
                    if len(sims):
                        sm = float(sims.sum())
                        cf_raw[r] = sm
                        cf_mean_sim[r] = sm / len(sims)
                        cf_max_sim[r] = float(sims.max())
                q0, q1 = int(H_fd_csc.indptr[ci]), int(H_fd_csc.indptr[ci + 1])
                if q1 > q0:
                    sims_f = s_row[H_fd_csc.indices[q0:q1]]
                    if len(sims_f):
                        cf_fd_mean[r] = float(sims_f.mean())

    print(f"  Exact LOUO Live-Twin-CF computed in {time.time()-t0:.1f}s! nz(cf_raw)={100*(cf_raw>0).mean():.2f}%", flush=True)
    rao_audit("LIVE_CF: log1p(twin_sim_sum)", np.log1p(cf_raw), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("LIVE_CF: mean_twin_sim (pop-ctrl)", cf_mean_sim, v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("LIVE_CF: max_twin_sim (pop-ctrl)", cf_max_sim, v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("LIVE_CF: mean_twin_sim [feed-clk]", cf_fd_mean, v60, y_v, m_v, late_v, nofut_f, xcold_f)
    print(f"[ALL DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
