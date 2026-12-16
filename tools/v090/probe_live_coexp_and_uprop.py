#!/usr/bin/env python3
"""v090 Breakthrough Probe: Zero-Lag Transductive User-Centroid Propagation (`u_coexp`, `u_hist_live`),
Live Candidate Co-Exposure Physics (`coexp_rate`, `coexp_mean_M`, `coexp_mean_cosu`), and
Directional / High-Intent (`et>=2`) Zero-Lag Co-Visitation — tested strictly ABOVE full 3-stage LIVE (0.40819)!

100% leak-free (strictly Leave-One-User-Out / Leave-One-Feed-Out), ZERO labels, ZERO 10-day lag!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group

NN = ROOT / "artifacts/nn"
DATA = ROOT / "data/competition"
OUT80 = ROOT / "scratch/v080"


def feed_center(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    mu = np.add.reduceat(x, st) / np.maximum(m, 1)
    return x - np.repeat(mu, m)


def feed_z(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    xc = feed_center(x.astype(np.float64), m)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    var = np.add.reduceat(xc * xc, st) / np.maximum(m, 1)
    sd = np.repeat(np.sqrt(var) + 1e-6, m)
    return np.clip(xc / sd, -5.0, 5.0)


def eval_signals_above_live(feats: dict[str, np.ndarray], live: np.ndarray, y: np.ndarray, m: np.ndarray, late_f: np.ndarray, xcold_f: np.ndarray, fr_r: np.ndarray):
    """Compute exact Rao-Z score of `x` above LIVE softmax residual `(y/K - p_live)` on ALL, LATE, X-COLD, FRESH!"""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    mx = np.repeat(np.maximum.reduceat(live, st), m)
    ex = np.exp(np.clip(live - mx, -50.0, 0.0))
    p = ex / np.repeat(np.maximum(np.add.reduceat(ex, st), 1e-12), m)
    K = np.add.reduceat(y, st)
    ok = K > 0
    yw = np.where(np.repeat(ok, m), y / np.maximum(np.repeat(K, m), 1.0), 0.0)
    resid = yw - np.where(np.repeat(ok, m), p, 0.0)  # sum per feed = 0!
    ok_r = np.repeat(ok, m)

    # Also evaluate exact +alpha 1D blend on ALL & LATE NDCG / QSM for any hit with |Z| >= 3.0!
    nd_ref = ndcg_by_group(y, live, m, (None,))["ndcg"]
    all_v = m > 0
    q_ref = float(qsm_loss_np(live, y, m, all_v))
    ql_ref = float(qsm_loss_np(live, y, m, late_f))
    nd_all0, nd_la0, nd_xc0 = float(nd_ref.mean()), float(nd_ref[late_f].mean()), float(nd_ref[xcold_f].mean())

    print(f"\n[LIVE REF] ALL={nd_all0:.5f} LATE={nd_la0:.5f} XCOLD={nd_xc0:.5f} | Q={q_ref:.5f} Ql={ql_ref:.5f}", flush=True)
    print(f"{'Signal':28s} | {'nz%':5s} | {'Z_ALL':>7s} {'Z_LA':>7s} {'Z_XC':>7s} {'Z_FR':>7s} | {'best_a':>6s} {'dALL':>8s} {'dLA':>8s} {'dXC':>8s} {'dQ':>8s} {'dQl':>8s}", flush=True)
    print("-" * 124, flush=True)

    for nm, raw in feats.items():
        x = np.nan_to_num(raw.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        nz = 100.0 * float((np.abs(x) > 1e-8).mean())
        xz = feed_z(x, m)
        # Per-feed dot product g_f = sum_{i in f} resid_i * xz_i (exact feed-level Rao score!)
        gf = np.add.reduceat(resid * xz, st)

        def z_stat(fmask):
            g = gf[fmask & ok]
            return float(g.mean() / (g.std() / np.sqrt(len(g)) + 1e-12))

        z_all = z_stat(all_v)
        z_la = z_stat(late_f)
        z_xc = z_stat(xcold_f)
        # Fresh-only row-level score
        gf_fr = np.add.reduceat(resid * np.where(fr_r, xz, 0.0), st)
        gfr = gf_fr[ok]
        z_fr = float(gfr.mean() / (gfr.std() / np.sqrt(len(gfr)) + 1e-12))

        extra = ""
        if max(abs(z_all), abs(z_la), abs(z_xc), abs(z_fr)) >= 2.8:
            sgn = 1.0 if z_all >= 0 else -1.0
            best = None
            for a in (0.01, 0.02, 0.04, 0.07):
                sc = live + (sgn * a) * xz
                ql = float(qsm_loss_np(sc, y, m, late_f))
                if best is None or ql < best[0]:
                    qa = float(qsm_loss_np(sc, y, m, all_v))
                    nd = ndcg_by_group(y, sc, m, (None,))["ndcg"]
                    best = (ql, sgn * a, float(nd.mean()) - nd_all0, float(nd[late_f].mean()) - nd_la0, float(nd[xcold_f].mean()) - nd_xc0, qa - q_ref, ql - ql_ref)
            _, ba, da, dl, dx, dq, dql = best
            extra = f" | {ba:+6.2f} {da:+8.5f} {dl:+8.5f} {dx:+8.5f} {dq:+8.5f} {dql:+8.5f}"
        print(f"{nm:28s} | {nz:4.1f}% | {z_all:+7.2f} {z_la:+7.2f} {z_xc:+7.2f} {z_fr:+7.2f}{extra}", flush=True)


def build_split_signals(sp: str):
    t0 = time.time()
    sd = NN / sp
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    u = np.load(sd / "user_id.npy").astype(np.int32)
    ts = np.load(sd / "timestamp.npy").astype(np.int64)
    iid = np.load(sd / "item_id.npy").astype(np.int32)
    uemb_i8 = np.load(sd / "user_embedding.npy")  # [N_feeds, 128] int8
    uemb = uemb_i8.astype(np.float32)
    unorm = np.linalg.norm(uemb, axis=1, keepdims=True)
    u_ok = (unorm[:, 0] > 1e-3)
    uemb = np.where(u_ok[:, None], uemb / np.maximum(unorm, 1e-6), 0.0).astype(np.float32)

    n_feeds = len(m)
    n_rows = len(iid)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    rf = np.repeat(np.arange(n_feeds, dtype=np.int32), m)
    ru = u[rf]
    rm = m[rf].astype(np.float32)
    rh = h[rf].astype(np.float32)
    rts = ts[rf]

    # Map candidate item_ids in this split to compact [0..U_i-1] (super fast & tiny RAM!)
    u_items, inv = np.unique(iid, return_inverse=True)
    n_u = len(u_items)
    print(f"[{sp}] feeds={n_feeds:,} rows={n_rows:,} unique_cand_items={n_u:,} ({time.time()-t0:.1f}s)", flush=True)

    # -------------------------------------------------------------------------
    # 1. LEAVE-ONE-FEED-OUT (LOO) CANDIDATE CO-EXPOSURE STATS IN THIS SPLIT!
    #    (For multi-feed users, subtract ALL exposures of same (user, item) for strict LOUO!)
    # -------------------------------------------------------------------------
    cnt_tot = np.bincount(inv, minlength=n_u).astype(np.float32)
    sum_M = np.bincount(inv, weights=rm, minlength=n_u).astype(np.float32)
    sum_H = np.bincount(inv, weights=rh, minlength=n_u).astype(np.float32)
    sum_ts = np.bincount(inv, weights=(rts - ts.min()).astype(np.float64), minlength=n_u)

    # Exact item_emb * user_emb cosine (for coexp_mean_cosu!)
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    emb_mm = np.memmap(DATA / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
    c_eidx = np.load(sd / "item_id__embedding_idx.npy").astype(np.int32)
    # Chunked cos_u computation (<100 MB RAM)
    cos_u = np.zeros(n_rows, dtype=np.float32)
    c_has = c_eidx >= 0
    for r0 in range(0, n_rows, 500_000):
        r1 = min(n_rows, r0 + 500_000)
        ok_b = c_has[r0:r1] & u_ok[rf[r0:r1]]
        if ok_b.any():
            idx_b = np.flatnonzero(ok_b)
            ie = emb_mm[c_eidx[r0 + idx_b]].astype(np.float32)
            inm = np.linalg.norm(ie, axis=1, keepdims=True)
            ie = ie / np.maximum(inm, 1e-6)
            cos_u[r0 + idx_b] = np.einsum("ij,ij->i", ie, uemb[rf[r0 + idx_b]])
    sum_cosu = np.bincount(inv, weights=cos_u, minlength=n_u).astype(np.float32)

    # Strict LOUO subtraction for same (user, item) pairs (only known users u > 0)
    # Since most users appear 1-3 times in val, pack (u, inv) key to get exact per-(user, item) count & sums!
    # Fast vectorized LOUO using sorted (u, inv):
    known = ru > 0
    # Compute LOO (subtract self row) AND strict LOUO (subtract same user's rows for same item)
    key = np.where(known, (ru.astype(np.int64) << 24) + inv.astype(np.int64), -np.arange(1, n_rows + 1, dtype=np.int64))
    ord_k = np.argsort(key, kind="mergesort")
    ks = key[ord_k]
    is_new = np.r_[True, ks[1:] != ks[:-1]]
    grp_id = np.cumsum(is_new) - 1
    n_g = int(grp_id[-1]) + 1
    g_cnt = np.bincount(grp_id, minlength=n_g).astype(np.float32)[grp_id]
    g_sumM = np.bincount(grp_id, weights=rm[ord_k], minlength=n_g).astype(np.float32)[grp_id]
    g_sumH = np.bincount(grp_id, weights=rh[ord_k], minlength=n_g).astype(np.float32)[grp_id]
    g_sumC = np.bincount(grp_id, weights=cos_u[ord_k], minlength=n_g).astype(np.float32)[grp_id]
    g_sumT = np.bincount(grp_id, weights=(rts[ord_k] - ts.min()).astype(np.float64), minlength=n_g)[grp_id]

    louo_sub_cnt = np.empty(n_rows, dtype=np.float32); louo_sub_cnt[ord_k] = g_cnt
    louo_sub_M = np.empty(n_rows, dtype=np.float32); louo_sub_M[ord_k] = g_sumM
    louo_sub_H = np.empty(n_rows, dtype=np.float32); louo_sub_H[ord_k] = g_sumH
    louo_sub_C = np.empty(n_rows, dtype=np.float32); louo_sub_C[ord_k] = g_sumC
    louo_sub_T = np.empty(n_rows, dtype=np.float64); louo_sub_T[ord_k] = g_sumT

    c_oth = np.maximum(cnt_tot[inv] - louo_sub_cnt, 0.0)
    has_oth = c_oth >= 1.0
    mean_M_oth = np.where(has_oth, (sum_M[inv] - louo_sub_M) / np.maximum(c_oth, 1.0), 100.0)
    mean_H_oth = np.where(has_oth, (sum_H[inv] - louo_sub_H) / np.maximum(c_oth, 1.0), 100.0)
    mean_cosu_oth = np.where(has_oth, (sum_cosu[inv] - louo_sub_C) / np.maximum(c_oth, 1.0), 0.0)
    mean_dt_oth = np.where(has_oth, ((rts - ts.min()) - (sum_ts[inv] - louo_sub_T) / np.maximum(c_oth, 1.0)) / 3600.0, 0.0)

    # -------------------------------------------------------------------------
    # 2. ZERO-LAG COLLABORATIVE USER-EMBEDDING PROPAGATION `u_coexp(item)`!
    #    For every item i, accumulate SUM of unit `user_emb` across ALL feeds where i appears!
    #    Then for row r (user u, item i): u_oth = (sum_u[i] - cnt_same_u * uemb[f]),
    #    score = cos(uemb[f], u_oth)!! (ZERO item_emb needed! Works on cold & missing-emb items!)
    # -------------------------------------------------------------------------
    t2 = time.time()
    # u_sum [n_u, 128] float32: for val n_u ~ 1.3M -> 660 MB RAM!
    u_sum = np.zeros((n_u, 128), dtype=np.float32)
    u_cnt_ok = np.zeros(n_u, dtype=np.float32)
    # Accumulate in chunks using np.add.at per chunk (or blockwise!)
    # Even faster: sort by inv once -> sequential reduceat!
    ord_i = np.argsort(inv, kind="mergesort")
    inv_s = inv[ord_i]
    rf_s = rf[ord_i]
    bounds = np.r_[0, np.flatnonzero(inv_s[1:] != inv_s[:-1]) + 1, n_rows]
    # Process in slices of 128-d? No, 16-d strips or direct loop over chunks of items!
    # Actually vectorized np.add.reduceat over `uemb[rf_s]` in 1M-row chunks is ~2s!
    chunk_u = 250_000
    for b0 in range(0, len(bounds) - 1, chunk_u):
        b1 = min(len(bounds) - 1, b0 + chunk_u)
        s0, s1 = int(bounds[b0]), int(bounds[b1])
        loc_b = bounds[b0:b1] - s0
        items_b = inv_s[bounds[b0:b1]]
        ub = uemb[rf_s[s0:s1]]
        u_sum[items_b] = np.add.reduceat(ub, loc_b, axis=0)
        u_cnt_ok[items_b] = np.add.reduceat(u_ok[rf_s[s0:s1]].astype(np.float32), loc_b)

    # Compute exact LOUO dot(uemb[f], u_coexp_other(i))!
    # Note: for a row with `louo_sub_cnt` occurrences of same user, subtracting `louo_sub_cnt * uemb[f]`
    # is exact when user_emb is constant per user (and conservative exact-self subtraction even when user_emb drifts!)
    u_coexp_cos = np.zeros(n_rows, dtype=np.float32)
    u_coexp_dot = np.zeros(n_rows, dtype=np.float32)
    for r0 in range(0, n_rows, 300_000):
        r1 = min(n_rows, r0 + 300_000)
        ii_b = inv[r0:r1]
        uf_b = uemb[rf[r0:r1]]
        sub_c = np.where(u_ok[rf[r0:r1]], louo_sub_cnt[r0:r1], 0.0)[:, None]
        oth_v = u_sum[ii_b] - sub_c * uf_b
        oth_n = np.linalg.norm(oth_v, axis=1)
        dot_b = np.einsum("ij,ij->i", uf_b, oth_v)
        valid = (c_oth[r0:r1] >= 1.0) & u_ok[rf[r0:r1]] & (oth_n > 1e-4)
        u_coexp_cos[r0:r1] = np.where(valid, dot_b / np.maximum(oth_n, 1e-6), 0.0)
        u_coexp_dot[r0:r1] = np.where(valid, dot_b / np.maximum(c_oth[r0:r1], 1.0), 0.0)
    del u_sum
    print(f"  [u_coexp built in {time.time()-t2:.1f}s] nz={100*(u_coexp_cos!=0).mean():.1f}%", flush=True)

    # -------------------------------------------------------------------------
    # 3. ZERO-LAG LIVE HISTORY USER-CENTROID PROPAGATION `u_hist_live(item)`!
    #    Accumulate unit `user_emb` of OTHER users in this split who HAVE item `i` in their history
    #    (all events AND high-intent `et >= 2`)!
    # -------------------------------------------------------------------------
    t3 = time.time()
    hiid = np.load(sd / "history__item_id.npy").astype(np.int32)
    het = np.load(sd / "history__event_type.npy").astype(np.int8)
    hrf = np.repeat(np.arange(n_feeds, dtype=np.int32), h)
    # Match history item_ids to candidate u_items via searchsorted!
    pos_h = np.searchsorted(u_items, hiid)
    in_cand = (pos_h < n_u)
    in_cand[in_cand] &= (u_items[pos_h[in_cand]] == hiid[in_cand])
    sel_h = np.flatnonzero(in_cand & u_ok[hrf])
    h_inv = pos_h[sel_h]
    h_rf = hrf[sel_h]
    h_et = het[sel_h]
    h_u = u[h_rf]

    # Deduplicate (h_rf, h_inv) so each feed contributes at most once per item
    h_key = (h_rf.astype(np.int64) << 24) + h_inv.astype(np.int64)
    ord_h = np.argsort(h_key, kind="mergesort")
    ks_h = h_key[ord_h]
    uniq_h = np.r_[True, ks_h[1:] != ks_h[:-1]]
    uh_idx = ord_h[uniq_h]
    uh_inv = h_inv[uh_idx]
    uh_rf = h_rf[uh_idx]
    uh_u = h_u[uh_idx]

    # Accumulate user_emb sum per item from history (using sorted uh_inv)
    uh_sum = np.zeros((n_u, 128), dtype=np.float32)
    uh_cnt = np.bincount(uh_inv, minlength=n_u).astype(np.float32)
    ord_hi = np.argsort(uh_inv, kind="mergesort")
    hi_s = uh_inv[ord_hi]
    hrf_s = uh_rf[ord_hi]
    hb = np.r_[0, np.flatnonzero(hi_s[1:] != hi_s[:-1]) + 1, len(hi_s)]
    for b0 in range(0, len(hb) - 1, 250_000):
        b1 = min(len(hb) - 1, b0 + 250_000)
        s0, s1 = int(hb[b0]), int(hb[b1])
        loc_b = hb[b0:b1] - s0
        items_b = hi_s[hb[b0:b1]]
        uh_sum[items_b] = np.add.reduceat(uemb[hrf_s[s0:s1]], loc_b, axis=0)

    # Subtract same-user history entries via fast sorted lookup on (u, inv)
    # Build (u, inv) count for known users in uh
    k_uh = np.where(uh_u > 0, (uh_u.astype(np.int64) << 24) + uh_inv.astype(np.int64), -1)
    m_kuh = k_uh >= 0
    ku_vals, ku_cnts = np.unique(k_uh[m_kuh], return_counts=True)
    # Match candidate rows' (u, inv) against ku_vals
    c_key = np.where(known, (ru.astype(np.int64) << 24) + inv.astype(np.int64), -2)
    p_ck = np.searchsorted(ku_vals, c_key)
    hit_ck = (p_ck < len(ku_vals))
    hit_ck[hit_ck] &= (ku_vals[p_ck[hit_ck]] == c_key[hit_ck])
    sub_uh = np.where(hit_ck, ku_cnts[np.minimum(p_ck, max(len(ku_cnts) - 1, 0))], 0).astype(np.float32)

    uh_oth_cnt = np.maximum(uh_cnt[inv] - sub_uh, 0.0)
    u_hist_cos = np.zeros(n_rows, dtype=np.float32)
    u_hist_dot = np.zeros(n_rows, dtype=np.float32)
    for r0 in range(0, n_rows, 300_000):
        r1 = min(n_rows, r0 + 300_000)
        ii_b = inv[r0:r1]
        uf_b = uemb[rf[r0:r1]]
        oth_v = uh_sum[ii_b] - sub_uh[r0:r1, None] * uf_b
        oth_n = np.linalg.norm(oth_v, axis=1)
        dot_b = np.einsum("ij,ij->i", uf_b, oth_v)
        valid = (uh_oth_cnt[r0:r1] >= 1.0) & u_ok[rf[r0:r1]] & (oth_n > 1e-4)
        u_hist_cos[r0:r1] = np.where(valid, dot_b / np.maximum(oth_n, 1e-6), 0.0)
        u_hist_dot[r0:r1] = np.where(valid, dot_b / np.maximum(uh_oth_cnt[r0:r1], 1.0), 0.0)
    del uh_sum
    print(f"  [u_hist_live built in {time.time()-t3:.1f}s] nz={100*(u_hist_cos!=0).mean():.1f}%", flush=True)

    # Also compute HIGH-INTENT (`et >= 2`) live history rate & user centroid!
    t4 = time.time()
    sel_hi = np.flatnonzero(in_cand & (het >= 2) & u_ok[hrf])
    hi_inv2 = pos_h[sel_hi]
    hi_rf2 = hrf[sel_hi]
    hi_u2 = u[hi_rf2]
    hk2 = (hi_rf2.astype(np.int64) << 24) + hi_inv2.astype(np.int64)
    o2 = np.argsort(hk2, kind="mergesort")
    ks2 = hk2[o2]
    uq2 = o2[np.r_[True, ks2[1:] != ks2[:-1]]]
    hi_inv2, hi_rf2, hi_u2 = hi_inv2[uq2], hi_rf2[uq2], hi_u2[uq2]
    hi_cnt2 = np.bincount(hi_inv2, minlength=n_u).astype(np.float32)
    k_hi2 = np.where(hi_u2 > 0, (hi_u2.astype(np.int64) << 24) + hi_inv2.astype(np.int64), -1)
    ku2_v, ku2_c = np.unique(k_hi2[k_hi2 >= 0], return_counts=True)
    p2 = np.searchsorted(ku2_v, c_key)
    h2 = (p2 < len(ku2_v))
    h2[h2] &= (ku2_v[p2[h2]] == c_key[h2])
    sub_hi2 = np.where(h2, ku2_c[np.minimum(p2, max(len(ku2_c) - 1, 0))], 0).astype(np.float32)
    hi_oth_cnt = np.maximum(hi_cnt2[inv] - sub_hi2, 0.0)
    # High-intent conversion ratio in live split histories: (hi_oth + 0.5) / (uh_oth + 2.5)
    hi_conv_live = np.log((hi_oth_cnt + 0.5) / (uh_oth_cnt + 2.5))
    # Live demand/supply ratio: history engagements per candidate exposure in split!
    live_eng_per_exp = np.log((uh_oth_cnt + 0.5) / (c_oth + 2.0))
    live_hi_per_exp = np.log((hi_oth_cnt + 0.25) / (c_oth + 2.0))
    print(f"  [hi_live built in {time.time()-t4:.1f}s] hi_oth>0={100*(hi_oth_cnt>0).mean():.1f}%", flush=True)

    feats = {
        "coexp_log_rate": np.log1p(c_oth / (n_feeds / 50000.0)),
        "coexp_mean_M": np.log1p(mean_M_oth),
        "coexp_mean_H": np.log1p(mean_H_oth),
        "coexp_mean_cosu": mean_cosu_oth,
        "coexp_cosu_diff": np.where(has_oth, cos_u - mean_cosu_oth, 0.0),
        "coexp_mean_dt_h": np.clip(mean_dt_oth, -72.0, 72.0),
        "u_coexp_cos": u_coexp_cos,
        "u_coexp_dot": u_coexp_dot,
        "u_coexp_minus_cosu": np.where(u_coexp_cos != 0, u_coexp_cos - cos_u, 0.0),
        "u_hist_live_cos": u_hist_cos,
        "u_hist_live_dot": u_hist_dot,
        "u_hist_log_rate": np.log1p(uh_oth_cnt / (n_feeds / 50000.0)),
        "u_hi_log_rate": np.log1p(hi_oth_cnt / (n_feeds / 50000.0)),
        "hi_conv_live": hi_conv_live,
        "live_eng_per_exp": live_eng_per_exp,
        "live_hi_per_exp": live_hi_per_exp,
    }
    return feats


def main():
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    _, _, late_v = val_splits(str(NN))
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    xcold_v = (np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / m_v) >= 0.50

    live_v = np.load(ROOT / "runs/v090/repro/val_v090_repro_g3.npy").astype(np.float64)
    feats_v = build_split_signals("val")
    eval_signals_above_live(feats_v, live_v, y_v, m_v, late_v, xcold_v, fr_v)

    # Also check exact val vs test distribution parity on top signals!
    feats_t = build_split_signals("test")
    print("\n[VAL vs TEST PARITY CHECK]", flush=True)
    for k in feats_v:
        sv = float(np.std(feats_v[k]))
        st = float(np.std(feats_t[k]))
        mv = float(np.mean(feats_v[k]))
        mt = float(np.mean(feats_t[k]))
        print(f"  {k:26s} | val: mu={mv:+.4f} sd={sv:.4f} | test: mu={mt:+.4f} sd={st:.4f} | par={100*st/max(sv,1e-8):5.1f}%", flush=True)


if __name__ == "__main__":
    main()
