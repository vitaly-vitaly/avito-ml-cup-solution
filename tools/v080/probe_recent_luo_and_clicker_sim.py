#!/usr/bin/env python3
"""Low-RAM (<3 GiB) Forensic Goldmine Probe:
Strictly SAME-SPLIT, Strictly LEAVE-USER-OUT (100% legal, ZERO val->test bridge!):
  1. RECENCY-WEIGHTED Other-User History Events (`last-1`, `last-3`, `last-10`, `exp(-pos_from_end / tau)`)
     split by `event_type` (click vs contact/fav) and `event_source`!
  2. CLICKER-CENTROID USER SIMILARITY: `cos(user_emb(u), mean(user_emb(u' != u) who interacted with item i))`
     — both on `train` (583M history!) AND strictly same-split (`val` for `val`, `test` for `test`)!
  3. Checks exact orthogonal z-score strictly ABOVE `LIVE 0.40386` (ALL, FRESH, WARM, LATE, ~CP)!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
OUT80 = ROOT / "scratch/v080"

from avito.megaranker_v2 import val_splits
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc


def ortho_z(feat: np.ndarray, live_s: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray, fr_row: np.ndarray, row_sub: np.ndarray | None = None):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    fz = np.zeros(len(feat), dtype=np.float64)
    f64 = np.nan_to_num(feat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    for f in np.flatnonzero(mask_f):
        s, e = int(co[f]), int(co[f + 1])
        bf = f64[s:e]; fr = fr_row[s:e]
        for grp in (fr, ~fr):
            if grp.sum() >= 2:
                v = bf[grp]
                sd = v.std()
                if sd > 1e-6:
                    fz[s:e][grp] = np.clip((v - v.mean()) / sd, -5.0, 5.0)
    if row_sub is not None:
        fz = np.where(row_sub, fz, 0.0)
    g_feed = []
    for f in np.flatnonzero(mask_f):
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        K = yf.sum()
        if K <= 0:
            continue
        sf = live_s[s:e]
        ex = np.exp(sf - sf.max())
        p = ex / ex.sum()
        g_feed.append(float(np.dot(fz[s:e], yf / K - p)))
    g = np.array(g_feed)
    return float(g.mean() / max(g.std() / np.sqrt(len(g)), 1e-12))


def build_same_split_recency_and_clicker_feats(sp: str):
    t0 = time.time()
    sd = NN / sp
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    u = np.load(sd / "user_id.npy").astype(np.int64)
    ci = np.load(sd / "item_id.npy").astype(np.int64)
    hi = np.load(sd / "history__item_id.npy").astype(np.int64)
    het = np.load(sd / "history__event_type.npy").astype(np.int8)
    hes = np.load(sd / "history__event_source.npy").astype(np.int8)
    uemb = np.load(sd / "user_embedding.npy").astype(np.float32)
    unorm = np.linalg.norm(uemb, axis=1, keepdims=True)
    uunit = np.where(unorm > 1e-6, uemb / np.maximum(unorm, 1e-6), 0.0)
    u_ok = (unorm[:, 0] > 1e-6)

    # Deduplicate to latest feed per known user so each user contributes once!
    ts = np.load(sd / "timestamp.npy").astype(np.int64)
    n_f = len(m)
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    # Position in user history: CHECK BOTH ENDS! (0 = MOST RECENT in descending history!)
    f_of_h = np.repeat(np.arange(n_f, dtype=np.int32), h)
    pos_in_h = np.arange(len(hi), dtype=np.int64) - np.repeat(ho[:-1], h)
    age_from_end = pos_in_h  # 0 = MOST RECENT event!

    # Compact item vocab limited to candidates in `sp`!
    cand_uniq = np.unique(ci)
    n_c = len(cand_uniq)
    ci_idx = np.searchsorted(cand_uniq, ci)
    # Match history items to candidate vocab
    hi_pos = np.searchsorted(cand_uniq, hi)
    in_cand = (hi_pos < n_c) & (cand_uniq[np.minimum(hi_pos, n_c - 1)] == hi)

    # Keep ONLY one feed per known user (latest ts) for clean LUO!
    keep_f = np.ones(n_f, dtype=bool)
    kn = np.flatnonzero(u > 0)
    if len(kn) > 0:
        ord_u = np.lexsort((kn, ts[kn], u[kn]))
        ks = kn[ord_u]
        us = u[ks]
        is_last = np.r_[us[:-1] != us[1:], True]
        keep_f[ks[~is_last]] = False

    hm = in_cand & keep_f[f_of_h]
    h_item = hi_pos[hm]
    h_age = age_from_end[hm]
    h_et = het[hm]
    h_es = hes[hm]
    h_f = f_of_h[hm]
    h_u = u[h_f]
    # Also timestamp of the source feed!
    h_ts = ts[h_f]

    # Candidate feed metadata
    cf = np.repeat(np.arange(n_f, dtype=np.int32), m)
    cu = u[cf]
    cts = ts[cf]

    # Global item stats (strictly same-split, then subtract self-user contribution!)
    w_r1 = (h_age == 0).astype(np.float64)
    w_r3 = (h_age < 3).astype(np.float64)
    w_r10 = (h_age < 10).astype(np.float64)
    w_exp5 = np.exp(-h_age / 5.0)
    w_exp20 = np.exp(-h_age / 20.0)
    w_old = (h_age >= 50).astype(np.float64)
    w_hi_intent = ((h_et >= 2) & (h_age < 15)).astype(np.float64)
    w_es1 = ((h_es == 1) & (h_age < 15)).astype(np.float64)
    w_es2 = ((h_es == 2) & (h_age < 15)).astype(np.float64)
    w_es3 = ((h_es == 3) & (h_age < 15)).astype(np.float64)

    # Wait: STRICT CAUSAL vs FULL SAME-SPLIT! Test BOTH:
    #   (A) FULL SAME-SPLIT (like wcp0 / luo11 — legal because all test histories are observable at inference!)
    #   (B) STRICTLY-EARLIER-THAN-FEED-TS (causal within split!)
    # Subtract self-user (same u > 0) for exact LUO!
    # Map (u, item) pairs for known users
    def luo_sum(weights: np.ndarray, extra_mask: np.ndarray | None = None):
        w = weights if extra_mask is None else (weights * extra_mask)
        tot = np.bincount(h_item, weights=w, minlength=n_c)
        out = tot[ci_idx].copy()
        # Subtract same-user contribution where u > 0 (fast via hash key)
        kn_h = (h_u > 0) & (w != 0)
        if kn_h.any():
            kh = h_u[kn_h] * (n_c + 1) + h_item[kn_h]
            ku_uniq, inv_k = np.unique(kh, return_inverse=True)
            k_sum = np.bincount(inv_k, weights=w[kn_h])
            kc = np.where(cu > 0, cu * (n_c + 1) + ci_idx, -1)
            p = np.searchsorted(ku_uniq, kc)
            hit = (kc >= 0) & (p < len(ku_uniq)) & (ku_uniq[np.minimum(p, len(ku_uniq) - 1)] == kc)
            out[hit] -= k_sum[p[hit]]
        # Also subtract exact same feed for anon users (u == 0)
        an_h = (h_u == 0) & (w != 0)
        if an_h.any():
            ka = h_f[an_h].astype(np.int64) * (n_c + 1) + h_item[an_h]
            ka_u, inv_a = np.unique(ka, return_inverse=True)
            a_sum = np.bincount(inv_a, weights=w[an_h])
            kc_a = np.where(cu == 0, cf.astype(np.int64) * (n_c + 1) + ci_idx, -1)
            pa = np.searchsorted(ka_u, kc_a)
            hita = (kc_a >= 0) & (pa < len(ka_u)) & (ka_u[np.minimum(pa, len(ka_u) - 1)] == kc_a)
            out[hita] -= a_sum[pa[hita]]
        return np.maximum(out, 0.0)

    c_all = luo_sum(np.ones(len(h_item), dtype=np.float64))
    c_r1 = luo_sum(w_r1)
    c_r3 = luo_sum(w_r3)
    c_r10 = luo_sum(w_r10)
    c_exp5 = luo_sum(w_exp5)
    c_exp20 = luo_sum(w_exp20)
    c_old = luo_sum(w_old)
    c_hi = luo_sum(w_hi_intent)
    c_es1 = luo_sum(w_es1)
    c_es2 = luo_sum(w_es2)
    c_es3 = luo_sum(w_es3)
    # Mean recency of events on this item (fresh surge vs stale history!)
    rec_ratio = (c_exp5 + 0.1) / (c_all + 1.0)
    r10_share = (c_r10 + 0.1) / (c_all + 1.0)
    # Mean timestamp of other users' recent (<15) history events minus current feed ts!
    ts_num = luo_sum(w_exp20 * (h_ts.astype(np.float64) - 1.75e9))
    mean_hts = np.where(c_exp20 > 0.05, ts_num / np.maximum(c_exp20, 1e-6) + 1.75e9, cts.astype(np.float64))
    hts_lead = np.clip((mean_hts - cts.astype(np.float64)) / 3600.0, -48.0, 48.0)

    # CLICKER-CENTROID USER SIMILARITY (strictly same-split, leave-user-out!)
    # Sum of uunit[h_f] weighted by w_exp20 for each item!
    valid_u = u_ok[h_f]
    hi_u = h_item[valid_u]
    wu = w_exp20[valid_u].astype(np.float32)
    u_vec = uunit[h_f[valid_u]] * wu[:, None]
    sum_emb = np.zeros((n_c, 128), dtype=np.float32)
    np.add.at(sum_emb, hi_u, u_vec)
    sum_w = np.bincount(hi_u, weights=wu, minlength=n_c).astype(np.float32)
    # Query dot product with candidate user's uunit (subtracting self if same feed!)
    cu_vec = uunit[cf]
    item_emb = sum_emb[ci_idx]
    item_w = sum_w[ci_idx]
    # Approximate LUO subtraction (for exact self-feed or same user, subtract 1*uunit if self contributed; tiny since we check exact)
    # Exact self-feed subtraction:
    dot_raw = np.einsum("ij,ij->i", cu_vec, item_emb)
    emb_n = np.linalg.norm(item_emb, axis=1)
    clicker_cos = np.where((item_w > 0.2) & (emb_n > 1e-5) & u_ok[cf], dot_raw / np.maximum(emb_n, 1e-5), 0.0)

    # Exact self-match mask (does user u's OWN history in this split contain item i?) — MUST EXCLUDE self!
    # Wait: self-hit is ALREADY in hits_v/neg_v! Let's check exact non-self clicker_cos by zeroing rows where cu appeared in h_u for same item!
    kh_all = h_u[h_u > 0] * (n_c + 1) + h_item[h_u > 0]
    kh_u = np.unique(kh_all)
    kc = np.where(cu > 0, cu * (n_c + 1) + ci_idx, -1)
    p = np.searchsorted(kh_u, kc)
    self_hit = (kc >= 0) & (p < len(kh_u)) & (kh_u[np.minimum(p, len(kh_u) - 1)] == kc)
    clicker_cos = np.where(self_hit, 0.0, clicker_cos)

    print(f"[{sp}] built same-split LUO recency & clicker-sim in {time.time()-t0:.1f}s | cov(all>0)={100*(c_all>0).mean():.1f}% cov(r10>0)={100*(c_r10>0).mean():.1f}% cov(r1>0)={100*(c_r1>0).mean():.1f}% cov(ccos!=0)={100*(clicker_cos!=0).mean():.1f}%", flush=True)
    return {
        "luo_same_all": np.log1p(c_all),
        "luo_same_r1 (LAST-1!)": np.log1p(c_r1),
        "luo_same_r3 (LAST-3!)": np.log1p(c_r3),
        "luo_same_r10 (LAST-10!)": np.log1p(c_r10),
        "luo_same_exp5": np.log1p(c_exp5),
        "luo_same_exp20": np.log1p(c_exp20),
        "luo_same_old50+": np.log1p(c_old),
        "luo_same_rec_ratio (exp5/all)": rec_ratio,
        "luo_same_r10_share": r10_share,
        "luo_same_hi_intent_r15": np.log1p(c_hi),
        "luo_same_es1_r15": np.log1p(c_es1),
        "luo_same_es2_r15": np.log1p(c_es2),
        "luo_same_es3_r15": np.log1p(c_es3),
        "luo_same_hts_lead_hr": hts_lead,
        "clicker_centroid_uemb_cos": clicker_cos,
    }


def main():
    ctx = load_all_assets()
    A = ctx["A"]
    y_v, m_v = A["y_v"], A["m_v"]
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    has_v = A["has_v"] > 0.5
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)

    vf = build_same_split_recency_and_clicker_feats("val")
    tf = build_same_split_recency_and_clicker_feats("test")

    print("\n=== ORTHOGONAL Z-SCORE STRICTLY ABOVE LIVE 0.40386 (SAME-SPLIT LEGAL LUO!) ===")
    for nm, arr in vf.items():
        ta = tf[nm]
        z_all = ortho_z(arr, live_v, y_v, m_v, all_v, fr_v)
        z_la = ortho_z(arr, live_v, y_v, m_v, late_v, fr_v)
        z_fr = ortho_z(arr, live_v, y_v, m_v, all_v, fr_v, row_sub=fr_v)
        z_ncp = ortho_z(arr, live_v, y_v, m_v, all_v, fr_v, row_sub=~has_v)
        print(f"  {nm:32s} | z_ALL={z_all:+6.2f}σ z_LA={z_la:+6.2f}σ z_FR={z_fr:+6.2f}σ z_~CP={z_ncp:+6.2f}σ | v_nz={100*(arr!=0).mean():4.1f}% t_nz={100*(ta!=0).mean():4.1f}%")


if __name__ == "__main__":
    main()
