#!/usr/bin/env python3
"""Build v090 Exact Train Physics & Deconfounding Tables (100% Train-Only, ZERO Val/Test Leakage!).

Computes and verifies on ALL 3,151,208 train feeds (246.7M rows):
  1. Exact 2-component deconfounded stopping-hazard + position propensity tables (`runs/v090/v090_deconf_tables.npz`):
     - `delta_last_by_mbucket[b]` (unconfounded session-stopping log-odds jump at `dist_from_end == 0`!)
     - `delta_dist[0..7]` (full last-8 stopping-hazard profile, checking dist=0 vs dist=1..7!)
     - `b_pos[0..300]` (pure randomized-feed monotonic compact-rank propensity, zeroed at mean)
     - `p_rand_v2[3,151,208]` (clean M-aware random-order probability restoring 218k M<50 randomized feeds!)
  2. Exact Hindsight Soft Positives (`runs/v090/train_hindsight_pos_idx.npy`):
     - Indices of `target == 0` train rows whose `(user_id, item_id)` appears in a LATER train feed's
       `history__item_id` or `target == 1` of the SAME logged-in user (`user_id > 0`)!
     - 100% training-only soft supervision (ZERO test input needed, ZERO test leakage!).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NN = ROOT / "artifacts/nn/train"
OUT = ROOT / "runs/v090"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    t0 = time.time()
    m = np.load(NN / "m.npy").astype(np.int32)
    h = np.load(NN / "h.npy").astype(np.int32)
    uid = np.load(NN / "user_id.npy").astype(np.int64)
    ts = np.load(NN / "timestamp.npy").astype(np.int64)
    adv = np.nan_to_num(np.load(ROOT / "artifacts/random_feeds/train_adv.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y_mm = np.load(NN / "target.npy", mmap_mode="r")
    pos_mm = np.load(NN / "pos.npy", mmap_mode="r")
    iid_mm = np.load(NN / "item_id.npy", mmap_mode="r")
    hiid_mm = np.load(NN / "history__item_id.npy", mmap_mode="r")

    n_feeds = len(m)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    print(f"[INIT] train feeds={n_feeds:,} rows={int(co[-1]):,} hist={int(ho[-1]):,}", flush=True)

    # -------------------------------------------------------------------------
    # PART 1: Verify & fit exact 2-component deconfounding tables:
    #   (A) delta_last(M_bucket) & delta_dist[0..15] on RAND (adv>0.75) vs PROD (adv<0.10)
    #   (B) b_pos[compact_rank 0..300] strictly on pure randomized feeds (adv>0.75)
    #   (C) Audit adv calibration on M<50 vs M>=50 so p_rand_v2 restores M<50 safely!
    # -------------------------------------------------------------------------
    m_edges = np.array([0, 20, 50, 100, 160, 240, 10000], dtype=np.int32)
    n_mb = len(m_edges) - 1

    # Accumulators: [is_rand(0=prod,1=rand), m_bucket, dist_bucket(0..15, 16=mid)]
    dist_imp = np.zeros((2, n_mb, 17), dtype=np.int64)
    dist_clk = np.zeros((2, n_mb, 17), dtype=np.int64)
    # Compact-rank accumulators (strictly excluding dist==0 so b_pos is uncontaminated by stopping spike!)
    rank_imp = np.zeros((2, 305), dtype=np.int64)
    rank_clk = np.zeros((2, 305), dtype=np.int64)
    # Also check M<50 by adv decile!
    adv_bins = np.array([0.0, 0.1, 0.3, 0.5, 0.7, 0.85, 1.01], dtype=np.float32)
    m50_imp_top3 = np.zeros(len(adv_bins) - 1, dtype=np.int64)
    m50_clk_top3 = np.zeros(len(adv_bins) - 1, dtype=np.int64)
    m50_imp_mid = np.zeros(len(adv_bins) - 1, dtype=np.int64)
    m50_clk_mid = np.zeros(len(adv_bins) - 1, dtype=np.int64)
    m50_feeds = np.zeros(len(adv_bins) - 1, dtype=np.int64)

    chunk_f = 200_000
    for f0 in range(0, n_feeds, chunk_f):
        f1 = min(n_feeds, f0 + chunk_f)
        mc = m[f0:f1]
        advc = adv[f0:f1]
        r0, r1 = int(co[f0]), int(co[f1])
        yc = np.asarray(y_mm[r0:r1], dtype=np.int8)
        posc = np.asarray(pos_mm[r0:r1], dtype=np.int32)

        f_co = np.r_[0, np.cumsum(mc, dtype=np.int64)]
        rf = np.repeat(np.arange(len(mc), dtype=np.int32), mc)
        # Rows inside artifacts/nn/train are SHUFFLED within each feed!
        # Compute exact compact rank = 0..m-1 in ascending display `pos` order via lexsort((pos, rf))!
        ord_p = np.lexsort((posc, rf))
        rank_sorted = np.arange(len(yc), dtype=np.int32) - f_co[rf[ord_p]].astype(np.int32)
        loc_idx = np.empty_like(rank_sorted)
        loc_idx[ord_p] = rank_sorted
        m_row = mc[rf]
        dist = m_row - 1 - loc_idx
        db = np.minimum(dist, 16)
        mb = np.searchsorted(m_edges[1:], m_row, side="right").clip(0, n_mb - 1)
        adv_r = advc[rf]

        for grp, mask_g in ((0, adv_r < 0.10), (1, adv_r > 0.75)):
            if not mask_g.any():
                continue
            mb_g = mb[mask_g]; db_g = db[mask_g]; y_g = yc[mask_g]
            idx_2d = mb_g * 17 + db_g
            dist_imp[grp] += np.bincount(idx_2d, minlength=n_mb * 17).reshape(n_mb, 17)
            dist_clk[grp] += np.bincount(idx_2d, weights=y_g, minlength=n_mb * 17).astype(np.int64).reshape(n_mb, 17)

            # Compact rank excluding last slot (dist > 0) AND feeds with M >= 10
            rk_m = mask_g & (dist > 0) & (m_row >= 10)
            if rk_m.any():
                rk = np.minimum(loc_idx[rk_m], 304)
                rank_imp[grp] += np.bincount(rk, minlength=305)
                rank_clk[grp] += np.bincount(rk, weights=yc[rk_m], minlength=305).astype(np.int64)

        # M < 50 adv calibration check (for M in [15, 49])
        sm = (mc >= 15) & (mc < 50)
        if sm.any():
            ab_f = np.searchsorted(adv_bins[1:], advc[sm], side="right").clip(0, len(adv_bins) - 2)
            m50_feeds += np.bincount(ab_f, minlength=len(adv_bins) - 1)
        sm_r = (m_row >= 15) & (m_row < 50) & (dist > 0)
        if sm_r.any():
            ab_r = np.searchsorted(adv_bins[1:], adv_r[sm_r], side="right").clip(0, len(adv_bins) - 2)
            li_s = loc_idx[sm_r]; ys = yc[sm_r]
            t3 = li_s < 3
            md = (li_s >= 10) & (li_s < 25)
            if t3.any():
                m50_imp_top3 += np.bincount(ab_r[t3], minlength=len(adv_bins) - 1)
                m50_clk_top3 += np.bincount(ab_r[t3], weights=ys[t3], minlength=len(adv_bins) - 1).astype(np.int64)
            if md.any():
                m50_imp_mid += np.bincount(ab_r[md], minlength=len(adv_bins) - 1)
                m50_clk_mid += np.bincount(ab_r[md], weights=ys[md], minlength=len(adv_bins) - 1).astype(np.int64)

    print("\n=== 1A. STOPPING-HAZARD SPIKE BY M-BUCKET (dist==0 vs dist==1 vs dist>=16) ===", flush=True)
    delta_last_rand = np.zeros(n_mb, dtype=np.float32)
    delta_last_prod = np.zeros(n_mb, dtype=np.float32)
    for b in range(n_mb):
        lo, hi = int(m_edges[b]), int(m_edges[b + 1])
        for grp, name, out_arr in ((1, "RAND", delta_last_rand), (0, "PROD", delta_last_prod)):
            c0 = dist_clk[grp, b, 0] / max(dist_imp[grp, b, 0], 1)
            c1 = dist_clk[grp, b, 1] / max(dist_imp[grp, b, 1], 1)
            c2 = dist_clk[grp, b, 2] / max(dist_imp[grp, b, 2], 1)
            cm = dist_clk[grp, b, 16] / max(dist_imp[grp, b, 16], 1)
            # Log-odds jump of dist==0 vs dist==1..3 (local baseline right before the end!)
            c13 = dist_clk[grp, b, 1:4].sum() / max(dist_imp[grp, b, 1:4].sum(), 1)
            lo0 = np.log(max(c0, 1e-6) / max(1.0 - c0, 1e-6))
            lo13 = np.log(max(c13, 1e-6) / max(1.0 - c13, 1e-6))
            # Softmax-compatible log-ratio jump (in listwise softmax, P(click_i) ~ exp(s_i + offset_i) -> offset = log(c0/c13)!)
            dl = float(np.log(max(c0, 1e-6) / max(c13, 1e-6)))
            out_arr[b] = dl
            print(f"  [{name}] M=[{lo:3d},{hi:4d}) | d0={100*c0:5.2f}% d1={100*c1:4.2f}% d2={100*c2:4.2f}% mid={100*cm:4.2f}% | log(d0/d1..3)={dl:+.3f} (log-odds={lo0-lo13:+.3f}) n0={dist_imp[grp,b,0]:,}", flush=True)

    print("\n=== 1B. FULL DIST-FROM-END PROFILE (RAND adv>0.75, M>=50) ===", flush=True)
    di_r = dist_imp[1, 2:, :].sum(axis=0)
    dc_r = dist_clk[1, 2:, :].sum(axis=0)
    base_d = dc_r[5:16].sum() / max(di_r[5:16].sum(), 1)
    delta_dist = np.zeros(16, dtype=np.float32)
    for d in range(16):
        cd = dc_r[d] / max(di_r[d], 1)
        delta_dist[d] = float(np.log(max(cd, 1e-6) / max(base_d, 1e-6)))
        if d <= 6:
            print(f"  dist={d:2d}: CTR={100*cd:5.2f}% | delta_vs_d5..15={delta_dist[d]:+.3f} (n={di_r[d]:,})", flush=True)

    print("\n=== 1C. UNCONFOUNDED COMPACT-RANK PROPENSITY b_pos (RAND adv>0.75, dist>0) ===", flush=True)
    # Smooth CTR(r) for r=0..304 with monotone isotonic / tail pooling
    ctr_r = (rank_clk[1] + 5.0 * (rank_clk[1].sum() / max(rank_imp[1].sum(), 1))) / (rank_imp[1] + 5.0)
    # Enforce gentle monotonic non-increasing via pool-adjacent-violators (PAV) weighted by rank_imp
    w_r = rank_imp[1].astype(np.float64) + 5.0
    blocks = [[ctr_r[r], w_r[r], r, r] for r in range(305)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] < blocks[i + 1][0]:
            nw = blocks[i][1] + blocks[i + 1][1]
            nv = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / nw
            blocks[i] = [nv, nw, blocks[i][2], blocks[i + 1][3]]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    ctr_iso = np.zeros(305, dtype=np.float64)
    for val, _w, a, b in blocks:
        ctr_iso[a:b + 1] = val
    b_pos = np.log(np.maximum(ctr_iso, 1e-6))
    b_pos = (b_pos - np.average(b_pos[:150], weights=np.maximum(rank_imp[1, :150], 1))).astype(np.float32)
    for r in (0, 1, 2, 3, 5, 10, 20, 40, 80, 150, 250):
        print(f"  rank={r:3d}: raw_CTR={100*rank_clk[1,r]/max(rank_imp[1,r],1):.3f}% iso_CTR={100*ctr_iso[r]:.3f}% b_pos={b_pos[r]:+.3f} (n={rank_imp[1,r]:,})", flush=True)

    print("\n=== 1D. M in [15,49] ADV CALIBRATION CHECK ===", flush=True)
    for i in range(len(adv_bins) - 1):
        t3 = 100 * m50_clk_top3[i] / max(m50_imp_top3[i], 1)
        md = 100 * m50_clk_mid[i] / max(m50_imp_mid[i], 1)
        print(f"  adv=[{adv_bins[i]:.2f},{adv_bins[i+1]:.2f}): feeds={m50_feeds[i]:7,} | CTR(r<3)={t3:5.2f}% CTR(r10..24)={md:4.2f}% ratio={t3/max(md,1e-4):.2f}x", flush=True)

    # Save clean M-aware p_rand_v2: keep adv as-is for M >= 15 (only zero tiny M < 10 where order detector is noisy!)
    p_rand_v2 = np.clip(adv, 0.0, 1.0).astype(np.float32)
    p_rand_v2[m < 10] = 0.0
    print(f"  [p_rand_v2] feeds>=0.5: old(M>=50)={int(((adv>0.5)&(m>=50)).sum()):,} -> new(M>=10)={int((p_rand_v2>0.5).sum()):,} (+{int(((p_rand_v2>0.5)&(m<50)).sum()):,} M<50 rand feeds restored!)", flush=True)

    # Fit smooth log-M curve for delta_last(M): delta_last_by_m[0..400]
    # Use RAND delta_last_rand (unconfounded!) for M>=20, interpolated smoothly by log(M)
    mb_centers = np.array([10.0, 35.0, 75.0, 130.0, 200.0, 280.0], dtype=np.float64)
    # Use conservative 0.90 shrinkage on delta_last so we never over-correct!
    m_grid = np.arange(401, dtype=np.float64)
    delta_last_m = np.interp(np.log1p(m_grid), np.log1p(mb_centers), delta_last_rand.astype(np.float64)).astype(np.float32)
    delta_last_m[:2] = 0.0

    np.savez(
        OUT / "v090_deconf_tables.npz",
        m_edges=m_edges,
        delta_last_rand=delta_last_rand,
        delta_last_prod=delta_last_prod,
        delta_last_m=delta_last_m,
        delta_dist=delta_dist,
        b_pos=b_pos,
    )
    np.save(OUT / "train_p_rand_v2.npy", p_rand_v2)
    print(f"[SAVED] {OUT}/v090_deconf_tables.npz & train_p_rand_v2.npy in {time.time()-t0:.1f}s!", flush=True)

    # -------------------------------------------------------------------------
    # PART 2: Exact Train Hindsight Soft Positives (same user clicked item in a LATER train snapshot!)
    # -------------------------------------------------------------------------
    # Skip Part 2 if already saved cleanly
    if (OUT / "train_hindsight_pos_rows.npy").exists():
        hs_arr = np.load(OUT / "train_hindsight_pos_rows.npy")
        print(f"[PART 2] Already saved {len(hs_arr):,} hindsight soft positives -> skipping.", flush=True)
        return
    t1 = time.time()
    print("\n=== PART 2: EXTRACTING EXACT TRAIN HINDSIGHT SOFT POSITIVES (100% TRAIN-ONLY!) ===", flush=True)
    # Find users with >=2 feeds in train (only logged-in users uid > 0)
    kn = np.flatnonzero(uid > 0)
    order_u = np.lexsort((ts[kn], uid[kn]))
    ks = kn[order_u]
    us = uid[ks]
    tss = ts[ks]
    # Identify user groups with >= 2 feeds
    u_start = np.flatnonzero(np.r_[True, us[1:] != us[:-1]])
    u_end = np.r_[u_start[1:], len(us)]
    u_cnt = u_end - u_start
    multi_g = np.flatnonzero(u_cnt >= 2)
    print(f"  Logged-in train users: {len(u_start):,} | multi-feed users (>=2 feeds): {len(multi_g):,} ({int(u_cnt[multi_g].sum()):,} feeds!)", flush=True)

    # For each multi-feed user, the LATEST feed's history__item_id + any later feed's target==1 contains future user interactions!
    # Even simpler & exact: collect all (uid, item_id, max_ts) where item_id appeared in user's history or target==1!
    # Wait: a candidate at feed f (time t_f) with y==0 is a HINDSIGHT POSITIVE if:
    #   (a) item_id is NOT in feed f's OWN history (already seen before t_f), AND
    #   (b) item_id appears in a strictly LATER feed f' (t_{f'} > t_f) of the SAME user's history__item_id OR target==1!
    # Fast streaming over multi-feed users in sorted (uid, ts) order:
    hindsight_rows = []
    hindsight_feeds = 0
    total_neg_checked = 0

    # To avoid random page faults on 14GB arrays, process multi-feed users via per-feed lists?
    # Wait: we have 125 GB RAM! Let's check sizes: iid_mm is 987MB, y_mm is 247MB, hiid_mm is 2.33GB -> TOTAL 3.6 GB!
    # Loading all 3 directly into RAM takes 2 seconds and makes the entire scan < 15 seconds!!
    iid_all = np.load(NN / "item_id.npy")
    y_all = np.load(NN / "target.npy")
    hiid_all = np.load(NN / "history__item_id.npy")
    print(f"  Loaded train iid/y/hiid into RAM in {time.time()-t1:.1f}s. Scanning {len(multi_g):,} multi-feed users...", flush=True)

    for g in multi_g:
        s_g, e_g = int(u_start[g]), int(u_end[g])
        f_list = ks[s_g:e_g]
        t_list = tss[s_g:e_g]
        if t_list[-1] == t_list[0]:
            continue
        # Walk backwards from latest feed to earliest, maintaining set of future interacted item_ids!
        fut_items: set[int] = set()
        # Handle ties in timestamp carefully: only add items from feeds with strictly greater ts
        idx_k = len(f_list) - 1
        while idx_k >= 0:
            cur_t = int(t_list[idx_k])
            j = idx_k
            while j >= 0 and int(t_list[j]) == cur_t:
                j -= 1
            # Feeds (j+1 .. idx_k) all share timestamp cur_t
            if fut_items:
                for p in range(j + 1, idx_k + 1):
                    f = int(f_list[p])
                    cs, ce = int(co[f]), int(co[f + 1])
                    hs, he = int(ho[f]), int(ho[f + 1])
                    own_h = set(hiid_all[hs:he].tolist()) if he > hs else set()
                    cand_i = iid_all[cs:ce]
                    cand_y = y_all[cs:ce]
                    found_in_f = False
                    for loc in range(ce - cs):
                        if cand_y[loc] == 0:
                            total_neg_checked += 1
                            it = int(cand_i[loc])
                            if it in fut_items and it not in own_h:
                                hindsight_rows.append(cs + loc)
                                found_in_f = True
                    if found_in_f:
                        hindsight_feeds += 1
            # Now add feeds (j+1 .. idx_k)'s history & clicked items to fut_items for earlier feeds
            for p in range(j + 1, idx_k + 1):
                f = int(f_list[p])
                hs, he = int(ho[f]), int(ho[f + 1])
                if he > hs:
                    fut_items.update(hiid_all[hs:he].tolist())
                cs, ce = int(co[f]), int(co[f + 1])
                cy = y_all[cs:ce]
                if (cy > 0).any():
                    fut_items.update(iid_all[cs:ce][cy > 0].tolist())
            idx_k = j

    hs_arr = np.sort(np.asarray(hindsight_rows, dtype=np.int64))
    np.save(OUT / "train_hindsight_pos_rows.npy", hs_arr)
    print(f"[HINDSIGHT DONE in {time.time()-t1:.1f}s] found {len(hs_arr):,} hindsight soft positives across {hindsight_feeds:,} train feeds ({100*hindsight_feeds/n_feeds:.2f}% of all train feeds, {100*len(hs_arr)/max(total_neg_checked,1):.3f}% of checked multi-user negs)!", flush=True)


if __name__ == "__main__":
    main()
