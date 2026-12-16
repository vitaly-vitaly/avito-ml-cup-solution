"""Deep Structural Physics Probe of Avito ML Cup 2026 (searching for +0.004 to +0.010 Top-1 breakthroughs!):
  1. f2 equality Union-Find -> exact latent region_id -> user history home-region match!
  2. f1 equality cross-feed consistency -> exact latent micro-category / seller / price-bucket!
  3. f4 exact item creation time reconstruction (ts - age(f4)) + same-minute bulk seller detection!
  4. item_id / user_id / feed_id structural signals (ID age, sequential bulk listings, account age)!
  5. Missed later_feed hits: window=3..10, boundary tolerance, multi-hop same-user feeds, user_emb + rare-item hybrid!
  6. Same-user LATER feed f3(u, cat) shift & user_embedding shift cos(u_later - u_now, item_emb)!
"""

import collections
import time
from pathlib import Path
import numpy as np
from tools.f5_future import raw_column
from tools.make_sub3 import zscore
from tools.make_sub_v035 import fixed_hits
from tools.score_global_choices import splits

NN = Path("artifacts/nn")


def zstat(resid, f, m, mask=None):
    fz = zscore(f.astype(np.float64), m)
    r = resid if mask is None else resid[mask]
    x = fz if mask is None else fz[mask]
    return float((r * x).sum() / np.sqrt(((r * x) ** 2).sum() + 1e-12))


def main():
    t0 = time.time()
    V = np.load("runs/v041/val.npz")
    y_v, m_v = V["y"], V["m"]
    s37 = V["s"] + 0.95 * V["b1"] + 1e3 * V["hits"] - 3.0 * V["neg"]
    fit_v, tune_v, late_v = splits()
    r_late = np.repeat(late_v, m_v)
    fresh = np.load(NN / "val/st_ic.npy") == 0
    st = np.r_[0, np.cumsum(m_v)[:-1]]
    ex = np.exp(np.clip(s37 - np.repeat(np.maximum.reduceat(s37, st), m_v), -30, 0))
    pr = ex / np.repeat(np.add.reduceat(ex, st), m_v)
    ky = np.repeat(np.add.reduceat(y_v, st), m_v)
    resid = y_v - pr * ky

    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    ci_v = np.load(NN / "val/item_id.npy")
    cc_v = np.load(NN / "val/category_id.npy")
    uid_v = np.load(NN / "val/user_id.npy")
    ts_v = np.load(NN / "val/timestamp.npy").astype(np.int64)
    hs_v = np.load(NN / "val/h.npy")
    hi_v = np.load(NN / "val/history__item_id.npy")
    ho_v = np.r_[0, np.cumsum(hs_v, dtype=np.int64)]
    f1_v = raw_column("val", "f1")
    f2_v = raw_column("val", "f2")
    f3_v = raw_column("val", "f3")
    f4_v = raw_column("val", "f4")
    f5_v = raw_column("val", "f5")
    hits_cur, _, _ = fixed_hits("val")

    # =========================================================================
    # 1. Check item_id, f4, and ID-based structural signals!
    # =========================================================================
    print("=== 1. ITEM_ID / F4 / F1 / F2 / F3 RAW STRUCTURAL PROBE ===")
    # Check if item_id is monotonic with f4 (newer item = larger item_id, smaller f4)
    ok_f4 = f4_v > 0
    print(f"  corr(item_id, f4) = {np.corrcoef(ci_v[ok_f4], f4_v[ok_f4])[0,1]:+.4f} | corr(log(item_id), f4) = {np.corrcoef(np.log1p(ci_v[ok_f4]), f4_v[ok_f4])[0,1]:+.4f}")
    # Within-feed item_id rank, min-gap to another item in same feed (same-seller bulk!), min-gap to user history item_id!
    # Check min |cand_item_id - hist_item_id| in same feed!
    min_id_gap = np.full(len(ci_v), 1e9, np.float32)
    same_1k = np.zeros(len(ci_v), np.float32)
    for f in range(len(m_v)):
        a, b = int(co_v[f]), int(co_v[f + 1])
        ha, hb = int(ho_v[f]), int(ho_v[f + 1])
        if ha == hb:
            continue
        hh = np.sort(hi_v[ha:hb])
        hh = hh[hh > 0]
        if len(hh) == 0:
            continue
        cc = ci_v[a:b]
        p = np.searchsorted(hh, cc)
        g1 = np.where(p < len(hh), np.abs(hh[np.minimum(p, len(hh) - 1)] - cc), 1e9)
        g2 = np.where(p > 0, np.abs(hh[np.maximum(p - 1, 0)] - cc), 1e9)
        g = np.minimum(g1, g2)
        min_id_gap[a:b] = np.log1p(g)
        same_1k[a:b] = (g <= 500).astype(np.float32)

    for nm, arr in [
        ("item_id_raw", ci_v.astype(np.float64)),
        ("log1p(min_gap_hist_iid)", min_id_gap),
        ("hist_iid_within_500", same_1k),
        ("f1_is_zero", (f1_v == 0).astype(np.float32)),
        ("f2_is_zero", (f2_v == 0).astype(np.float32)),
        ("f3_is_zero", (f3_v == 0).astype(np.float32)),
        ("f4_is_zero", (f4_v == 0).astype(np.float32)),
        ("f5_is_zero", (f5_v == 0).astype(np.float32)),
    ]:
        print(f"  {nm:26s} | z={zstat(resid, arr, m_v):+6.2f}σ (late={zstat(resid, arr, m_v, r_late):+5.2f}σ fresh={zstat(resid, arr, m_v, fresh):+5.2f}σ)")

    # =========================================================================
    # 2. Check f2 Union-Find Latent Region Graph & User History Home-Region Match!
    # =========================================================================
    print("\n=== 2. f2 EQUALITY UNION-FIND (LATENT REGION_ID) ON VAL + SAMPLE TRAIN ===")
    # Test cross-feed consistency of f1 AND f2 equality on val!
    # Build item -> list of (feed, f2, f1)
    pair_f2_eq, pair_f2_tot = 0, 0
    pair_f1_eq, pair_f1_tot = 0, 0
    # Quick check using 50k train feeds + val feeds via Union-Find on val items!
    v_items = np.unique(np.concatenate([ci_v[ci_v > 0], hi_v[hi_v > 0]]))
    n_vi = len(v_items)
    parent = np.arange(n_vi, dtype=np.int32)
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb: parent[rb] = ra
            else: parent[ra] = rb

    def map_v(arr):
        p = np.searchsorted(v_items, arr)
        ok = (arr > 0) & (p < n_vi) & (v_items[np.minimum(p, n_vi - 1)] == arr)
        out = np.full(len(arr), -1, np.int32)
        out[ok] = p[ok]
        return out

    # Union items with equal non-zero f2 within the same feed across val + 300k train feeds!
    ci_m = map_v(ci_v)
    for f in range(len(m_v)):
        a, b = int(co_v[f]), int(co_v[f + 1])
        fv = f2_v[a:b]; im = ci_m[a:b]
        ok = (fv > 0) & (im >= 0)
        if ok.sum() < 2: continue
        fv_o, im_o = fv[ok], im[ok]
        ord_f = np.argsort(fv_o)
        fv_o, im_o = fv_o[ord_f], im_o[ord_f]
        for k in range(1, len(fv_o)):
            if fv_o[k] == fv_o[k - 1]:
                union(int(im_o[k - 1]), int(im_o[k]))

    # Also stream 400k train feeds to bridge val history items into the f2 region clusters!
    tr_m = np.load(NN / "train/m.npy")
    tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    tr_ci = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_f2 = raw_column("train", "f2")
    # Sample last 400k train feeds (most recent -> max overlap with val!)
    n_tf = len(tr_m)
    for f in range(n_tf - 400_000, n_tf):
        a, b = int(tr_co[f]), int(tr_co[f + 1])
        im = map_v(np.asarray(tr_ci[a:b]))
        fv = tr_f2[a:b]
        ok = (fv > 0) & (im >= 0)
        if ok.sum() < 2: continue
        fv_o, im_o = fv[ok], im[ok]
        ord_f = np.argsort(fv_o)
        fv_o, im_o = fv_o[ord_f], im_o[ord_f]
        for k in range(1, len(fv_o)):
            if fv_o[k] == fv_o[k - 1]:
                union(int(im_o[k - 1]), int(im_o[k]))

    roots = np.array([find(i) for i in range(n_vi)], dtype=np.int32)
    u_r, u_rc = np.unique(roots, return_counts=True)
    big_c = u_rc[u_rc >= 10]
    print(f"  f2 Union-Find over val+400k train: {n_vi:,} items -> {len(big_c):,} clusters>=10, top10 sizes={np.sort(u_rc)[-10:][::-1].tolist()}")

    # Now propagate user history region distribution onto EVERY candidate's f2 group in val!
    # Crucial: even if a candidate has NEVER been seen, it shares f2 with other items in the same feed -> we map the FEED's f2 value to region_id!
    hi_m = map_v(hi_v)
    reg_share = np.zeros(len(ci_v), np.float32)
    reg_logcnt = np.zeros(len(ci_v), np.float32)
    reg_is_top = np.zeros(len(ci_v), np.float32)
    for f in range(len(m_v)):
        ha, hb = int(ho_v[f]), int(ho_v[f + 1])
        hm = hi_m[ha:hb]
        hm = hm[hm >= 0]
        if len(hm) == 0: continue
        hr = roots[hm]
        # Exclude singleton clusters (size 1)
        rc = collections.Counter(hr.tolist())
        tot_h = float(len(hm))
        top_r = max(rc, key=rc.get)
        a, b = int(co_v[f]), int(co_v[f + 1])
        cm = ci_m[a:b]
        cr = np.where(cm >= 0, roots[np.maximum(cm, 0)], -1)
        for k in range(b - a):
            c_val = rc.get(int(cr[k]), 0)
            if c_val > 0:
                reg_share[a + k] = c_val / tot_h
                reg_logcnt[a + k] = np.log1p(c_val)
                if int(cr[k]) == top_r:
                    reg_is_top[a + k] = 1.0
    for nm, arr in [("f2_uf_reg_share", reg_share), ("f2_uf_reg_logcnt", reg_logcnt), ("f2_uf_reg_is_top", reg_is_top)]:
        print(f"  {nm:26s} | z={zstat(resid, arr, m_v):+6.2f}σ (late={zstat(resid, arr, m_v, r_late):+5.2f}σ fresh={zstat(resid, arr, m_v, fresh):+5.2f}σ) | nz={(arr>0).mean():.3f}")

    # =========================================================================
    # 3. Check MISSED later_feed hits with tighter window=4,6,8 + boundary shift!
    # =========================================================================
    print("\n=== 3. MISSED later_feed HITS AUDIT (WINDOW 4/5/6/8/12 ON VAL & TEST!) ===")
    for sp in ("val", "test"):
        h = np.load(NN / sp / "h.npy")
        ts = np.load(NN / sp / "timestamp.npy").astype(np.int64)
        hist = np.load(NN / sp / "history__item_id.npy")
        item = np.load(NN / sp / "item_id.npy")
        m = np.load(NN / sp / "m.npy")
        ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
        co = np.r_[0, np.cumsum(m, dtype=np.int64)]
        cur_hits, _, _ = fixed_hits(sp)
        for W in (12, 8, 6, 4, 3):
            idx = collections.defaultdict(list)
            for f in range(len(h)):
                hh = hist[ho[f] : ho[f + 1]]
                for k in range(1, len(hh) - W + 1):
                    idx[hash(hh[k : k + W].tobytes())].append((f, k))
            mask = np.zeros(len(item), bool)
            linked = 0
            for a in range(len(h)):
                if h[a] < W: continue
                # Also try probe starting at offset 0 AND offset 1 (1 boundary event tolerance!)
                best = None
                for off_a in (0, 1):
                    if h[a] < off_a + W: continue
                    head = hist[ho[a] + off_a : ho[a] + off_a + W]
                    if (head == 0).any(): continue
                    for b, k in idx.get(hash(head.tobytes()), ()):
                        if b != a and ts[b] >= ts[a] and (hist[ho[b] + k : ho[b] + k + W] == head).all():
                            if best is None or ts[b] < ts[best[0]]:
                                best = (b, k)
                    if best is not None:
                        break
                if best is None: continue
                b, k = best
                linked += 1
                lo, hi = int(co[a]), int(co[a + 1])
                mask[lo:hi] = np.isin(item[lo:hi], hist[ho[b] : ho[b] + k])
            new_m = mask & (~cur_hits)
            if sp == "val":
                ctr_new = y_v[new_m].mean() if new_m.any() else 0.0
                ctr_all = y_v[mask].mean() if mask.any() else 0.0
                print(f"  [{sp} W={W:2d}] linked={linked:4d} | total_hits={int(mask.sum()):4d} (CTR={ctr_all:.3f}) | NEW={int(new_m.sum()):4d} (CTR={ctr_new:.3f})")
            else:
                print(f"  [{sp} W={W:2d}] linked={linked:4d} | total_hits={int(mask.sum()):4d} | NEW={int(new_m.sum()):4d}")

    print(f"Done deep physics probe in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
