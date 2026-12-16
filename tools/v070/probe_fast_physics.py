#!/usr/bin/env python3
"""Ultra-fast, low-RAM (<3GB, <=8 threads) physics probe using ONLY pre-extracted .npy arrays:
1. Exact f5 value histogram, rational step / denominator structure, and exact clock schedule on val & test!
2. Exact val Day 22 -> Day 24 future other-user history lift by (et, es, hpos) + test Public/Private coverage!
3. Exact val+test 0-day fresh coverage of 'cold' test items (how much of the 10-day staleness wall disappears!).
4. Exact item survival (Day 24 candidate appearance count vs Day 22 CTR) & f2 hidden region structure!
5. Exact f4 posting-time batch bursts (ts - age(f4))!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")


def main():
    t0 = time.time()
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vh = np.load(NN / "val/h.npy").astype(np.int32)
    vts_f = np.load(NN / "val/timestamp.npy").astype(np.int64)
    vuid_f = np.load(NN / "val/user_id.npy").astype(np.int32)
    viid = np.load(NN / "val/item_id.npy").astype(np.int32)
    vcat = np.load(NN / "val/category_id.npy").astype(np.int8)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    v_stic = np.load(NN / "val/st_ic.npy").astype(np.int32)
    vf1 = np.load(F32 / "val_f1.npy").astype(np.float32)
    vf2 = np.load(F32 / "val_f2.npy").astype(np.float32)
    vf3 = np.load(F32 / "val_f3.npy").astype(np.float32)
    vf4 = np.load(F32 / "val_f4.npy").astype(np.float32)
    vf5 = np.load(F32 / "val_f5.npy").astype(np.float32)
    vts = np.repeat(vts_f, vm)
    vuid = np.repeat(vuid_f, vm)
    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]

    tm = np.load(NN / "test/m.npy").astype(np.int32)
    th = np.load(NN / "test/h.npy").astype(np.int32)
    tts_f = np.load(NN / "test/timestamp.npy").astype(np.int64)
    tuid_f = np.load(NN / "test/user_id.npy").astype(np.int32)
    tiid = np.load(NN / "test/item_id.npy").astype(np.int32)
    tcat = np.load(NN / "test/category_id.npy").astype(np.int8)
    t_stic = np.load(NN / "test/st_ic.npy").astype(np.int32)
    tf4 = np.load(F32 / "test_f4.npy").astype(np.float32)
    tf5 = np.load(F32 / "test_f5.npy").astype(np.float32)
    tts = np.repeat(tts_f, tm)
    pub_cut = int(np.quantile(tts_f, 0.30))
    t_pub_r = tts <= pub_cut
    print(f"Loaded core arrays in {time.time()-t0:.2f}s", flush=True)

    # =========================================================================
    # 1. EXACT f5 HISTOGRAM, DISCRETE SPIKES, RATIONAL STRUCTURE & CLOCK
    # =========================================================================
    print("\n=== 1. EXACT f5 DISCRETE STRUCTURE & UPDATE CLOCK ===", flush=True)
    phys = np.load(ROOT / "runs/v042/f5_physics.npz")
    print("  f5_physics.npz keys:", list(phys.keys()))
    for k in phys.keys():
        arr = phys[k]
        print(f"    {k}: shape={arr.shape} min={np.nanmin(arr):.6f} max={np.nanmax(arr):.6f}")
    phi_knots = phys["phi_knots"].astype(np.float64)
    print("  phi_knots[:15]:", np.round(phi_knots[:15], 6))
    print("  phi_knots[-10:]:", np.round(phi_knots[-10:], 6))

    # Top 25 most frequent EXACT float32 values in test_f5!
    u5, c5 = np.unique(tf5, return_counts=True)
    top_idx = np.argsort(-c5)[:25]
    print(f"  test_f5 unique float32 values: {len(u5):,} / {len(tf5):,}")
    print("  Top 25 exact test_f5 values (val, count, pct, val*62, interp_phi):")
    grid = np.linspace(0.0, 1.0, len(phi_knots))
    for i in top_idx:
        v = float(u5[i])
        phi = float(np.interp(v, grid, phi_knots))
        print(f"    f5={v:.8f} | cnt={c5[i]:7d} ({100*c5[i]/len(tf5):5.2f}%) | f5*62={v*62:7.4f} | phi={phi:.6f} | 1/phi={1/phi if phi>1e-9 else 0:7.2f}")

    # Test clock boundary check using test_f5.npy (instant!)
    tord = np.lexsort((tts, tiid))
    tsi = tiid[tord]; tst = tts[tord]; tsf5 = tf5[tord]
    tsame = (tsi[1:] == tsi[:-1])
    tdt = tst[1:] - tst[:-1]
    tdf5 = tsf5[1:] - tsf5[:-1]
    tchg = np.abs(tdf5) > 1e-6
    tshort = tsame & (tdt >= 128) & (tdt <= 960)
    print(f"\n  [TEST] Same-item pairs: {tsame.sum():,} | short [128s,960s]: {tshort.sum():,}")
    for period in [300, 600, 900, 1200, 1800, 3600]:
        crossed = (tst[:-1] // period) != (tst[1:] // period)
        c1 = tshort & crossed
        c0 = tshort & (~crossed)
        print(f"    period={period:4d}s: chg(crossed)={tchg[c1].mean():.4f} (n={c1.sum():6d}) vs chg(same)={tchg[c0].mean():.4f} (n={c0.sum():6d})")
    t128 = tsame & (tdt == 128)
    print(f"  [TEST] dt==128s: n={t128.sum():,}, chg={tchg[t128].mean():.4f}")
    mins = (tst[1:][t128] % 3600) // 60
    c128 = tchg[t128]
    print("    chg rate by 5-min bin of hour:", " ".join(
        f"{m0:02d}:{c128[(mins>=m0)&(mins<m0+5)].mean():.3f}" for m0 in range(0, 60, 5)
    ))
    # Check dt vs chg rate finely on TEST from 0 to 120m
    print("  [TEST] chg / up / dn rate by exact dt:")
    for lo, hi in [(0, 1), (1, 129), (129, 300), (300, 600), (600, 960), (960, 1200), (1200, 1800), (1800, 3600), (3600, 7200), (7200, 21600), (21600, 86400)]:
        mk = tsame & (tdt >= lo) & (tdt < hi)
        if mk.sum() > 0:
            print(f"    dt=[{lo:5d},{hi:5d})s: n={mk.sum():6d} | chg={tchg[mk].mean():.4f} up={(tdf5[mk]>1e-6).mean():.4f} dn={(tdf5[mk]<-1e-6).mean():.4f}")

    # =========================================================================
    # 2. FUTURE OTHER-USER HISTORY LIFT BY (ET, ES, HPOS) ON VAL & COVERAGE ON TEST
    # =========================================================================
    print("\n=== 2. FUTURE OTHER-USER HISTORY LIFT (VAL D22->D24) & TEST COVERAGE ===", flush=True)
    vhiid = np.load(NN / "val/history__item_id.npy").astype(np.int32)
    vhet = np.load(NN / "val/history__event_type.npy").astype(np.int8)
    vhes = np.load(NN / "val/history__event_source.npy").astype(np.int8)
    vh_fidx = np.repeat(np.arange(len(vh), dtype=np.int32), vh)
    vh_ts = vts_f[vh_fidx]
    vh_pos = np.concatenate([np.arange(h, dtype=np.int16) for h in vh])

    d22_cut = 1790150000
    d22_mask = vts < d22_cut
    same_u_set = set(np.intersect1d(vuid_f[vts_f < d22_cut], vuid_f[vts_f > d22_cut]).tolist()) - {0}
    clean_d22 = d22_mask & (~np.isin(vuid, list(same_u_set)))
    c_i = viid[clean_d22]; c_y = vy[clean_d22]; c_fresh = (v_stic[clean_d22] == 0)
    print(f"  Clean Day22 rows={len(c_y):,}, base CTR={c_y.mean():.5f} (fresh={c_y[c_fresh].mean():.5f}, warm={c_y[~c_fresh].mean():.5f})")

    d24_h = vh_ts > d22_cut
    h24_i = vhiid[d24_h]; h24_et = vhet[d24_h]; h24_es = vhes[d24_h]; h24_p = vh_pos[d24_h]
    for desc, flt in [
        ("ANY Day24 other-user hist", np.ones(len(h24_i), dtype=bool)),
        ("et==1 (view), es==1 (main feed)", (h24_et == 1) & (h24_es == 1)),
        ("et==1 (view), es==2 (search)", (h24_et == 1) & (h24_es == 2)),
        ("et==1 (view), es==4 (similar)", (h24_et == 1) & (h24_es == 4)),
        ("et==2/3 (contact)", (h24_et == 2) | (h24_et == 3)),
        ("et==4 (fav)", h24_et == 4),
        ("et==5/6/8/9 (order/delivery)", np.isin(h24_et, [5, 6, 8, 9])),
        ("hpos < 20 (recent on Day24)", h24_p < 20),
        ("hpos >= 80 (older -> closer to Day22!)", h24_p >= 80),
        ("et==1 & es==1 & hpos>=50", (h24_et == 1) & (h24_es == 1) & (h24_p >= 50)),
    ]:
        s_items = np.unique(h24_i[flt])
        hit = np.isin(c_i, s_items)
        if hit.sum() > 50:
            print(f"    {desc:40s}: cov={100*hit.mean():5.2f}% | CTR={c_y[hit].mean():.5f} vs {c_y[~hit].mean():.5f} ({c_y[hit].mean()/c_y[~hit].mean():.2f}x) | fresh CTR={c_y[hit&c_fresh].mean():.5f} vs {c_y[(~hit)&c_fresh].mean():.5f}")

    # Test coverage of val+test unlabeled histories & impressions (0-3 day fresh!)
    thiid = np.load(NN / "test/history__item_id.npy").astype(np.int32)
    thet = np.load(NN / "test/history__event_type.npy").astype(np.int8)
    thes = np.load(NN / "test/history__event_source.npy").astype(np.int8)
    th_fidx = np.repeat(np.arange(len(th), dtype=np.int32), th)
    th_ts = tts_f[th_fidx]

    u_val_all = np.unique(np.concatenate([viid, vhiid]))
    u_val_h = np.unique(vhiid)
    u_test_h = np.unique(thiid)
    u_test_h_fut_pub = np.unique(thiid[th_ts > pub_cut])
    u_test_h_es1_fut = np.unique(thiid[(th_ts > pub_cut) & (thet == 1) & (thes == 1)])
    u_vt_all = np.unique(np.concatenate([u_val_all, u_test_h]))

    print("\n=== 3. STALENESS RESCUE: COLD (st_ic==0) TEST ITEMS COVERED BY VAL+TEST UNLABELED DATA ===")
    for sp_lbl, rmask in [("TEST_ALL", np.ones(len(tiid), bool)), ("TEST_PUB", t_pub_r), ("TEST_PRIV", ~t_pub_r)]:
        ii = tiid[rmask]
        cold = t_stic[rmask] == 0
        c_val = np.isin(ii, u_val_all)
        c_th = np.isin(ii, u_test_h)
        c_vt = np.isin(ii, u_vt_all)
        # Also count other-feed candidate appearances in test
        print(f"  [{sp_lbl:9s}] total={len(ii):,} | cold(st_ic==0)={100*cold.mean():.2f}%")
        print(f"    ALL  covered by: val(c+h)={100*c_val.mean():.2f}% | test_hist={100*c_th.mean():.2f}% | val+test_h={100*c_vt.mean():.2f}%")
        print(f"    COLD covered by: val(c+h)={100*c_val[cold].mean():.2f}% | test_hist={100*c_th[cold].mean():.2f}% | val+test_h={100*c_vt[cold].mean():.2f}%")
    # Specifically for TEST_PUB: future (>pub_cut) test histories!
    ii_p = tiid[t_pub_r]; cold_p = t_stic[t_pub_r] == 0
    fp_any = np.isin(ii_p, u_test_h_fut_pub)
    fp_es1 = np.isin(ii_p, u_test_h_es1_fut)
    print(f"  [TEST_PUB future>pub_cut hist]: ALL any={100*fp_any.mean():.2f}% es1={100*fp_es1.mean():.2f}% | COLD any={100*fp_any[cold_p].mean():.2f}% es1={100*fp_es1[cold_p].mean():.2f}%")

    # =========================================================================
    # 4. ITEM SURVIVAL (DAY 24 CAND COUNT vs DAY 22 CTR) & f2 REGION CLUSTERS
    # =========================================================================
    print("\n=== 4. ITEM SURVIVAL (D24 CAND COUNT vs D22 CTR) & f2 REGION MODE ===", flush=True)
    u24, cnt24_u = np.unique(viid[~d22_mask], return_counts=True)
    p24 = np.searchsorted(u24, c_i)
    in24 = (p24 < len(u24)) & (u24[np.minimum(p24, len(u24)-1)] == c_i)
    cnt24 = np.where(in24, cnt24_u[np.minimum(p24, len(u24)-1)], 0)
    for lo, hi in [(0, 0), (1, 1), (2, 3), (4, 10), (11, 10000)]:
        m = (cnt24 >= lo) & (cnt24 <= hi)
        if m.sum() > 50:
            print(f"    Day24 cand cnt [{lo:2d},{hi:5d}]: n={m.sum():7d} ({100*m.mean():5.2f}%) | D22 CTR={c_y[m].mean():.5f}")

    # f2 mode vs non-mode
    hs = hn = os_ = on = zs = zn = 0
    for f in range(len(vm)):
        s, e = int(voff[f]), int(voff[f+1])
        f2f = vf2[s:e]; yf = vy[s:e]
        vals, cnts = np.unique(f2f, return_counts=True)
        nz = vals > 1e-6
        if nz.any():
            mv = vals[nz][np.argmax(cnts[nz])]
            ih = np.abs(f2f - mv) < 1e-6
            iz = f2f <= 1e-6
            io = (~ih) & (~iz)
            hs += int(yf[ih].sum()); hn += int(ih.sum())
            os_ += int(yf[io].sum()); on += int(io.sum())
            zs += int(yf[iz].sum()); zn += int(iz.sum())
    print(f"  f2==mode(nz) CTR={hs/max(hn,1):.5f} (n={hn:,}) | other_nz={os_/max(on,1):.5f} (n={on:,}) | zero={zs/max(zn,1):.5f} (n={zn:,})")

    # =========================================================================
    # 5. f4 EXACT POSTING TIME AUTOLOAD / BATCH BURST CHECK
    # =========================================================================
    print("\n=== 5. f4 EXACT POSTING TIME AUTOLOAD / BATCH BURST CHECK ===", flush=True)
    # Approximate age in seconds using val consecutive same-item pairs (f4 vs dt)
    ord_v = np.lexsort((vts, viid))
    svi = viid[ord_v]; svt = vts[ord_v]; sv4 = vf4[ord_v]
    sm = (svi[1:] == svi[:-1]) & (svt[1:] > svt[:-1]) & (sv4[1:] > sv4[:-1] + 1e-7)
    # Check unique (cat, round(f4, 4)) at same timestamp or approximate t_post
    # First check how smoothly df4/dt behaves as function of f4
    df4 = sv4[1:][sm] - sv4[:-1][sm]
    ddt = (svt[1:][sm] - svt[:-1][sm]).astype(np.float64)
    mid_f4 = 0.5 * (sv4[1:][sm] + sv4[:-1][sm])
    # Fit piecewise integral dt/df4 across 64 bins of f4
    edges = np.linspace(0.0, 1.0, 65)
    dt_per_df4 = np.zeros(64, dtype=np.float64)
    for b in range(64):
        bm = (mid_f4 >= edges[b]) & (mid_f4 < edges[b+1]) & (ddt < 86400)
        if bm.sum() > 20:
            dt_per_df4[b] = np.median(ddt[bm] / df4[bm])
        elif b > 0:
            dt_per_df4[b] = dt_per_df4[b-1]
    age_knots = np.r_[0.0, np.cumsum(dt_per_df4 * (1.0 / 64.0))]
    v_age_s = np.interp(vf4, edges, age_knots)
    v_tpost = vts - v_age_s
    # Round posting time to 10-min buckets within category and count UNIQUE items posted in same (cat, 10m-bucket)!
    v_bucket = np.round(v_tpost / 600.0).astype(np.int64)
    keys = vcat.astype(np.int64) * 10_000_000 + (v_bucket - v_bucket.min())
    # Count unique items per (cat, bucket)
    u_pairs = np.unique(np.column_stack([keys, viid]), axis=0)
    uk, ucnt = np.unique(u_pairs[:, 0], return_counts=True)
    pk = np.searchsorted(uk, keys)
    burst_cnt = ucnt[pk]
    for lo, hi in [(1, 1), (2, 2), (3, 5), (6, 15), (16, 10000)]:
        bm = (burst_cnt >= lo) & (burst_cnt <= hi)
        if bm.sum() > 500:
            print(f"    (cat, 10m t_post) burst [{lo:2d},{hi:5d}]: n={bm.sum():7d} ({100*bm.mean():5.2f}%) | CTR={vy[bm].mean():.5f}")

    print(f"\nDone in {time.time()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
