#!/usr/bin/env python3
"""Deep first-principles probes for +0.004 to +0.008 breakthroughs on Avito ML Cup 2026:
1. Item embedding drift physics: train->val and val->test! Does e_val - e_train encode val clicks (end-of-split snapshot)?!
2. Exact f5 update clock / batch schedule / rational denominator quantization physics!
3. Future other-user history physics on val (Sep 22 -> Sep 24) AND train contiguous 4-day clone (no 24h hole!) broken down by (et, es, hpos, dt)!
4. Exact f4 posting-timestamp batch structure (pro-seller / autoload bursts) & f2 hidden region clusters!
5. Exact item survival / disappearance after click (sold/deactivated hypothesis)!
"""
from __future__ import annotations

import glob
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
COMP = ROOT / "data/competition"
NN = ROOT / "artifacts/nn"


def load_emb(split: str):
    meta = json.load(open(COMP / split / "item_embeddings/data.meta"))
    return np.memmap(COMP / split / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))


def main():
    t0 = time.time()
    print("=== LOADING NN ARRAYS FOR VAL & TEST (FAST) ===", flush=True)
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vh = np.load(NN / "val/h.npy").astype(np.int32)
    vts_f = np.load(NN / "val/timestamp.npy").astype(np.int64)
    vuid_f = np.load(NN / "val/user_id.npy").astype(np.int32)
    vuemb = np.load(NN / "val/user_embedding.npy").astype(np.float32)
    viid = np.load(NN / "val/item_id.npy").astype(np.int32)
    veidx = np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int32)
    vcat = np.load(NN / "val/category_id.npy").astype(np.int8)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    # Load raw float32 f1..f5 from raw val parquet so zero fp16 loss!
    vfiles = sorted(glob.glob(str(COMP / "val/impressions/*.parquet")))
    vtbl = pa.concat_tables([pq.read_table(f, columns=["feed_id", "f1", "f2", "f3", "f4", "f5"]) for f in vfiles])
    vfid_raw = vtbl["feed_id"].to_numpy()
    vfid_nn = np.load(NN / "val/feed_id.npy")
    # Align raw parquet feed order to NN feed order!
    fid_to_idx = {int(f): i for i, f in enumerate(vfid_raw)}
    vperm = np.array([fid_to_idx[int(f)] for f in vfid_nn], dtype=np.int64)
    vf = []
    for k in range(1, 6):
        col = vtbl[f"f{k}"].to_numpy(zero_copy_only=False)
        vf.append(np.concatenate([col[i] for i in vperm]).astype(np.float32))
    vf1, vf2, vf3, vf4, vf5 = vf

    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    vts = np.repeat(vts_f, vm)
    vuid = np.repeat(vuid_f, vm)
    vfidx = np.repeat(np.arange(len(vm), dtype=np.int32), vm)

    # Test arrays
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    th = np.load(NN / "test/h.npy").astype(np.int32)
    tts_f = np.load(NN / "test/timestamp.npy").astype(np.int64)
    tuid_f = np.load(NN / "test/user_id.npy").astype(np.int32)
    tiid = np.load(NN / "test/item_id.npy").astype(np.int32)
    teidx = np.load(NN / "test/item_id__embedding_idx.npy").astype(np.int32)
    tts = np.repeat(tts_f, tm)
    tuid = np.repeat(tuid_f, tm)

    val_emb = load_emb("val")
    test_emb = load_emb("test")
    train_emb = load_emb("train")

    print(f"Loaded in {time.time()-t0:.1f}s", flush=True)

    # =========================================================================
    # PROBE 1: ITEM EMBEDDING DRIFT PHYSICS (TRAIN->VAL & VAL->TEST)
    # =========================================================================
    print("\n================ PROBE 1: ITEM EMBEDDING DRIFT PHYSICS ================", flush=True)
    # Build item_id -> emb_idx for train (from train candidates + history? Start with train candidates for speed, then test)
    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_eidx = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    # Build lookup ONLY for items present in val candidates!
    u_viid = np.unique(viid)
    max_iid = max(int(viid.max()), int(tiid.max()), int(tr_iid.max())) + 1
    # Map val unique items to 0..U-1 via binary search
    val_has_tr_eidx = np.full(len(u_viid), -1, dtype=np.int32)
    # Scan train candidates in chunks to find eidx for val candidate items
    chunk = 20_000_000
    for s in range(0, len(tr_iid), chunk):
        ci = np.asarray(tr_iid[s:s+chunk])
        ce = np.asarray(tr_eidx[s:s+chunk])
        pos = np.searchsorted(u_viid, ci)
        hit = (pos < len(u_viid)) & (u_viid[np.minimum(pos, len(u_viid)-1)] == ci) & (ce >= 0)
        if hit.any():
            val_has_tr_eidx[pos[hit]] = ce[hit]
    # Also scan test candidates + test history for val candidate items
    val_has_te_eidx = np.full(len(u_viid), -1, dtype=np.int32)
    for arr_i, arr_e in [
        (tiid, teidx),
        (np.load(NN / "test/history__item_id.npy"), np.load(NN / "test/history__item_id__embedding_idx.npy")),
    ]:
        pos = np.searchsorted(u_viid, arr_i)
        hit = (pos < len(u_viid)) & (u_viid[np.minimum(pos, len(u_viid)-1)] == arr_i) & (arr_e >= 0)
        if hit.any():
            val_has_te_eidx[pos[hit]] = arr_e[hit]

    # Map each val row to its train_eidx and test_eidx
    v_pos = np.searchsorted(u_viid, viid)
    v_tr_e = val_has_tr_eidx[v_pos]
    v_te_e = val_has_te_eidx[v_pos]
    has_tv = (veidx >= 0) & (v_tr_e >= 0)
    has_vt = (veidx >= 0) & (v_te_e >= 0)
    print(f"  val rows w/ train_emb: {has_tv.sum():,} ({100*has_tv.mean():.2f}%) | w/ test_emb: {has_vt.sum():,} ({100*has_vt.mean():.2f}%)", flush=True)

    # Normalize user embeddings
    unorm = np.linalg.norm(vuemb, axis=1, keepdims=True)
    uunit = np.where(unorm > 1e-3, vuemb / np.maximum(unorm, 1e-3), 0.0)
    u_ok_row = (unorm[:, 0] > 1e-3)[vfidx]

    # 1A: train -> val drift (100% CAUSAL if val_emb is start-of-val, or LEAKY if val_emb is end-of-val!)
    idx_tv = np.flatnonzero(has_tv)
    ev = val_emb[veidx[idx_tv]].astype(np.float32)
    et = train_emb[v_tr_e[idx_tv]].astype(np.float32)
    ev_u = ev / np.maximum(np.linalg.norm(ev, axis=1, keepdims=True), 1e-6)
    et_u = et / np.maximum(np.linalg.norm(et, axis=1, keepdims=True), 1e-6)
    cos_tv = (ev_u * et_u).sum(axis=1)
    drifted_tv = cos_tv < 0.9999
    drift_l2_tv = np.linalg.norm(ev_u - et_u, axis=1)
    y_tv = vy[idx_tv]
    ur_tv = uunit[vfidx[idx_tv]]
    dot_ev = (ur_tv * ev_u).sum(axis=1)
    dot_et = (ur_tv * et_u).sum(axis=1)
    dot_diff_tv = dot_ev - dot_et

    print(f"  [TRAIN->VAL] drifted (cos<0.9999): {drifted_tv.sum():,} ({100*drifted_tv.mean():.2f}%) | mean_cos={cos_tv.mean():.5f}")
    print(f"    CTR drifted={y_tv[drifted_tv].mean():.5f} vs unchanged={y_tv[~drifted_tv].mean():.5f}")
    d_m = drifted_tv & u_ok_row[idx_tv]
    print(f"    On drifted+u_ok (n={d_m.sum():,}):")
    print(f"      mean dot(u, e_val)  y=1: {dot_ev[d_m & (y_tv==1)].mean():.5f} | y=0: {dot_ev[d_m & (y_tv==0)].mean():.5f} | diff={dot_ev[d_m & (y_tv==1)].mean()-dot_ev[d_m & (y_tv==0)].mean():+.5f}")
    print(f"      mean dot(u, e_tr)   y=1: {dot_et[d_m & (y_tv==1)].mean():.5f} | y=0: {dot_et[d_m & (y_tv==0)].mean():.5f} | diff={dot_et[d_m & (y_tv==1)].mean()-dot_et[d_m & (y_tv==0)].mean():+.5f}")
    print(f"      mean dot(u, ev-et)  y=1: {dot_diff_tv[d_m & (y_tv==1)].mean():.5f} | y=0: {dot_diff_tv[d_m & (y_tv==0)].mean():.5f} | diff={dot_diff_tv[d_m & (y_tv==1)].mean()-dot_diff_tv[d_m & (y_tv==0)].mean():+.5f}")
    # Also check by val day (Day 22 vs Day 24)! If val_emb is end-of-val snapshot, Day 22 clicks might drift MORE than Day 24!
    vday = (vts[idx_tv] + 3*3600) // 86400
    for d in np.unique(vday):
        dm = d_m & (vday == d)
        if dm.sum() > 1000:
            print(f"      day {d} (n={dm.sum():,}): dot(u, ev-et) y=1={dot_diff_tv[dm&(y_tv==1)].mean():.5f} y=0={dot_diff_tv[dm&(y_tv==0)].mean():.5f} diff={dot_diff_tv[dm&(y_tv==1)].mean()-dot_diff_tv[dm&(y_tv==0)].mean():+.5f}")

    # 1B: val -> test drift (DOES val click cause e_test - e_val to point toward u_val?!)
    idx_vt = np.flatnonzero(has_vt)
    ev2 = val_emb[veidx[idx_vt]].astype(np.float32)
    ete = test_emb[v_te_e[idx_vt]].astype(np.float32)
    ev2_u = ev2 / np.maximum(np.linalg.norm(ev2, axis=1, keepdims=True), 1e-6)
    ete_u = ete / np.maximum(np.linalg.norm(ete, axis=1, keepdims=True), 1e-6)
    cos_vt = (ev2_u * ete_u).sum(axis=1)
    drifted_vt = cos_vt < 0.9999
    y_vt = vy[idx_vt]
    ur_vt = uunit[vfidx[idx_vt]]
    dot_ev2 = (ur_vt * ev2_u).sum(axis=1)
    dot_ete = (ur_vt * ete_u).sum(axis=1)
    dot_diff_vt = dot_ete - dot_ev2
    d_m2 = drifted_vt & u_ok_row[idx_vt]
    print(f"  [VAL->TEST] drifted (cos<0.9999): {drifted_vt.sum():,} ({100*drifted_vt.mean():.2f}%) | mean_cos={cos_vt.mean():.5f}")
    print(f"    CTR drifted={y_vt[drifted_vt].mean():.5f} vs unchanged={y_vt[~drifted_vt].mean():.5f}")
    print(f"    On drifted+u_ok (n={d_m2.sum():,}):")
    print(f"      mean dot(u, e_val)   y=1: {dot_ev2[d_m2 & (y_vt==1)].mean():.5f} | y=0: {dot_ev2[d_m2 & (y_vt==0)].mean():.5f} | diff={dot_ev2[d_m2 & (y_vt==1)].mean()-dot_ev2[d_m2 & (y_vt==0)].mean():+.5f}")
    print(f"      mean dot(u, e_test)  y=1: {dot_ete[d_m2 & (y_vt==1)].mean():.5f} | y=0: {dot_ete[d_m2 & (y_vt==0)].mean():.5f} | diff={dot_ete[d_m2 & (y_vt==1)].mean()-dot_ete[d_m2 & (y_vt==0)].mean():+.5f}")
    print(f"      mean dot(u, ete-ev)  y=1: {dot_diff_vt[d_m2 & (y_vt==1)].mean():.5f} | y=0: {dot_diff_vt[d_m2 & (y_vt==0)].mean():.5f} | diff={dot_diff_vt[d_m2 & (y_vt==1)].mean()-dot_diff_vt[d_m2 & (y_vt==0)].mean():+.5f}")

    # =========================================================================
    # PROBE 2: EXACT f5 UPDATE CLOCK / BATCH SCHEDULE / STEP PHYSICS
    # =========================================================================
    print("\n================ PROBE 2: EXACT f5 UPDATE SCHEDULE & STEP PHYSICS ================", flush=True)
    # Sort val candidates by (item_id, timestamp)
    ord_it = np.lexsort((vts, viid))
    si = viid[ord_it]; st = vts[ord_it]; sf5 = vf5[ord_it]; sf4 = vf4[ord_it]; sy = vy[ord_it]
    same = (si[1:] == si[:-1])
    dt = st[1:] - st[:-1]
    df5 = sf5[1:] - sf5[:-1]
    chg = np.abs(df5) > 1e-6
    up = df5 > 1e-6
    dn = df5 < -1e-6
    # Fine dt buckets from 0 to 120 minutes!
    print("  [VAL] f5 change/up/dn rates by exact dt (minutes) for y=1 vs y=0 (warm f5 > 0.02 & f5 < 0.97):")
    warm = (sf5[:-1] > 0.02) & (sf5[:-1] < 0.97)
    cold = (sf5[:-1] <= 0.02)
    for lo_m, hi_m in [(0, 0.1), (0.1, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 45), (45, 60), (60, 120), (120, 360), (360, 1440), (1440, 10000)]:
        m_w = same & warm & (dt >= lo_m * 60) & (dt < hi_m * 60)
        m1 = m_w & (sy[:-1] == 1)
        m0 = m_w & (sy[:-1] == 0)
        if m1.sum() >= 5:
            print(f"    dt=[{lo_m:5.1f},{hi_m:6.1f})m | n1={m1.sum():4d} n0={m0.sum():5d} | "
                  f"chg: {chg[m1].mean():.3f}/{chg[m0].mean():.3f} | "
                  f"up: {up[m1].mean():.3f}/{up[m0].mean():.3f} (LR={up[m1].mean()/max(up[m0].mean(),1e-5):.2f}) | "
                  f"dn: {dn[m1].mean():.3f}/{dn[m0].mean():.3f}")
    print("  [VAL] COLD (f5<=0.02) f5 up rate by dt (minutes):")
    for lo_m, hi_m in [(0, 15), (15, 25), (25, 45), (45, 90), (90, 360), (360, 3000)]:
        m_c = same & cold & (dt >= lo_m * 60) & (dt < hi_m * 60)
        m1 = m_c & (sy[:-1] == 1)
        m0 = m_c & (sy[:-1] == 0)
        if m1.sum() >= 2:
            print(f"    dt=[{lo_m:4.0f},{hi_m:4.0f})m | n1={m1.sum():3d} n0={m0.sum():5d} | up: {up[m1].mean():.3f}/{up[m0].mean():.3f} (LR={up[m1].mean()/max(up[m0].mean(),1e-5):.2f})")

    # Check if f5 updates on fixed clock boundaries (e.g. crossing hour boundary, 30m, 20m, 15m, 10m)!
    print("  [VAL] Does f5 change depend on crossing a fixed clock boundary (for dt in [128s, 960s] = 2..16m)?")
    short = same & (dt >= 128) & (dt <= 960)
    for period in [600, 900, 1200, 1800, 3600]:
        crossed = (st[:-1] // period) != (st[1:] // period)
        c1 = short & crossed
        c0 = short & (~crossed)
        if c1.sum() > 20 and c0.sum() > 20:
            print(f"    period={period:4d}s: chg(crossed)={chg[c1].mean():.4f} (n={c1.sum()}) vs chg(same_bucket)={chg[c0].mean():.4f} (n={c0.sum()})")
    # Also test on TEST (much larger sample!)
    tord = np.lexsort((tts, tiid))
    tsi = tiid[tord]; tst = tts[tord]
    tfiles = sorted(glob.glob(str(COMP / "test/impressions/*.parquet")))
    ttbl = pa.concat_tables([pq.read_table(f, columns=["feed_id", "f4", "f5"]) for f in tfiles])
    tfid_raw = ttbl["feed_id"].to_numpy()
    tfid_nn = np.load(NN / "test/feed_id.npy")
    tfmap = {int(f): i for i, f in enumerate(tfid_raw)}
    tperm = np.array([tfmap[int(f)] for f in tfid_nn], dtype=np.int64)
    tf5 = np.concatenate([ttbl["f5"].to_numpy(zero_copy_only=False)[i] for i in tperm]).astype(np.float32)
    tf4 = np.concatenate([ttbl["f4"].to_numpy(zero_copy_only=False)[i] for i in tperm]).astype(np.float32)
    tsf5 = tf5[tord]
    tsame = (tsi[1:] == tsi[:-1])
    tdt = tst[1:] - tst[:-1]
    tchg = np.abs(tsf5[1:] - tsf5[:-1]) > 1e-6
    tshort = tsame & (tdt >= 128) & (tdt <= 960)
    print("  [TEST] Clock boundary check (dt in [128s, 960s]):")
    for period in [600, 900, 1200, 1800, 3600]:
        crossed = (tst[:-1] // period) != (tst[1:] // period)
        c1 = tshort & crossed
        c0 = tshort & (~crossed)
        print(f"    period={period:4d}s: chg(crossed)={tchg[c1].mean():.4f} (n={c1.sum()}) vs chg(same_bucket)={tchg[c0].mean():.4f} (n={c0.sum()})")
    # Check exact minute-of-hour of tst[1:] when tchg is True and tdt == 128s!
    t128 = tsame & (tdt == 128)
    print(f"  [TEST] dt==128s pairs: n={t128.sum()}, chg_rate={tchg[t128].mean():.4f}")
    if t128.sum() > 100:
        mins = (tst[1:][t128] % 3600) // 60
        c128 = tchg[t128]
        # Print 5-min bins
        bins = []
        for m0 in range(0, 60, 5):
            bm = (mins >= m0) & (mins < m0 + 5)
            bins.append(f"{m0:02d}:{c128[bm].mean():.3f}({bm.sum()})")
        print("    chg rate by minute-of-hour (5m bins): " + " ".join(bins))

    # =========================================================================
    # PROBE 3: FUTURE OTHER-USER HISTORY EVENT TYPES & SOURCES ON VAL (DAY 22 -> DAY 24)
    # =========================================================================
    print("\n================ PROBE 3: FUTURE OTHER-USER HISTORY LIFT BY (ET, ES, HPOS) ON VAL ================", flush=True)
    vhiid = np.load(NN / "val/history__item_id.npy").astype(np.int32)
    vhet = np.load(NN / "val/history__event_type.npy").astype(np.int8)
    vhes = np.load(NN / "val/history__event_source.npy").astype(np.int8)
    vho = np.r_[0, np.cumsum(vh, dtype=np.int64)]
    vh_fidx = np.repeat(np.arange(len(vh), dtype=np.int32), vh)
    vh_ts = vts_f[vh_fidx]
    vh_uid = vuid_f[vh_fidx]
    vh_pos = np.concatenate([np.arange(h, dtype=np.int16) for h in vh])

    # Evaluate strictly on val Day 22 feeds (ts < 1790150000) using OTHER users' histories in val Day 24 (ts > 1790150000)!
    d22_cut = 1790150000
    d22_mask = vts < d22_cut
    d24_h_mask = vh_ts > d22_cut
    d22_y = vy[d22_mask]
    d22_i = viid[d22_mask]
    d22_u = vuid[d22_mask]
    base_ctr = d22_y.mean()
    print(f"  Val Day 22 rows={d22_mask.sum():,}, base CTR={base_ctr:.5f}")

    # For speed, mark items appearing in Day 24 OTHER-user histories (excluding same user_id > 0)
    # Build dict item -> set of (uid, et, es, hpos) for Day 24 histories that intersect Day 22 items
    u_d22 = np.unique(d22_i)
    h24_i = vhiid[d24_h_mask]; h24_u = vh_uid[d24_h_mask]; h24_et = vhet[d24_h_mask]; h24_es = vhes[d24_h_mask]; h24_p = vh_pos[d24_h_mask]
    pos_h = np.searchsorted(u_d22, h24_i)
    in_d22 = (pos_h < len(u_d22)) & (u_d22[np.minimum(pos_h, len(u_d22)-1)] == h24_i)
    print(f"  Day 24 history events matching Day 22 candidate items: {in_d22.sum():,}")
    # Filter to matching events
    mi = h24_i[in_d22]; mu = h24_u[in_d22]; met = h24_et[in_d22]; mes = h24_es[in_d22]; mp = h24_p[in_d22]
    # Also check same-user exclusion!
    # Map Day 22 item -> row indices in d22
    # Simpler: count per (item) excluding exact same user (very few same-user collisions across days: only 25 users!)
    same_u_set = set(np.intersect1d(vuid_f[vts_f < d22_cut], vuid_f[vts_f > d22_cut]).tolist()) - {0}
    clean_d22 = np.array([int(u) not in same_u_set for u in d22_u], dtype=bool)
    c_i = d22_i[clean_d22]; c_y = d22_y[clean_d22]
    print(f"  Clean (strictly different-user) Day 22 rows={len(c_y):,}, base CTR={c_y.mean():.5f}")

    for desc, flt in [
        ("ANY Day24 other-user hist", np.ones(len(mi), dtype=bool)),
        ("et==1 (view), es==1 (main feed)", (met == 1) & (mes == 1)),
        ("et==1 (view), es==2 (search)", (met == 1) & (mes == 2)),
        ("et==1 (view), es==4 (similar)", (met == 1) & (mes == 4)),
        ("et==2/3 (contact)", (met == 2) | (met == 3)),
        ("et==4 (fav)", met == 4),
        ("et==5/6/8/9 (order/delivery)", np.isin(met, [5, 6, 8, 9])),
        ("hpos < 20 (very recent on Day24)", mp < 20),
        ("hpos 20..100", (mp >= 20) & (mp < 100)),
        ("hpos >= 100 (older -> closer to Day22!)", mp >= 100),
        ("et==1 & es==1 & hpos>=50", (met == 1) & (mes == 1) & (mp >= 50)),
        ("et==1 & es==1 & hpos<20", (met == 1) & (mes == 1) & (mp < 20)),
    ]:
        s_items = np.unique(mi[flt])
        hit = np.isin(c_i, s_items)
        if hit.sum() > 50:
            ctr_h = c_y[hit].mean()
            ctr_0 = c_y[~hit].mean()
            print(f"    {desc:42s}: cov={100*hit.mean():5.2f}% (n={hit.sum():6d}) | CTR={ctr_h:.5f} vs {ctr_0:.5f} (lift={ctr_h/ctr_0:.3f}x)")

    # Check SAME-SPLIT coverage on TEST PUBLIC (Sep 26-27 noon) of FUTURE TEST OTHER-USER HISTORIES!
    thiid = np.load(NN / "test/history__item_id.npy").astype(np.int32)
    thet = np.load(NN / "test/history__event_type.npy").astype(np.int8)
    thes = np.load(NN / "test/history__event_source.npy").astype(np.int8)
    th_fidx = np.repeat(np.arange(len(th), dtype=np.int32), th)
    th_ts = tts_f[th_fidx]
    pub_cut = int(np.quantile(tts_f, 0.30))
    pub_i = tiid[tts <= pub_cut]
    fut_h_i = thiid[th_ts > pub_cut]
    fut_h_es = thes[th_ts > pub_cut]
    fut_h_et = thet[th_ts > pub_cut]
    all_h_i = thiid
    cov_fut_any = np.isin(pub_i, np.unique(fut_h_i)).mean()
    cov_fut_es1 = np.isin(pub_i, np.unique(fut_h_i[(fut_h_et == 1) & (fut_h_es == 1)])).mean()
    cov_fut_tx = np.isin(pub_i, np.unique(fut_h_i[fut_h_et >= 2])).mean()
    cov_all_h = np.isin(pub_i, np.unique(all_h_i)).mean()
    print(f"\n  [TEST PUBLIC COVERAGE] rows={len(pub_i):,}:")
    print(f"    in ANY test history:                {100*cov_all_h:.2f}%")
    print(f"    in FUTURE (>pub_cut) test history:  {100*cov_fut_any:.2f}% (et=1,es=1: {100*cov_fut_es1:.2f}%, et>=2: {100*cov_fut_tx:.2f}%)")

    # =========================================================================
    # PROBE 4: ITEM SURVIVAL / DEATH (DOES CLICK -> ITEM DISAPPEARS OR SURVIVES?)
    # =========================================================================
    print("\n================ PROBE 4: ITEM SURVIVAL / FUTURE APPEARANCE COUNT ON VAL ================", flush=True)
    # On Day 22, count how many times item appears in Day 24 feeds (as candidate)
    d24_cands = viid[~d22_mask]
    u24, c24 = np.unique(d24_cands, return_counts=True)
    p24 = np.searchsorted(u24, c_i)
    in24 = (p24 < len(u24)) & (u24[np.minimum(p24, len(u24)-1)] == c_i)
    cnt24 = np.where(in24, c24[np.minimum(p24, len(u24)-1)], 0)
    for lo, hi in [(0, 0), (1, 1), (2, 3), (4, 10), (11, 10000)]:
        m = (cnt24 >= lo) & (cnt24 <= hi)
        if m.sum() > 50:
            print(f"    Day24 cand count [{lo:2d},{hi:5d}]: n={m.sum():7d} ({100*m.mean():5.2f}%) | Day22 CTR={c_y[m].mean():.5f}")

    # =========================================================================
    # PROBE 5: f4 EXACT POSTING TIME BATCHES & f2 HIDDEN REGION CLUSTERS
    # =========================================================================
    print("\n================ PROBE 5: f2 EQUALITY CLUSTERS & f4 POSTING BATCHES ON VAL ================", flush=True)
    # Within each val feed, check how many unique f2 values exist, and whether home-region (mode f2) vs non-home predicts y!
    home_hits = []
    nonhome_hits = []
    f2_zero_hits = []
    n_uniq_f2 = []
    for f in range(len(vm)):
        s, e = int(voff[f]), int(voff[f+1])
        f2f = vf2[s:e]
        yf = vy[s:e]
        vals, cnts = np.unique(f2f, return_counts=True)
        n_uniq_f2.append(len(vals))
        nz = vals > 1e-6
        if nz.any():
            mode_val = vals[nz][np.argmax(cnts[nz])]
            is_home = np.abs(f2f - mode_val) < 1e-6
            is_zero = f2f <= 1e-6
            is_other = (~is_home) & (~is_zero)
            home_hits.append((yf[is_home].sum(), is_home.sum()))
            nonhome_hits.append((yf[is_other].sum(), is_other.sum()))
            f2_zero_hits.append((yf[is_zero].sum(), is_zero.sum()))
    hs, hn = np.sum([x[0] for x in home_hits]), np.sum([x[1] for x in home_hits])
    os_, on = np.sum([x[0] for x in nonhome_hits]), np.sum([x[1] for x in nonhome_hits])
    zs, zn = np.sum([x[0] for x in f2_zero_hits]), np.sum([x[1] for x in f2_zero_hits])
    print(f"  Mean unique f2 per feed: {np.mean(n_uniq_f2):.2f} (median {np.median(n_uniq_f2):.0f})")
    print(f"  f2==mode(nz) CTR: {hs/max(hn,1):.5f} (n={hn:,}) | f2 other nz CTR: {os_/max(on,1):.5f} (n={on:,}) | f2==0 CTR: {zs/max(zn,1):.5f} (n={zn:,})")

    # Check f1 within-(feed, cat) exact ties (sub-categories!)
    print(f"\nTotal time: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
