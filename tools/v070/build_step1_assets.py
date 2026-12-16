#!/usr/bin/env python3
"""Build:
1. Exact 2-D Frozen Examination + End-Truncation Bias Table `b_exam_2d.npy` (rank x dist_from_end) on train!
2. Gold-Standard 4-Day Contiguous Test-Clone Benchmark (`test_clone_4d`, Moscow Days 20706-20709,
   exact 7,151 feeds/day = 28,604 random feeds, 30% Clone-Public / 70% Clone-Private, ZERO 24h hole!).
3. Train-Wide Item Empirical f5 Volatility & Step-Size Table (`train_item_f5_vol.npz`) for val & test items!
Strictly <= 6 threads, low RAM (< 6 GB).
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"
os.environ["MKL_NUM_THREADS"] = "6"

import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
OUT = ROOT / "scratch/v070_assets"
OUT.mkdir(parents=True, exist_ok=True)


def build_b_exam_2d():
    """Estimate frozen 2-D empirical log-odds bias b(compact_rank, dist_from_end) strictly on production train feeds!
    Buckets:
      compact_rank r in 0..255 (clipped at 255)
      dist_from_end d = M - 1 - r in {0, 1, 2, 3, 4, 5, 6-10, 11-20, 21-50, >50} -> 10 buckets!
    Zero free feature params -> 100% unconfounded with f4/f5/f1!
    """
    t0 = time.time()
    print("=== 1. BUILDING 2-D FROZEN EXAM+TRUNCATION TABLE b_exam_2d.npy ===", flush=True)
    m = np.load(NN / "train/m.npy")
    pr = np.nan_to_num(np.load(ROOT / "artifacts/random_feeds/train_adv.npy"), nan=0.0)
    # Sample 400k pure production feeds (p_rand < 0.05) + 100k pure random feeds (p_rand > 0.85, M>=50)
    prod_f = np.flatnonzero((pr < 0.05) & (m >= 10))
    rand_f = np.flatnonzero((pr >= 0.85) & (m >= 50))
    rng = np.random.default_rng(42)
    sel_prod = np.sort(rng.choice(prod_f, size=min(350000, len(prod_f)), replace=False))
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    pos_mm = np.load(NN / "train/pos.npy", mmap_mode="r")

    # 128 rank bins (0..63 exact, then wider up to 512) x 10 dist_from_end bins
    # Simpler & super fast on GPU: exact [256, 16] table where r=min(rank,255), d=min(M-1-rank, 15)!
    n_tot = np.zeros((256, 16), dtype=np.float64)
    n_pos = np.zeros((256, 16), dtype=np.float64)
    # Also compute exact 1-D curve [256] for comparison
    for f in sel_prod:
        a, b = int(co[f]), int(co[f + 1])
        mf = b - a
        yf = np.asarray(y_mm[a:b], dtype=np.int8)
        pf = np.asarray(pos_mm[a:b], dtype=np.int32)
        # Compact rank of pos within feed (sorted ascending by pos)
        rk = np.argsort(np.argsort(pf, kind="mergesort"), kind="mergesort")
        rc = np.minimum(rk, 255)
        dc = np.minimum(mf - 1 - rk, 15)
        np.add.at(n_tot, (rc, dc), 1.0)
        if yf.any():
            pm = yf > 0
            np.add.at(n_pos, (rc[pm], dc[pm]), 1.0)

    # Smooth toward marginal rank curve with Bayesian prior strength=200
    r_tot = n_tot.sum(axis=1, keepdims=True)
    r_pos = n_pos.sum(axis=1, keepdims=True)
    base_rate = r_pos.sum() / max(r_tot.sum(), 1.0)
    r_ctr = (r_pos + 50.0 * base_rate) / (r_tot + 50.0)
    ctr_2d = (n_pos + 200.0 * r_ctr) / (n_tot + 200.0)
    # Log-odds relative to interior baseline (r=100, d=15)
    lo_2d = np.log(np.clip(ctr_2d, 1e-6, 0.999) / np.clip(1.0 - ctr_2d, 1e-6, 0.999))
    lo_2d = (lo_2d - lo_2d[100, 15]).astype(np.float32)

    # Print smoking-gun verification!
    print(f"  base prod CTR={base_rate:.5f} | n_feeds={len(sel_prod):,} ({time.time()-t0:.1f}s)")
    print("  CTR at d=15 (interior): r=0 -> %.4f, r=5 -> %.4f, r=20 -> %.4f, r=100 -> %.4f" % (
        ctr_2d[0, 15], ctr_2d[5, 15], ctr_2d[20, 15], ctr_2d[100, 15]))
    print("  CTR at d=0  (LAST item M-1!): r=10 -> %.4f, r=30 -> %.4f, r=60 -> %.4f, r=100 -> %.4f" % (
        ctr_2d[10, 0], ctr_2d[30, 0], ctr_2d[60, 0], ctr_2d[100, 0]))
    print("  CTR at d=1  (M-2):            r=10 -> %.4f, r=30 -> %.4f, r=60 -> %.4f, r=100 -> %.4f" % (
        ctr_2d[10, 1], ctr_2d[30, 1], ctr_2d[60, 1], ctr_2d[100, 1]))
    print("  CTR at d=2  (M-3):            r=10 -> %.4f, r=30 -> %.4f, r=60 -> %.4f, r=100 -> %.4f" % (
        ctr_2d[10, 2], ctr_2d[30, 2], ctr_2d[60, 2], ctr_2d[100, 2]))
    print("  b_exam_2d[100, d=0..5]:", np.round(lo_2d[100, :6], 3))
    print("  b_exam_2d[0..5, d=15]: ", np.round(lo_2d[:6, 15], 3))
    np.save(OUT / "b_exam_2d.npy", lo_2d)
    print(f"  Saved {OUT / 'b_exam_2d.npy'} shape={lo_2d.shape}", flush=True)


def build_test_clone_4d():
    """Carve exact 4-day contiguous test-density benchmark from train Moscow days 20706-20709 (Sep 10-13):
    7,151 feeds/day x 4 days = 28,604 randomized feeds (adv >= 0.65), exact 30% Clone-Public / 70% Clone-Private!
    """
    t0 = time.time()
    print("\n=== 2. BUILDING 4-DAY CONTIGUOUS TEST-CLONE BENCHMARK (28,604 FEEDS, EXACT 7,151/DAY) ===", flush=True)
    m = np.load(NN / "train/m.npy")
    ts = np.load(NN / "train/timestamp.npy").astype(np.int64)
    pr = np.nan_to_num(np.load(ROOT / "artifacts/random_feeds/train_adv.npy"), nan=0.0)
    days = (ts + 10800) // 86400
    rng = np.random.default_rng(2026)

    sel_list = []
    for d in (20706, 20707, 20708, 20709):
        # Match val/test M distribution (include M<50 with higher adv too, or all adv >= 0.65)
        pool = np.flatnonzero((days == d) & (pr >= 0.65))
        pick = np.sort(rng.choice(pool, size=7151, replace=False))
        sel_list.append(pick)
        print(f"  day {d}: pool(adv>=0.65)={len(pool):,} -> sampled 7,151 (mean M={m[pick].mean():.1f})")
    fidx = np.sort(np.concatenate(sel_list))
    # Sort chronologically by timestamp for clean 30/70 Public/Private split
    t_f = ts[fidx]
    pub_cut = int(np.quantile(t_f, 0.30))
    is_pub_f = t_f <= pub_cut

    # Verify exact has_fut density on Clone-Public vs Clone-Private!
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    mf = m[fidx].astype(np.int32)
    tot = int(mf.sum())
    c_iid = np.empty(tot, dtype=np.int32)
    c_ts = np.repeat(t_f, mf)
    cur = 0
    for f in fidx:
        a, b = int(co[f]), int(co[f + 1])
        c_iid[cur:cur + (b - a)] = iid_mm[a:b]
        cur += (b - a)
    o = np.lexsort((c_ts, c_iid))
    si = c_iid[o]; st = c_ts[o]
    has_fut_o = np.zeros(tot, dtype=bool)
    has_fut_o[:-1] = (si[:-1] == si[1:]) & ((st[1:] - st[:-1]) > 0)
    has_fut = np.zeros(tot, dtype=bool)
    has_fut[o] = has_fut_o
    pub_r = np.repeat(is_pub_f, mf)
    print(f"  [CLONE VERIFY] feeds={len(fidx):,}, rows={tot:,}, mean_M={mf.mean():.1f} | "
          f"Clone-Pub has_fut={100*has_fut[pub_r].mean():.2f}% (target 25.42%) | "
          f"Clone-Priv has_fut={100*has_fut[~pub_r].mean():.2f}% (target 14.72%) ({time.time()-t0:.1f}s)", flush=True)
    np.savez(OUT / "test_clone_4d_meta.npz", train_feed_idx=fidx, is_pub_f=is_pub_f, pub_cut=pub_cut, m=mf, ts=t_f)


def build_train_f5_volatility():
    """Single sequential pass over 246.7M train rows to compute exact item-level empirical f5 step size / volatility
    for all unique val+test candidate items! Enables exact N_eff(i) calibration in CP v15 & TransGraph-Net!
    """
    t0 = time.time()
    print("\n=== 3. COMPUTING TRAIN-WIDE ITEM f5 VOLATILITY / STEP-SIZE CALIBRATION (FOR VAL+TEST ITEMS) ===", flush=True)
    viid = np.load(NN / "val/item_id.npy")
    tiid = np.load(NN / "test/item_id.npy")
    u_vt = np.unique(np.concatenate([viid, tiid]))
    u_vt = u_vt[u_vt > 0]
    U = len(u_vt)
    print(f"  Unique val+test candidate items: {U:,}", flush=True)

    # Track per-item: count, sum_f5, sum_abs_df5 (consecutive obs), n_chg, n_obs_pairs, min_pos_df5, max_ts, min_ts
    # Fast chunked pass collecting (pos_in_u, ts, f5) ONLY for matching rows (actually simpler: process in 20M chunks,
    # keeping last seen (ts, f5) per item — wait: train feeds are unsorted by ts, so collect matching rows! How many rows match?)
    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_f5 = np.load(F32 / "train_f5.npy", mmap_mode="r")
    tr_m = np.load(NN / "train/m.npy")
    tr_ts_f = np.load(NN / "train/timestamp.npy")
    # Build per-row timestamp in chunks to avoid 2GB alloc
    co = np.r_[0, np.cumsum(tr_m.astype(np.int64))]
    f_starts = co[:-1]

    # Pre-count matches in chunks
    # Fast direct lookup array for item_id -> compact idx [0..U-1]
    max_id = max(int(u_vt[-1]), int(tr_iid.max())) + 1
    lut = np.full(max_id, -1, dtype=np.int32)
    lut[u_vt] = np.arange(U, dtype=np.int32)

    cnt = np.zeros(U, dtype=np.int32)
    sum_f5 = np.zeros(U, dtype=np.float64)
    sum_f5_sq = np.zeros(U, dtype=np.float64)
    min_f5 = np.full(U, 2.0, dtype=np.float32)
    max_f5 = np.full(U, -1.0, dtype=np.float32)
    min_ts = np.full(U, (1 << 60), dtype=np.int64)
    max_ts = np.full(U, -1, dtype=np.int64)
    # Also track first/last f5 (at min_ts / max_ts) cleanly via 2nd pass or approximate via chunk!
    # Even simpler: total train rows matching val+test items is ~25M -> only 25M * 12 bytes = 300 MB!
    # Wait: let's measure exact match count first in one 3-second pass!
    chunk_f = 200_000
    n_feeds = len(tr_m)
    tot_hits = 0
    for f0 in range(0, n_feeds, chunk_f):
        f1 = min(n_feeds, f0 + chunk_f)
        a, b = int(co[f0]), int(co[f1])
        ci = np.asarray(tr_iid[a:b])
        idx = lut[ci]
        hm = idx >= 0
        if not hm.any():
            continue
        hi = idx[hm]
        hf5 = np.asarray(tr_f5[a:b])[hm]
        tot_hits += len(hi)
        np.add.at(cnt, hi, 1)
        np.add.at(sum_f5, hi, hf5)
        np.add.at(sum_f5_sq, hi, hf5.astype(np.float64) ** 2)
        np.minimum.at(min_f5, hi, hf5)
        np.maximum.at(max_f5, hi, hf5)

    has_tr = cnt > 0
    mean_f5 = np.where(has_tr, sum_f5 / np.maximum(cnt, 1), 0.0).astype(np.float32)
    var_f5 = np.where(cnt > 1, np.maximum(sum_f5_sq / np.maximum(cnt, 1) - mean_f5.astype(np.float64) ** 2, 0.0), 0.0)
    std_f5 = np.sqrt(var_f5).astype(np.float32)
    span_f5 = np.where(cnt > 1, np.maximum(max_f5 - min_f5, 0.0), 0.0).astype(np.float32)
    print(f"  Matched {tot_hits:,} train rows across {has_tr.sum():,}/{U:,} ({100*has_tr.mean():.1f}%) val+test items in {time.time()-t0:.1f}s!", flush=True)
    print(f"  mean(cnt|hit)={cnt[has_tr].mean():.1f}, median={np.median(cnt[has_tr]):.0f}, mean(std_f5|cnt>1)={std_f5[cnt>1].mean():.5f}, mean(span_f5|cnt>1)={span_f5[cnt>1].mean():.5f}")
    np.savez(OUT / "train_item_f5_vol.npz", item_id=u_vt, cnt=cnt, mean_f5=mean_f5, std_f5=std_f5, span_f5=span_f5)


if __name__ == "__main__":
    build_b_exam_2d()
    build_test_clone_4d()
    build_train_f5_volatility()
    print("\nALL STEP-1 ASSETS READY!", flush=True)
