#!/usr/bin/env python3
"""Lightweight 5-second Probe (2 threads!):
  1. Strictly Causal Recent-Past (2-7d) User-History Engagement Bridge:
       - For `val` (Sep 22-24): aggregates `train` final 3 days (Moscow days 20713-20715, Sep 17-19)
         user histories (granularity: all, fav, sim, feed, contact, order, unique_users) — ZERO leak!
       - For `test` (Sep 26-29): measures exact coverage from `val` user histories (Sep 18-24, strictly PAST!)!
  2. Live Behavioral-Centroid Twin-User CF (`cos(hrec_q, hrec_other)` using ALREADY-COMPUTED `emb_292k/{val,test}_hrec_emb.npy`!)
       - Checks Rao QSM z-score ABOVE `v060_solo_final` (`0.40357 LB`) on ALL, CLEAN75, LATE, and ~FUT!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
EMB = Path("/data/avito_v049_cpu/emb_292k")
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"

from avito.megaranker_v2 import val_splits


def fz_np(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    x64 = x.astype(np.float64)
    mu = np.repeat(np.add.reduceat(x64, st) / m, m)
    xc = x64 - mu
    sd = np.repeat(np.sqrt(np.add.reduceat(xc * xc, st) / m) + 1e-6, m)
    return (xc / sd).astype(np.float32)


def qsm_rao_z(x: np.ndarray, r: np.ndarray, m: np.ndarray, fmask: np.ndarray) -> float:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    g = np.add.reduceat(r * x.astype(np.float64), st)[fmask]
    return float(g.mean() / (g.std() / np.sqrt(len(g)) + 1e-12))


def main():
    t0 = time.time()
    vm = np.load(NN / "val/m.npy").astype(np.int64)
    vy = np.load(NN / "val/target.npy").astype(np.float64)
    viid = np.load(NN / "val/item_id.npy")
    tiid = np.load(NN / "test/item_id.npy")
    v_h = np.load(NN / "val/h.npy").astype(np.int64)
    v_hi = np.load(NN / "val/history__item_id.npy")
    v_het = np.load(NN / "val/history__event_type.npy")
    v_hes = np.load(NN / "val/history__event_source.npy")
    v_uid = np.load(NN / "val/user_id.npy")

    # 0. Check coverage of test items in strictly-PAST val user histories!
    vh_uniq = np.unique(v_hi[v_hi > 0])
    t_in_vh = np.isin(tiid, vh_uniq)
    t_stic = np.load(NN / "test/st_ic.npy")
    print(f"[Coverage: val_hist (Sep 18-24) -> test (Sep 26-29)] ALL={100*t_in_vh.mean():.2f}% | COLD(st_ic==0)={100*t_in_vh[t_stic==0].mean():.2f}%", flush=True)

    # 1. Exact QSM residual ABOVE v060_solo_final (0.40357 LB!)
    _, _, late_v = val_splits(str(NN))
    all_v = vm > 0
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    st_v = co_v[:-1]
    s3_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    mx = np.repeat(np.maximum.reduceat(s3_v, st_v), vm)
    ex = np.exp(s3_v - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st_v), vm)
    ys = np.repeat(np.add.reduceat(vy, st_v), vm)
    r = (vy / np.maximum(ys, 1.0)) - p

    lg_v = np.load(ASSETS / "transgraph_v1/val_lgv3_48.npy", mmap_mode="r")
    has_fut_r = (lg_v[:, 44] > 0.5) | (lg_v[:, 45] > 0.5)
    nofut_v = (np.add.reduceat(has_fut_r.astype(np.int32), st_v) == 0)

    # CLEAN75 mask
    t_hi = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(t_hi[t_hi > 0]))
    thlk_f = np.array([(in_th[co_v[i]:co_v[i + 1]] & (vy[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])
    cln_v = ~thlk_f

    # 2. Strictly Causal Recent-Train (last 3 days: Moscow day >= 20713) User-History Engagement -> VAL!
    tr_ts = np.load(NN / "train/timestamp.npy").astype(np.int64)
    tr_days = (tr_ts + 10800) // 86400
    tr_h = np.load(NN / "train/h.npy").astype(np.int64)
    tr_ho = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]
    recent_f = np.flatnonzero(tr_days >= 20713)
    h_start = int(tr_ho[recent_f[0]])
    h_end = int(tr_ho[recent_f[-1] + 1])
    # Verify contiguous (train is roughly sorted; slice only recent_f cleanly via last 15% if non-contiguous)
    tr_hi_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    tr_het_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    tr_hes_mm = np.load(NN / "train/history__event_source.npy", mmap_mode="r")

    need = np.unique(viid)
    need.sort()
    n_need = len(need)
    cnt_all = np.zeros(n_need, dtype=np.float32)
    cnt_fav = np.zeros(n_need, dtype=np.float32)
    cnt_sim = np.zeros(n_need, dtype=np.float32)
    cnt_feed = np.zeros(n_need, dtype=np.float32)
    cnt_cnt = np.zeros(n_need, dtype=np.float32)
    cnt_ord = np.zeros(n_need, dtype=np.float32)

    # Sample up to 350,000 recent train feeds (contiguous chunks) for fast exact 2-thread scan
    # Build boolean mask over feeds or scan recent_f in slices
    # Check if recent_f is contiguous
    is_contig = (recent_f[-1] - recent_f[0] + 1) == len(recent_f)
    print(f"[Recent train >=20713] n_feeds={len(recent_f):,} contig={is_contig}", flush=True)
    # Process in blocks of 50k feeds
    for s0 in range(0, len(recent_f), 50000):
        bf = recent_f[s0:s0 + 50000]
        # Gather history rows
        a_l = tr_ho[bf]; b_l = tr_ho[bf + 1]
        if is_contig:
            ha, hb = int(a_l[0]), int(b_l[-1])
            hi = np.asarray(tr_hi_mm[ha:hb])
            het = np.asarray(tr_het_mm[ha:hb])
            hes = np.asarray(tr_hes_mm[ha:hb])
        else:
            # Take every 3rd feed if fragmented to stay fast (<5s)
            idx = np.concatenate([np.arange(a, b, dtype=np.int64) for a, b in zip(a_l[::3], b_l[::3])])
            hi = np.asarray(tr_hi_mm[idx])
            het = np.asarray(tr_het_mm[idx])
            hes = np.asarray(tr_hes_mm[idx])
        pos = np.searchsorted(need, hi)
        ok = pos < n_need
        ok_i = np.flatnonzero(ok)
        p_ok = pos[ok_i]
        hit = need[p_ok] == hi[ok_i]
        h_i = ok_i[hit]; p_h = p_ok[hit]
        if len(p_h) == 0:
            continue
        np.add.at(cnt_all, p_h, 1.0)
        et_h = het[h_i]; es_h = hes[h_i]
        np.add.at(cnt_fav, p_h[et_h == 4], 1.0)
        np.add.at(cnt_sim, p_h[(et_h == 1) & (es_h == 4)], 1.0)
        np.add.at(cnt_feed, p_h[(et_h == 1) & (es_h == 1)], 1.0)
        np.add.at(cnt_cnt, p_h[(et_h == 2) | (et_h == 3)], 1.0)
        np.add.at(cnt_ord, p_h[(et_h == 5) | (et_h == 6) | (et_h == 8) | (et_h == 9)], 1.0)

    v_pos = np.searchsorted(need, viid)
    v_stic = np.load(NN / "val/st_ic.npy")
    print(f"[Recent train_hist -> val] ALL cov={100*(cnt_all[v_pos]>0).mean():.2f}% | COLD(st_ic==0) cov={100*(cnt_all[v_pos[v_stic==0]]>0).mean():.2f}% ({time.time()-t0:.1f}s)", flush=True)

    # 3. In-Window Behavioral-Centroid Twin-User CF (`cos(hrec_q, hrec_other)` over val histories!)
    hrec = np.load(EMB / "val_hrec_emb.npy").astype(np.float32)
    hrec_n = np.linalg.norm(hrec, axis=1, keepdims=True)
    hrec_u = np.where(hrec_n > 1e-6, hrec / np.maximum(hrec_n, 1e-6), 0.0)
    hlast = np.load(EMB / "val_hlast3_emb.npy").astype(np.float32)
    hlast_n = np.linalg.norm(hlast, axis=1, keepdims=True)
    hlast_u = np.where(hlast_n > 1e-6, hlast / np.maximum(hlast_n, 1e-6), 0.0)

    # Map val history events (item -> list of (feed_idx, user_id, et, es))
    v_ho = np.r_[0, np.cumsum(v_h, dtype=np.int64)]
    h_feed = np.repeat(np.arange(len(vm), dtype=np.int32), v_h)
    h_user = v_uid[h_feed]
    # Keep only items appearing in val candidates!
    in_vc = np.isin(v_hi, need)
    hi_k = v_hi[in_vc]; hf_k = h_feed[in_vc]; hu_k = h_user[in_vc]; het_k = v_het[in_vc]
    ord_h = np.argsort(hi_k, kind="mergesort")
    hi_s, hf_s, hu_s, het_s = hi_k[ord_h], hf_k[ord_h], hu_k[ord_h], het_k[ord_h]
    chg = np.flatnonzero(np.r_[True, hi_s[1:] != hi_s[:-1], True])
    u_hi = hi_s[chg[:-1]]

    twin_hrec_max = np.zeros(len(viid), dtype=np.float32)
    twin_hlast_max = np.zeros(len(viid), dtype=np.float32)
    twin_hrec_mean = np.zeros(len(viid), dtype=np.float32)
    cand_f = np.repeat(np.arange(len(vm), dtype=np.int32), vm)
    cand_u = v_uid[cand_f]

    # Lookup each candidate item in u_hi
    c_pos = np.searchsorted(u_hi, viid)
    c_ok = (c_pos < len(u_hi)) & (u_hi[np.minimum(c_pos, len(u_hi) - 1)] == viid)
    for idx_r in np.flatnonzero(c_ok):
        p0 = int(c_pos[idx_r])
        a, b = int(chg[p0]), int(chg[p0 + 1])
        qf = cand_f[idx_r]; qu = cand_u[idx_r]
        of = hf_s[a:b]; ou = hu_s[a:b]
        # Strictly LOUO!
        keep = (of != qf) & ((qu == 0) | (ou != qu))
        if not keep.any():
            continue
        of_k = of[keep]
        sr = hrec_u[of_k] @ hrec_u[qf]
        sl = hlast_u[of_k] @ hlast_u[qf]
        twin_hrec_max[idx_r] = float(sr.max())
        twin_hrec_mean[idx_r] = float(sr.mean())
        twin_hlast_max[idx_r] = float(sl.max())

    print(f"\n=== Exact QSM Rao Probe ABOVE v060_solo_final (0.40357 LB) ({time.time()-t0:.1f}s) ===")
    print(f"{'Feature':34s} | {'z_ALL':>7s} {'z_CLN75':>7s} {'z_LATE':>7s} {'z_~FUT':>7s} | {'fz_ALL':>7s} {'fz_CLN':>7s} {'fz_LA':>7s}")
    feats = [
        ("rec_tr_hist_log_all", np.log1p(cnt_all[v_pos])),
        ("rec_tr_hist_log_fav", np.log1p(cnt_fav[v_pos])),
        ("rec_tr_hist_log_sim", np.log1p(cnt_sim[v_pos])),
        ("rec_tr_hist_log_feed", np.log1p(cnt_feed[v_pos])),
        ("rec_tr_hist_log_cnt", np.log1p(cnt_cnt[v_pos])),
        ("rec_tr_hist_log_ord", np.log1p(cnt_ord[v_pos])),
        ("rec_tr_hist_fav_ratio", cnt_fav[v_pos] / (cnt_all[v_pos] + 2.0)),
        ("rec_tr_hist_ord_ratio", cnt_ord[v_pos] / (cnt_all[v_pos] + 2.0)),
        ("inwin_twin_hrec_max", twin_hrec_max),
        ("inwin_twin_hrec_mean", twin_hrec_mean),
        ("inwin_twin_hlast_max", twin_hlast_max),
    ]
    for nm, x in feats:
        xfz = fz_np(x, vm)
        print(
            f"{nm:34s} | {qsm_rao_z(x, r, vm, all_v):+7.2f} {qsm_rao_z(x, r, vm, cln_v):+7.2f} "
            f"{qsm_rao_z(x, r, vm, late_v):+7.2f} {qsm_rao_z(x, r, vm, nofut_v):+7.2f} | "
            f"{qsm_rao_z(xfz, r, vm, all_v):+7.2f} {qsm_rao_z(xfz, r, vm, cln_v):+7.2f} {qsm_rao_z(xfz, r, vm, late_v):+7.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
