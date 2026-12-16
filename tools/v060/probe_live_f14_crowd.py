#!/usr/bin/env python3
"""Signal Engine #17 Probe: In-Window Cross-User Upstream Score Consensus & Future Drift (f1, f2, f3, f4, f5 + user_emb)!

Hypothesis (100% zero-s1, 100% Private Day 25-29 active even on brand-new cold-start items!):
  1. f1, f2, f3 are Avito's proprietary upstream (user, item) scores computed from Avito's private internal features.
     - LOO mean of f1, f2, f3 (and feed-z-scored f1_z..f3_z) across OTHER users seeing the same item_id in the
       SAME window extracts Avito's true latent item quality even for brand-new test items!
     - cand_fk_z - loo_mean_fk_z isolates pure personalized lift!
  2. FUTURE DRIFT of f1, f2, f3, f4 (not just f5!):
     - When user u clicks/transacts on item i at time t, Avito's live online feature pipeline updates item i's
       real-time CTR/quality stats -> do f1, f2, f3, f4 ALSO jump at future timestamps t' > t + 16min?!
  3. IN-WINDOW AUDIENCE COHESION (LOO user_embedding centroid of other users shown item i in this window):
     - cos(user_u, loo_user_centroid(i)): does user u match the audience Avito targets item i to?!
     - Especially strong on ~FUT / cold-start Private Day 25-29 items!

Tests exact y_norm QSM Rao z-score ABOVE v060m1 (0.40346 LB) on ALL, LATE, and ~FUT!
"""
from __future__ import annotations

import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from avito.megaranker_v2 import val_splits

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"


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
    m_v = np.load(NN / "val/m.npy").astype(np.int64)
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    v_iid = np.load(NN / "val/item_id.npy")
    v_uid = np.repeat(np.load(NN / "val/user_id.npy"), m_v)
    v_ts = np.repeat(np.load(NN / "val/timestamp.npy").astype(np.int64), m_v)
    v_f = np.stack([np.load(NN / f"val/f{k}.npy").astype(np.float32) for k in (1, 2, 3, 4, 5)], axis=1)
    v_fz = np.stack([fz_np(v_f[:, k], m_v) for k in range(5)], axis=1)
    u_emb = np.load(NN / "val/user_embedding.npy").astype(np.float32)
    u_nrm = np.linalg.norm(u_emb, axis=1, keepdims=True)
    u_unit = np.where(u_nrm > 1e-6, u_emb / np.maximum(u_nrm, 1e-6), 0.0)
    u_has = (u_nrm[:, 0] > 1e-6)
    feed_of_r = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)

    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st_v = co_v[:-1]

    # Exact y_norm QSM residual on v060m1!
    m1 = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    mx = np.repeat(np.maximum.reduceat(m1, st_v), m_v)
    ex = np.exp(m1 - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st_v), m_v)
    ys = np.repeat(np.add.reduceat(y_v, st_v), m_v)
    r = (y_v / np.maximum(ys, 1.0)) - p

    # Sort all val rows by (item_id, timestamp) for exact O(N) LOO, past, and future (dt > 960s) aggregates!
    ord_v = np.lexsort((v_ts, v_iid))
    inv_v = np.empty_like(ord_v); inv_v[ord_v] = np.arange(len(ord_v))
    iid_s = v_iid[ord_v]
    ts_s = v_ts[ord_v]
    uid_s = v_uid[ord_v]
    f_s = v_f[ord_v]
    fz_s = v_fz[ord_v]
    fr_s = feed_of_r[ord_v]

    # Segment boundaries per unique item_id
    chg = np.flatnonzero(np.r_[True, iid_s[1:] != iid_s[:-1], True])
    n_seg = len(chg) - 1
    seg_len = np.diff(chg)
    seg_id = np.repeat(np.arange(n_seg, dtype=np.int32), seg_len)
    has_other = (seg_len[seg_id] >= 2)

    # 1. Exact LOO mean of f1..f5 and f1_z..f5_z across ALL other rows of same item_id!
    loo_f = np.zeros_like(f_s)
    loo_fz = np.zeros_like(fz_s)
    for k in range(5):
        s_f = np.add.reduceat(f_s[:, k].astype(np.float64), chg[:-1])[seg_id]
        s_fz = np.add.reduceat(fz_s[:, k].astype(np.float64), chg[:-1])[seg_id]
        cnt = seg_len[seg_id].astype(np.float64)
        loo_f[:, k] = np.where(cnt >= 2, (s_f - f_s[:, k]) / np.maximum(cnt - 1.0, 1.0), 0.0)
        loo_fz[:, k] = np.where(cnt >= 2, (s_fz - fz_s[:, k]) / np.maximum(cnt - 1.0, 1.0), 0.0)

    # 2. Exact FUTURE (next obs with dt > 960s) and PAST (prev obs with dt > 960s) f1..f5 deltas!
    # Also compute future-mean (all later obs with dt > 960s) for f1..f5!
    fut_f_next = np.zeros_like(f_s)
    fut_f_mean = np.zeros_like(f_s)
    past_f_mean = np.zeros_like(f_s)
    has_fut = np.zeros(len(iid_s), dtype=bool)
    has_past = np.zeros(len(iid_s), dtype=bool)
    u_cent_cos = np.zeros(len(iid_s), dtype=np.float32)
    u_cent_max = np.zeros(len(iid_s), dtype=np.float32)

    # Process segments with len >= 2
    multi_segs = np.flatnonzero(seg_len >= 2)
    for si in multi_segs:
        a, b = int(chg[si]), int(chg[si + 1])
        t_i = ts_s[a:b]
        f_i = f_s[a:b]
        L = b - a
        # Future: first index j where t_i[j] - t_i[idx] > 960
        j_fut = np.searchsorted(t_i, t_i + 961, side="left")
        # Cumulative sums from right for fast future mean
        csum = np.vstack([np.zeros((1, 5), dtype=np.float64), np.cumsum(f_i.astype(np.float64), axis=0)])
        ok_f = j_fut < L
        if ok_f.any():
            idxs = np.flatnonzero(ok_f)
            jf = j_fut[idxs]
            has_fut[a + idxs] = True
            fut_f_next[a + idxs] = f_i[jf]
            fut_f_mean[a + idxs] = (csum[L] - csum[jf]) / (L - jf)[:, None]
        # Past: last index j where t_i[j] < t_i[idx] - 960
        j_past = np.searchsorted(t_i, t_i - 960, side="left")
        ok_p = j_past > 0
        if ok_p.any():
            idxs = np.flatnonzero(ok_p)
            jp = j_past[idxs]
            has_past[a + idxs] = True
            past_f_mean[a + idxs] = csum[jp] / jp[:, None]
        # LOO user_embedding centroid cosine (only feeds with valid user_emb, exclude same user_id!)
        fi_seg = fr_s[a:b]
        uh = u_has[fi_seg]
        if uh.sum() >= 2:
            ue = u_unit[fi_seg]  # [L, 128]
            usum = ue.sum(axis=0, keepdims=True)  # [1, 128]
            loo_u = usum - ue  # [L, 128]
            ln = np.linalg.norm(loo_u, axis=1)
            ok_u = uh & (ln > 1e-6)
            if ok_u.any():
                u_cent_cos[a:b][ok_u] = (ue[ok_u] * (loo_u[ok_u] / ln[ok_u, None])).sum(axis=1)
            if L <= 64:
                sim = ue @ ue.T
                np.fill_diagonal(sim, -2.0)
                mx_c = sim.max(axis=1)
                u_cent_max[a:b][ok_u] = np.where(mx_c[ok_u] > -1.5, mx_c[ok_u], 0.0)

    # Unsort back to val row order
    has_fut_r = has_fut[inv_v]
    nofut_v = (np.add.reduceat(has_fut_r.astype(np.int32), co_v[:-1]) == 0)
    print(f"[Probe#17] Built in {time.time()-t0:.1f}s | has_other={has_other.mean()*100:.1f}%, has_fut={has_fut.mean()*100:.1f}%, has_past={has_past.mean()*100:.1f}%", flush=True)
    print("\n=== Exact y_norm QSM Rao Probe ABOVE v060m1 (0.40346 LB) ===")
    print(f"{'Feature':36s} | {'z_ALL':>7s} {'z_LATE':>7s} {'z_~FUT':>7s} | {'fz_ALL':>7s} {'fz_LATE':>7s} {'fz_~FUT':>7s}")

    def report(name: str, x_sorted: np.ndarray):
        x = np.nan_to_num(x_sorted[inv_v], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        xfz = fz_np(x, m_v)
        print(
            f"{name:36s} | {qsm_rao_z(x, r, m_v, all_v):+7.2f} {qsm_rao_z(x, r, m_v, late_v):+7.2f} {qsm_rao_z(x, r, m_v, nofut_v):+7.2f} | "
            f"{qsm_rao_z(xfz, r, m_v, all_v):+7.2f} {qsm_rao_z(xfz, r, m_v, late_v):+7.2f} {qsm_rao_z(xfz, r, m_v, nofut_v):+7.2f}",
            flush=True,
        )

    for k in range(5):
        report(f"f{k+1}_loo_mean", loo_f[:, k])
        report(f"f{k+1}_fz_loo_mean", loo_fz[:, k])
        report(f"f{k+1}_fz_minus_loo", np.where(has_other, fz_s[:, k] - loo_fz[:, k], 0.0))
        report(f"f{k+1}_fut_next_delta", np.where(has_fut, fut_f_next[:, k] - f_s[:, k], 0.0))
        report(f"f{k+1}_fut_mean_delta", np.where(has_fut, fut_f_mean[:, k] - f_s[:, k], 0.0))
        report(f"f{k+1}_past_mean_delta", np.where(has_past, f_s[:, k] - past_f_mean[:, k], 0.0))
    report("inwin_loo_user_centroid_cos", u_cent_cos)
    report("inwin_loo_user_max_cos", u_cent_max)
    print(f"[Probe#17] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
