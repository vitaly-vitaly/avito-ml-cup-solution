#!/usr/bin/env python3
"""Signal Engine #16 Probe: Strict-Train Item-Baseline f1..f5 Residuals & Attribute Velocity!

Discovery from Probe #15:
  - f1, f2, f3 vary strongly across users for the SAME item (within-item std ~ 0.21-0.23):
    they are Avito upstream (user, item) scores!
    -> cand_fk(u, i) - train_item_mean_fk(i) isolates PURE PERSONALIZATION LIFT above item baseline!
    -> train_item_mean_fk(i) is the item's crowd-averaged upstream relevance across all train users!
  - f4 (within-item std=0.021) and f5 (within-item std=0.052) are 96-99.4% static item attributes:
    -> cand_f4 - train_item_last_f4 detects EXACT attribute/price/promo changes since train!
    -> cand_f5 - train_item_last_f5 detects EXACT f5 popularity/quality momentum from train -> val/test!
    -> train_item_f5_slope (last - first in train) measures pre-window item velocity!

100% strictly causal (computed ONLY from train!), zero leakage!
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
    v_iid = np.load(NN / "val/item_id.npy")
    t_iid = np.load(NN / "test/item_id.npy")
    need_ids = np.unique(np.concatenate([v_iid, t_iid]))
    need_ids.sort()
    n_need = len(need_ids)
    print(f"[Probe#16] Unique val+test candidate item_ids: {n_need:,}", flush=True)

    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_y = np.load(NN / "train/target.npy", mmap_mode="r")
    tr_f = [np.load(NN / f"train/f{k}.npy", mmap_mode="r") for k in (1, 2, 3, 4, 5)]
    tr_m = np.load(NN / "train/m.npy").astype(np.int64)
    tr_ts_f = np.load(NN / "train/timestamp.npy").astype(np.int64)
    # Build chunk-level timestamps lazily via searchsorted on cand_offsets
    tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]

    f_sum = np.zeros((n_need, 5), dtype=np.float64)
    f_pos_sum = np.zeros((n_need, 5), dtype=np.float64)  # Mean f1..f5 specifically on CLICKED rows!
    f_cnt = np.zeros(n_need, dtype=np.int32)
    f_pos_cnt = np.zeros(n_need, dtype=np.int32)
    f_first_ts = np.full(n_need, np.iinfo(np.int64).max, dtype=np.int64)
    f_last_ts = np.full(n_need, -1, dtype=np.int64)
    f4_first = np.zeros(n_need, dtype=np.float32)
    f4_last = np.zeros(n_need, dtype=np.float32)
    f5_first = np.zeros(n_need, dtype=np.float32)
    f5_last = np.zeros(n_need, dtype=np.float32)

    N = len(tr_iid)
    chunk = 25_000_000
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        ids = np.asarray(tr_iid[s:e])
        pos = np.searchsorted(need_ids, ids)
        ok = pos < n_need
        ok_idx = np.flatnonzero(ok)
        pos_ok = pos[ok_idx]
        hit = need_ids[pos_ok] == ids[ok_idx]
        h_idx = ok_idx[hit]
        p_hit = pos_ok[hit]
        if len(h_idx) == 0:
            continue
        np.add.at(f_cnt, p_hit, 1)
        y_hit = np.asarray(tr_y[s:e][h_idx], dtype=np.float32) > 0
        p_pos = p_hit[y_hit]
        if len(p_pos):
            np.add.at(f_pos_cnt, p_pos, 1)
        # Approximate feed timestamp for matched rows
        f_idx = np.searchsorted(tr_co, s + h_idx, side="right") - 1
        ts_hit = tr_ts_f[f_idx]
        for k in range(5):
            vals = np.asarray(tr_f[k][s:e][h_idx], dtype=np.float64)
            np.add.at(f_sum[:, k], p_hit, vals)
            if len(p_pos):
                np.add.at(f_pos_sum[:, k], p_pos, vals[y_hit])
            if k == 3:
                f4_v = vals.astype(np.float32)
            elif k == 4:
                f5_v = vals.astype(np.float32)
        # Track earliest and latest f4, f5 per item (chunk order is chronological, but enforce exact ts!)
        # Sort by ts_hit ascending so last write wins for latest, reverse for earliest
        ord_ts = np.argsort(ts_hit, kind="mergesort")
        p_s, ts_s, f4_s, f5_s = p_hit[ord_ts], ts_hit[ord_ts], f4_v[ord_ts], f5_v[ord_ts]
        # Earliest
        upd_first = ts_s < f_first_ts[p_s]
        # To keep earliest among duplicates in chunk, iterate reverse so smallest ts writes last
        p_r, ts_r, f4_r, f5_r = p_s[::-1], ts_s[::-1], f4_s[::-1], f5_s[::-1]
        m_f = ts_r < f_first_ts[p_r]
        f_first_ts[p_r[m_f]] = ts_r[m_f]
        f4_first[p_r[m_f]] = f4_r[m_f]
        f5_first[p_r[m_f]] = f5_r[m_f]
        # Latest (ascending order so largest ts writes last)
        m_l = ts_s >= f_last_ts[p_s]
        f_last_ts[p_s[m_l]] = ts_s[m_l]
        f4_last[p_s[m_l]] = f4_s[m_l]
        f5_last[p_s[m_l]] = f5_s[m_l]

    has = f_cnt > 0
    has_pos = f_pos_cnt > 0
    f_mean = np.zeros((n_need, 5), dtype=np.float32)
    f_mean[has] = (f_sum[has] / f_cnt[has, None]).astype(np.float32)
    f_pos_mean = np.zeros((n_need, 5), dtype=np.float32)
    f_pos_mean[has_pos] = (f_pos_sum[has_pos] / f_pos_cnt[has_pos, None]).astype(np.float32)
    print(f"[Probe#16] Train scan done in {time.time()-t0:.1f}s | item cov={has.mean()*100:.2f}%, pos cov={has_pos.mean()*100:.2f}%", flush=True)

    # Map to val candidates
    m_v = np.load(NN / "val/m.npy").astype(np.int64)
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    v_ts_f = np.load(NN / "val/timestamp.npy").astype(np.int64)
    v_ts = np.repeat(v_ts_f, m_v)
    cand_f = np.stack([np.load(NN / f"val/f{k}.npy").astype(np.float32) for k in (1, 2, 3, 4, 5)], axis=1)
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0

    ord_v = np.lexsort((v_ts, v_iid))
    sn = np.zeros(len(v_iid), dtype=bool)
    sn[:-1] = (v_iid[ord_v[:-1]] == v_iid[ord_v[1:]]) & ((v_ts[ord_v[1:]] - v_ts[ord_v[:-1]]) > 960)
    inv_v = np.empty_like(ord_v); inv_v[ord_v] = np.arange(len(ord_v))
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    nofut_v = (np.add.reduceat(sn[inv_v].astype(np.int32), co_v[:-1]) == 0)

    # Exact y_norm QSM residual on v060m1!
    m1 = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    st_v = co_v[:-1]
    mx = np.repeat(np.maximum.reduceat(m1, st_v), m_v)
    ex = np.exp(m1 - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st_v), m_v)
    ys = np.repeat(np.add.reduceat(y_v, st_v), m_v)
    r = (y_v / np.maximum(ys, 1.0)) - p

    pv = np.searchsorted(need_ids, v_iid)
    ok_v = has[pv]
    ok_pv = has_pos[pv]
    cnt_v = f_cnt[pv].astype(np.float32)
    print(f"[Probe#16] Val row cov={ok_v.mean()*100:.2f}%, val pos-item cov={ok_pv.mean()*100:.2f}%", flush=True)
    # Check test row cov too (public vs private!)
    pt = np.searchsorted(need_ids, t_iid)
    m_t = np.load(NN / "test/m.npy").astype(np.int64)
    t_ts_f = np.load(NN / "test/timestamp.npy").astype(np.int64)
    t_days = (t_ts_f - t_ts_f.min()) // 86400
    pub_r = np.repeat(t_days <= 4, m_t)
    print(f"[Probe#16] Test row cov: PUB={has[pt][pub_r].mean()*100:.2f}%, PRIV={has[pt][~pub_r].mean()*100:.2f}%", flush=True)

    print("\n=== Exact y_norm QSM Rao Probe ABOVE v060m1 (0.40346 LB) ===")
    print(f"{'Feature':36s} | {'z_ALL':>7s} {'z_LATE':>7s} {'z_~FUT':>7s} | {'fz_ALL':>7s} {'fz_LATE':>7s} {'fz_~FUT':>7s}")

    def report(name: str, x: np.ndarray):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        xfz = fz_np(x, m_v)
        print(
            f"{name:36s} | {qsm_rao_z(x, r, m_v, all_v):+7.2f} {qsm_rao_z(x, r, m_v, late_v):+7.2f} {qsm_rao_z(x, r, m_v, nofut_v):+7.2f} | "
            f"{qsm_rao_z(xfz, r, m_v, all_v):+7.2f} {qsm_rao_z(xfz, r, m_v, late_v):+7.2f} {qsm_rao_z(xfz, r, m_v, nofut_v):+7.2f}",
            flush=True,
        )

    for k in range(5):
        mu_k = f_mean[pv, k]
        pmu_k = f_pos_mean[pv, k]
        fk = cand_f[:, k]
        report(f"f{k+1}_tr_item_mean", np.where(ok_v, mu_k, 0.0))
        report(f"f{k+1}_minus_tr_mean", np.where(ok_v, fk - mu_k, 0.0))
        report(f"f{k+1}_tr_pos_minus_all", np.where(ok_pv, pmu_k - mu_k, 0.0))
        report(f"f{k+1}_minus_tr_pos_mean", np.where(ok_pv, fk - pmu_k, 0.0))

    # Attribute velocity & freshness!
    report("f4_delta_since_tr_last", np.where(ok_v, cand_f[:, 3] - f4_last[pv], 0.0))
    report("f4_changed_flag", np.where(ok_v, (np.abs(cand_f[:, 3] - f4_last[pv]) > 0.01).astype(np.float32), 0.0))
    report("f4_tr_slope_last_minus_first", np.where(ok_v, f4_last[pv] - f4_first[pv], 0.0))
    report("f5_delta_since_tr_last", np.where(ok_v, cand_f[:, 4] - f5_last[pv], 0.0))
    report("f5_tr_slope_last_minus_first", np.where(ok_v, f5_last[pv] - f5_first[pv], 0.0))
    report("f5_delta_per_day", np.where(ok_v, (cand_f[:, 4] - f5_last[pv]) / np.maximum(1.0, (v_ts - f_last_ts[pv]) / 86400.0), 0.0))
    report("item_age_since_tr_first_log", np.where(ok_v, np.log1p(np.maximum(0.0, (v_ts - f_first_ts[pv]) / 3600.0)), 0.0))
    report("item_gap_since_tr_last_log", np.where(ok_v, np.log1p(np.maximum(0.0, (v_ts - f_last_ts[pv]) / 3600.0)), 0.0))
    report("item_tr_span_hours_log", np.where(ok_v, np.log1p(np.maximum(0.0, (f_last_ts[pv] - f_first_ts[pv]) / 3600.0)), 0.0))
    print(f"[Probe#16] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
