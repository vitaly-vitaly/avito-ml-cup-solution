#!/usr/bin/env python3
"""Signal Engine #15 Probe: Strictly-Causal User Historical Numeric Taste (f1..f5) Matching!

Hypothesis:
  Stage-1 neural models (MT*, NI*, DCN-v2, SIM-NDCG, SlatePair-v2) NEVER see the numeric
  attributes (f1, f2, f3, f4, f5) of the items in the user's history (history__item_id)!
  They only see history embeddings, category_id, event_type, event_source.
  Yet f1..f4 (e.g. price tier / item age / seller tier / quality score) are strongly item-static
  attributes! If a user historically clicks/transacts on items with specific f1..f4 levels
  (globally or within the same category), matching cand f1..f4 to user_hist f1..f4 is
  100% strictly causal (item f1..f4 built strictly from train!), 100% lag-proof for Private Day 25-29,
  and completely absent from ALL Stage-1 neural architectures!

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
    sd = g.std()
    return float(g.mean() / (sd / np.sqrt(len(g)) + 1e-12))


def main():
    t0 = time.time()
    # 1. Check item_id coverage and build strict-train item -> (f1..f4) lookup table!
    # We only need items that appear in val/test histories + val/test candidates.
    vh_iid = np.load(NN / "val/history__item_id.npy")
    vh_cat = np.load(NN / "val/history__category_id.npy")
    vh_et = np.load(NN / "val/history__event_type.npy")
    vh_len = np.load(NN / "val/h.npy").astype(np.int64)
    th_iid = np.load(NN / "test/history__item_id.npy")

    need_ids = np.unique(np.concatenate([vh_iid[vh_iid > 0], th_iid[th_iid > 0]]))
    need_ids.sort()
    print(f"[Probe#15] Unique val+test history item_ids: {len(need_ids):,} ({time.time()-t0:.1f}s)", flush=True)

    # Stream train item_id & f1..f5 in 20M-row chunks to compute exact mean f1..f4 per item_id (strictly from train!)
    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_f = [np.load(NN / f"train/f{k}.npy", mmap_mode="r") for k in (1, 2, 3, 4, 5)]
    n_need = len(need_ids)
    f_sum = np.zeros((n_need, 5), dtype=np.float64)
    f_cnt = np.zeros(n_need, dtype=np.int32)
    f_sq = np.zeros((n_need, 5), dtype=np.float64)
    N = len(tr_iid)
    chunk = 20_000_000
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        ids = np.asarray(tr_iid[s:e])
        pos = np.searchsorted(need_ids, ids)
        ok = (pos < n_need)
        ok_idx = np.flatnonzero(ok)
        pos_ok = pos[ok_idx]
        hit = need_ids[pos_ok] == ids[ok_idx]
        h_idx = ok_idx[hit]
        p_hit = pos_ok[hit]
        if len(h_idx) == 0:
            continue
        np.add.at(f_cnt, p_hit, 1)
        for k in range(5):
            vals = np.asarray(tr_f[k][s:e][h_idx], dtype=np.float64)
            np.add.at(f_sum[:, k], p_hit, vals)
            np.add.at(f_sq[:, k], p_hit, vals * vals)

    has = f_cnt > 0
    f_mean = np.zeros((n_need, 5), dtype=np.float32)
    f_mean[has] = (f_sum[has] / f_cnt[has, None]).astype(np.float32)
    # Measure within-item std (to check if f1..f5 are static item attributes!)
    multi = f_cnt >= 5
    var = np.maximum(0.0, f_sq[multi] / f_cnt[multi, None] - f_mean[multi].astype(np.float64) ** 2)
    print(f"[Probe#15] Train coverage of val+test history items: {has.mean()*100:.2f}% ({has.sum():,}/{n_need:,}) in {time.time()-t0:.1f}s", flush=True)
    for k in range(5):
        print(f"  f{k+1}: within-item mean std (cnt>=5) = {np.sqrt(var[:, k]).mean():.5f}, global std = {f_mean[has, k].std():.5f}", flush=True)

    # 2. Compute val history f1..f5 profiles per feed (all, click/tx, tx-only, recent-10, same-cat)!
    m_v = np.load(NN / "val/m.npy").astype(np.int64)
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    cat_v = np.load(NN / "val/category_id.npy")
    cand_f = np.stack([np.load(NN / f"val/f{k}.npy").astype(np.float32) for k in (1, 2, 3, 4, 5)], axis=1)
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0

    # No-future mask on val
    v_iid = np.load(NN / "val/item_id.npy")
    v_ts = np.repeat(np.load(NN / "val/timestamp.npy").astype(np.int64), m_v)
    ord_v = np.lexsort((v_ts, v_iid))
    sn = np.zeros(len(v_iid), dtype=bool)
    sn[:-1] = (v_iid[ord_v[:-1]] == v_iid[ord_v[1:]]) & ((v_ts[ord_v[1:]] - v_ts[ord_v[:-1]]) > 960)
    inv_v = np.empty_like(ord_v); inv_v[ord_v] = np.arange(len(ord_v))
    has_fut_r = sn[inv_v]
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    nofut_v = (np.add.reduceat(has_fut_r.astype(np.int32), co_v[:-1]) == 0)

    # Exact y_norm QSM residual on v060m1!
    m1 = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    st_v = co_v[:-1]
    mx = np.repeat(np.maximum.reduceat(m1, st_v), m_v)
    ex = np.exp(m1 - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st_v), m_v)
    ys = np.repeat(np.add.reduceat(y_v, st_v), m_v)
    yn = y_v / np.maximum(ys, 1.0)
    r = yn - p  # Exact QSM gradient wrt logit!

    # Lookup val history item_ids in need_ids
    pos_h = np.searchsorted(need_ids, vh_iid)
    pos_h_c = np.clip(pos_h, 0, n_need - 1)
    h_ok = (vh_iid > 0) & (need_ids[pos_h_c] == vh_iid) & has[pos_h_c]
    h_f = np.where(h_ok[:, None], f_mean[pos_h_c], 0.0)
    print(f"[Probe#15] Val history event coverage: {h_ok.mean()*100:.2f}% ({len(vh_iid):,} events)", flush=True)

    # Per-feed weighted averages of history f1..f5
    nF = len(m_v)
    ho = np.r_[0, np.cumsum(vh_len, dtype=np.int64)]
    # Recency weights within each feed (slot 0 = most recent in Avito nn format!)
    feed_of_h = np.repeat(np.arange(nF, dtype=np.int64), vh_len)
    slot_h = np.arange(len(vh_iid), dtype=np.int64) - ho[feed_of_h]
    w_all = h_ok.astype(np.float64)
    w_rec = w_all * np.exp(-slot_h / 12.0)
    w_tx = w_all * (vh_et > 1).astype(np.float64)
    w_ck = w_all * (vh_et >= 1).astype(np.float64)

    def feed_mean_f(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        den = np.bincount(feed_of_h, weights=w, minlength=nF)
        out = np.zeros((nF, 5), dtype=np.float32)
        ok_f = den > 0
        for k in range(5):
            num = np.bincount(feed_of_h, weights=w * h_f[:, k], minlength=nF)
            out[ok_f, k] = (num[ok_f] / den[ok_f]).astype(np.float32)
        return out, ok_f

    mu_all, ok_all = feed_mean_f(w_all)
    mu_rec, ok_rec = feed_mean_f(w_rec)
    mu_tx, ok_tx = feed_mean_f(w_tx)
    mu_ck, ok_ck = feed_mean_f(w_ck)

    # Also compute exact SAME-CATEGORY history mean f1..f5 per candidate!
    # Fast vectorized lookup per feed
    sc_mu = np.zeros((len(y_v), 5), dtype=np.float32)
    sc_ok = np.zeros(len(y_v), dtype=bool)
    for fi in range(nF):
        hs, he = ho[fi], ho[fi + 1]
        if hs == he:
            continue
        ok_i = h_ok[hs:he]
        if not ok_i.any():
            continue
        cs, ce = co_v[fi], co_v[fi + 1]
        hc = vh_cat[hs:he][ok_i]
        hf = h_f[hs:he][ok_i]
        cc = cat_v[cs:ce]
        for ucat in np.unique(cc):
            hm = hc == ucat
            if hm.any():
                cm = cc == ucat
                sc_mu[cs:ce][cm] = hf[hm].mean(axis=0)
                sc_ok[cs:ce][cm] = True

    print(f"[Probe#15] Feed coverage: all={ok_all.mean()*100:.1f}%, ck={ok_ck.mean()*100:.1f}%, tx={ok_tx.mean()*100:.1f}%, same-cat row={sc_ok.mean()*100:.1f}%", flush=True)
    print("\n=== Exact y_norm QSM Rao Probe ABOVE v060m1 (0.40346 LB) ===")
    print(f"{'Feature':34s} | {'z_ALL':>7s} {'z_LATE':>7s} {'z_~FUT':>7s} | {'fz_ALL':>7s} {'fz_LATE':>7s} {'fz_~FUT':>7s}")

    def report(name: str, x: np.ndarray):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        xfz = fz_np(x, m_v)
        print(
            f"{name:34s} | {qsm_rao_z(x, r, m_v, all_v):+7.2f} {qsm_rao_z(x, r, m_v, late_v):+7.2f} {qsm_rao_z(x, r, m_v, nofut_v):+7.2f} | "
            f"{qsm_rao_z(xfz, r, m_v, all_v):+7.2f} {qsm_rao_z(xfz, r, m_v, late_v):+7.2f} {qsm_rao_z(xfz, r, m_v, nofut_v):+7.2f}",
            flush=True,
        )

    for k in range(5):
        fk = cand_f[:, k]
        # All history
        m_a = np.repeat(mu_all[:, k], m_v); o_a = np.repeat(ok_all, m_v)
        report(f"f{k+1}_absdiff_all", np.where(o_a, np.abs(fk - m_a), 0.0))
        report(f"f{k+1}_diff_all", np.where(o_a, fk - m_a, 0.0))
        # Recent-12 weighted
        m_r = np.repeat(mu_rec[:, k], m_v); o_r = np.repeat(ok_rec, m_v)
        report(f"f{k+1}_absdiff_rec12", np.where(o_r, np.abs(fk - m_r), 0.0))
        # TX only
        m_t = np.repeat(mu_tx[:, k], m_v); o_t = np.repeat(ok_tx, m_v)
        report(f"f{k+1}_absdiff_tx", np.where(o_t, np.abs(fk - m_t), 0.0))
        # Same-category
        report(f"f{k+1}_absdiff_samecat", np.where(sc_ok, np.abs(fk - sc_mu[:, k]), 0.0))
        report(f"f{k+1}_diff_samecat", np.where(sc_ok, fk - sc_mu[:, k], 0.0))

    print(f"[Probe#15] Done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
