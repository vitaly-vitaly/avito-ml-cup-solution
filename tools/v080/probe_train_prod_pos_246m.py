#!/usr/bin/env python3
"""LOW-RAM (< 5 GiB) PROBE & FEATURE BUILDER:
Avito Internal Production-Ranker `pos` Statistics Across ALL 3,151,208 Train Feeds (246.7M Rows, Including ALL 2.25M Zero-Click Feeds!).

100% Train-Only -> ZERO Val/Test Leakage!
Directly reads out Avito's internal production ranker's opinion of every `item_id` (and `user_id`!)
across all 246,745,836 train impressions, then audits EVERY column's orthogonal z-score ABOVE LIVE 0.40386078!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"
FRESH.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from tools.make_sub_v043 import fc


def main():
    t0 = time.time()
    # Collect ONLY item_ids & user_ids appearing in val or test (~3-4M unique items -> tiny RAM!)
    vi = np.load(NN / "val/item_id.npy")
    ti = np.load(NN / "test/item_id.npy")
    need_i = np.unique(np.concatenate([vi, ti]))
    need_i = need_i[need_i > 0]
    n_i = len(need_i)

    vu = np.load(NN / "val/user_id.npy")
    tu = np.load(NN / "test/user_id.npy")
    need_u = np.unique(np.concatenate([vu, tu]))
    need_u = need_u[need_u > 0]
    n_u = len(need_u)
    print(f"[INIT] need_items={n_i:,} need_users={n_u:,} (max_i={need_i[-1]:,})", flush=True)

    # Accumulators strictly for need_i (12 x float64/float32 x ~2.5M = ~180 MB RAM!)
    i_cnt = np.zeros(n_i, dtype=np.int32)
    i_lpos = np.zeros(n_i, dtype=np.float64)
    i_lpos2 = np.zeros(n_i, dtype=np.float64)
    i_rpos = np.zeros(n_i, dtype=np.float64)
    i_top3 = np.zeros(n_i, dtype=np.int32)
    i_top10 = np.zeros(n_i, dtype=np.int32)
    i_minp = np.full(n_i, 32767, dtype=np.int16)
    i_gap = np.zeros(n_i, dtype=np.float64)
    i_l4_cnt = np.zeros(n_i, dtype=np.int32)
    i_l4_lpos = np.zeros(n_i, dtype=np.float64)
    i_e_cnt = np.zeros(n_i, dtype=np.int32)
    i_e_lpos = np.zeros(n_i, dtype=np.float64)
    # Also click-weighted pos vs all pos (position-excess CTR signal!)
    i_ycnt = np.zeros(n_i, dtype=np.int32)
    i_ylpos = np.zeros(n_i, dtype=np.float64)

    # User accumulators: user's typical click scroll depth in train!
    u_ycnt = np.zeros(n_u, dtype=np.int32)
    u_ylpos = np.zeros(n_u, dtype=np.float64)
    u_icnt = np.zeros(n_u, dtype=np.int32)
    u_mlen = np.zeros(n_u, dtype=np.float64)

    tr_m = np.load(NN / "train/m.npy").astype(np.int32)
    tr_ts = np.load(NN / "train/timestamp.npy").astype(np.int64)
    tr_uid = np.load(NN / "train/user_id.npy")
    tr_iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_pos_mm = np.load(NN / "train/pos.npy", mmap_mode="r")
    tr_y_mm = np.load(NN / "train/target.npy", mmap_mode="r")

    t_max = int(tr_ts.max())
    t_late = t_max - 4 * 86400
    t_early = t_max - 8 * 86400
    n_feeds = len(tr_m)
    co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]

    # Stream in chunks of 100,000 feeds (~7.8M rows -> < 600 MB working RAM!)
    F_CHUNK = 100_000
    g_lpos_sum = 0.0; g_rpos_sum = 0.0; g_top3_sum = 0; g_top10_sum = 0; g_rows = 0
    for fs in range(0, n_feeds, F_CHUNK):
        fe = min(n_feeds, fs + F_CHUNK)
        rs, re = int(co[fs]), int(co[fe])
        mc = tr_m[fs:fe]
        tsc = tr_ts[fs:fe]
        uidc = tr_uid[fs:fe]

        iid = np.array(tr_iid_mm[rs:re], dtype=np.int32)
        pos = np.array(tr_pos_mm[rs:re], dtype=np.int32)
        y = np.array(tr_y_mm[rs:re], dtype=np.int8)

        # Within-feed rank of pos (remember train rows are ordered by pos ascending, or compute feed-local max/idx!)
        # Actually check whether pos is already sorted per feed; compute local idx via cumsum!
        f_co = np.r_[0, np.cumsum(mc, dtype=np.int64)]
        row_f = np.repeat(np.arange(len(mc), dtype=np.int32), mc)
        idx_in_f = np.arange(len(iid), dtype=np.int32) - f_co[row_f].astype(np.int32)
        # Note: max_pos per feed (handles filtered gaps accurately!)
        f_maxp = np.maximum.reduceat(pos, f_co[:-1])
        rpos = pos.astype(np.float32) / np.maximum(f_maxp[row_f].astype(np.float32), 1.0)
        lpos = np.log1p(np.maximum(pos, 0).astype(np.float32))
        gap = np.maximum(pos - idx_in_f, 0).astype(np.float32)

        g_lpos_sum += float(lpos.sum())
        g_rpos_sum += float(rpos.sum())
        g_top3_sum += int((pos < 3).sum())
        g_top10_sum += int((pos < 10).sum())
        g_rows += len(iid)

        # Fast binary search for need_i
        idx = np.searchsorted(need_i, iid)
        ok = (idx < n_i) & (need_i[np.minimum(idx, n_i - 1)] == iid)
        if ok.any():
            k = idx[ok]
            lp = lpos[ok].astype(np.float64)
            rp = rpos[ok].astype(np.float64)
            p_ok = pos[ok]
            g_ok = gap[ok].astype(np.float64)
            y_ok = y[ok]
            ts_ok = tsc[row_f[ok]]

            np.add.at(i_cnt, k, 1)
            np.add.at(i_lpos, k, lp)
            np.add.at(i_lpos2, k, lp * lp)
            np.add.at(i_rpos, k, rp)
            np.add.at(i_top3, k, (p_ok < 3).astype(np.int32))
            np.add.at(i_top10, k, (p_ok < 10).astype(np.int32))
            np.minimum.at(i_minp, k, np.minimum(p_ok, 32767).astype(np.int16))
            np.add.at(i_gap, k, g_ok)

            m_l4 = ts_ok >= t_late
            if m_l4.any():
                np.add.at(i_l4_cnt, k[m_l4], 1)
                np.add.at(i_l4_lpos, k[m_l4], lp[m_l4])
            m_e = ts_ok < t_early
            if m_e.any():
                np.add.at(i_e_cnt, k[m_e], 1)
                np.add.at(i_e_lpos, k[m_e], lp[m_e])
            m_y = y_ok > 0
            if m_y.any():
                np.add.at(i_ycnt, k[m_y], 1)
                np.add.at(i_ylpos, k[m_y], lp[m_y])

        # User click scroll depth
        uy_m = y > 0
        if uy_m.any():
            u_pos_ids = uidc[row_f[uy_m]]
            uidx = np.searchsorted(need_u, u_pos_ids)
            uok = (uidx < n_u) & (need_u[np.minimum(uidx, n_u - 1)] == u_pos_ids)
            if uok.any():
                uk = uidx[uok]
                np.add.at(u_ycnt, uk, 1)
                np.add.at(u_ylpos, uk, lpos[uy_m][uok].astype(np.float64))
        uf_idx = np.searchsorted(need_u, uidc)
        uf_ok = (uf_idx < n_u) & (need_u[np.minimum(uf_idx, n_u - 1)] == uidc)
        if uf_ok.any():
            np.add.at(u_icnt, uf_idx[uf_ok], 1)
            np.add.at(u_mlen, uf_idx[uf_ok], mc[uf_ok].astype(np.float64))

        if (fs // F_CHUNK) % 8 == 0 or fe == n_feeds:
            print(f"  [SCAN] feeds {fe:,}/{n_feeds:,} ({100*fe/n_feeds:.1f}%) in {time.time()-t0:.1f}s", flush=True)

    mu_lpos = g_lpos_sum / g_rows
    mu_rpos = g_rpos_sum / g_rows
    mu_top3 = g_top3_sum / g_rows
    mu_top10 = g_top10_sum / g_rows
    print(f"[GLOBAL TRAIN 246.7M] mu_lpos={mu_lpos:.4f} mu_rpos={mu_rpos:.4f} mu_top3={mu_top3:.4f} mu_top10={mu_top10:.4f}", flush=True)

    # Compute 12 clean per-item production-ranker features for need_i
    cnt = i_cnt.astype(np.float64)
    seen = cnt > 0
    # Prior weight m0=5 for Bayesian shrinkage
    f_lpos_sm = np.where(seen, (i_lpos + 5.0 * mu_lpos) / (cnt + 5.0) - mu_lpos, 0.0)
    f_lpos_raw = np.where(seen, i_lpos / np.maximum(cnt, 1.0) - mu_lpos, 0.0)
    f_rpos_sm = np.where(seen, (i_rpos + 5.0 * mu_rpos) / (cnt + 5.0) - mu_rpos, 0.0)
    f_top3_sm = np.where(seen, (i_top3 + 8.0 * mu_top3) / (cnt + 8.0) - mu_top3, 0.0)
    f_top10_sm = np.where(seen, (i_top10 + 8.0 * mu_top10) / (cnt + 8.0) - mu_top10, 0.0)
    f_minp = np.where(seen, np.log1p(np.maximum(i_minp.astype(np.float64), 0.0)) - mu_lpos, 0.0)
    var_lp = np.maximum(i_lpos2 / np.maximum(cnt, 1.0) - (i_lpos / np.maximum(cnt, 1.0)) ** 2, 0.0)
    f_stdp = np.where(cnt >= 2, np.sqrt(var_lp), 0.0)
    f_gap = np.where(seen, np.log1p(i_gap / np.maximum(cnt, 1.0)), 0.0)
    l4c = i_l4_cnt.astype(np.float64); ec = i_e_cnt.astype(np.float64)
    l4_mu = np.where(l4c > 0, (i_l4_lpos + 3.0 * mu_lpos) / (l4c + 3.0) - mu_lpos, f_lpos_sm)
    e_mu = np.where(ec > 0, (i_e_lpos + 3.0 * mu_lpos) / (ec + 3.0) - mu_lpos, f_lpos_sm)
    f_l4_lpos = np.where(l4c > 0, l4_mu, 0.0)
    f_trend = np.where((l4c > 0) & (ec > 0), l4_mu - e_mu, 0.0)
    yc = i_ycnt.astype(np.float64)
    f_ylpos_diff = np.where(yc > 0, (i_ylpos / np.maximum(yc, 1.0)) - (i_lpos / np.maximum(cnt, 1.0)), 0.0)
    # Log top-10 impression count (volume of high-prod-rank slots!)
    f_log_top10_cnt = np.log1p(i_top10.astype(np.float64))

    F_item = np.column_stack([
        f_lpos_sm, f_lpos_raw, f_rpos_sm, f_top3_sm, f_top10_sm,
        f_minp, f_stdp, f_gap, f_l4_lpos, f_trend, f_ylpos_diff, f_log_top10_cnt,
    ]).astype(np.float32)
    col_names = [
        "tr_pos_lpos_sm", "tr_pos_lpos_raw", "tr_pos_rpos_sm", "tr_pos_top3_sm", "tr_pos_top10_sm",
        "tr_pos_minp", "tr_pos_stdp", "tr_pos_gap_mean", "tr_pos_l4_lpos", "tr_pos_trend_l4me",
        "tr_pos_ylpos_diff", "tr_pos_log_top10_cnt",
    ]

    def map_split(split: str) -> np.ndarray:
        ii = np.load(NN / split / "item_id.npy")
        ix = np.searchsorted(need_i, ii)
        ok = (ix < n_i) & (need_i[np.minimum(ix, n_i - 1)] == ii)
        out = np.zeros((len(ii), F_item.shape[1]), dtype=np.float32)
        out[ok] = F_item[ix[ok]]
        return out

    Xv = map_split("val")
    Xt = map_split("test")
    np.save(FRESH / "val_tr_prod_pos12.npy", Xv)
    np.save(FRESH / "test_tr_prod_pos12.npy", Xt)

    # Audit STRICTLY ABOVE LIVE 0.40386078 (val_v080_gen11_gpu_fullval.npy)!
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    fr_t = (np.load(NN / "test/st_ic.npy") == 0)
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0

    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st_v = co_v[:-1]
    mx = np.repeat(np.maximum.reduceat(live_v, st_v), m_v)
    ex = np.exp(live_v - mx)
    p_live = ex / np.repeat(np.add.reduceat(ex, st_v), m_v)
    K_v = np.add.reduceat(y_v, st_v)
    ok_f = K_v > 0
    y_norm = np.where(np.repeat(ok_f, m_v), y_v / np.maximum(np.repeat(K_v, m_v), 1.0), 0.0)
    resid = np.where(np.repeat(ok_f, m_v), y_norm - p_live, 0.0)
    q0 = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql0 = float(qsm_loss_np(live_v, y_v, m_v, late_v))

    cov_v = (Xv[:, 0] != 0).mean() * 100.0
    cov_t = (Xt[:, 0] != 0).mean() * 100.0
    print(f"\n[SAVED] {FRESH}/{{val,test}}_tr_prod_pos12.npy | cov: val={cov_v:.1f}% test={cov_t:.1f}% (warm val={100*(~fr_v).mean():.1f}%, warm test={100*(~fr_t).mean():.1f}%)", flush=True)
    print("\n=== ORTHOGONAL SCORE TEST ABOVE LIVE 0.40386078 (STRICTLY WITHIN-(FEED, WARM/FRESH) Z-SCORED!) ===", flush=True)
    for j, cname in enumerate(col_names):
        xv = Xv[:, j].astype(np.float64)
        xt = Xt[:, j].astype(np.float64)
        # Feed-fresh z-score so ZERO warm/fresh mean shift!
        xz = np.zeros_like(xv)
        for f in range(len(m_v)):
            s, e = int(co_v[f]), int(co_v[f + 1])
            b = xv[s:e]; frf = fr_v[s:e]
            for grp in (frf, ~frf):
                if grp.sum() >= 2:
                    bg = b[grp]; sd = bg.std()
                    if sd > 1e-6:
                        xz[s:e][grp] = np.clip((bg - bg.mean()) / sd, -5.0, 5.0)
        # Per-feed score gradient g_f = sum_{i in f} resid_i * xz_i
        gf = np.add.reduceat(resid * xz, st_v)
        g_all = gf[ok_f]; g_la = gf[ok_f & late_v]
        z_all = g_all.mean() / max(g_all.std() / np.sqrt(len(g_all)), 1e-12)
        z_la = g_la.mean() / max(g_la.std() / np.sqrt(len(g_la)), 1e-12)
        # Direct 1D QSM step check (sign * 0.025)
        sgn = 1.0 if z_all >= 0 else -1.0
        q1 = float(qsm_loss_np(live_v + sgn * 0.025 * xz, y_v, m_v, all_v))
        ql1 = float(qsm_loss_np(live_v + sgn * 0.025 * xz, y_v, m_v, late_v))
        par_sd = 100.0 * xt[~fr_t].std() / max(xv[~fr_v].std(), 1e-8)
        print(f"  [{j:2d}] {cname:22s} | z_ALL={z_all:+6.2f}σ z_LATE={z_la:+6.2f}σ | dQ={q1-q0:+.5f} dQl={ql1-ql0:+.5f} | warm_sd_par={par_sd:5.1f}%", flush=True)


if __name__ == "__main__":
    main()
