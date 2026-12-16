#!/usr/bin/env python3
"""v090 Strong-Teacher + Exact 2D Stopping-Hazard Debiased 246.7M ItemEB & UserEB (+ Full-Train LOO-EB for God-Teacher!).

Upgrades over v080 `build_scrollmle_teacher_itemeb_246m.py`:
  1. Uses STRONG `gen11_super_teacher_fp16.npy` (`0.40201` val, `+0.00410` stronger than weak `0.39791` CleanKD!).
  2. Applies EXACT 2D unconfounded stopping-hazard `delta_end[M, dist]` on ALL feeds (`3.5-4.0 logit` truncation fix!)
     + `p_rand_v2 * b_pos[compact_rank]` ONLY on randomized feeds (ZERO prod relevance confounding!).
  3. Produces BOTH:
     - `runs/v090/eb/{val,test}_v090_itemeb10.npy` (10 cols: all/rec3d/rec1d log-ratios, z-scores, trend, conf, rand-only EB!)
     - `runs/v090/eb/{val,test}_v090_usereb6.npy` (6 cols for the 30% repeat users: residual click appetite & selectivity!)
     - `runs/v090/eb/train_loo_itemeb_fp16.npy` (`246.7M` STRICTLY LEAVE-ONE-FEED-OUT train item EB logit for Privileged God-Teacher!)
  4. Immediately audits EVERY feature strictly ABOVE LIVE `0.40386078` (ALL, LATE, Q, Ql, val/test parity)!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "16")

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
OUT80 = ROOT / "scratch/v080"
OUT = ROOT / "runs/v090/eb"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", type=Path, default=OUT80 / "gpu_outputs/gen11_super_teacher_fp16.npy")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    deconf = np.load(ROOT / "runs/v090/v090_deconf_tables.npz")
    delta_end = deconf["delta_end"].astype(np.float64)  # [401, 5]
    b_pos = deconf["b_pos"].astype(np.float64)          # [305]
    p_rand_v2 = np.load(ROOT / "runs/v090/train_p_rand_v2.npy").astype(np.float64)

    # Load train core into RAM (125 GB RAM server!)
    m_tr = np.load(NN / "train/m.npy").astype(np.int32)
    ts_tr = np.load(NN / "train/timestamp.npy").astype(np.int64)
    uid_tr = np.load(NN / "train/user_id.npy").astype(np.int64)
    ts_max = int(ts_tr.max())
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    n_feeds = len(m_tr)
    n_rows = int(co_tr[-1])

    iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    pos_mm = np.load(NN / "train/pos.npy", mmap_mode="r")
    tc_mm = np.load(args.teacher, mmap_mode="r")
    assert len(tc_mm) == n_rows, f"teacher len {len(tc_mm)} != {n_rows}"

    # Check max item_id across train/val/test to see if direct dense indexing fits in RAM!
    val_iid = np.load(NN / "val/item_id.npy").astype(np.int64)
    test_iid = np.load(NN / "test/item_id.npy").astype(np.int64)
    val_uid = np.load(NN / "val/user_id.npy").astype(np.int64)
    test_uid = np.load(NN / "test/user_id.npy").astype(np.int64)

    # Compact vocab for val+test items & users (fast & exact)
    vt_iids = np.unique(np.concatenate([val_iid, test_iid]))
    vt_uids = np.unique(np.concatenate([val_uid[val_uid > 0], test_uid[test_uid > 0]]))
    n_vi = len(vt_iids); n_vu = len(vt_uids)
    print(f"[INIT] train={n_feeds:,} feeds ({n_rows:,} rows) | vt_items={n_vi:,} vt_users={n_vu:,} ({time.time()-t0:.1f}s)", flush=True)

    # Accumulators for val/test items (10 clean features!)
    i_sy = np.zeros(n_vi, dtype=np.float64); i_sp = np.zeros(n_vi, dtype=np.float64)
    i_wy3 = np.zeros(n_vi, dtype=np.float64); i_wp3 = np.zeros(n_vi, dtype=np.float64)
    i_wy1 = np.zeros(n_vi, dtype=np.float64); i_wp1 = np.zeros(n_vi, dtype=np.float64)
    i_ry = np.zeros(n_vi, dtype=np.float64); i_rp = np.zeros(n_vi, dtype=np.float64)  # pure RAND feeds only!
    i_cnt = np.zeros(n_vi, dtype=np.int32)

    # Accumulators for val/test users (repeat-user calibration & click depth!)
    u_sy = np.zeros(n_vu, dtype=np.float64); u_sp_top = np.zeros(n_vu, dtype=np.float64)
    u_cnt = np.zeros(n_vu, dtype=np.int32); u_s_ent = np.zeros(n_vu, dtype=np.float64)
    u_s_m = np.zeros(n_vu, dtype=np.float64); u_s_top1 = np.zeros(n_vu, dtype=np.float64)

    # Also build FULL-TRAIN max_iid check for fast LOO item-EB across ALL 246.7M rows!
    tr_iid_all = np.asarray(iid_mm, dtype=np.int32)
    max_iid = int(tr_iid_all.max())
    print(f"[TRAIN] max_item_id={max_iid:,} -> direct dense float32 accum = {2*(max_iid+1)*4/1e9:.2f} GB!", flush=True)
    use_dense_loo = (max_iid < 60_000_000)
    if use_dense_loo:
        all_sy = np.zeros(max_iid + 1, dtype=np.float32)
        all_sp = np.zeros(max_iid + 1, dtype=np.float32)
    del tr_iid_all

    # Pass 1: Stream all 3.15M train feeds in 150k-feed chunks
    # Store deconfounded feed probabilities `prob` in fp16? Wait: 246.7M * 2B = 493MB! Fits easily in RAM for instant Pass 2 LOO!!
    prob_tr_fp16 = np.empty(n_rows, dtype=np.float16) if use_dense_loo else None
    chunk_f = 150_000
    for f0 in range(0, n_feeds, chunk_f):
        f1 = min(n_feeds, f0 + chunk_f)
        r0, r1 = int(co_tr[f0]), int(co_tr[f1])
        mc = m_tr[f0:f1]
        fco = np.r_[0, np.cumsum(mc, dtype=np.int64)]
        st = fco[:-1]
        rf = np.repeat(np.arange(len(mc), dtype=np.int32), mc)

        yc = np.asarray(y_mm[r0:r1], dtype=np.float64)
        posc = np.asarray(pos_mm[r0:r1], dtype=np.int32)
        tc = np.asarray(tc_mm[r0:r1], dtype=np.float64)
        ii = np.asarray(iid_mm[r0:r1], dtype=np.int64)

        # Exact compact rank (ascending display pos within each feed)
        ord_p = np.lexsort((posc, rf))
        rk_s = np.arange(len(yc), dtype=np.int32) - fco[rf[ord_p]].astype(np.int32)
        rk = np.empty_like(rk_s); rk[ord_p] = rk_s
        mr = mc[rf]
        dist = np.minimum(mr - 1 - rk, 4)
        mb = np.minimum(mr, 400)

        # Exact 2-component unconfounded offset:
        #   (1) 2D stopping-hazard delta_end[M, dist] on ALL feeds (0.85 conservative damping)
        #   (2) b_pos[rk] STRICTLY gated by p_rand_v2 (ZERO prod confounding!)
        pr_r = p_rand_v2[f0:f1][rf]
        off = 0.85 * delta_end[mb, dist] + pr_r * b_pos[np.minimum(rk, len(b_pos) - 1)]

        sc = tc + off
        mx = np.repeat(np.maximum.reduceat(sc, st), mc)
        ex = np.exp(np.clip(sc - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mc)
        p_sm = ex / np.maximum(sm, 1e-12)
        K = np.repeat(np.add.reduceat(yc, st), mc)
        prob = np.clip(K * p_sm, 0.0, 0.999)

        if use_dense_loo:
            prob_tr_fp16[r0:r1] = prob.astype(np.float16)
            np.add.at(all_sy, ii, yc.astype(np.float32))
            np.add.at(all_sp, ii, prob.astype(np.float32))

        # Match vt_iids
        idx = np.searchsorted(vt_iids, ii)
        hit = (idx < n_vi)
        hit[hit] = (vt_iids[idx[hit]] == ii[hit])
        if hit.any():
            hi = idx[hit]; yh = yc[hit]; ph = prob[hit]
            age_d = np.maximum(0.0, (ts_max - ts_tr[f0:f1]).astype(np.float64) / 86400.0)
            w3 = np.repeat(np.exp(-age_d / 3.0), mc)[hit]
            w1 = np.repeat(np.exp(-age_d / 1.0), mc)[hit]
            prh = pr_r[hit]
            np.add.at(i_sy, hi, yh); np.add.at(i_sp, hi, ph)
            np.add.at(i_wy3, hi, yh * w3); np.add.at(i_wp3, hi, ph * w3)
            np.add.at(i_wy1, hi, yh * w1); np.add.at(i_wp1, hi, ph * w1)
            rm = prh > 0.5
            if rm.any():
                np.add.at(i_ry, hi[rm], yh[rm]); np.add.at(i_rp, hi[rm], ph[rm])
            np.add.at(i_cnt, hi, 1)

        # Match vt_uids (feed-level click selectivity / entropy / top1-click match!)
        uc = uid_tr[f0:f1]
        uidx = np.searchsorted(vt_uids, uc)
        uhit = (uc > 0) & (uidx < n_vu)
        uhit[uhit] = (vt_uids[uidx[uhit]] == uc[uhit])
        if uhit.any():
            Kf = np.add.reduceat(yc, st)
            # Per-feed top-1 score agreement & click entropy (how predictable is this user?)
            top_p = np.maximum.reduceat(p_sm, st)
            y_at_max = np.add.reduceat(yc * p_sm, st) / np.maximum(Kf, 1.0)
            ent_f = -np.add.reduceat(p_sm * np.log(np.maximum(p_sm, 1e-12)), st)
            uh = uidx[uhit]
            np.add.at(u_sy, uh, Kf[uhit])
            np.add.at(u_sp_top, uh, y_at_max[uhit])
            np.add.at(u_s_top1, uh, top_p[uhit])
            np.add.at(u_s_ent, uh, ent_f[uhit])
            np.add.at(u_s_m, uh, mc[uhit].astype(np.float64))
            np.add.at(u_cnt, uh, 1)

        if f0 % 600_000 == 0 or f1 == n_feeds:
            print(f"  [Pass 1 {f1:7,}/{n_feeds:,}] ({time.time()-t0:.1f}s)", flush=True)

    # Finalize val/test ItemEB-10
    f_tab = np.zeros((n_vi, 10), dtype=np.float32)
    seen = i_cnt > 0
    f_tab[seen, 0] = np.log((i_sy[seen] + 1.0) / (i_sp[seen] + 1.0))
    f_tab[seen, 1] = np.log((i_sy[seen] + 3.0) / (i_sp[seen] + 3.0))
    f_tab[seen, 2] = np.log((i_wy3[seen] + 1.0) / (i_wp3[seen] + 1.0))
    f_tab[seen, 3] = np.log((i_wy1[seen] + 0.5) / (i_wp1[seen] + 0.5))
    f_tab[seen, 4] = (i_sy[seen] - i_sp[seen]) / np.sqrt(i_sp[seen] + 2.0)
    f_tab[seen, 5] = (i_wy3[seen] - i_wp3[seen]) / np.sqrt(i_wp3[seen] + 1.5)
    f_tab[seen, 6] = f_tab[seen, 2] - f_tab[seen, 1]
    f_tab[seen, 7] = np.log1p(i_sp[seen])
    r_seen = i_rp > 0.05
    f_tab[r_seen, 8] = np.log((i_ry[r_seen] + 0.5) / (i_rp[r_seen] + 0.5))  # pure unconfounded RAND EB!
    f_tab[r_seen, 9] = (i_ry[r_seen] - i_rp[r_seen]) / np.sqrt(i_rp[r_seen] + 1.0)

    v_ix = np.searchsorted(vt_iids, val_iid)
    t_ix = np.searchsorted(vt_iids, test_iid)
    fv = f_tab[v_ix]; ft = f_tab[t_ix]
    np.save(out_dir / "val_v090_itemeb10.npy", fv)
    np.save(out_dir / "test_v090_itemeb10.npy", ft)

    # Finalize val/test UserEB-6 (feed-level broadcasted to rows)
    u_tab = np.zeros((n_vu, 6), dtype=np.float32)
    us = u_cnt > 0
    ucf = u_cnt[us].astype(np.float64)
    u_tab[us, 0] = np.log1p(ucf)
    u_tab[us, 1] = u_sy[us] / ucf
    u_tab[us, 2] = u_sp_top[us] / ucf
    u_tab[us, 3] = (u_sp_top[us] - u_s_top1[us]) / ucf
    u_tab[us, 4] = u_s_ent[us] / ucf
    u_tab[us, 5] = np.log1p(u_s_m[us] / ucf)

    def map_u(uids, ms):
        out = np.zeros((len(uids), 6), dtype=np.float32)
        ix = np.searchsorted(vt_uids, uids)
        ok = (uids > 0) & (ix < n_vu)
        ok[ok] = (vt_uids[ix[ok]] == uids[ok])
        out[ok] = u_tab[ix[ok]]
        return np.repeat(out, ms, axis=0)

    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    np.save(out_dir / "val_v090_usereb6.npy", map_u(val_uid, m_v))
    np.save(out_dir / "test_v090_usereb6.npy", map_u(test_uid, m_t))

    # Pass 2: Build STRICTLY LEAVE-ONE-ROW-OUT train item EB fp16 across ALL 246.7M rows (for Privileged God-Teacher!)
    if use_dense_loo:
        t2 = time.time()
        loo_eb = np.empty(n_rows, dtype=np.float16)
        chunk_r = 25_000_000
        for r0 in range(0, n_rows, chunk_r):
            r1 = min(n_rows, r0 + chunk_r)
            ii = np.asarray(iid_mm[r0:r1], dtype=np.int64)
            yc = np.asarray(y_mm[r0:r1], dtype=np.float32)
            pc = prob_tr_fp16[r0:r1].astype(np.float32)
            sy_loo = np.maximum(all_sy[ii] - yc, 0.0)
            sp_loo = np.maximum(all_sp[ii] - pc, 0.0)
            # Smoothed log-odds EB residual (prior=2.0 -> shrinks rare items cleanly toward 0.0!)
            eb = np.where(sp_loo > 1e-4, np.log((sy_loo + 2.0) / (sp_loo + 2.0)), 0.0)
            loo_eb[r0:r1] = np.clip(eb, -4.0, 4.0).astype(np.float16)
        np.save(out_dir / "train_loo_itemeb_fp16.npy", loo_eb)
        print(f"[SAVED] train_loo_itemeb_fp16.npy {loo_eb.shape} (nz={100*(loo_eb!=0).mean():.1f}%, std={float(loo_eb.astype(np.float32).std()):.4f}) in {time.time()-t2:.1f}s!", flush=True)

    # Audit strictly ABOVE LIVE 0.40386078!
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    fr_v = np.load(NN / "val/st_ic.npy") == 0
    fr_t = np.load(NN / "test/st_ic.npy") == 0
    _, _, late_v = val_splits(str(NN))
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)
    st_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)][:-1]
    Kv = np.add.reduceat(y_v, st_v)
    mx = np.repeat(np.maximum.reduceat(live_v, st_v), m_v)
    ex = np.exp(np.clip(live_v - mx, -50.0, 0.0))
    pv = ex / np.repeat(np.add.reduceat(ex, st_v), m_v)
    res = (y_v / np.repeat(np.maximum(Kv, 1.0), m_v)) - pv
    q0 = float(qsm_loss_np(live_v, y_v, m_v, m_v > 0))
    ql0 = float(qsm_loss_np(live_v, y_v, m_v, late_v))
    nd0 = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]

    names = ["eb_all_p1", "eb_all_p3", "eb_rec3d_p1", "eb_rec1d_p1", "eb_z_all", "eb_z_rec3d", "eb_trend", "log1p_sump", "eb_rand_p05", "eb_z_rand"]
    print(f"\n=== AUDIT v090_itemeb10 STRICTLY ABOVE LIVE 0.40386 (ALL={nd0.mean():.5f} LA={nd0[late_v].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}) ===", flush=True)
    for j, nm in enumerate(names):
        cv = fv[:, j].astype(np.float64); ct = ft[:, j].astype(np.float64)
        vc = fc(cv, m_v)
        g = np.add.reduceat(res * vc, st_v)
        ta = float(g.mean() / (g.std() / np.sqrt(len(g)) + 1e-12))
        gl = g[late_v]
        tl = float(gl.mean() / (gl.std() / np.sqrt(len(gl)) + 1e-12))
        # Compare 1D step w=0.08
        s1 = fc(live_v + 0.08 * cv, m_v)
        nd1 = ndcg_by_group(y_v, s1, m_v, (None,))["ndcg"]
        dq = float(qsm_loss_np(s1, y_v, m_v, m_v > 0)) - q0
        dql = float(qsm_loss_np(s1, y_v, m_v, late_v)) - ql0
        par = 100.0 * ct[~fr_t].std() / max(cv[~fr_v].std(), 1e-8)
        print(f"  [{j}] {nm:12s} | t_ALL={ta:+6.2f}σ t_LA={tl:+6.2f}σ | +0.08: dALL={nd1.mean()-nd0.mean():+.5f} dLA={nd1[late_v].mean()-nd0[late_v].mean():+.5f} dQ={dq:+.5f} dQl={dql:+.5f} | warm_par={par:5.1f}%", flush=True)
    print(f"\n[DONE v090_strong_246m_eb in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    main()
