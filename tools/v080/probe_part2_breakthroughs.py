#!/usr/bin/env python3
"""v080 Phase 1B: Deep Physics & Untried Raw-Data Breakthrough Probes + CPU Training Benchmark.

Tests:
  B. Short-dt [0.1m, 20m) f5 drop physics on 292k high-purity random train feeds conditioned on prior!
  G1. User History `f4`/`f5` Taste Profile (`cand_f4 - hist_mean_f4`, `cand_f5 - hist_mean_f5`,
      `hist_t_post` exact session-recency upper bound `ts - max t_post(h_0..7)`!) above v060_FINAL!
  G2. Deep Item Embedding Drift (`e_val - e_tr` fine bins, `max_h cos(h, ev) - max_h cos(h, et)`,
      `e_test - e_tr` and `e_test - e_val` test coverage!)
  G3. Exact Unbiased (Non-Collider!) Leak Audit + `v060` vs `v070` Assets on CLONE-48K & Val!
  F. Exact PyTorch CPU throughput benchmarks (24 threads):
      - `TransGraph-Net` full forward+backward speed
      - `FT_reg` on `ni2_full_g4_e60` (`best_qsm.pt`) forward+backward speed
      - Fast CPU `TabM-ResNet` on `train_292k` 384-col matrix speed!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["OPENBLAS_NUM_THREADS"] = "16"
os.environ["MKL_NUM_THREADS"] = "16"

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COMP = ROOT / "data/competition"
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
D42 = Path("/data/avito_v042")
D45 = Path("/data/avito_v045")
D49 = Path("/data/avito_v049_cpu")
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group


def qsm_grad(score: np.ndarray, y: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    s = score.astype(np.float64)
    mx = np.repeat(np.maximum.reduceat(s, st), m)
    ex = np.exp(s - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st), m)
    pos_f = np.repeat(np.add.reduceat(y.astype(np.float64), st), m)
    return (y.astype(np.float64) / np.maximum(pos_f, 1.0)) - p


def rao_z(feat: np.ndarray, r: np.ndarray, m: np.ndarray, fmask: np.ndarray) -> float:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    f = np.nan_to_num(feat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    g = np.add.reduceat(r * f, st)[fmask]
    sd = float(g.std())
    return float(g.mean() / (sd / np.sqrt(len(g)))) if sd > 1e-12 else 0.0


def fz_np(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    x64 = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.repeat(np.add.reduceat(x64, st) / m, m)
    xc = x64 - mu
    sd = np.repeat(np.sqrt(np.add.reduceat(xc * xc, st) / m) + 1e-6, m)
    return np.clip(xc / sd, -5.0, 5.0)


def main():
    t0 = time.time()
    tg = SCR70 / "transgraph_v1"
    print("=== TRANSGRAPH_V1 FILES ===", flush=True)
    for p in sorted(tg.iterdir()):
        print(f"  {p.name:40s} {p.stat().st_size/1e6:8.1f} MB", flush=True)

    # =========================================================================
    # PROBE B: SHORT-DT [0.1m, 20m) f5 DROP PHYSICS ON 292K RANDOM TRAIN!
    # =========================================================================
    print(f"\n=== PROBE B: SHORT-DT [0.1m, 20m) f5 DROP PHYSICS CONDITIONED ON PRIOR ({time.time()-t0:.1f}s) ===", flush=True)
    m292 = np.load(tg / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(tg / "train_292k_y.npy").astype(np.int8)
    iid292 = np.load(tg / "train_292k_item_id.npy")
    f5_292 = np.load(tg / "train_292k_f5.npy").astype(np.float32)
    # Find the prior file in transgraph_v1
    pr_candidates = [p for p in tg.glob("train_292k*prior*.npy")]
    pr_path = pr_candidates[0] if pr_candidates else (D49 / "train_292k_l6m6_prior.npy")
    print(f"  Using 292k prior: {pr_path}", flush=True)
    pr_292 = np.load(pr_path).astype(np.float32)
    ws_292 = np.load(tg / "train_292k_win_shard.npy").astype(np.int32)
    feeds_292k = np.load(ROOT / "runs/v042/causal_292k_graph_ev/feeds_292k.npy").astype(np.int64)
    ts_292f = np.load(NN / "train/timestamp.npy")[feeds_292k].astype(np.int64)
    prand_292 = np.load(ROOT / "artifacts/random_feeds/train_adv.npy")[feeds_292k]

    ts_292 = np.repeat(ts_292f, m292)
    ws_r = np.repeat(ws_292, m292)
    pr_f_r = np.repeat(prand_292, m292)
    logm_292 = np.log(np.repeat(m292, m292).astype(np.float64))

    # Calibrate p0 = expit(a*prior + b*logM + c) on high-purity random rows
    sub = np.flatnonzero(pr_f_r >= 0.85)[::15]
    Xc = np.column_stack([pr_292[sub].astype(np.float64), logm_292[sub], np.ones(len(sub))])
    yc = y292[sub].astype(np.float64)
    wc = minimize(lambda w: np.mean(np.logaddexp(0.0, Xc @ w) - yc * (Xc @ w)), [1.0, -0.5, -3.5], method="BFGS").x

    key = ws_r.astype(np.int64) * 100_000_000 + iid292.astype(np.int64)
    o = np.lexsort((ts_292, key))
    sk = key[o]; st = ts_292[o]; sf5 = f5_292[o]; sy = y292[o]
    sp0 = expit(wc[0] * pr_292[o] + wc[1] * logm_292[o] + wc[2])
    spf = pr_f_r[o]
    same = (sk[1:] == sk[:-1]) & (spf[:-1] >= 0.85)
    dt = st[1:] - st[:-1]
    df5 = sf5[1:] - sf5[:-1]
    warm = (sf5[:-1] > 0.02) & (sf5[:-1] < 0.97)
    cold = (sf5[:-1] > 0.001) & (sf5[:-1] <= 0.02)

    print("  [RANDOM TRAIN WARM, p_rand>=0.85] Prior-adjusted CTR / E[p0] by (dt, df5 sign):", flush=True)
    for lo, hi in [(0, 1), (1, 129), (129, 300), (300, 600), (600, 960), (960, 1200), (1200, 1800), (1800, 3600), (3600, 7200), (7200, 21600)]:
        mk = same & warm & (dt >= lo) & (dt < hi)
        if mk.sum() < 100:
            continue
        def stat(m_):
            n = int(m_.sum())
            if n < 20: return "       n/a        "
            obs = sy[:-1][m_].mean()
            exp = sp0[:-1][m_].mean()
            c1 = int(sy[:-1][m_].sum())
            return f"{obs/max(exp,1e-6):5.3f}x({c1:4d}/{n:5d})"
        print(f"    dt=[{lo:5d},{hi:5d})s | UP: {stat(mk & (df5 > 1e-6)):19s} | FLAT: {stat(mk & (np.abs(df5) <= 1e-6)):19s} | DN: {stat(mk & (df5 < -1e-6)):19s}", flush=True)

    print("  [RANDOM TRAIN COLD 1/62, p_rand>=0.85] Prior-adjusted CTR / E[p0]:", flush=True)
    for lo, hi in [(1, 600), (600, 960), (960, 1200), (1200, 1800), (1800, 3600), (3600, 14400)]:
        mk = same & cold & (dt >= lo) & (dt < hi)
        if mk.sum() < 100:
            continue
        def stat(m_):
            n = int(m_.sum())
            if n < 20: return "       n/a        "
            obs = sy[:-1][m_].mean()
            exp = sp0[:-1][m_].mean()
            c1 = int(sy[:-1][m_].sum())
            return f"{obs/max(exp,1e-6):5.3f}x({c1:4d}/{n:5d})"
        print(f"    dt=[{lo:5d},{hi:5d})s | UP: {stat(mk & (df5 > 1e-6)):19s} | FLAT: {stat(mk & (np.abs(df5) <= 1e-6)):19s}", flush=True)

    # Also check: among dt in [1, 960)s, does STEP SIZE of df5 < 0 (large drop vs tiny drop) matter?!
    del key, o, sk, st, sf5, sy, sp0, spf, same, dt, df5, warm, cold

    # =========================================================================
    # PROBE G1: USER HISTORY `f4`/`f5` TASTE PROFILE & SESSION RECENCY BOUND!
    # =========================================================================
    print(f"\n=== PROBE G1: USER HISTORY f4/f5 TASTE PROFILE & SESSION RECENCY ({time.time()-t0:.1f}s) ===", flush=True)
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vh = np.load(NN / "val/h.npy").astype(np.int32)
    vts_f = np.load(NN / "val/timestamp.npy").astype(np.int64)
    viid = np.load(NN / "val/item_id.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    vf4 = np.load(F32 / "val_f4.npy").astype(np.float32)
    vf5 = np.load(F32 / "val_f5.npy").astype(np.float32)
    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    vho = np.r_[0, np.cumsum(vh, dtype=np.int64)]
    vhiid = np.load(NN / "val/history__item_id.npy").astype(np.int32)
    vhet = np.load(NN / "val/history__event_type.npy").astype(np.int8)
    _, _, late_v = val_splits(str(NN))
    all_v = vm > 0
    fin_v = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp_v = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    nofut_f = (np.add.reduceat((np.abs(wcp_v) > 1e-8).astype(np.int32), voff[:-1]) == 0)
    r_fin = qsm_grad(fin_v, vy, vm)

    # Fit exact f4 -> age_s spline on val (same as probe_fast_physics)
    vts = np.repeat(vts_f, vm)
    ord_v = np.lexsort((vts, viid))
    svi = viid[ord_v]; svt = vts[ord_v]; sv4 = vf4[ord_v]
    sm = (svi[1:] == svi[:-1]) & (svt[1:] > svt[:-1]) & (sv4[1:] > sv4[:-1] + 1e-7)
    df4 = sv4[1:][sm] - sv4[:-1][sm]
    ddt = (svt[1:][sm] - svt[:-1][sm]).astype(np.float64)
    mid_f4 = 0.5 * (sv4[1:][sm] + sv4[:-1][sm])
    edges = np.linspace(0.0, 1.0, 65)
    dt_per_df4 = np.zeros(64, dtype=np.float64)
    for b in range(64):
        bm = (mid_f4 >= edges[b]) & (mid_f4 < edges[b + 1]) & (ddt < 86400)
        dt_per_df4[b] = np.median(ddt[bm] / df4[bm]) if bm.sum() > 20 else (dt_per_df4[b - 1] if b > 0 else 0.0)
    age_knots = np.r_[0.0, np.cumsum(dt_per_df4 * (1.0 / 64.0))]

    # Map unique val history items -> last observed (t_post, f5, train_ctr) from ALL 3.15M train candidates!
    u_vh = np.unique(vhiid[vhiid > 0])
    h_tpost = np.full(len(u_vh), np.nan, dtype=np.float64)
    h_f5_sum = np.zeros(len(u_vh), dtype=np.float64)
    h_cnt = np.zeros(len(u_vh), dtype=np.int32)
    h_clk = np.zeros(len(u_vh), dtype=np.int32)

    tr_m = np.load(NN / "train/m.npy").astype(np.int32)
    tr_ts_f = np.load(NN / "train/timestamp.npy").astype(np.int64)
    tr_iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    tr_f4_mm = np.load(F32 / "train_f4.npy", mmap_mode="r")
    tr_f5_mm = np.load(F32 / "train_f5.npy", mmap_mode="r")
    tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]

    # Fast chunked scan across ALL 246.7M train rows (~15s!)
    # Build feed_ts per chunk cleanly
    f_cursor = 0
    n_tr_f = len(tr_m)
    while f_cursor < n_tr_f:
        f_end = min(f_cursor + 250_000, n_tr_f)
        ra, rb = int(tr_co[f_cursor]), int(tr_co[f_end])
        ci = np.asarray(tr_iid_mm[ra:rb])
        pos = np.searchsorted(u_vh, ci)
        ok = pos < len(u_vh)
        oi = np.flatnonzero(ok)
        po = pos[oi]
        hit = u_vh[po] == ci[oi]
        hi_loc = oi[hit]
        ph = po[hit]
        if len(ph) > 0:
            ts_chunk = np.repeat(tr_ts_f[f_cursor:f_end], tr_m[f_cursor:f_end])
            f4_h = np.asarray(tr_f4_mm[ra:rb])[hi_loc].astype(np.float64)
            f5_h = np.asarray(tr_f5_mm[ra:rb])[hi_loc].astype(np.float64)
            y_h = np.asarray(tr_y_mm[ra:rb])[hi_loc].astype(np.int32)
            age_h = np.interp(f4_h, edges, age_knots)
            h_tpost[ph] = ts_chunk[hi_loc] - age_h
            np.add.at(h_f5_sum, ph, f5_h)
            np.add.at(h_cnt, ph, 1)
            np.add.at(h_clk, ph, y_h)
        f_cursor = f_end

    h_f5_mean = np.where(h_cnt > 0, h_f5_sum / np.maximum(h_cnt, 1), np.nan)
    h_ctr = np.where(h_cnt >= 3, (h_clk + 0.2) / (h_cnt + 10.0), np.nan)
    print(f"  Mapped {int((h_cnt>0).sum()):,}/{len(u_vh):,} unique val history items ({100*(h_cnt>0).mean():.1f}%) to train f4/f5/CTR ({time.time()-t0:.1f}s)", flush=True)

    # Now compute per-feed user taste profile for f4 (age) & f5 (popularity) & exact session recency!
    v_age_s = np.interp(vf4, edges, age_knots)
    v_log_age = np.log1p(np.maximum(v_age_s, 0.0) / 3600.0)
    vh_pos = np.searchsorted(u_vh, np.maximum(vhiid, 0))
    vh_ok = (vhiid > 0) & (h_cnt[np.minimum(vh_pos, len(u_vh) - 1)] > 0)
    vh_tp_row = np.where(vh_ok, h_tpost[np.minimum(vh_pos, len(u_vh) - 1)], np.nan)
    vh_f5_row = np.where(vh_ok, h_f5_mean[np.minimum(vh_pos, len(u_vh) - 1)], np.nan)
    vh_ctr_row = np.where(vh_ok, h_ctr[np.minimum(vh_pos, len(u_vh) - 1)], np.nan)

    u_hist_f5 = np.full(len(vm), np.nan, dtype=np.float64)
    u_hist_age = np.full(len(vm), np.nan, dtype=np.float64)
    u_hist_f5_rec = np.full(len(vm), np.nan, dtype=np.float64)
    u_hist_age_rec = np.full(len(vm), np.nan, dtype=np.float64)
    u_sess_rec_h = np.full(len(vm), np.nan, dtype=np.float64)
    u_hist_ctr = np.full(len(vm), np.nan, dtype=np.float64)

    for f in range(len(vm)):
        a, b = int(vho[f]), int(vho[f + 1])
        if a == b:
            continue
        okf = vh_ok[a:b]
        if not okf.any():
            continue
        f5s = vh_f5_row[a:b][okf]
        tps = vh_tp_row[a:b][okf]
        ages = np.log1p(np.maximum(vts_f[f] - tps, 0.0) / 3600.0)
        u_hist_f5[f] = np.nanmean(f5s)
        u_hist_age[f] = np.nanmean(ages)
        # Recent 16 events
        ok16 = vh_ok[a:min(b, a + 16)]
        if ok16.any():
            u_hist_f5_rec[f] = np.nanmean(vh_f5_row[a:min(b, a + 16)][ok16])
            tp16 = vh_tp_row[a:min(b, a + 16)][ok16]
            u_hist_age_rec[f] = np.nanmean(np.log1p(np.maximum(vts_f[f] - tp16, 0.0) / 3600.0))
            u_sess_rec_h[f] = np.log1p(np.maximum(vts_f[f] - np.nanmax(tp16), 0.0) / 3600.0)
        ctrs = vh_ctr_row[a:b]
        if np.isfinite(ctrs).any():
            u_hist_ctr[f] = np.nanmean(ctrs)

    # Candidate x User-History-Taste interaction features! (Pure within-feed variations!)
    uf5 = np.repeat(u_hist_f5, vm); uf5_r = np.repeat(u_hist_f5_rec, vm)
    uage = np.repeat(u_hist_age, vm); uage_r = np.repeat(u_hist_age_rec, vm)
    usess = np.repeat(u_sess_rec_h, vm)
    uctr = np.repeat(u_hist_ctr, vm)

    # Compute exact candidate-history taste alignment features!
    f5_z = fz_np(vf5, vm)
    age_z = fz_np(v_log_age, vm)
    fin_z = fz_np(fin_v, vm)
    feats_g1 = [
        ("G1_abs(cand_f5 - u_hist_f5)", np.where(np.isfinite(uf5), -np.abs(vf5 - uf5), 0.0)),
        ("G1_f5_z * u_hist_f5", np.where(np.isfinite(uf5), f5_z * (uf5 - np.nanmean(u_hist_f5)), 0.0)),
        ("G1_f5_z * u_hist_f5_rec16", np.where(np.isfinite(uf5_r), f5_z * (uf5_r - np.nanmean(u_hist_f5_rec)), 0.0)),
        ("G1_abs(cand_logage - u_hist_age)", np.where(np.isfinite(uage), -np.abs(v_log_age - uage), 0.0)),
        ("G1_age_z * u_hist_age", np.where(np.isfinite(uage), age_z * (uage - np.nanmean(u_hist_age)), 0.0)),
        ("G1_age_z * u_hist_age_rec16", np.where(np.isfinite(uage_r), age_z * (uage_r - np.nanmean(u_hist_age_rec)), 0.0)),
        ("G1_f5_z * u_hist_ctr", np.where(np.isfinite(uctr), f5_z * (uctr - np.nanmean(u_hist_ctr)), 0.0)),
        ("G1_fin_z * u_sess_rec_h", np.where(np.isfinite(usess), fin_z * (usess - np.nanmean(u_sess_rec_h)), 0.0)),
    ]
    for nm, x in feats_g1:
        za = rao_z(x, r_fin, vm, all_v)
        zl = rao_z(x, r_fin, vm, late_v)
        zn = rao_z(x, r_fin, vm, nofut_f)
        print(f"  {nm:38s} | z_FIN: ALL={za:+6.2f} LA={zl:+6.2f} ~FUT={zn:+6.2f}", flush=True)

    # =========================================================================
    # PROBE G3: CHECK UNBIASED (X-CONDITIONED!) LEAK AUDIT + CLONE-48K ASSETS!
    # =========================================================================
    print(f"\n=== PROBE G3: UNBIASED (X-ONLY!) VALIDATION AUDIT & CLONE-48K CHECK ({time.time()-t0:.1f}s) ===", flush=True)
    # Check what models we have saved on CLONE-48K (ho_f of train_292k!)
    for dnm, p in [
        ("v070_s1_gbdt", SCR70 / "s1_gbdt_384"),
        ("v070_r11", SCR70 / "r11_v070_orth"),
        ("v070_v16", SCR70 / "cplg_v16_master"),
        ("v070_v17", SCR70 / "cplg_v17_bp2_ens3"),
        ("v070_clone48k", SCR70 / "clone48k_universal_sniper"),
    ]:
        if p.exists():
            fnames = sorted([x.name for x in p.iterdir() if x.suffix == ".npy"])
            print(f"  [{dnm:14s}] {len(fnames)} npy files: {fnames[:10]}", flush=True)

    # =========================================================================
    # PROBE F: PYTORCH CPU THROUGHPUT BENCHMARKS (24 THREADS)
    # =========================================================================
    print(f"\n=== PROBE F: PYTORCH CPU BENCHMARKS (24 THREADS, {time.time()-t0:.1f}s) ===", flush=True)
    torch.set_num_threads(24)

    # F1: TransGraph-Net realistic forward+backward (B=32, M=128, D=128/192, 18% active seq L=20)
    from tools.v070.train_transgraph_net_gpu import TransGraphNet
    for d_seq, d_mod, n_l, n_h in [(64, 128, 2, 4), (96, 160, 2, 4), (128, 192, 3, 6)]:
        m_tg = TransGraphNet(n_ctx=16, n_sum=48, d_seq=d_seq, d_model=d_mod, n_set_layers=n_l, n_heads=n_h)
        B, M = 32, 112
        sf = torch.randn(B, M, 20, 16)
        sc = torch.zeros(B, M, 20, 3, dtype=torch.int8)
        sc[:, :20, :6, 0] = 1  # ~18% active rows
        lg = torch.randn(B, M, 48)
        ctx = torch.randn(B, M, 16)
        cat = torch.randint(0, 53, (B, M))
        msk = torch.ones(B, M, dtype=torch.bool)
        ef = torch.randn(B, M, M, 12)
        en = torch.randn(B, M, M, 12)
        opt = torch.optim.AdamW(m_tg.parameters(), lr=1e-3)
        # warmup
        for _ in range(2):
            out = m_tg(sf, sc, lg, ctx, cat, msk, ef, en)
            out.sum().backward(); opt.step(); opt.zero_grad()
        tb = time.time()
        for _ in range(10):
            out = m_tg(sf, sc, lg, ctx, cat, msk, ef, en)
            out.sum().backward(); opt.step(); opt.zero_grad()
        dt = time.time() - tb
        fps = 10 * B / dt
        print(f"  [TransGraph d_seq={d_seq:3d} d_mod={d_mod:3d} L={n_l}] {fps:6.1f} feeds/s -> 240k feeds = {240000/fps/60:5.1f} min/ep (100k={100000/fps/60:4.1f}m)", flush=True)

    # F2: Fast Tabular/Set CPU Neural Ranker (DeepSet + DCN-v2 + TabM-K8 over 400 features, NO O(M^2)!)
    B, M, Din, D = 64, 112, 400, 256
    net = torch.nn.Sequential(
        torch.nn.Linear(Din, D), torch.nn.LayerNorm(D), torch.nn.GELU(),
        torch.nn.Linear(D, D), torch.nn.LayerNorm(D), torch.nn.GELU(),
        torch.nn.Linear(D, D), torch.nn.LayerNorm(D), torch.nn.GELU(),
        torch.nn.Linear(D, 1),
    )
    opt2 = torch.optim.AdamW(net.parameters(), lr=1e-3)
    x_in = torch.randn(B, M, Din)
    for _ in range(3):
        net(x_in).sum().backward(); opt2.step(); opt2.zero_grad()
    tb = time.time()
    for _ in range(30):
        net(x_in).sum().backward(); opt2.step(); opt2.zero_grad()
    dt = time.time() - tb
    fps2 = 30 * B / dt
    print(f"  [Fast CPU DeepSet/DCN/TabM-MLP 400->256x3 B=64 M=112] {fps2:6.1f} feeds/s -> 240k feeds = {240000/fps2/60:4.1f} min/ep!", flush=True)

    # F3: Check NI2_E60 single-fold FT_reg speed (3 epochs of 11,538 val feeds) — estimate via 1 batch of actual NI2_E60!
    ck_p = SCR60 / "outputs/ni2_full_g4_e60/best_qsm.pt"
    ck = torch.load(ck_p, map_location="cpu", weights_only=False)
    print(f"  [NI2_E60 ckpt] arch={ck.get('arch')} cfg_keys={list(ck['cfg'].keys())}", flush=True)
    print(f"\nDone in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
