#!/usr/bin/env python3
"""Deep 20-second forensic physics dissection:
1. Exact physics of (f1, f2, f3, f4, f5) when same item appears at t1 < t2 (especially dt < 60s, 300s, 3600s, 86400s)
   for y1==1 vs y1==0! Can we invert (f4, f5, f3, f1, f2) to detect clicks MORE accurately than wcp0?!
2. Exact ceiling of Counter-Physics on val (how much NDCG is gained on `has_fut` feeds vs `~has_fut` feeds?
   What is the remaining QSM / NDCG error on `has_fut` vs `~has_fut` vs `FRESH` vs `WARM` vs `M>100` vs `near-dup`?)
3. Exact check of `v060` vs `s2_nocp` on `H2` (did `LG_ENS3`/`SLG_all` already capture `other_user_history`?)
   AND exact check of `slot`-calibrated recency (`dt` small & `slot` small)!
4. Check `val` -> `test` `ItemEB` (`flat_v049`) impact + check `val` early -> `val` late `ItemEB` + `val_hist` -> `val_late`!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A = ctx["A"]
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st_v = co_v[:-1]
    fit_v, tune_v, late_v = val_splits(str(NN))
    v60_v = fc(np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64), m_v)
    s2_v = fc(np.load(SCR60 / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64), m_v)
    wcp_v = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    nocp_v = s2_v - wcp_v
    has_v = A["has_v"] > 0.5
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)

    iid = np.load(NN / "val/item_id.npy")
    ts_f = np.load(NN / "val/timestamp.npy").astype(np.int64)
    ts = np.repeat(ts_f, m_v)
    uid = np.repeat(np.load(NN / "val/user_id.npy"), m_v)
    fs = {f"f{k}": np.load(F32 / f"val_f{k}.npy").astype(np.float64) for k in range(1, 6)}

    # =========================================================================
    # 1. EXACT PHYSICS OF f1..f5 AT CONSECUTIVE APPEARANCES OF SAME ITEM!
    # =========================================================================
    print("=" * 95)
    print("1. EXACT PHYSICS OF (f1, f2, f3, f4, f5) ON CONSECUTIVE SAME-ITEM APPEARANCES (val)")
    print("=" * 95)
    for k in range(1, 6):
        x = fs[f"f{k}"]
        u = np.unique(x)
        print(f"  f{k}: min={x.min():.6f} max={x.max():.6f} mean={x.mean():.5f} n_unique={len(u):,} first6={np.round(u[:6], 5)}", flush=True)

    ord_it = np.lexsort((ts, iid))
    si = iid[ord_it]; st = ts[ord_it]; sy = y_v[ord_it]; su = uid[ord_it]
    same_next = (si[:-1] == si[1:]) & (st[1:] > st[:-1]) & (su[:-1] != su[1:])
    idx1 = ord_it[:-1][same_next]
    idx2 = ord_it[1:][same_next]
    dt = ts[idx2] - ts[idx1]
    y1 = y_v[idx1]
    print(f"\n  Consecutive same-item pairs (diff user, dt>0): N={len(idx1):,} (y1=1: {int(y1.sum()):,}, CTR={y1.mean():.4f})", flush=True)
    for lo, hi, lbl in [(1, 60, "dt<=60s"), (61, 600, "60s<dt<=10m"), (601, 3600, "10m<dt<=1h"), (3601, 21600, "1h<dt<=6h"), (21601, 86400, "6h<dt<=24h"), (86401, 999999, "dt>24h")]:
        mk = (dt >= lo) & (dt <= hi)
        if mk.sum() < 20: continue
        m1 = mk & (y1 == 1); m0 = mk & (y1 == 0)
        parts = []
        for k in range(1, 6):
            d = fs[f"f{k}"][idx2] - fs[f"f{k}"][idx1]
            parts.append(f"df{k}(y1/y0)={d[m1].mean():+.5f}/{d[m0].mean():+.5f}")
        print(f"  [{lbl:12s} n={mk.sum():6d} pos={m1.sum():4d}] " + " | ".join(parts), flush=True)

    # Specifically inspect 15 pairs with tiny dt <= 120s (5 pos, 5 neg) to see exact discrete algebra!
    small = (dt <= 120)
    print("\n  Sample pairs with dt <= 120s (y1==1 vs y1==0):")
    for yval in (1, 0):
        sel = np.flatnonzero(small & (y1 == yval))[:6]
        for j in sel:
            i1, i2 = idx1[j], idx2[j]
            print(f"    y1={yval} dt={dt[j]:3d}s | f1:{fs['f1'][i1]:.4f}->{fs['f1'][i2]:.4f} | "
                  f"f2:{fs['f2'][i1]:.4f}->{fs['f2'][i2]:.4f} | f3:{fs['f3'][i1]:.5f}->{fs['f3'][i2]:.5f} | "
                  f"f4:{fs['f4'][i1]:.5f}->{fs['f4'][i2]:.5f} (d={fs['f4'][i2]-fs['f4'][i1]:+.5f}) | "
                  f"f5:{fs['f5'][i1]*62:.1f}->{fs['f5'][i2]*62:.1f} (d={(fs['f5'][i2]-fs['f5'][i1])*62:+.1f}) | "
                  f"wcp={wcp_v[i1]:+.3f} v60={v60_v[i1]:+.3f}", flush=True)

    # Check if df5 > 0 at dt <= 600s has MUCH higher CTR than v060_FINAL predicts!
    df5_p = (fs["f5"][idx2] - fs["f5"][idx1]) * 62.0
    df4_p = fs["f4"][idx2] - fs["f4"][idx1]
    df3_p = fs["f3"][idx2] - fs["f3"][idx1]
    # Compute v060_FINAL predicted softmax probability p_v!
    mx = np.repeat(np.maximum.reduceat(v60_v, st_v), m_v)
    ex = np.exp(np.clip(v60_v - mx, -40.0, 0.0))
    p_v = ex / np.maximum(np.repeat(np.add.reduceat(ex, st_v), m_v), 1e-12)
    # Check calibration of p_v vs actual y_v on df5 buckets!
    print("\n  [CP CALIBRATION AUDIT: ACTUAL y1 vs v060_FINAL E[y] ON CONSECUTIVE PAIRS]")
    # Expected clicks per row = p_v * feed_pos_rate (approx); better: compare mean(y1) vs mean(p_v) ratio & logit residual!
    for cond_name, mk in [
        ("dt<=600s & df5>=+1", (dt <= 600) & (df5_p >= 0.5)),
        ("dt<=600s & df5==0 ", (dt <= 600) & (np.abs(df5_p) < 0.5)),
        ("dt<=600s & df5<=-1", (dt <= 600) & (df5_p <= -0.5)),
        ("dt<=3600s & df5>=+2", (dt <= 3600) & (df5_p >= 1.5)),
        ("dt<=3600s & df5==+1", (dt <= 3600) & (df5_p >= 0.5) & (df5_p < 1.5)),
        ("dt<=3600s & df5==0 ", (dt <= 3600) & (np.abs(df5_p) < 0.5)),
        ("dt<=3600s & df5<=-1", (dt <= 3600) & (df5_p <= -0.5)),
        ("df5>=+5 (any dt)  ", (df5_p >= 4.5)),
        ("df5<=-5 (any dt)  ", (df5_p <= -4.5)),
        ("FRESH & df5>=+1   ", fr_v[idx1] & (df5_p >= 0.5)),
        ("FRESH & df5==0    ", fr_v[idx1] & (np.abs(df5_p) < 0.5)),
        ("FRESH & df5<=-1   ", fr_v[idx1] & (df5_p <= -0.5)),
    ]:
        if mk.sum() < 20: continue
        # Check exact avg feed rank and avg wcp!
        print(f"    {cond_name:22s}: n={mk.sum():6d} actual_CTR={y1[mk].mean():.4f} | mean_p_v60={p_v[idx1[mk]].mean():.4f} "
              f"(ratio={y1[mk].mean()/max(p_v[idx1[mk]].mean(),1e-6):.3f}) | mean_wcp={wcp_v[idx1[mk]].mean():+.3f}", flush=True)

    # =========================================================================
    # 2. FULL ERROR ANATOMY OF v060_FINAL ON VAL: WHERE IS THE 0.5914 LOST?!
    # =========================================================================
    print("\n" + "=" * 95)
    print("2. EXACT ERROR ANATOMY OF v060_FINAL (WHERE CAN +0.0035..+0.0050 ACTUALLY COME FROM?!)")
    print("=" * 95)
    nd_v60 = ndcg_by_group(y_v, v60_v, m_v, (None,))["ndcg"]
    nd_nocp = ndcg_by_group(y_v, nocp_v, m_v, (None,))["ndcg"]
    pc = np.add.reduceat(y_v.astype(np.int32), st_v)
    has_fut_f = np.add.reduceat(has_v.astype(np.int32), st_v) > 0
    fr_frac_f = np.add.reduceat(fr_v.astype(np.float64), st_v) / m_v
    h_v = np.load(NN / "val/h.npy")

    # Also check how much NDCG is lost by: (a) wrong category at top-1, (b) near-dup tie, (c) fresh vs warm calibration, (d) single-click vs multi-click!
    for nm, fm in [
        ("ALL feeds        ", np.ones(len(m_v), bool)),
        ("pos_cnt == 0     ", pc == 0),
        ("pos_cnt == 1     ", pc == 1),
        ("pos_cnt == 2     ", pc == 2),
        ("pos_cnt >= 3     ", pc >= 3),
        ("has_fut_f == True", has_fut_f),
        ("has_fut_f == Fals", ~has_fut_f),
        ("M <= 40          ", m_v <= 40),
        ("40 < M <= 100    ", (m_v > 40) & (m_v <= 100)),
        ("M > 100          ", m_v > 100),
        ("H == 0           ", h_v == 0),
        ("1 <= H <= 15     ", (h_v >= 1) & (h_v <= 15)),
        ("H > 15           ", h_v > 15),
        ("fresh < 25%      ", fr_frac_f < 0.25),
        ("25% <= fresh <50%", (fr_frac_f >= 0.25) & (fr_frac_f < 0.50)),
        ("fresh >= 50%     ", fr_frac_f >= 0.50),
    ]:
        if fm.sum() == 0:
            print(f"  {nm:18s}: n=    0 ( 0.0%) [empty]", flush=True)
            continue
        print(f"  {nm:18s}: n={fm.sum():5d} ({100*fm.mean():4.1f}%) | nocp={nd_nocp[fm].mean():.5f} -> v60={nd_v60[fm].mean():.5f} "
              f"(+{nd_v60[fm].mean()-nd_nocp[fm].mean():.5f}) | Q={qsm_loss_np(v60_v,y_v,m_v,fm):.5f}", flush=True)

    # Check ORACLE headroom decomposition on v060_FINAL!
    # (a) Oracle within-category (perfectly rank categories, keep v60 within each cat)
    # (b) Oracle within-near-dup (cos > 0.85)
    # (c) Oracle fresh-vs-warm (perfectly calibrate fresh offset per feed)
    # (d) Oracle on `has_fut` rows only (perfectly rank has_fut rows vs rest)
    cat_v = np.load(NN / "val/category_id.npy")
    sc_cat_or = v60_v.copy()
    sc_fr_or = v60_v.copy()
    sc_hf_or = v60_v.copy()
    for f in range(len(m_v)):
        s, e = int(co_v[f]), int(co_v[f + 1])
        yf = y_v[s:e]
        pos_cats = set(cat_v[s:e][yf > 0].tolist())
        in_pc = np.isin(cat_v[s:e], list(pos_cats))
        sc_cat_or[s:e] += 10.0 * in_pc
        # Fresh-vs-warm oracle: if all clicks are fresh, boost fresh, else boost warm
        if yf[fr_v[s:e]].sum() > 0 and yf[~fr_v[s:e]].sum() == 0:
            sc_fr_or[s:e] += 10.0 * fr_v[s:e]
        elif yf[~fr_v[s:e]].sum() > 0 and yf[fr_v[s:e]].sum() == 0:
            sc_fr_or[s:e] += 10.0 * (~fr_v[s:e])
        # has_fut oracle: perfect score on has_fut rows only!
        hf_f = has_v[s:e]
        if hf_f.any():
            sc_hf_or[s:e] = np.where(hf_f & (yf > 0), 10.0, np.where(hf_f & (yf == 0), -10.0, sc_hf_or[s:e]))
    print(f"\n  [ORACLE HEADROOM ABOVE v060_FINAL={nd_v60.mean():.5f}]")
    print(f"    Perfect Category Selection        : {ndcg_by_group(y_v, sc_cat_or, m_v, (None,))['ndcg'].mean():.5f} (+{ndcg_by_group(y_v, sc_cat_or, m_v, (None,))['ndcg'].mean()-nd_v60.mean():.5f})")
    print(f"    Perfect Fresh-vs-Warm Selection   : {ndcg_by_group(y_v, sc_fr_or, m_v, (None,))['ndcg'].mean():.5f} (+{ndcg_by_group(y_v, sc_fr_or, m_v, (None,))['ndcg'].mean()-nd_v60.mean():.5f})")
    print(f"    Perfect `has_fut` (10.8% rows)    : {ndcg_by_group(y_v, sc_hf_or, m_v, (None,))['ndcg'].mean():.5f} (+{ndcg_by_group(y_v, sc_hf_or, m_v, (None,))['ndcg'].mean()-nd_v60.mean():.5f} -> on 25.4% test_pub ~2.35x!)")

    # Quick Rao test on in-split LOO item_mean(f1, f2, f3) AND dt-aware df5 / df4/dt ABOVE v060_FINAL!
    mx = np.repeat(np.maximum.reduceat(v60_v, st_v), m_v)
    ex = np.exp(np.clip(v60_v - mx, -40.0, 0.0))
    p_v = ex / np.maximum(np.repeat(np.add.reduceat(ex, st_v), m_v), 1e-12)
    r_v = y_v.astype(np.float64) / np.maximum(np.repeat(pc.astype(np.float64), m_v), 1.0) - p_v
    u_i, inv_i, cnt_i = np.unique(iid, return_inverse=True, return_counts=True)
    print("\n  [RAO z-SCORES ABOVE v060_FINAL: IN-SPLIT LOO ITEM-MEAN f1..f5 & dt-AWARE CP!]")
    for fn in ("f1", "f2", "f3", "f4", "f5"):
        x = fs[fn]
        sm = np.bincount(inv_i, weights=x, minlength=len(u_i))
        loo_c = cnt_i[inv_i] - 1
        loo_mu = np.where(loo_c > 0, (sm[inv_i] - x) / np.maximum(loo_c, 1), 0.0)
        for tag, vec in [(f"loo_mu_{fn}", loo_mu), (f"x_minus_loo_{fn}", np.where(loo_c > 0, x - loo_mu, 0.0))]:
            epx = np.add.reduceat(p_v * vec, st_v)
            u_f = np.add.reduceat(r_v * (vec - np.repeat(epx, m_v)), st_v)
            z_all = u_f.mean() / max(u_f.std() / np.sqrt(len(u_f)), 1e-12)
            z_la = u_f[late_v].mean() / max(u_f[late_v].std() / np.sqrt(late_v.sum()), 1e-12)
            print(f"    {tag:20s}: ALL={z_all:+5.2f}σ | LA={z_la:+5.2f}σ", flush=True)
    # Also check dt<=600s wcp over-prediction and df4/log(1+dt)!
    dt_row = np.zeros(len(y_v), np.float64)
    df4_row = np.zeros(len(y_v), np.float64)
    df5_row = np.zeros(len(y_v), np.float64)
    dt_row[idx1] = dt
    df4_row[idx1] = fs["f4"][idx2] - fs["f4"][idx1]
    df5_row[idx1] = fs["f5"][idx2] - fs["f5"][idx1]
    for tag, vec in [
        ("short_dt600_x_wcp", np.where((dt_row > 0) & (dt_row <= 600), wcp_v, 0.0)),
        ("df4_per_hour", np.where(dt_row > 60, df4_row / (dt_row / 3600.0 + 0.1), 0.0)),
        ("df4_gt0_small_dt", np.where((dt_row > 60) & (dt_row <= 3600), df4_row, 0.0)),
        ("df5_10m_to_1h", np.where((dt_row > 600) & (dt_row <= 3600), df5_row, 0.0)),
    ]:
        epx = np.add.reduceat(p_v * vec, st_v)
        u_f = np.add.reduceat(r_v * (vec - np.repeat(epx, m_v)), st_v)
        z_all = u_f.mean() / max(u_f.std() / np.sqrt(len(u_f)), 1e-12)
        z_la = u_f[late_v].mean() / max(u_f[late_v].std() / np.sqrt(late_v.sum()), 1e-12)
        print(f"    {tag:20s}: ALL={z_all:+5.2f}σ | LA={z_la:+5.2f}σ", flush=True)

    # Check global temperature / scaling of wcp_v and fresh offset on v060_FINAL!
    print("\n  [CALIBRATION SWEEP ON v060_FINAL: wcp scale, fresh bias, f5 bias, st_ic bias]")
    q0 = qsm_loss_np(v60_v, y_v, m_v, m_v > 0)
    nd0 = nd_v60.mean()
    for nm, vec in [
        ("wcp_v (CP scale)", wcp_v),
        ("is_fresh (fr_v) ", fr_v.astype(np.float64)),
        ("f5_raw          ", fs["f5"]),
        ("f4_raw          ", fs["f4"]),
        ("log1p(st_ic)    ", np.log1p(np.load(NN / "val/st_ic.npy").astype(np.float64))),
        ("v60^2*sign(v60) ", np.sign(v60_v) * (v60_v ** 2)),
    ]:
        best = None
        for al in (-0.25, -0.10, -0.05, 0.05, 0.10, 0.25, 0.40):
            sc = v60_v + al * vec
            q = float(qsm_loss_np(sc, y_v, m_v, m_v > 0))
            nd = float(ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"].mean())
            if best is None or q < best[0]:
                best = (q, al, nd - nd0, q - q0)
        print(f"    {nm:18s}: best_a={best[1]:+.2f} dALL={best[2]:+.5f} dQ={best[3]:+.5f}", flush=True)

    # Check if LIVE physics (LG_ENS3, SLG_all) ALREADY captured other-user history!
    lg_v = ctx["live"]["LG_ENS3"][0]; slg_v = ctx["live"]["SLG_all"][0]
    print(f"\n  [LIVE PHYSICS CHECK] corr(LG_ENS3, wcp_v)={np.corrcoef(lg_v, wcp_v)[0,1]:+.4f} "
          f"corr(SLG_all, wcp_v)={np.corrcoef(slg_v, wcp_v)[0,1]:+.4f}", flush=True)
    # Check what happens if we test H2 (other-user future history) on s2_nocp WITHOUT LG_ENS3/SLG_all!
    s2_nolive = nocp_v - (0.45 * lg_v + 0.35 * slg_v)
    print(f"  s2_nolive NDCG={ndcg_by_group(y_v, s2_nolive, m_v, (None,))['ndcg'].mean():.5f} "
          f"-> +live={nd_nocp.mean():.5f} (+{nd_nocp.mean()-ndcg_by_group(y_v, s2_nolive, m_v, (None,))['ndcg'].mean():.5f})", flush=True)

    print(f"\n[DONE in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    main()
