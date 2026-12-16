#!/usr/bin/env python3
"""Parallel Low-RAM Research Audit (R1 + R2 + R3) for 0.408-0.410+ Breakthroughs!

Strictly ZERO val->test bridge leaks, ZERO banned features, < 6 GiB RAM:
  - Track R1: Differentiable SoftLambdaNDCG / Top-K Sharp-QSM (T in {0.5, 0.7, 0.85, 1.0}) vs Standard QSM
              for Stage-1 stacking — strictly audited on chronological EARLY->LATE (FWD) & 5-fold OOF!
  - Track R2: Within-split Item Velocity / Trajectory Audit on `f1..f5`, `cat`, `fresh_age`, & `panel_disagree`
              across repeated impressions of the SAME item within `val` (strictly same-split X, ZERO labels!),
              checking orthogonal z-score strictly ABOVE `LIVE 0.40386` (overall, fresh, warm, LATE)!
  - Track R3: Heteroscedastic Score-Scale Calibration (`s * (1 + a*is_fresh + b*has_cp + c*h0 + d*logM)`)
              & Multi-Model Uncertainty/Disagreement Risk-Adjustment on `LIVE 0.40386` (strict 5-fold OOF + FWD)!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
OUT80 = ROOT / "scratch/v080"
S2A = OUT80 / "stage2_anchors"
CO = OUT80 / "colab_outputs"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc
from tools.v070.build_v070_clean_stage2_anchors import make_exact_fold42


def ortho_z_above_live(feat: np.ndarray, live_s: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray, fr_row: np.ndarray):
    """Compute exact feed-clustered softmax-gradient z-score of `feat` (within-(feed, fresh) z-scored) strictly orthogonal to `live_s`."""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    # Within-(feed, fresh) standardize feat so zero fresh bias
    fz = np.zeros(len(feat), dtype=np.float64)
    f64 = np.nan_to_num(feat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    for f in np.flatnonzero(mask_f):
        s, e = int(co[f]), int(co[f + 1])
        bf = f64[s:e]; fr = fr_row[s:e]
        for grp in (fr, ~fr):
            if grp.sum() >= 2:
                v = bf[grp]
                sd = v.std()
                if sd > 1e-6:
                    fz[s:e][grp] = np.clip((v - v.mean()) / sd, -5.0, 5.0)
    # Softmax residual (y/K - p(live)) per feed
    g_feed = []
    for f in np.flatnonzero(mask_f):
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        K = yf.sum()
        if K <= 0:
            continue
        sf = live_s[s:e]
        ex = np.exp(sf - sf.max())
        p = ex / ex.sum()
        g_feed.append(float(np.dot(fz[s:e], yf / K - p)))
    g_arr = np.array(g_feed)
    return float(g_arr.mean() / max(g_arr.std() / np.sqrt(len(g_arr)), 1e-12))


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, cl = A["y_v"], A["m_v"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    has_v = A["has_v"] > 0.5
    ts_v = np.load(NN / "val/timestamp.npy").astype(np.float64)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    uid_v = np.load(NN / "val/user_id.npy").astype(np.int64)
    fid_v = np.load(NN / "val/feed_id.npy").astype(np.int64)
    folds42 = make_exact_fold42(uid_v, fid_v, 5)
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    all_v = m_v > 0
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]

    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)
    s2_v = fc(np.load(S2A / "val_v080_gen12_r1_nopc_solo.npy").astype(np.float64), m_v)
    cp_v = fc(np.load(S2A / "val_v080_gen12_r1_nopc_cp.npy").astype(np.float64), m_v)

    # =========================================================================
    # TRACK R2: WITHIN-SPLIT ITEM TRAJECTORY / VELOCITY / DISAGREEMENT PROBES
    # =========================================================================
    print("=== TRACK R2: UNEXPLORED WITHIN-SPLIT ITEM TRAJECTORY & CROSS-FEED PHYSICS (ABOVE LIVE 0.40386!) ===", flush=True)
    ts_r = np.repeat(ts_v, m_v)
    f5_mat = np.column_stack([np.load(f"/data/avito_v042/f32/val_f{k}.npy").astype(np.float64) for k in range(1, 6)])
    # Sort rows by (item_id, timestamp) to compute item trajectory features strictly within `val` (100% legal X!)
    order = np.lexsort((ts_r, iid_v))
    s_iid = iid_v[order]; s_ts = ts_r[order]
    uniq, first, cnt = np.unique(s_iid, return_index=True, return_counts=True)
    last = first + cnt - 1
    inv_cnt = np.repeat(cnt, cnt)
    inv_first = np.repeat(first, cnt)
    inv_last = np.repeat(last, cnt)
    # Time span, position in item's val lifecycle, local inter-impression gap (burstiness!)
    t_first = s_ts[inv_first]; t_last = s_ts[inv_last]
    span = np.maximum(t_last - t_first, 1.0)
    life_pos = np.where(inv_cnt > 1, (s_ts - t_first) / span, 0.5)
    prev_dt = np.where(np.arange(len(s_iid)) > inv_first, s_ts - np.roll(s_ts, 1), 86400.0)
    next_dt = np.where(np.arange(len(s_iid)) < inv_last, np.roll(s_ts, -1) - s_ts, 86400.0)
    burst_rate = np.log1p(inv_cnt / (span / 3600.0 + 0.5))
    min_adj_dt = np.log1p(np.minimum(prev_dt, next_dt))

    # Map back to original row order
    def unperm(arr_s):
        out = np.empty_like(arr_s)
        out[order] = arr_s
        return out

    # Also compute item-level trajectory of f1..f5 (delta from first impression, delta to last, slope!)
    probes = [
        ("item_life_pos (t-t0)/(t1-t0)", unperm(life_pos)),
        ("item_burst_rate cnt/(span+0.5h)", unperm(burst_rate)),
        ("item_min_adj_dt log1p(min_dt)", unperm(min_adj_dt)),
        ("item_prev_dt log1p(prev_dt)", unperm(np.log1p(prev_dt))),
        ("item_next_dt log1p(next_dt)", unperm(np.log1p(next_dt))),
        ("item_has_prev_imp (ts>t0)", unperm((s_ts > t_first).astype(np.float64))),
        ("item_has_next_imp (ts<t1)", unperm((s_ts < t_last).astype(np.float64))),
        ("item_future_cnt_log1p", unperm(np.log1p(inv_last - np.arange(len(s_iid))))),
        ("item_past_cnt_log1p", unperm(np.log1p(np.arange(len(s_iid)) - inv_first))),
        ("item_fut_minus_past_log", unperm(np.log1p(inv_last - np.arange(len(s_iid))) - np.log1p(np.arange(len(s_iid)) - inv_first))),
    ]
    for k in range(5):
        fk_s = f5_mat[order, k]
        df_start = fk_s - fk_s[inv_first]
        df_end = fk_s[inv_last] - fk_s
        df_tot = fk_s[inv_last] - fk_s[inv_first]
        probes.append((f"f{k+1}_delta_from_first", unperm(df_start)))
        probes.append((f"f{k+1}_delta_to_last", unperm(df_end)))
        probes.append((f"f{k+1}_total_span_delta", unperm(df_tot)))

    # Also check: item's average LIVE/MT24 score across OTHER feeds in val (crowd-consensus item quality!)
    g8_qsm = fc(np.load(CO / "ftreg_gold8_mt24_qsm/val_ft_scores.npy").astype(np.float64), m_v)
    g8_lup = fc(np.load(CO / "ftreg_gold8_mt24_lupi4/val_ft_scores.npy").astype(np.float64), m_v)
    g8_ni2 = fc(np.load(CO / "ftreg_gold8_gen9_ni2_full/val_ft_scores.npy").astype(np.float64), m_v)
    g8_avg = fc(0.35*g8_qsm/g8_qsm.std() + 0.35*g8_lup/g8_lup.std() + 0.30*g8_ni2/g8_ni2.std(), m_v)
    # Leave-one-out mean of g8_avg across same item in val (X-only model score consensus across users!)
    s_g8 = g8_avg[order]
    sum_g8 = np.add.reduceat(s_g8, first)
    loo_g8 = np.where(inv_cnt > 1, (np.repeat(sum_g8, cnt) - s_g8) / np.maximum(inv_cnt - 1, 1), 0.0)
    # Leave-one-out mean of s2_nocp across same item in val!
    s2_nocp = fc(np.load(S2A / "val_v080_gen12_r1_nopc_solo_nocp.npy").astype(np.float64), m_v)
    s_nc = s2_nocp[order]
    sum_nc = np.add.reduceat(s_nc, first)
    loo_nc = np.where(inv_cnt > 1, (np.repeat(sum_nc, cnt) - s_nc) / np.maximum(inv_cnt - 1, 1), 0.0)
    # Also item's avg rank/zscore of f1..f5 across OTHER feeds (how competitive this item is in OTHER slates!)
    s_f1 = f5_mat[order, 0]
    sum_f1 = np.add.reduceat(s_f1, first)
    loo_f1 = np.where(inv_cnt > 1, (np.repeat(sum_f1, cnt) - s_f1) / np.maximum(inv_cnt - 1, 1), 0.0)
    probes.extend([
        ("LOO_item_mean_G8_PureScroll", unperm(loo_g8)),
        ("LOO_item_mean_S2_nocp", unperm(loo_nc)),
        ("G8_minus_LOO_item_G8 (user_fit!)", g8_avg - unperm(loo_g8)),
        ("S2nc_minus_LOO_S2nc (user_fit!)", s2_nocp - unperm(loo_nc)),
        ("LOO_item_mean_f1", unperm(loo_f1)),
        ("disagree_G8_vs_LIVE", g8_avg / g8_avg.std() - live_v / live_v.std()),
    ])

    for nm, feat in probes:
        z_all = ortho_z_above_live(feat, live_v, y_v, m_v, all_v, fr_v)
        z_la = ortho_z_above_live(feat, live_v, y_v, m_v, late_v, fr_v)
        if abs(z_all) >= 2.0 or abs(z_la) >= 1.8 or nm.startswith(("LOO_", "G8_", "S2nc_", "disagree_", "item_")):
            print(f"  {nm:36s} | z_ALL={z_all:+6.2f}σ | z_LATE={z_la:+6.2f}σ", flush=True)

    # =========================================================================
    # TRACK R3: HETEROSCEDASTIC PER-GROUP SCORE TEMPERATURE CALIBRATION (OOF + FWD!)
    # =========================================================================
    print("\n=== TRACK R3: HETEROSCEDASTIC SCORE-SCALE CALIBRATION ON LIVE 0.40386 (5-FOLD OOF + FWD!) ===", flush=True)
    m_row = np.repeat(np.log(m_v.astype(np.float64)) - np.log(m_v.astype(np.float64)).mean(), m_v)
    h0_row = np.repeat((h_v == 0).astype(np.float64), m_v)
    h15_row = np.repeat(((h_v >= 1) & (h_v <= 15)).astype(np.float64), m_v)
    # Basis for multiplicative score-scale adjustment: s_new = s * (1 + Z @ theta) + b * is_fresh
    Z_het = np.column_stack([
        fr_v.astype(np.float64),
        has_v.astype(np.float64),
        (fr_v & has_v).astype(np.float64),
        h0_row,
        h15_row,
        m_row,
        np.abs(live_v),       # convex/concave warping of top scores!
        np.tanh(live_v),      # saturation vs sharpening!
    ])

    def fit_het(mask_f, reg=500.0):
        fids = np.flatnonzero(mask_f)
        rows = np.concatenate([np.arange(co_v[f], co_v[f + 1], dtype=np.int64) for f in fids])
        mf = m_v[fids]; st = np.r_[0, np.cumsum(mf, dtype=np.int64)][:-1]
        yf = y_v[rows].astype(np.float64); K = np.add.reduceat(yf, st); ok = K > 0
        wf = np.where(ok, 1.0, 0.0); wf_r = np.repeat(wf, mf)
        yw = np.where(np.repeat(ok, mf), yf / np.maximum(np.repeat(K, mf), 1.0), 0.0)
        sf = live_v[rows]; Zf = Z_het[rows]
        Sz = sf[:, None] * Zf

        def fg(th):
            s = sf * (1.0 + Zf @ th)
            mx = np.repeat(np.maximum.reduceat(s, st), mf)
            ex = np.exp(np.clip(s - mx, -50.0, 0.0))
            sm = np.repeat(np.add.reduceat(ex, st), mf)
            p = ex / np.maximum(sm, 1e-12)
            lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
            loss = (np.sum(wf * lse) - np.sum(yw * s)) + 0.5 * reg * np.dot(th, th)
            grad = Sz.T @ (wf_r * p - yw) + reg * th
            return loss, grad

        return minimize(fg, np.zeros(Z_het.shape[1]), jac=True, method="L-BFGS-B", bounds=[(-0.5, 0.5)] * Z_het.shape[1]).x

    oof_het = np.zeros_like(live_v)
    ths = []
    for k in range(5):
        th = fit_het(folds42 != k)
        ths.append(th)
        for f in np.flatnonzero(folds42 == k):
            s, e = int(co_v[f]), int(co_v[f + 1])
            oof_het[s:e] = live_v[s:e] * (1.0 + Z_het[s:e] @ th)
    th_fw = fit_het(early_v)
    fwd_het = fc(live_v * (1.0 + Z_het @ th_fw), m_v)
    oof_het = fc(oof_het, m_v)
    nd0 = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]
    nd1 = ndcg_by_group(y_v, oof_het, m_v, (None,))["ndcg"]
    ndf = ndcg_by_group(y_v, fwd_het, m_v, (None,))["ndcg"]
    q0 = float(qsm_loss_np(live_v, y_v, m_v, all_v)); ql0 = float(qsm_loss_np(live_v, y_v, m_v, late_v))
    q1 = float(qsm_loss_np(oof_het, y_v, m_v, all_v)); ql1 = float(qsm_loss_np(oof_het, y_v, m_v, late_v))
    qlf = float(qsm_loss_np(fwd_het, y_v, m_v, late_v))
    print(f"  mean_theta = {np.round(np.mean(ths, axis=0), 4)}")
    print(f"  ALL={nd1.mean():.5f}({nd1.mean()-nd0.mean():+.5f}) LA={nd1[late_v].mean():.5f}({nd1[late_v].mean()-nd0[late_v].mean():+.5f}) FWD={ndf[late_v].mean():.5f}({ndf[late_v].mean()-nd0[late_v].mean():+.5f})")
    print(f"  Q={q1:.5f}({q1-q0:+.5f}) Ql={ql1:.5f}({ql1-ql0:+.5f}) Qlf={qlf:.5f}({qlf-ql0:+.5f})")

    # =========================================================================
    # TRACK R1: TOP-K SHARP-QSM (T < 1) STAGE-1 WEIGHTING ABLATION (EARLY -> LATE!)
    # =========================================================================
    print("\n=== TRACK R1: TOP-K SHARP-QSM (T in {0.4, 0.6, 0.8, 1.0}) ON GEN-12 STAGE-1 + G8 PURE-SCROLL ===", flush=True)
    # Test sharp-T simplex mixing of (S2_gen12_nocp, G8_MT24_QSM, G8_MT24_LUPI4, G8_MT24_SWA, G8_GEN9_NI2) + fixed CP!
    g8_swa = fc(np.load(CO / "ftreg_gold8_mt24_swa/val_ft_scores.npy").astype(np.float64), m_v)
    M_c = np.column_stack([
        s2_nocp / s2_nocp.std(),
        g8_qsm / g8_qsm.std(),
        g8_lup / g8_lup.std(),
        g8_swa / g8_swa.std(),
        g8_ni2 / g8_ni2.std(),
    ])
    sd_ref = float(s2_nocp.std())
    for T in [1.0, 0.75, 0.55, 0.40]:
        def fit_T(mask_f):
            fids = np.flatnonzero(mask_f)
            rows = np.concatenate([np.arange(co_v[f], co_v[f + 1], dtype=np.int64) for f in fids])
            mf = m_v[fids]; st = np.r_[0, np.cumsum(mf, dtype=np.int64)][:-1]
            yf = y_v[rows].astype(np.float64); K = np.add.reduceat(yf, st); ok = K > 0
            wf = np.where(ok, 1.0, 0.0); wf_r = np.repeat(wf, mf)
            yw = np.where(np.repeat(ok, mf), yf / np.maximum(np.repeat(K, mf), 1.0), 0.0)
            Mf = M_c[rows] * sd_ref; cpf = cp_v[rows]

            def fg(w):
                s = (cpf + Mf @ w) / T
                mx = np.repeat(np.maximum.reduceat(s, st), mf)
                ex = np.exp(np.clip(s - mx, -50.0, 0.0))
                sm = np.repeat(np.add.reduceat(ex, st), mf)
                p = ex / np.maximum(sm, 1e-12)
                lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
                loss = (np.sum(wf * lse) - np.sum(yw * s)) + 50.0 * np.sum((w - np.array([0.85, 0.04, 0.05, 0.02, 0.04])) ** 2)
                grad = (Mf.T @ (wf_r * p - yw)) / T + 100.0 * (w - np.array([0.85, 0.04, 0.05, 0.02, 0.04]))
                return loss, grad

            w = minimize(fg, np.array([0.85, 0.04, 0.05, 0.02, 0.04]), jac=True, method="L-BFGS-B", bounds=[(0.0, 1.2)] * 5).x
            return w / max(w.sum(), 1e-8)

        oof_t = np.zeros_like(s2_v)
        ws = []
        for k in range(5):
            wk = fit_T(folds42 != k); ws.append(wk)
            pk = fc(M_c @ wk * sd_ref + cp_v, m_v)
            for f in np.flatnonzero(folds42 == k):
                oof_t[co_v[f]:co_v[f + 1]] = pk[co_v[f]:co_v[f + 1]]
        wfw = fit_T(early_v)
        fwd_t = fc(M_c @ wfw * sd_ref + cp_v, m_v)
        nd_t = ndcg_by_group(y_v, oof_t, m_v, (None,))["ndcg"]
        nd_tf = ndcg_by_group(y_v, fwd_t, m_v, (None,))["ndcg"]
        print(f"  T={T:.2f} w={np.round(np.mean(ws,0),3)} | ALL={nd_t.mean():.5f} LA={nd_t[late_v].mean():.5f} FWD={nd_tf[late_v].mean():.5f} | Q={qsm_loss_np(oof_t,y_v,m_v,all_v):.5f} Qlf={qsm_loss_np(fwd_t,y_v,m_v,late_v):.5f}", flush=True)

    print(f"\n[RESEARCH AUDIT R1+R2+R3 DONE in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    main()
