#!/usr/bin/env python3
"""v090 WAVE-4 OMEGA v3 GRAND OPTIMIZER (Single-Load Fast Surgical Sweep + 16-Gate Gatekeeper + Export)!

Upgrades over v2 (`ALL=+0.00067, PUB=+0.00071, LA=+0.00106, M160=+0.00098, 108h=+0.00031, 16/16 PASS`):
  1. C1_NEURAL_ZVL:
     - Fixes `rh_d192_c100` M100-159 drag (`-0.00081`): caps weight OR gates `rh_d192_c100` to `M>=160` only (`+0.00078 4/4`!).
     - Auto-incorporates standalone-verified `RawHist-ShortMid-150K-Dual` (`d160_s2026`, `d192_s7777`, `sddcn_d192_s303`)!
  2. C2_292K_DECONF:
     - Wires in BOTH standalone-verified Wave-4 Deep Tabular Neural champions:
       `SetDCNv3-Strict70-d256` (`ALL=+0.00017 4/5, M160=+0.00083 4/4, dQlf=-0.00076`)
       + `SetDCNv3-PLR-292K` (`ALL=+0.00017 4/5, M160=+0.00082 4/4, 108h=+0.00138`)!
     - Supports BOTH merged `C2` AND split (`C2_TREES292K` + `C2B_TABNEURAL`) comparison on Strict Nested OOF!
  3. C4_META_V5:
     - Auto-incorporates standalone-verified `Meta-v5e-OMEGA` (`wcat_tx`, `pair_mlp`, `pair_tx`)!
  4. C5_TS_ALL & C6_TS_LONG:
     - Auto-incorporates standalone-verified `TreeSniper-v19b-OMEGA-Clean` (`M100`, `M50`, `ALL`) with strict `CP0` + `M<50` `tau_lo=0.35` shield!
  5. C9_XCAT_CATPRIOR:
     - Upgrades `CatPrior-v1` with `RawHist-ShortMid-150K` 256-Hist Neural Episode-Return `CatPrior` (70%+ LATE win!)
       + `CatPrior-v3-EpisodeReturn` (`ep_lgb_all`, `ep_cb6`)!
  6. Smooth Joint-Likelihood Per-Length-Bin Temperature Calibration `(1/T_b, w)` option inside Strict Nested 5-Fold OOF!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from tools.v090.build_wave3_grand_blend import export_wave3_submission
from tools.v090.build_wave4_omega_blend import Wave4Workspace
from tools.v090.optimize_wave4_omega import check_16_gates
from tools.v090.optimize_wave4_omega_7cluster import (
    _cp_mask_m_only,
    _load_raw_norm,
    fit_cluster_weights,
    run_7cluster_nested,
)


def _feed_zm(x: np.ndarray, m_arr: np.ndarray) -> np.ndarray:
    co = np.r_[0, np.cumsum(m_arr, dtype=np.int64)]
    fi = np.repeat(np.arange(len(m_arr), dtype=np.int64), m_arr)
    return x - (np.add.reduceat(x, co[:-1]) / np.maximum(m_arr.astype(np.float64), 1.0))[fi]


def _orth_catprior(xv_raw: np.ndarray, xt_raw: np.ndarray, ws):
    xv = _feed_zm(xv_raw.astype(np.float64), ws.m_v)
    xt = _feed_zm(xt_raw.astype(np.float64), ws.m_t)
    sd_x = max(float(xv.std()), 1e-8)
    xv /= sd_x; xt /= sd_x
    lv_v = _feed_zm(ws.live_v.astype(np.float64), ws.m_v)
    lv_f = _feed_zm(ws.live_f.astype(np.float64), ws.m_v)
    lv_t = _feed_zm(ws.live_t.astype(np.float64), ws.m_t)
    xvo = _feed_zm(xv - float(np.dot(xv, lv_v) / max(np.dot(lv_v, lv_v), 1e-8)) * lv_v, ws.m_v)
    xfo = _feed_zm(xv - float(np.dot(xv, lv_f) / max(np.dot(lv_f, lv_f), 1e-8)) * lv_f, ws.m_v)
    xto = _feed_zm(xt - float(np.dot(xt, lv_t) / max(np.dot(lv_t, lv_t), 1e-8)) * lv_t, ws.m_t)
    sdo = max(float(xvo.std()), 1e-8)
    return xvo / sdo, xfo / sdo, xto / sdo


def fit_joint_temp_and_weights(
    live, cp, extra_cp, y, m, mask_f, deltas, bounds, init_w, late_mask,
    late_w=0.25, l2_reg=4e-4, n_rounds=4,
):
    """Joint smooth QSM likelihood fit of (T_b for 4 M-bins, cluster weights w)!
    Minimizes QSM(live / T_b + extra_cp * cp + sum_i w_i * d_i) where ranking score is
    `live + T_b * (extra_cp * cp + sum_i w_i * d_i)` -> pure smooth likelihood, 4 scalar T_b params!
    """
    m_row = np.repeat(m, m)
    bins_r = [
        m_row < 50,
        (m_row >= 50) & (m_row < 100),
        (m_row >= 100) & (m_row < 160),
        m_row >= 160,
    ]
    w = list(init_w)
    inv_t = [1.0, 1.0, 1.0, 1.0]
    mk_l = (mask_f & late_mask) if (late_mask is not None and (mask_f & late_mask).sum() > 200) else None

    def _inv_t_row(it_v):
        out = np.ones_like(live)
        for bi, mr in enumerate(bins_r):
            out[mr] = it_v[bi]
        return out

    def obj(it_v, wv, d_sum):
        sc = _inv_t_row(it_v) * live + d_sum
        q = float(qsm_loss_np(sc, y, m, mask_f))
        if mk_l is not None and late_w > 0.0:
            q = late_w * float(qsm_loss_np(sc, y, m, mk_l)) + (1.0 - late_w) * q
        pen_w = l2_reg * sum(((wv[i] - init_w[i]) / max(bounds[i][1] - bounds[i][0], 1e-4)) ** 2 for i in range(len(wv)))
        pen_t = 3e-4 * sum(((it_v[b] - 1.0) / 0.25) ** 2 for b in range(4))
        return q + pen_w + pen_t

    d_sum = extra_cp * cp.copy()
    for wi, di in zip(w, deltas):
        d_sum += wi * di
    best = obj(inv_t, w, d_sum)

    for rnd in range(n_rounds):
        frac = (0.20, 0.12, 0.06, 0.03)[rnd]
        # 1. Update cluster weights w
        for i in range(len(w)):
            lo, hi = bounds[i]
            step = (hi - lo) * frac
            cands = sorted(set([lo, hi, w[i]] + [float(np.clip(w[i] + k * step, lo, hi)) for k in (-2, -1, 1, 2)]))
            d0 = d_sum - w[i] * deltas[i]
            wi_b = w[i]
            for cw in cands:
                wt = list(w); wt[i] = cw
                val = obj(inv_t, wt, d0 + cw * deltas[i])
                if val < best - 1e-8:
                    best = val; wi_b = cw
            w[i] = wi_b; d_sum = d0 + wi_b * deltas[i]
        # 2. Update 4 per-bin inverse temperatures inv_t in [0.78, 1.28]
        t_step = 0.25 * frac
        for b in range(4):
            cands = sorted(set([inv_t[b]] + [float(np.clip(inv_t[b] + k * t_step, 0.78, 1.28)) for k in (-2, -1, 1, 2)]))
            tb = inv_t[b]
            for ct in cands:
                itt = list(inv_t); itt[b] = ct
                val = obj(itt, w, d_sum)
                if val < best - 1e-8:
                    best = val; tb = ct
            inv_t[b] = tb

    return w, [1.0 / t for t in inv_t]  # return w and T_b = 1 / inv_t


def run_temp_nested(w4: Wave4Workspace, C: dict, spec: list[tuple[str, tuple[float, float], float]],
                    extra_cp: float, tag: str, late_w: float):
    """Strict Nested 5-Fold OOF + Honest FWD with per-bin smooth QSM temperature T_b!"""
    ws = w4.ws
    y_v = ws.y_v.astype(np.float64)
    keys = [x[0] for x in spec if x[0] in C]
    bounds = [x[1] for x in spec if x[0] in C]
    init_w = [x[2] for x in spec if x[0] in C]
    dvs = [C[k][0] for k in keys]; dfs = [C[k][1] for k in keys]; dts = [C[k][2] for k in keys]
    cp_v, cp_t = ws.ls2["cpv"], ws.ls2["cpt"]

    def _apply_t(d_raw, t_bins, m_row):
        out = np.empty_like(d_raw)
        out[m_row < 50] = t_bins[0] * d_raw[m_row < 50]
        m50 = (m_row >= 50) & (m_row < 100); out[m50] = t_bins[1] * d_raw[m50]
        m100 = (m_row >= 100) & (m_row < 160); out[m100] = t_bins[2] * d_raw[m100]
        out[m_row >= 160] = t_bins[3] * d_raw[m_row >= 160]
        return out

    ts_v = np.load(NN / "val/timestamp.npy")
    early_late = (~ws.late_v) & (ts_v >= np.median(ts_v[~ws.late_v]))
    w_fwd, t_fwd = fit_joint_temp_and_weights(ws.live_f, cp_v, extra_cp, y_v, ws.m_v, ~ws.late_v, dfs, bounds, init_w, early_late, late_w=late_w)
    df_raw = extra_cp * cp_v.copy()
    for wi, d in zip(w_fwd, dfs):
        df_raw += wi * d
    df_oof = _apply_t(df_raw, t_fwd, w4.proj_v.m_row)

    dv_oof = np.zeros_like(ws.live_v)
    dt_5f = np.zeros_like(ws.live_t)
    fold_ws, fold_ts = [], []
    for k in range(5):
        wk, tk = fit_joint_temp_and_weights(ws.live_v, cp_v, extra_cp, y_v, ws.m_v, ws.folds != k, dvs, bounds, init_w, ws.late_v, late_w=late_w)
        fold_ws.append(wk); fold_ts.append(tk)
        rm = np.repeat(ws.folds == k, ws.m_v)
        dk = extra_cp * cp_v.copy()
        for wi, d in zip(wk, dvs):
            dk += wi * d
        dk_t = _apply_t(dk, tk, w4.proj_v.m_row)
        dv_oof[rm] = dk_t[rm]
        dtk = extra_cp * cp_t.copy()
        for wi, d in zip(wk, dts):
            dtk += wi * d
        dt_5f += _apply_t(dtk, tk, w4.proj_t.m_row) / 5.0

    med_w = [float(np.median([fw[i] for fw in fold_ws])) for i in range(len(keys))]
    med_t = [float(np.median([ft[b] for ft in fold_ts])) for b in range(4)]
    print(f"\n[{tag}] Joint-Temp Weights (extra_cp={extra_cp}, late_w={late_w}, med_T={[round(x,3) for x in med_t]}, fwd_T={[round(x,3) for x in t_fwd]}):", flush=True)
    for k, mw, wf in zip(keys, med_w, w_fwd):
        print(f"    {k:20s}: med_5f={mw:.4f} | fwd_early={wf:.4f}", flush=True)

    m_n, _, _, _ = w4.ev.eval_delta(f"{tag} (STRICT NESTED OOF)", dv_oof, df_oof, dt_5f)
    dv_raw = extra_cp * cp_v.copy(); df_raw = extra_cp * cp_v.copy(); dt_raw = extra_cp * cp_t.copy()
    for wi, d1, d2, d3 in zip(med_w, dvs, dfs, dts):
        dv_raw += wi * d1; df_raw += wi * d2; dt_raw += wi * d3
    dv_m = _apply_t(dv_raw, med_t, w4.proj_v.m_row)
    df_m = _apply_t(df_raw, med_t, w4.proj_v.m_row)
    dt_m = _apply_t(dt_raw, med_t, w4.proj_t.m_row)
    m_m, _, _, _ = w4.ev.eval_delta(f"{tag} (MEDIAN WEIGHTS)", dv_m, df_m, dt_m)
    ok_n, fl_n = check_16_gates(m_n, is_long_only=False)
    ok_m, fl_m = check_16_gates(m_m, is_long_only=False)
    print(f"    16-GATE NESTED: {'*** PASS ALL 16!! ***' if ok_n else 'FAIL ' + str(fl_n)}", flush=True)
    print(f"    16-GATE MEDIAN: {'*** PASS ALL 16!! ***' if ok_m else 'FAIL ' + str(fl_m)}", flush=True)
    nd0 = ndcg_by_group(y_v, ws.live_v, ws.m_v)["ndcg"]
    d = ndcg_by_group(y_v, ws.live_v + dv_m, ws.m_v)["ndcg"] - nd0
    print(f"    M-bins (MED): M<50={d[ws.m_v<50].mean():+.5f} M50-99={d[(ws.m_v>=50)&(ws.m_v<100)].mean():+.5f} M100-159={d[(ws.m_v>=100)&(ws.m_v<160)].mean():+.5f} M160+={d[ws.m_v>=160].mean():+.5f}", flush=True)
    return dict(
        keys=keys, med_w=dict(zip(keys, med_w)), fwd_w=dict(zip(keys, w_fwd)), med_t=med_t, fwd_t=t_fwd,
        extra_cp=extra_cp, m_nest=m_n, m_med=m_m, ok_nest=ok_n, ok_med=ok_m, deltas_med=(dv_m, df_m, dt_m),
    )


def build_v3_components(w4: Wave4Workspace, use_shortmid_c1: bool = False, use_m5e: bool = False, use_v19b: bool = False, c1_sc_w: float = 0.50):
    ws = w4.ws
    P = w4.build_pillars(cp_protect_m100=False, skip_zvl_orth=True)
    m = w4.models

    def _avg_p(keys_w):
        avail = [(k, wt) for k, wt in keys_w if k in P]
        if not avail:
            return None, []
        tot = sum(wt for _, wt in avail)
        dv = np.zeros_like(ws.live_v); df = np.zeros_like(ws.live_f); dt = np.zeros_like(ws.live_t)
        for k, wt in avail:
            v0, f0, t0 = P[k]
            dv += (wt / tot) * v0; df += (wt / tot) * f0; dt += (wt / tot) * t0
        return (dv, df, dt), [(k, wt / tot) for k, wt in avail]

    def _proj_mix(raw_list, w_list, m_min=100, sc_w=0.50):
        tot = sum(w_list)
        vr = sum((w / tot) * r[0] for r, w in zip(raw_list, w_list))
        tr = sum((w / tot) * r[1] for r, w in zip(raw_list, w_list))
        sc = w4.cp_mask_subcell(*w4.live_orth_subcell(vr, tr, m_min=m_min, do_cp=True), m_min=m_min)
        wc = w4.cp_mask_wcat(*w4.live_orth_wcat(vr, tr, m_min=m_min, do_cp=True), m_min=m_min)
        return tuple(sc_w * sc[i] + (1.0 - sc_w) * wc[i] for i in range(3))

    # --- C1: EXACT v2 Base (NO rh_d192_c100!) + Verified ShortMid-150K & 278K Ultra-Pure! ---
    rh_dir = ROOT / "runs/v090/rawhist_whitecat_128k"
    sm_dir = ROOT / "runs/v090/rawhist_shortmid_150k"
    u278_dir = ROOT / "runs/v090/rawhist_278k_ultrapure"
    c1_specs = [
        ("rh_d128",          rh_dir / "rh_wc_128k_d128_s42/val_zeroshot.npy",               rh_dir / "rh_wc_128k_d128_s42/test_zeroshot.npy",               1.0),
        ("rh_d160",          rh_dir / "rh_wc_128k_d160_s101/val_zeroshot.npy",              rh_dir / "rh_wc_128k_d160_s101/test_zeroshot.npy",              1.0),
        ("rh_d160_last",     rh_dir / "rh_wc_128k_d160_s101/val_zeroshot_last.npy",         rh_dir / "rh_wc_128k_d160_s101/test_zeroshot_last.npy",         1.5),
        ("rh_dcn",           rh_dir / "rh_sd_dcn_128k_s777/val_zeroshot.npy",               rh_dir / "rh_sd_dcn_128k_s777/test_zeroshot.npy",               1.1),
        ("rh_dcn_c100",      rh_dir / "rh_sd_dcn_128k_click100_s999/val_zeroshot.npy",      rh_dir / "rh_sd_dcn_128k_click100_s999/test_zeroshot.npy",      1.3),
        ("rh_dcn_c100_last", rh_dir / "rh_sd_dcn_128k_click100_s999/val_zeroshot_last.npy", rh_dir / "rh_sd_dcn_128k_click100_s999/test_zeroshot_last.npy", 1.3),
        ("rh_d160_c100",     rh_dir / "rh_wc_128k_d160_click100_s888/val_zeroshot.npy",     rh_dir / "rh_wc_128k_d160_click100_s888/test_zeroshot.npy",     2.0),
    ]
    sm_specs = [
        ("rh_sm160",            sm_dir / "rh_sm_150k_d160_s2026/val_zeroshot.npy",             sm_dir / "rh_sm_150k_d160_s2026/test_zeroshot.npy",             2.0),
        ("rh_sm192",            sm_dir / "rh_sm_150k_d192_s7777/val_zeroshot.npy",             sm_dir / "rh_sm_150k_d192_s7777/test_zeroshot.npy",             2.0),
        ("rh_sm_sddcn",         sm_dir / "rh_sm_150k_sddcn_d192_s303/val_zeroshot.npy",        sm_dir / "rh_sm_150k_sddcn_d192_s303/test_zeroshot.npy",        2.0),
        ("rh_278k_sddcn",       u278_dir / "rh_278k_sddcn_d192_s303/val_zeroshot.npy",         u278_dir / "rh_278k_sddcn_d192_s303/test_zeroshot.npy",         2.5),
        ("rh_278k_sddcn_last",  u278_dir / "rh_278k_sddcn_d192_s303/val_zeroshot_last.npy",    u278_dir / "rh_278k_sddcn_d192_s303/test_zeroshot_last.npy",    2.5),
        ("rh_278k_tx",          u278_dir / "rh_278k_tx_d192_s404/val_zeroshot.npy",              u278_dir / "rh_278k_tx_d192_s404/test_zeroshot.npy",              2.5),
        ("rh_278k_tx_last",     u278_dir / "rh_278k_tx_d192_s404/val_zeroshot_last.npy",         u278_dir / "rh_278k_tx_d192_s404/test_zeroshot_last.npy",         2.0),
        ("rh_496k_sddcn",       ROOT / "runs/v090/rawhist_496k_mega/rh_496k_sddcn_d256_L5_s808/val_zeroshot.npy",      ROOT / "runs/v090/rawhist_496k_mega/rh_496k_sddcn_d256_L5_s808/test_zeroshot.npy",      3.0),
        ("rh_496k_sddcn_last",  ROOT / "runs/v090/rawhist_496k_mega/rh_496k_sddcn_d256_L5_s808/val_zeroshot_last.npy", ROOT / "runs/v090/rawhist_496k_mega/rh_496k_sddcn_d256_L5_s808/test_zeroshot_last.npy", 3.0),
    ]
    if use_shortmid_c1:
        c1_specs += sm_specs
    n_raws, n_ws, n_names = [], [], []
    for nm, vp, tp, wt in c1_specs:
        r = _load_raw_norm(vp, tp)
        if r is not None:
            n_raws.append(r); n_ws.append(wt); n_names.append(nm)
    c1_mix = _proj_mix(n_raws, n_ws, m_min=100, sc_w=c1_sc_w)
    c1b_short = None; sm_names = []; sm_ws = []

    # --- C2: EXACT v2 Base (deconf_lgb + deconf_xgb + TabM + qsm8 + grand) + SetDCNv3-Strict70 & SetDCNv3-292K! ---
    tree_specs = [
        ("c278k_up_lgb",     ROOT / "runs/v090/click100_278k_ultrapure/lgb_deconf_278k_ultrapure_l127",    2.0),
        ("c278k_up_xgb",     ROOT / "runs/v090/click100_278k_ultrapure/xgb_deconf_278k_ultrapure_d7",      1.6),
        ("c278k_up_cb",      ROOT / "runs/v090/click100_278k_ultrapure/cb_deconf_278k_ultrapure_d7",       1.6),
        ("c278k_up_et",      ROOT / "runs/v090/click100_278k_ultrapure/lgb_et_deconf_278k_ultrapure_l127", 1.4),
        ("c292k_deconf_lgb", ROOT / "runs/v090/click100_292k_titan/lgb_deconf_pure_l127",        1.5),
        ("c292k_deconf_xgb", ROOT / "runs/v090/click100_292k_titan/xgb_deconf_pure_d7",          1.1),
        ("c292k_qsm8",       ROOT / "runs/v090/click100_292k_titan/ens8_click100_292k_qsm",      2.4),
        ("c100k_grand",      ROOT / "runs/v090/godkd_60k_v2/ens8_click100_100k_grand",           1.2),
        ("gk60k_grand",      ROOT / "runs/v090/godkd_60k_v2/ens8_godkd60k_grand",                0.9),
        ("gk40k_super",      ROOT / "runs/v090/treesniper_40k_godkd/ens11_godkd35k_super",       0.9),
    ]
    tneu_specs = [
        ("c278k_up_setdcn",  ROOT / "runs/v090/set_dcnv3_278k_ultrapure",  2.2),
        ("c278k_up_tabm",    ROOT / "runs/v090/tabm_278k_ultrapure",       1.8),
        ("c292k_tabm",       ROOT / "runs/v090/tabm_click100_292k",        1.8),
        ("c292k_setdcn_s70", ROOT / "runs/v090/set_dcnv3_strict70_292k",   1.6),
        ("c292k_setdcn_all", ROOT / "runs/v090/set_dcnv3_click100_292k",   0.8),
    ]
    tr_raws, tr_ws, tr_names = [], [], []
    for nm, d, wt in tree_specs:
        r = _load_raw_norm(d / "val_raw.npy", d / "test_raw.npy")
        if r is not None:
            tr_raws.append(r); tr_ws.append(wt); tr_names.append(nm)
    tn_raws, tn_ws, tn_names = [], [], []
    for nm, d, wt in tneu_specs:
        r = _load_raw_norm(d / "val_raw.npy", d / "test_raw.npy")
        if r is not None:
            tn_raws.append(r); tn_ws.append(wt); tn_names.append(nm)

    c2_merged = _proj_mix(tr_raws + tn_raws, tr_ws + tn_ws, m_min=100)
    c2_trees_only = _proj_mix(tr_raws, tr_ws, m_min=100)
    c2b_tabneu_only = _proj_mix(tn_raws, tn_ws, m_min=100) if tn_raws else None

    # --- C3 FT Long (EXACT v2 Base — NO FT_RHDCN_M100 drag!) ---
    c3_raw, m3 = _avg_p([
        ("FT_RH128K_M100", 1.0), ("FT_RH160_M100", 1.2),
    ])
    c3_cp0 = w4.cp_mask_subcell(*c3_raw, m_min=100)

    # --- C4 Meta-v5 (+ optional Meta-v5e-OMEGA!) ---
    c4_items = [("M5D_TX_M100", 1.3), ("M5C_TX_M100", 1.1), ("M5_SC", 1.0)]
    c4_v = np.zeros_like(ws.live_v); c4_f = np.zeros_like(ws.live_f); c4_t = np.zeros_like(ws.live_t)
    c4_tot = 0.0; m4 = []
    for k, wt in c4_items:
        if k in P:
            v0, f0, t0 = P[k]
            c4_v += wt * v0; c4_f += wt * f0; c4_t += wt * t0; c4_tot += wt; m4.append((k, wt))
    if use_m5e:
        m5e_dir = ROOT / "runs/v090/meta_v5e_omega"
        for nm, wt in [
            ("m5e_k160_wcat_tx_subcell_omega_m100", 1.8),
            ("m5e_k160_pair_mlp_subcell_omega_m100", 1.4),
            ("m5e_k160_pair_tx_subcell_omega_m100", 1.4),
        ]:
            d = m5e_dir / nm
            if (d / "val_oof_delta.npy").exists() and (d / "test_pred_delta.npy").exists():
                dv0 = np.load(d / "val_oof_delta.npy").astype(np.float64)
                df0 = np.load(d / "val_fwd_delta.npy").astype(np.float64)
                dt0 = np.load(d / "test_pred_delta.npy").astype(np.float64)
            elif (d / "val_oof.npy").exists() and (d / "test_pred.npy").exists():
                dv0 = np.load(d / "val_oof.npy").astype(np.float64) - ws.live_v
                df0 = (np.load(d / "val_fwd_late.npy").astype(np.float64) - ws.live_f) if (d / "val_fwd_late.npy").exists() else dv0.copy()
                dt0 = np.load(d / "test_pred.npy").astype(np.float64) - ws.live_t
            else:
                continue
            v0, f0, t0 = w4.subcell_cp(dv0, df0, dt0, m_min=100, do_cp=True)
            c4_v += wt * v0; c4_f += wt * f0; c4_t += wt * t0; c4_tot += wt; m4.append((nm, wt))
    c4_cp0 = w4.cp_mask_subcell(c4_v / c4_tot, c4_f / c4_tot, c4_t / c4_tot, m_min=100)

    # --- C5 TS ALL (v2 clean M<50 with tau_lo=0.35 + optional v19b on M>=50!) ---
    c5_specs_all = [
        ("ts18:xgb_qsm_d3_v18_all", 2.2), ("ts18:lgb_qsm_d3_v18_all", 1.8),
        ("ts17:xgb_qsm_d3_v17_all", 1.8), ("ts17:lgb_qsm_d3_v17_all", 1.5),
        ("ts17:xgb_hyb_d3_v17_all", 1.0), ("ts15:xgb_hyb_d3_clean255_all", 0.9),
        ("ts15:xgb_qsm_d3_clean255_all", 0.9), ("ts11:xgb_qsm_whitecat_all", 0.6),
    ]
    c5_hi = [np.zeros_like(ws.live_v), np.zeros_like(ws.live_f), np.zeros_like(ws.live_t)]
    c5_lo = [np.zeros_like(ws.live_v), np.zeros_like(ws.live_f), np.zeros_like(ws.live_t)]
    t5_hi = 0.0; t5_lo = 0.0; m5_hi = []; m5_lo = []
    for mk, wt in c5_specs_all:
        if mk in m:
            v0, f0, t0 = w4.subcell_cp(*m[mk][:3], m_min=0, do_cp=True)
            c5_hi[0] += wt * v0; c5_hi[1] += wt * f0; c5_hi[2] += wt * t0; t5_hi += wt; m5_hi.append((mk, wt))
            if not mk.startswith("ts18:"):
                c5_lo[0] += wt * v0; c5_lo[1] += wt * f0; c5_lo[2] += wt * t0; t5_lo += wt; m5_lo.append((mk, wt))
    if use_v19b:
        v19b_dir = ROOT / "runs/v090/treesniper_v19b_omega"
        for nm, wt in [
            ("xgb_qsm_d3_v19b_all", 2.2), ("lgb_qsm_d3_v19b_all", 2.0), ("lgb_et_qsm_d3_v19b_all", 1.4),
        ]:
            d = v19b_dir / nm
            if (d / "val_oof_delta.npy").exists():
                v0, f0, t0 = w4.subcell_cp(
                    np.load(d / "val_oof_delta.npy").astype(np.float64),
                    np.load(d / "val_fwd_delta.npy").astype(np.float64),
                    np.load(d / "test_pred_delta.npy").astype(np.float64),
                    m_min=0, do_cp=True,
                )
                c5_hi[0] += wt * v0; c5_hi[1] += wt * f0; c5_hi[2] += wt * t0; t5_hi += wt; m5_hi.append((nm, wt))
    mv50 = w4.proj_v.m_row >= 50; mt50 = w4.proj_t.m_row >= 50
    c5_raw = (
        np.where(mv50, c5_hi[0] / t5_hi, c5_lo[0] / t5_lo),
        np.where(mv50, c5_hi[1] / t5_hi, c5_lo[1] / t5_lo),
        np.where(mt50, c5_hi[2] / t5_hi, c5_lo[2] / t5_lo),
    )
    c5_cp0 = _cp_mask_m_only(w4, *c5_raw, m_lo=50, tau_lo=0.35)

    # --- C6 TS LONG (M100+ + M50-99 @ 0.40x + optional v19b_m100 & v19b_m50!) ---
    c6_hi_v = np.zeros_like(ws.live_v); c6_hi_f = np.zeros_like(ws.live_f); c6_hi_t = np.zeros_like(ws.live_t)
    t6_hi = 0.0; m6_hi = []
    for k, wt in [("PC10_M100", 1.5), ("V15B_M100", 1.2)]:
        if k in P:
            v0, f0, t0 = P[k]
            c6_hi_v += wt * v0; c6_hi_f += wt * f0; c6_hi_t += wt * t0; t6_hi += wt; m6_hi.append((k, wt))
    c6_mid_v = np.zeros_like(ws.live_v); c6_mid_f = np.zeros_like(ws.live_f); c6_mid_t = np.zeros_like(ws.live_t)
    t6_mid = 0.0; m6_mid = []
    for k, wt in [("V18_ZL_M50", 1.2), ("V17_ZL_M50", 0.8)]:
        if k in P:
            v0, f0, t0 = P[k]
            c6_mid_v += wt * v0; c6_mid_f += wt * f0; c6_mid_t += wt * t0; t6_mid += wt; m6_mid.append((k, wt))
    if use_v19b:
        v19b_dir = ROOT / "runs/v090/treesniper_v19b_omega"
        for nm, wt in [
            ("xgb_qsm_d3_v19b_m100", 1.5), ("xgb_wcqsm_d3_v19b_m100", 1.5),
            ("lgb_qsm_d3_v19b_m100", 1.5), ("lgb_et_qsm_d3_v19b_m100", 1.2),
        ]:
            d = v19b_dir / nm
            if (d / "val_oof_delta.npy").exists():
                v0, f0, t0 = w4.subcell_cp(
                    np.load(d / "val_oof_delta.npy").astype(np.float64),
                    np.load(d / "val_fwd_delta.npy").astype(np.float64),
                    np.load(d / "test_pred_delta.npy").astype(np.float64),
                    m_min=100, do_cp=True,
                )
                c6_hi_v += wt * v0; c6_hi_f += wt * f0; c6_hi_t += wt * t0; t6_hi += wt; m6_hi.append((nm, wt))
        for nm, wt in [("xgb_qsm_d3_v19b_m50", 1.4), ("lgb_qsm_d3_v19b_m50", 1.4)]:
            d = v19b_dir / nm
            if (d / "val_oof_delta.npy").exists():
                v0, f0, t0 = w4.subcell_cp(
                    np.load(d / "val_oof_delta.npy").astype(np.float64),
                    np.load(d / "val_fwd_delta.npy").astype(np.float64),
                    np.load(d / "test_pred_delta.npy").astype(np.float64),
                    m_min=50, do_cp=True,
                )
                c6_mid_v += wt * v0; c6_mid_f += wt * f0; c6_mid_t += wt * t0; t6_mid += wt; m6_mid.append((nm, wt))
    mv_mid = (w4.proj_v.m_row >= 50) & (w4.proj_v.m_row < 100)
    mt_mid = (w4.proj_t.m_row >= 50) & (w4.proj_t.m_row < 100)
    c6_cp0 = _cp_mask_m_only(
        w4,
        np.where(mv_mid, 0.40 * (c6_mid_v / t6_mid), c6_hi_v / t6_hi),
        np.where(mv_mid, 0.40 * (c6_mid_f / t6_mid), c6_hi_f / t6_hi),
        np.where(mt_mid, 0.40 * (c6_mid_t / t6_mid), c6_hi_t / t6_hi),
        m_lo=50,
    )

    # --- C7 Analytical (+ Behav256 & Raw Multi-Temp Weighted Softmax Cosine!) ---
    v7 = 0.65 * P["ZVL3_M100"][0] + 0.35 * P["GEO4_M160"][0]
    f7 = 0.65 * P["ZVL3_M100"][1] + 0.35 * P["GEO4_M160"][1]
    t7 = 0.65 * P["ZVL3_M100"][2] + 0.35 * P["GEO4_M160"][2]
    c7_base = w4.cp_mask_subcell(v7, f7, t7, m_min=100)
    sav7 = np.load(ROOT / "runs/v090/wcat_long/wcat_v7_softattn/val_softattn10_z.npy")[:, 7].astype(np.float64)
    sat7 = np.load(ROOT / "runs/v090/wcat_long/wcat_v7_softattn/test_softattn10_z.npy")[:, 7].astype(np.float64)
    v8v = np.load(ROOT / "runs/v090/wcat_long/wcat_v8_local_softattn/val_local_softattn10_z.npy")
    v8t = np.load(ROOT / "runs/v090/wcat_long/wcat_v8_local_softattn/test_local_softattn10_z.npy")
    sav_all = 0.50 * sav7 + 0.20 * v8v[:, 7].astype(np.float64) + 0.15 * v8v[:, 6].astype(np.float64) + 0.15 * v8v[:, 9].astype(np.float64)
    sat_all = 0.50 * sat7 + 0.20 * v8t[:, 7].astype(np.float64) + 0.15 * v8t[:, 6].astype(np.float64) + 0.15 * v8t[:, 9].astype(np.float64)
    sa7 = w4.cp_mask_subcell(*w4.live_orth_subcell(sav_all, sat_all, m_min=100, do_cp=True), m_min=100)
    wcos_vp = ROOT / "runs/v090/eb/val_weighted_cos8.npy"
    wcos_tp = ROOT / "runs/v090/eb/test_weighted_cos8.npy"
    if wcos_vp.exists() and wcos_tp.exists():
        wcv = np.load(wcos_vp).astype(np.float64)
        wct = np.load(wcos_tp).astype(np.float64)
        # Cols: 0:beh_t05, 1:beh_t10, 2:beh_lse10, 3:beh_rec10, 4:beh_ev10, 5:raw_t10, 6:raw_rec10, 7:raw_ev10
        wm_v = 0.30 * wcv[:, 3] + 0.25 * wcv[:, 2] + 0.20 * wcv[:, 4] + 0.15 * wcv[:, 5] + 0.10 * wcv[:, 7]
        wm_t = 0.30 * wct[:, 3] + 0.25 * wct[:, 2] + 0.20 * wct[:, 4] + 0.15 * wct[:, 5] + 0.10 * wct[:, 7]
        wc7 = w4.cp_mask_subcell(*w4.live_orth_subcell(wm_v, wm_t, m_min=100, do_cp=True), m_min=100)
        c7_cp0 = tuple(0.55 * c7_base[i] + 0.20 * sa7[i] + 0.25 * wc7[i] for i in range(3))
    else:
        c7_cp0 = tuple(0.70 * c7_base[i] + 0.30 * sa7[i] for i in range(3))

    # --- C8 M4_TX ---
    c8 = P["M4_TX"]

    # --- C9 XCAT CatPrior variants (v1_base, v1+v3, v1+rhSM, v1+v3+rhSM) ---
    cp1_cb = _load_raw_norm(ROOT / "runs/v090/catprior_v1/val_S1_v090_CatPrior243k_CB_item.npy",
                            ROOT / "runs/v090/catprior_v1/test_S1_v090_CatPrior243k_CB_item.npy")
    cp1_lgb = _load_raw_norm(ROOT / "runs/v090/catprior_v1/val_S1_v090_CatPrior243k_LGB_item.npy",
                             ROOT / "runs/v090/catprior_v1/test_S1_v090_CatPrior243k_LGB_item.npy")
    v1_r = (0.60 * cp1_cb[0] + 0.40 * cp1_lgb[0], 0.60 * cp1_cb[1] + 0.40 * cp1_lgb[1])

    cp3_parts = []
    for nm, f_v, f_t, wt in [
        ("cp3_cb6", "val_catprior_v3_ep_cb6_item.npy", "test_catprior_v3_ep_cb6_item.npy", 0.55),
        ("cp3_lgb", "val_catprior_v3_ep_lgb_all_item.npy", "test_catprior_v3_ep_lgb_all_item.npy", 0.45),
    ]:
        r = _load_raw_norm(ROOT / "runs/v090/catprior_v3_episode" / f_v, ROOT / "runs/v090/catprior_v3_episode" / f_t)
        if r is not None:
            cp3_parts.append((nm, r, wt))

    rh_cp_parts = []
    m496_dir = ROOT / "runs/v090/rawhist_496k_mega"
    for nm, root_d, sub, fv, ft, wt in [
        ("rh_sm160_cp",          sm_dir,   "rh_sm_150k_d160_s2026",         "val_catprior.npy",      "test_catprior.npy",      1.0),
        ("rh_sm160_cp_last",     sm_dir,   "rh_sm_150k_d160_s2026",         "val_catprior_last.npy", "test_catprior_last.npy", 0.8),
        ("rh_sm192_cp",          sm_dir,   "rh_sm_150k_d192_s7777",         "val_catprior.npy",      "test_catprior.npy",      1.2),
        ("rh_sm_sddcn_cp",       sm_dir,   "rh_sm_150k_sddcn_d192_s303",    "val_catprior.npy",      "test_catprior.npy",      1.2),
        ("rh_278k_sddcn_cp",     u278_dir, "rh_278k_sddcn_d192_s303",       "val_catprior.npy",      "test_catprior.npy",      1.8),
        ("rh_278k_sddcn_cp_last",u278_dir, "rh_278k_sddcn_d192_s303",       "val_catprior_last.npy", "test_catprior_last.npy", 1.8),
        ("rh_278k_tx_cp",        u278_dir, "rh_278k_tx_d192_s404",          "val_catprior.npy",      "test_catprior.npy",      1.8),
        ("rh_496k_sddcn_cp",     m496_dir, "rh_496k_sddcn_d256_L5_s808",    "val_catprior.npy",      "test_catprior.npy",      2.2),
        ("rh_496k_sddcn_cp_last",m496_dir, "rh_496k_sddcn_d256_L5_s808",    "val_catprior_last.npy", "test_catprior_last.npy", 2.2),
    ]:
        r = _load_raw_norm(root_d / sub / fv, root_d / sub / ft)
        if r is not None:
            rh_cp_parts.append((nm, r, wt))

    def _gate_soft160(o):
        gv = np.where(w4.proj_v.m_row < 160, 1.0, 0.50)
        gt = np.where(w4.proj_t.m_row < 160, 1.0, 0.50)
        return gv * o[0], gv * o[1], gt * o[2]

    c9_map = {"v1_soft160": _gate_soft160(_orth_catprior(v1_r[0], v1_r[1], ws))}
    c9_members = {"v1_soft160": [("cp1_cb", 0.6), ("cp1_lgb", 0.4)]}

    if cp3_parts:
        t3 = sum(x[2] for x in cp3_parts)
        v3_r = (sum((x[2] / t3) * x[1][0] for x in cp3_parts), sum((x[2] / t3) * x[1][1] for x in cp3_parts))
        b = (0.55 * v1_r[0] + 0.45 * v3_r[0], 0.55 * v1_r[1] + 0.45 * v3_r[1])
        c9_map["v1_v3_soft160"] = _gate_soft160(_orth_catprior(b[0], b[1], ws))
        c9_members["v1_v3_soft160"] = [("v1", 0.55)] + [(x[0], 0.45 * x[2] / t3) for x in cp3_parts]

    if rh_cp_parts:
        trh = sum(x[2] for x in rh_cp_parts)
        rh_r = (sum((x[2] / trh) * x[1][0] for x in rh_cp_parts), sum((x[2] / trh) * x[1][1] for x in rh_cp_parts))
        for tag_c9, w1, w3, wrh in [
            ("v1_rh45_soft160", 0.55, 0.00, 0.45),
            ("v1_rh60_soft160", 0.40, 0.00, 0.60),
            ("v1_v3_rh45_soft160", 0.35, 0.20, 0.45),
            ("v1_v3_rh55_all", 0.25, 0.20, 0.55),
        ]:
            if w3 > 0 and not cp3_parts:
                continue
            bv = w1 * v1_r[0] + wrh * rh_r[0] + (w3 * v3_r[0] if w3 > 0 else 0.0)
            bt = w1 * v1_r[1] + wrh * rh_r[1] + (w3 * v3_r[1] if w3 > 0 else 0.0)
            o = _orth_catprior(bv, bt, ws)
            c9_map[tag_c9] = o if tag_c9.endswith("_all") else _gate_soft160(o)
            c9_members[tag_c9] = [("v1", w1), ("v3", w3)] + [(x[0], wrh * x[2] / trh) for x in rh_cp_parts]

    members = dict(
        C1=list(zip(n_names, n_ws)), C1B_short=list(zip(sm_names, sm_ws)),
        C2_trees=list(zip(tr_names, tr_ws)), C2_tabneu=list(zip(tn_names, tn_ws)),
        C3=m3, C4=m4, C5_hi=m5_hi, C5_lo=m5_lo, C6_hi=m6_hi, C6_mid=m6_mid, C9=c9_members,
    )
    return dict(
        c1=c1_mix, c1b_short=c1b_short, c2_merged=c2_merged, c2_trees=c2_trees_only, c2b_tabneu=c2b_tabneu_only,
        c3=c3_cp0, c4=c4_cp0, c5=c5_cp0, c6=c6_cp0, c7=c7_cp0, c8=c8, c9=c9_map, members=members,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-shortmid-c1", action="store_true")
    ap.add_argument("--use-m5e", action="store_true")
    ap.add_argument("--use-v19b", action="store_true")
    ap.add_argument("--c1-sc-w", type=float, default=0.50)
    ap.add_argument("--only-keys", type=str, default=None)
    ap.add_argument("--extra-cp", type=float, default=0.003)
    ap.add_argument("--late-w", type=float, default=0.25)
    ap.add_argument("--save-json", type=str, default="runs/v090/opt_w4_v3_omega.json")
    ap.add_argument("--export-key", type=str, default=None)
    ap.add_argument("--export-name", type=str, default=None)
    ap.add_argument("--eb-mode", type=str, default="flat_v049", choices=["flat_v049", "flat_v049_plus_vhfr", "nocp_100_50_tau2d"])
    a = ap.parse_args()

    t0 = time.time()
    w4 = Wave4Workspace()
    sh = build_v3_components(w4, use_shortmid_c1=a.use_shortmid_c1, use_m5e=a.use_m5e, use_v19b=a.use_v19b, c1_sc_w=a.c1_sc_w)
    print(f"[v3 Components built in {time.time()-t0:.1f}s]", flush=True)
    for k, v in sh["members"].items():
        if k != "C9":
            print(f"  {k}: {v}", flush=True)
    print(f"  C9 variants available: {list(sh['c9'].keys())}", flush=True)

    spec_9 = [
        ("C1_NEURAL128K_ZVL", (0.012, 0.032), 0.018),
        ("C2_TREES292K_ZVL",  (0.014, 0.038), 0.024),
        ("C3_FT_LONG",        (0.00, 1.00),   0.60),
        ("C4_META_V5",        (0.30, 1.25),   0.90),
        ("C5_TS_ALL",         (0.35, 1.10),   0.85),
        ("C6_TS_LONG",        (0.15, 1.00),   0.60),
        ("C7_ANALYTICAL",     (0.008, 0.028), 0.016),
        ("C8_M4_TX",          (0.12, 0.19),   0.18),
        ("C9_XCAT_CATPRIOR",  (0.004, 0.028), 0.014),
    ]
    spec_10 = [
        ("C1_NEURAL128K_ZVL", (0.012, 0.032), 0.018),
        ("C2_TREES292K_ZVL",  (0.006, 0.028), 0.014),
        ("C2B_TABNEURAL_292K",(0.006, 0.028), 0.014),
        ("C3_FT_LONG",        (0.00, 1.00),   0.60),
        ("C4_META_V5",        (0.30, 1.25),   0.90),
        ("C5_TS_ALL",         (0.35, 1.10),   0.85),
        ("C6_TS_LONG",        (0.15, 1.00),   0.60),
        ("C7_ANALYTICAL",     (0.008, 0.028), 0.016),
        ("C8_M4_TX",          (0.12, 0.19),   0.18),
        ("C9_XCAT_CATPRIOR",  (0.004, 0.028), 0.014),
    ]

    spec_10_sm0 = [
        ("C1_NEURAL128K_ZVL", (0.012, 0.036), 0.020),
        ("C1B_SHORTMID_M0",   (0.000, 0.024), 0.010),
        ("C2_TREES292K_ZVL",  (0.014, 0.038), 0.024),
        ("C3_FT_LONG",        (0.00, 1.00),   0.60),
        ("C4_META_V5",        (0.30, 1.25),   0.90),
        ("C5_TS_ALL",         (0.35, 1.10),   0.85),
        ("C6_TS_LONG",        (0.15, 1.00),   0.60),
        ("C7_ANALYTICAL",     (0.008, 0.032), 0.018),
        ("C8_M4_TX",          (0.12, 0.19),   0.18),
        ("C9_XCAT_CATPRIOR",  (0.004, 0.028), 0.014),
    ]

    configs = []
    for c9k in sh["c9"].keys():
        configs.append((f"V3_9c_{c9k}", False, c9k, False, False))
    best_c9_k = "v1_v3_rh45_soft160" if "v1_v3_rh45_soft160" in sh["c9"] else (
        "v1_rh45_soft160" if "v1_rh45_soft160" in sh["c9"] else (
            "v1_v3_soft160" if "v1_v3_soft160" in sh["c9"] else "v1_soft160"
        )
    )
    if sh["c1b_short"] is not None:
        configs.append((f"V3_SM0_{best_c9_k}", False, best_c9_k, False, True))
        configs.append((f"V3_SM0_{best_c9_k}_TEMP", False, best_c9_k, True, True))
    configs.append((f"V3_9c_{best_c9_k}_TEMP", False, best_c9_k, True, False))
    if "v1_rh45_soft160" in sh["c9"] and best_c9_k != "v1_rh45_soft160":
        configs.append(("V3_9c_v1_rh45_soft160_TEMP", False, "v1_rh45_soft160", True, False))
    configs.append((f"V3_10c_{best_c9_k}", True, best_c9_k, False, False))
    if a.only_keys:
        keep = set(x.strip() for x in a.only_keys.split(",") if x.strip())
        configs = [c for c in configs if c[0] in keep]

    results, cache = {}, {}
    for cfg_key, split_c2, c9k, use_temp, use_sm0 in configs:
        print(f"\n================ [{cfg_key}] ================", flush=True)
        C = {
            "C1_NEURAL128K_ZVL": sh["c1"],
            "C3_FT_LONG":        sh["c3"],
            "C4_META_V5":        sh["c4"],
            "C5_TS_ALL":         sh["c5"],
            "C6_TS_LONG":        sh["c6"],
            "C7_ANALYTICAL":     sh["c7"],
            "C8_M4_TX":          sh["c8"],
            "C9_XCAT_CATPRIOR":  sh["c9"][c9k],
        }
        if use_sm0 and sh["c1b_short"] is not None:
            C["C1B_SHORTMID_M0"] = sh["c1b_short"]
            C["C2_TREES292K_ZVL"] = sh["c2_merged"]
            sp = spec_10_sm0
        elif split_c2 and sh["c2b_tabneu"] is not None:
            C["C2_TREES292K_ZVL"] = sh["c2_trees"]
            C["C2B_TABNEURAL_292K"] = sh["c2b_tabneu"]
            sp = spec_10
        else:
            C["C2_TREES292K_ZVL"] = sh["c2_merged"]
            sp = spec_9

        if use_temp:
            rf = run_temp_nested(w4, C, sp, extra_cp=a.extra_cp, tag=cfg_key, late_w=a.late_w)
        else:
            rf = run_7cluster_nested(w4, C, sp, extra_cp=a.extra_cp, tag=cfg_key, late_w=a.late_w, is_long_only=False)
        meta_c = dict(
            cfg_key=cfg_key, split_c2=split_c2, c9_key=c9k, use_temp=use_temp,
            use_shortmid_c1=a.use_shortmid_c1, use_m5e=a.use_m5e, use_v19b=a.use_v19b,
            late_w=a.late_w, members={k: v for k, v in sh["members"].items() if k != "C9"},
            c9_members=sh["members"]["C9"][c9k],
        )
        cache[cfg_key] = (rf, meta_c)
        results[cfg_key] = {"cfg": meta_c, "full": {k: v for k, v in rf.items() if k != "deltas_med"}}

    p = Path(a.save_json); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, indent=2, default=float))
    print(f"\nSaved v3 omega results -> {p} ({time.time()-t0:.1f}s)", flush=True)

    if a.export_key and a.export_name:
        rf, meta_c = cache[a.export_key]
        assert rf["ok_nest"] and rf["ok_med"], f"REFUSING EXPORT {a.export_name}: failed 16-gate check!"
        spec_out = {
            "type": "wave4_omega_v3", "cfg_key": a.export_key, "meta": meta_c,
            "cluster_weights": rf["med_w"], "med_t": rf.get("med_t"), "extra_cp": rf["extra_cp"], "eb_mode": a.eb_mode,
        }
        export_wave3_submission(
            w4.ws, w4.ev, a.export_name, f"Wave-4 Omega v3 ({a.export_key}, eb={a.eb_mode})",
            *rf["deltas_med"], eb_mode=a.eb_mode, blend_spec=spec_out,
        )


if __name__ == "__main__":
    main()
