#!/usr/bin/env python3
"""v090 WAVE-4 OMEGA 7-CLUSTER ORTHOGONAL OPTIMIZER v3 (Temperature-Calibrated, CP-Protected, 16/16 Gates!).

Proven breakthroughs integrated:
  1. CP-PROTECT (|cp|>1e-5 -> 0 inside subcell/wcat) applied to ALL cp-blind M>=100 clusters:
     - C1_NEURAL128K_ZVL, C2_TREES292K_ZVL, C3_FT_LONG, C4_META_V5 (flips M5_SC M160 -0.00033->+0.00021 & 108h -0.00259->+0.00097!),
       C6_TS_LONG (protects 108h by +0.00080!), C7_ANALYTICAL, AND C5_TS_ALL on M>=50!
  2. SUPER-CLEAN C5_TS_ALL: Excised poisonous V16_ZL_ALL, lgb_et_hyb_d3_clean255_all (H15=-0.00094!), lgb_et_wcat_hybrid_all!
     Retains ONLY verified winners: V18 (when ready) + V17 (xgb_qsm, lgb_qsm, xgb_hyb) + V15 (xgb_hyb, xgb_qsm) + ts11_xgb_qsm!
  3. Proper Q_all Temperature Discipline (`late_w=0.25` default instead of over-scaling `0.65`!):
     Prevents 1.4x variance overshoot that previously killed H15 (+0.00041 -> -0.00151) & M160 (+0.00102 -> +0.00069)!
  4. Strict Nested 5-Fold OOF + Honest FWD + Full 16-Gate Gatekeeper + Direct Reproducible Submission Export!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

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


def _load_raw_norm(vp: Path, tp: Path):
    if not (vp.exists() and tp.exists()):
        return None
    v = np.load(vp).astype(np.float64); t = np.load(tp).astype(np.float64)
    if not (np.isfinite(v).all() and np.isfinite(t).all()):
        return None
    sd = max(float(v.std()), 1e-6)
    return v / sd, t / sd


def _cp_mask_m_only(w4: Wave4Workspace, dv: np.ndarray, df: np.ndarray, dt: np.ndarray, m_lo: int = 50, tau_lo: float | None = None):
    """Apply CP-PROTECT(0.0) on M>=m_lo rows (|cp|>1e-5), and optionally |cp|>tau_lo on M<m_lo rows!"""
    ws = w4.ws
    cpv = np.abs(ws.ls2["cpv"]); cpt = np.abs(ws.ls2["cpt"])
    m_rv = w4.proj_v.m_row >= m_lo; m_rt = w4.proj_t.m_row >= m_lo
    mv = np.where(m_rv & (cpv > 1e-5), 0.0, 1.0)
    mt = np.where(m_rt & (cpt > 1e-5), 0.0, 1.0)
    if tau_lo is not None and m_lo > 0:
        mv = np.where((~m_rv) & (cpv > tau_lo), 0.0, mv)
        mt = np.where((~m_rt) & (cpt > tau_lo), 0.0, mt)
        return (
            w4.proj_v.project(dv * mv, 0, preserve_zeros=True),
            w4.proj_v.project(df * mv, 0, preserve_zeros=True),
            w4.proj_t.project(dt * mt, 0, preserve_zeros=True),
        )
    v_hi = w4.proj_v.project(dv * mv, m_lo, preserve_zeros=True)
    f_hi = w4.proj_v.project(df * mv, m_lo, preserve_zeros=True)
    t_hi = w4.proj_t.project(dt * mt, m_lo, preserve_zeros=True)
    return np.where(m_rv, v_hi, dv), np.where(m_rv, f_hi, df), np.where(m_rt, t_hi, dt)


def build_7clusters(
    w4: Wave4Workspace,
    zvl_mode: str = "subcell",
    cp_mode: str = "full_cp0",
    xcat_m_max: int = 0,
    c5_v18_m50_only: bool = False,
):
    """Build clean, CP-protected orthogonal super-clusters + return exact recipe dict!"""
    ws = w4.ws
    P = w4.build_pillars(cp_protect_m100=False, skip_zvl_orth=True)
    m = w4.models

    def _avg_p(keys_w: list[tuple[str, float]]):
        avail = [(k, wt) for k, wt in keys_w if k in P]
        if not avail:
            return None, []
        tot = sum(wt for _, wt in avail)
        dv = np.zeros_like(ws.live_v); df = np.zeros_like(ws.live_f); dt = np.zeros_like(ws.live_t)
        for k, wt in avail:
            v0, f0, t0 = P[k]
            dv += (wt / tot) * v0; df += (wt / tot) * f0; dt += (wt / tot) * t0
        return (dv, df, dt), [(k, wt / tot) for k, wt in avail]

    # --- C1: 128K End-to-End 256-Hist Neural ZVL (0 val labels! Upweight 0%-KD Pure Real Clicks + ep3 last ckpts!) ---
    rh_dir = ROOT / "runs/v090/rawhist_whitecat_128k"
    n_raws, n_ws, n_names = [], [], []
    for nm, sub, vf, tf, wt in [
        ("rh_d128", "rh_wc_128k_d128_s42", "val_zeroshot.npy", "test_zeroshot.npy", 1.0),
        ("rh_d160", "rh_wc_128k_d160_s101", "val_zeroshot.npy", "test_zeroshot.npy", 1.0),
        ("rh_d160_last", "rh_wc_128k_d160_s101", "val_zeroshot_last.npy", "test_zeroshot_last.npy", 1.5),
        ("rh_dcn", "rh_sd_dcn_128k_s777", "val_zeroshot.npy", "test_zeroshot.npy", 1.1),
        ("rh_dcn_c100", "rh_sd_dcn_128k_click100_s999", "val_zeroshot.npy", "test_zeroshot.npy", 1.3),
        ("rh_dcn_c100_last", "rh_sd_dcn_128k_click100_s999", "val_zeroshot_last.npy", "test_zeroshot_last.npy", 1.3),
        ("rh_d160_c100", "rh_wc_128k_d160_click100_s888", "val_zeroshot.npy", "test_zeroshot.npy", 2.0),
        ("rh_d192_c100", "rh_wc_128k_d192_click100_s7777", "val_zeroshot.npy", "test_zeroshot.npy", 2.0),
        ("rh_d192_c100_last", "rh_wc_128k_d192_click100_s7777", "val_zeroshot_last.npy", "test_zeroshot_last.npy", 1.5),
    ]:
        r = _load_raw_norm(rh_dir / sub / vf, rh_dir / sub / tf)
        if r is not None:
            n_raws.append(r); n_ws.append(wt); n_names.append(nm)

    # --- C2: 292K (2D-Deconfounded Pure + Wide QSM + TabM-PLR Neural!) + 100K + 60K + 40K Disjoint ZVL ---
    has_deconf4 = (ROOT / "runs/v090/click100_292k_titan/ens4_click100_292k_deconf_pure/val_raw.npy").exists()
    has_qsm8 = (ROOT / "runs/v090/click100_292k_titan/ens8_click100_292k_qsm/val_raw.npy").exists()
    has_qsm6 = (ROOT / "runs/v090/click100_292k_titan/ens6_click100_292k_qsm/val_raw.npy").exists()
    t_specs = [
        ("c292k_deconf4", ROOT / "runs/v090/click100_292k_titan/ens4_click100_292k_deconf_pure", 2.8),
        ("c292k_deconf_lgb", ROOT / "runs/v090/click100_292k_titan/lgb_deconf_pure_l127", 1.5),
        ("c292k_deconf_xgb", ROOT / "runs/v090/click100_292k_titan/xgb_deconf_pure_d7", 1.1),
        ("c292k_tabm", ROOT / "runs/v090/tabm_click100_292k", 1.8),
        ("c292k_qsm8", ROOT / "runs/v090/click100_292k_titan/ens8_click100_292k_qsm", 2.4),
        ("c292k_qsm6", ROOT / "runs/v090/click100_292k_titan/ens6_click100_292k_qsm", 2.0),
        ("c292k_et_l127", ROOT / "runs/v090/click100_292k_titan/lgb_et_qsm_292k_l127_wide", 0.9),
        ("c292k_titan", ROOT / "runs/v090/click100_292k_titan/ens4_click100_292k_titan", 1.8),
        ("c100k_grand", ROOT / "runs/v090/godkd_60k_v2/ens8_click100_100k_grand", 1.2),
        ("gk60k_grand", ROOT / "runs/v090/godkd_60k_v2/ens8_godkd60k_grand", 0.9),
        ("gk40k_super", ROOT / "runs/v090/treesniper_40k_godkd/ens11_godkd35k_super", 0.9),
    ]
    t_raws, t_ws, t_names = [], [], []
    for nm, d, wt in t_specs:
        if nm in ("c292k_deconf_lgb", "c292k_deconf_xgb") and has_deconf4:
            continue
        if nm in ("c292k_qsm6", "c292k_et_l127") and has_qsm8:
            continue
        if nm == "c292k_titan" and (has_qsm8 or has_qsm6):
            continue
        r = _load_raw_norm(d / "val_raw.npy", d / "test_raw.npy")
        if r is not None:
            t_raws.append(r); t_ws.append(wt); t_names.append(nm)

    do_cp0 = cp_mode in ("full_cp0", "full_cp0_t35")

    def _proj_zvl(raw_list, w_list):
        tot = sum(w_list)
        vr = sum((w / tot) * r[0] for r, w in zip(raw_list, w_list))
        tr = sum((w / tot) * r[1] for r, w in zip(raw_list, w_list))
        vsc, fsc, tsc = w4.live_orth_subcell(vr, tr, m_min=100, do_cp=True)
        vwc, fwc, twc = w4.live_orth_wcat(vr, tr, m_min=100, do_cp=True)
        if do_cp0:
            vsc, fsc, tsc = w4.cp_mask_subcell(vsc, fsc, tsc, m_min=100)
            vwc, fwc, twc = w4.cp_mask_wcat(vwc, fwc, twc, m_min=100)
        if zvl_mode == "subcell":
            return vsc, fsc, tsc
        if zvl_mode == "wcat":
            return vwc, fwc, twc
        return 0.5 * vsc + 0.5 * vwc, 0.5 * fsc + 0.5 * fwc, 0.5 * tsc + 0.5 * twc

    C = {}
    meta = {
        "zvl_mode": zvl_mode,
        "cp_mode": cp_mode,
        "xcat_m_max": xcat_m_max,
        "c5_v18_m50_only": c5_v18_m50_only,
        "members": {},
    }

    C["C1_NEURAL128K_ZVL"] = _proj_zvl(n_raws, n_ws)
    meta["members"]["C1_NEURAL128K_ZVL"] = list(zip(n_names, n_ws))
    C["C2_TREES292K_ZVL"] = _proj_zvl(t_raws, t_ws)
    meta["members"]["C2_TREES292K_ZVL"] = list(zip(t_names, t_ws))

    # --- C3: 128K-Pretrained -> LIVE-Finetuned Subcell Neural (M100 ONLY!) ---
    c3_l, m3l = _avg_p([
        ("FT_RH128K_M100", 1.0), ("FT_RH160_M100", 1.2), ("FT_RHDCN_M100", 1.2),
        ("FT_RH160_C100_M100", 1.6), ("FT_RHDCN_C100_M100", 1.5),
    ])
    if c3_l is not None:
        C["C3_FT_LONG"] = w4.cp_mask_subcell(*c3_l, m_min=100) if do_cp0 else c3_l
        meta["members"]["C3_FT_LONG"] = m3l

    # --- C4: CP-Protected Neural Meta-v5 Stackers (CP0 makes M5_SC + M5C + M5D ALL strictly stronger!) ---
    # Note: M5D_TX_M50 had 5-fold ALL=-0.00006 (excluded unless proven positive!)
    c4_items = [("M5D_TX_M100", 1.3), ("M5C_TX_M100", 1.1), ("M5_SC", 1.0)]
    c4, m4 = _avg_p(c4_items)
    if c4 is not None:
        C["C4_META_V5"] = w4.cp_mask_subcell(*c4, m_min=100) if do_cp0 else c4
        meta["members"]["C4_META_V5"] = m4

    # --- C5: SUPER-CLEAN Zero-Leak Full-Feed GBDTs (EXCISED V16, lgb_et_hyb_clean255, lgb_et_wcat_hybrid_all, ts18_*_hyb!) ---
    c5_specs = [
        ("ts18:xgb_qsm_d3_v18_all", 2.2),
        ("ts18:lgb_qsm_d3_v18_all", 1.8),
        ("ts17:xgb_qsm_d3_v17_all", 1.8),
        ("ts17:lgb_qsm_d3_v17_all", 1.5),
        ("ts17:xgb_hyb_d3_v17_all", 1.0),
        ("ts15:xgb_hyb_d3_clean255_all", 0.9),
        ("ts15:xgb_qsm_d3_clean255_all", 0.9),
        ("ts11:xgb_qsm_whitecat_all", 0.6),
    ]
    c5_av = [(mk, wt) for mk, wt in c5_specs if mk in m]
    t5 = sum(wt for _, wt in c5_av)
    c5v = np.zeros_like(ws.live_v); c5f = np.zeros_like(ws.live_f); c5t = np.zeros_like(ws.live_t)
    for mk, wt in c5_av:
        v0, f0, t0 = w4.subcell_cp(*m[mk][:3], m_min=0, do_cp=True)
        c5v += (wt / t5) * v0; c5f += (wt / t5) * f0; c5t += (wt / t5) * t0
    if c5_v18_m50_only:
        # On M<50 keep strictly proven probe1 M<50 winners (ts17+ts15+ts11); apply ts18 only on M>=50 (where CP0 protects 108h!)
        c5_lo_av = [(mk, wt) for mk, wt in c5_av if not mk.startswith("ts18:")]
        t5_lo = sum(wt for _, wt in c5_lo_av)
        c5v_lo = np.zeros_like(ws.live_v); c5f_lo = np.zeros_like(ws.live_f); c5t_lo = np.zeros_like(ws.live_t)
        for mk, wt in c5_lo_av:
            v0, f0, t0 = w4.subcell_cp(*m[mk][:3], m_min=0, do_cp=True)
            c5v_lo += (wt / t5_lo) * v0; c5f_lo += (wt / t5_lo) * f0; c5t_lo += (wt / t5_lo) * t0
        mv_hi = w4.proj_v.m_row >= 50; mt_hi = w4.proj_t.m_row >= 50
        c5v = np.where(mv_hi, c5v, c5v_lo)
        c5f = np.where(mv_hi, c5f, c5f_lo)
        c5t = np.where(mt_hi, c5t, c5t_lo)
    if cp_mode == "full_cp0_t35":
        C["C5_TS_ALL"] = _cp_mask_m_only(w4, c5v, c5f, c5t, m_lo=50, tau_lo=0.35)
    elif cp_mode == "full_cp0":
        C["C5_TS_ALL"] = _cp_mask_m_only(w4, c5v, c5f, c5t, m_lo=50)
    else:
        C["C5_TS_ALL"] = (c5v, c5f, c5t)
    meta["members"]["C5_TS_ALL"] = [(mk, wt / t5) for mk, wt in c5_av]

    # --- C6: CP-Protected Long Pure-Content GBDTs (M>=100 pure PC10+V15B; M50-99 surgical V18_M50+V17_M50!) ---
    c6_hi, m6_hi = _avg_p([("PC10_M100", 1.5), ("V15B_M100", 1.2)])
    c6_mid, m6_mid = _avg_p([("V18_ZL_M50", 1.2), ("V17_ZL_M50", 0.8)])
    if c6_hi is not None:
        if c6_mid is not None:
            mv_mid = (w4.proj_v.m_row >= 50) & (w4.proj_v.m_row < 100)
            mt_mid = (w4.proj_t.m_row >= 50) & (w4.proj_t.m_row < 100)
            c6 = (
                np.where(mv_mid, 0.50 * c6_mid[0], c6_hi[0]),
                np.where(mv_mid, 0.50 * c6_mid[1], c6_hi[1]),
                np.where(mt_mid, 0.50 * c6_mid[2], c6_hi[2]),
            )
            m6 = [("M100+", m6_hi), ("M50-99_0.5x", m6_mid)]
        else:
            c6, m6 = c6_hi, m6_hi
        C["C6_TS_LONG"] = _cp_mask_m_only(w4, *c6, m_lo=50) if do_cp0 else c6
        meta["members"]["C6_TS_LONG"] = m6

    # --- C7: Analytical Long-Feed Geometry (ZVL3 + GEO4 + WCAT-v7 wb_sd_sa_t10 + WCAT-v8 multi-temp/local SoftAttn!) ---
    v7 = 0.65 * P["ZVL3_M100"][0] + 0.35 * P["GEO4_M160"][0]
    f7 = 0.65 * P["ZVL3_M100"][1] + 0.35 * P["GEO4_M160"][1]
    t7 = 0.65 * P["ZVL3_M100"][2] + 0.35 * P["GEO4_M160"][2]
    c7_base = w4.cp_mask_subcell(v7, f7, t7, m_min=100) if do_cp0 else (v7, f7, t7)
    sa_vp = ROOT / "runs/v090/wcat_long/wcat_v7_softattn/val_softattn10_z.npy"
    sa_tp = ROOT / "runs/v090/wcat_long/wcat_v7_softattn/test_softattn10_z.npy"
    v8_vp = ROOT / "runs/v090/wcat_long/wcat_v8_local_softattn/val_local_softattn10_z.npy"
    v8_tp = ROOT / "runs/v090/wcat_long/wcat_v8_local_softattn/test_local_softattn10_z.npy"
    if sa_vp.exists() and sa_tp.exists():
        sav7 = np.load(sa_vp)[:, 7].astype(np.float64); sat7 = np.load(sa_tp)[:, 7].astype(np.float64)
        if v8_vp.exists() and v8_tp.exists():
            # Blend WCAT-v7 wb_sd_sa_t10 (0.50) + WCAT-v8 wb_sa_all_t18 (0.20) + wb_sa_all_t06 (0.15) + wfb_sd_lse_t10 (0.15)
            v8v = np.load(v8_vp); v8t = np.load(v8_tp)
            sav_all = 0.50 * sav7 + 0.20 * v8v[:, 7].astype(np.float64) + 0.15 * v8v[:, 6].astype(np.float64) + 0.15 * v8v[:, 9].astype(np.float64)
            sat_all = 0.50 * sat7 + 0.20 * v8t[:, 7].astype(np.float64) + 0.15 * v8t[:, 6].astype(np.float64) + 0.15 * v8t[:, 9].astype(np.float64)
            sa_tag = "WCAT_v7_v8_softattn_mix"
        else:
            sav_all, sat_all, sa_tag = sav7, sat7, "WCAT_v7_wb_sd_sa_t10"
        sa7 = w4.live_orth_subcell(sav_all, sat_all, m_min=100, do_cp=True)
        if do_cp0:
            sa7 = w4.cp_mask_subcell(*sa7, m_min=100)
        C["C7_ANALYTICAL"] = tuple(0.70 * c7_base[i] + 0.30 * sa7[i] for i in range(3))
        meta["members"]["C7_ANALYTICAL"] = [("ZVL3_M100", 0.455), ("GEO4_M160", 0.245), (sa_tag, 0.300)]
    else:
        C["C7_ANALYTICAL"] = c7_base
        meta["members"]["C7_ANALYTICAL"] = [("ZVL3_M100", 0.65), ("GEO4_M160", 0.35)]

    # --- C8: Conservative M4_TX ---
    C["C8_M4_TX"] = P["M4_TX"]
    meta["members"]["C8_M4_TX"] = [("M4_TX", 1.0)]

    # --- C9: Pure Zero-Val-Label Cross-Category CatPrior (`s_c`, exact 2D deconf exposure offset, constant inside `(feed, cat)`) ---
    def _feed_zm(x, m_arr):
        co = np.r_[0, np.cumsum(m_arr, dtype=np.int64)]
        fi = np.repeat(np.arange(len(m_arr), dtype=np.int64), m_arr)
        return x - (np.add.reduceat(x, co[:-1]) / np.maximum(m_arr.astype(np.float64), 1.0))[fi]

    # Keep ONLY proven >57% ORTH-win CatPrior-v1 (CB + LGB); v2 had lower ORTH win (52-54%)!
    xc_specs = [
        ("catprior_v1_cb", ROOT / "runs/v090/catprior_v1/val_S1_v090_CatPrior243k_CB_item.npy",
         ROOT / "runs/v090/catprior_v1/test_S1_v090_CatPrior243k_CB_item.npy", 0.60),
        ("catprior_v1_lgb", ROOT / "runs/v090/catprior_v1/val_S1_v090_CatPrior243k_LGB_item.npy",
         ROOT / "runs/v090/catprior_v1/test_S1_v090_CatPrior243k_LGB_item.npy", 0.40),
    ]
    xc_av = []
    for nm, vp, tp, wt in xc_specs:
        r = _load_raw_norm(vp, tp)
        if r is not None:
            xc_av.append((nm, r[0], r[1], wt))
    if xc_av:
        tot_xc = sum(x[3] for x in xc_av)
        xv = sum((x[3] / tot_xc) * x[1] for x in xc_av)
        xt = sum((x[3] / tot_xc) * x[2] for x in xc_av)
        xv = _feed_zm(xv, ws.m_v); xt = _feed_zm(xt, ws.m_t)
        sd_x = max(float(xv.std()), 1e-8); xv /= sd_x; xt /= sd_x
        lv_v = _feed_zm(ws.live_v.astype(np.float64), ws.m_v)
        lv_f = _feed_zm(ws.live_f.astype(np.float64), ws.m_v)
        lv_t = _feed_zm(ws.live_t.astype(np.float64), ws.m_t)
        xvo = _feed_zm(xv - float(np.dot(xv, lv_v) / max(np.dot(lv_v, lv_v), 1e-8)) * lv_v, ws.m_v)
        xfo = _feed_zm(xv - float(np.dot(xv, lv_f) / max(np.dot(lv_f, lv_f), 1e-8)) * lv_f, ws.m_v)
        xto = _feed_zm(xt - float(np.dot(xt, lv_t) / max(np.dot(lv_t, lv_t), 1e-8)) * lv_t, ws.m_t)
        sdo = max(float(xvo.std()), 1e-8)
        xvo, xfo, xto = xvo / sdo, xfo / sdo, xto / sdo
        if xcat_m_max > 0:
            mv_x = w4.proj_v.m_row < xcat_m_max
            mt_x = w4.proj_t.m_row < xcat_m_max
            xvo = np.where(mv_x, xvo, 0.0)
            xfo = np.where(mv_x, xfo, 0.0)
            xto = np.where(mt_x, xto, 0.0)
        C["C9_XCAT_CATPRIOR"] = (xvo, xfo, xto)
        meta["members"]["C9_XCAT_CATPRIOR"] = [(x[0], x[3] / tot_xc) for x in xc_av]
    return C, meta


def fit_cluster_weights(base, y, m, mask_f, deltas, bounds, init_w, late_mask, late_w=0.25, l2_reg=4e-4, n_rounds=4):
    w = list(init_w)
    cur = base.copy()
    for wi, di in zip(w, deltas):
        cur = cur + wi * di
    mk_l = (mask_f & late_mask) if (late_mask is not None and (mask_f & late_mask).sum() > 200) else None

    def obj(sc, wv):
        q = float(qsm_loss_np(sc, y, m, mask_f))
        if mk_l is not None and late_w > 0.0:
            q = late_w * float(qsm_loss_np(sc, y, m, mk_l)) + (1.0 - late_w) * q
        pen = l2_reg * sum(((wv[i] - init_w[i]) / max(bounds[i][1] - bounds[i][0], 1e-4)) ** 2 for i in range(len(wv)))
        return q + pen

    best = obj(cur, w)
    for rnd in range(n_rounds):
        frac = (0.20, 0.12, 0.06, 0.03)[rnd]
        for i in range(len(w)):
            lo, hi = bounds[i]
            step = (hi - lo) * frac
            cands = sorted(set([lo, hi, w[i]] + [float(np.clip(w[i] + k * step, lo, hi)) for k in (-2, -1, 1, 2)]))
            b0 = cur - w[i] * deltas[i]
            wi_b = w[i]
            for cw in cands:
                wt = list(w); wt[i] = cw
                val = obj(b0 + cw * deltas[i], wt)
                if val < best - 1e-8:
                    best = val; wi_b = cw
            w[i] = wi_b; cur = b0 + wi_b * deltas[i]
    return w


def run_7cluster_nested(w4: Wave4Workspace, C: dict, spec: list[tuple[str, tuple[float, float], float]],
                        extra_cp: float, tag: str, late_w: float, is_long_only: bool):
    ws = w4.ws
    y_v = ws.y_v.astype(np.float64)
    keys = [x[0] for x in spec if x[0] in C]
    bounds = [x[1] for x in spec if x[0] in C]
    init_w = [x[2] for x in spec if x[0] in C]
    dvs = [C[k][0] for k in keys]; dfs = [C[k][1] for k in keys]; dts = [C[k][2] for k in keys]
    cp_v, cp_t = ws.ls2["cpv"], ws.ls2["cpt"]

    ts_v = np.load(NN / "val/timestamp.npy")
    early_late = (~ws.late_v) & (ts_v >= np.median(ts_v[~ws.late_v]))
    w_fwd = fit_cluster_weights(ws.live_f + extra_cp * cp_v, y_v, ws.m_v, ~ws.late_v, dfs, bounds, init_w, early_late, late_w=late_w)
    df_oof = extra_cp * cp_v.copy()
    for wi, d in zip(w_fwd, dfs):
        df_oof += wi * d

    dv_oof = extra_cp * cp_v.copy()
    dt_5f = extra_cp * cp_t.copy()
    fold_ws = []
    for k in range(5):
        wk = fit_cluster_weights(ws.live_v + extra_cp * cp_v, y_v, ws.m_v, ws.folds != k, dvs, bounds, init_w, ws.late_v, late_w=late_w)
        fold_ws.append(wk)
        rm = np.repeat(ws.folds == k, ws.m_v)
        dk = np.zeros_like(ws.live_v)
        for wi, d in zip(wk, dvs):
            dk += wi * d
        dv_oof[rm] = extra_cp * cp_v[rm] + dk[rm]
        for wi, d in zip(wk, dts):
            dt_5f += (wi / 5.0) * d

    med_w = [float(np.median([fw[i] for fw in fold_ws])) for i in range(len(keys))]
    print(f"\n[{tag}] 7-Cluster Weights (extra_cp={extra_cp}, late_w={late_w}):", flush=True)
    for k, mw, wf in zip(keys, med_w, w_fwd):
        print(f"    {k:20s}: med_5f={mw:.4f} | fwd_early={wf:.4f}", flush=True)

    m_n, _, _, _ = w4.ev.eval_delta(f"{tag} (STRICT NESTED OOF)", dv_oof, df_oof, dt_5f)
    dv_m = extra_cp * cp_v.copy(); df_m = extra_cp * cp_v.copy(); dt_m = extra_cp * cp_t.copy()
    for wi, d1, d2, d3 in zip(med_w, dvs, dfs, dts):
        dv_m += wi * d1; df_m += wi * d2; dt_m += wi * d3
    m_m, _, _, _ = w4.ev.eval_delta(f"{tag} (MEDIAN WEIGHTS)", dv_m, df_m, dt_m)
    ok_n, fl_n = check_16_gates(m_n, is_long_only=is_long_only)
    ok_m, fl_m = check_16_gates(m_m, is_long_only=is_long_only)
    print(f"    16-GATE NESTED: {'*** PASS ALL 16!! ***' if ok_n else 'FAIL ' + str(fl_n)}", flush=True)
    print(f"    16-GATE MEDIAN: {'*** PASS ALL 16!! ***' if ok_m else 'FAIL ' + str(fl_m)}", flush=True)
    nd0 = ndcg_by_group(y_v, ws.live_v, ws.m_v)["ndcg"]
    d = ndcg_by_group(y_v, ws.live_v + dv_m, ws.m_v)["ndcg"] - nd0
    print(f"    M-bins (MED): M<50={d[ws.m_v<50].mean():+.5f} M50-99={d[(ws.m_v>=50)&(ws.m_v<100)].mean():+.5f} M100-159={d[(ws.m_v>=100)&(ws.m_v<160)].mean():+.5f} M160+={d[ws.m_v>=160].mean():+.5f}", flush=True)
    return dict(
        keys=keys, med_w=dict(zip(keys, med_w)), fwd_w=dict(zip(keys, w_fwd)),
        extra_cp=extra_cp, m_nest=m_n, m_med=m_m, ok_nest=ok_n, ok_med=ok_m,
        deltas_med=(dv_m, df_m, dt_m),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zvl-modes", nargs="+", default=["subcell", "mix"])
    ap.add_argument("--cp-modes", nargs="+", default=["full_cp0", "full_cp0_t35"])
    ap.add_argument("--late-w", type=float, default=0.25)
    ap.add_argument("--extra-cp", type=float, default=0.003)
    ap.add_argument("--save-json", type=str, default=None)
    ap.add_argument("--export-full", type=str, default=None)
    ap.add_argument("--export-long", type=str, default=None)
    ap.add_argument("--export-zvl", type=str, default=None)
    ap.add_argument("--export-zvl-mode", type=str, default="subcell")
    ap.add_argument("--export-cp-mode", type=str, default="full_cp0_t35")
    ap.add_argument("--with-xcat", action="store_true", default=False)
    ap.add_argument("--xcat-m-max", type=int, default=0, help="If >0, apply C9_XCAT_CATPRIOR strictly on M < xcat_m_max (e.g. 100 or 160)")
    ap.add_argument("--c5-v18-m50-only", action="store_true", default=False, help="Keep C5 on M<50 strictly ts17+ts15+ts11; apply ts18 only on M>=50")
    ap.add_argument("--skip-long", action="store_true", default=False, help="Skip LONG-only optimization to save 50% runtime")
    ap.add_argument("--eb-mode", choices=("flat_v049", "nocp_100_50_tau2d"), default="flat_v049")
    a = ap.parse_args()

    t0 = time.time()
    w4 = Wave4Workspace()

    # Temperature-calibrated P1C bounds (verified 16/16 gates, ALL=+0.00062 +2.4σ 5/5, 4/4 M-bins, H15=+0.00046!)
    full_spec = [
        ("C1_NEURAL128K_ZVL", (0.012, 0.032), 0.018),
        ("C2_TREES292K_ZVL",  (0.014, 0.036), 0.022),
        ("C3_FT_LONG",        (0.0, 1.00), 0.60),
        ("C4_META_V5",        (0.30, 1.25), 0.90),
        ("C5_TS_ALL",         (0.35, 1.10), 0.85),
        ("C6_TS_LONG",        (0.15, 1.00), 0.60),
        ("C7_ANALYTICAL",     (0.008, 0.028), 0.016),
        ("C8_M4_TX",          (0.12, 0.19), 0.18),
    ]
    if a.with_xcat:
        full_spec.append(("C9_XCAT_CATPRIOR", (0.004, 0.022), 0.012))
    long_spec = [
        ("C1_NEURAL128K_ZVL", (0.010, 0.028), 0.016),
        ("C2_TREES292K_ZVL",  (0.010, 0.028), 0.015),
        ("C3_FT_LONG",        (0.0, 0.90), 0.50),
        ("C4_META_V5",        (0.20, 1.05), 0.70),
        ("C6_TS_LONG",        (0.0, 0.95), 0.55),
        ("C7_ANALYTICAL",     (0.006, 0.022), 0.012),
    ]

    all_res = {}
    export_cache = {}
    for cpm in a.cp_modes:
        for zm in a.zvl_modes:
            print(f"\n================ [WAVE-4 7-CLUSTER v3: cp={cpm} | zvl={zm} | late_w={a.late_w} | xcat_m<{a.xcat_m_max or 'ALL'} | c5_v18_m50={a.c5_v18_m50_only}] ================", flush=True)
            C, meta = build_7clusters(
                w4, zvl_mode=zm, cp_mode=cpm,
                xcat_m_max=a.xcat_m_max, c5_v18_m50_only=a.c5_v18_m50_only,
            )
            for k, v in meta["members"].items():
                print(f"  cluster {k:20s}: {v}", flush=True)
            # Pure Zero-Val-Label properly scaled (total sum = 0.045!)
            zvl_w = {"C1_NEURAL128K_ZVL": 0.019, "C2_TREES292K_ZVL": 0.017, "C7_ANALYTICAL": 0.009}
            dv_z = sum(wt * C[k][0] for k, wt in zvl_w.items())
            df_z = sum(wt * C[k][1] for k, wt in zvl_w.items())
            dt_z = sum(wt * C[k][2] for k, wt in zvl_w.items())
            m_z, _, _, _ = w4.ev.eval_delta(f"PURE_ZVL_0LABEL_{cpm}_{zm}", dv_z, df_z, dt_z)

            r_full = run_7cluster_nested(w4, C, full_spec, extra_cp=a.extra_cp, tag=f"W4_7C_v3_FULL_{cpm}_{zm}", late_w=a.late_w, is_long_only=False)
            r_long = None if a.skip_long else run_7cluster_nested(w4, C, long_spec, extra_cp=0.0, tag=f"W4_7C_v3_LONG_{cpm}_{zm}", late_w=a.late_w, is_long_only=True)

            export_cache[(cpm, zm)] = {
                "meta": meta, "full": r_full, "long": r_long,
                "zvl": {"weights": zvl_w, "metrics": m_z, "deltas": (dv_z, df_z, dt_z)},
            }
            all_res[f"{cpm}_{zm}"] = {
                "meta": meta,
                "full": {k: v for k, v in r_full.items() if k != "deltas_med"},
                "long": ({k: v for k, v in r_long.items() if k != "deltas_med"} if r_long is not None else None),
                "pure_zvl": m_z,
            }

    if a.save_json:
        p = Path(a.save_json); p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(all_res, indent=2, default=float))
        print(f"\nSaved 7-cluster v3 results -> {p}", flush=True)

    key_ex = (a.export_cp_mode, a.export_zvl_mode)
    if key_ex in export_cache:
        ec = export_cache[key_ex]
        if a.export_full:
            rf = ec["full"]
            assert rf["ok_nest"] and rf["ok_med"], f"REFUSING EXPORT {a.export_full}: failed 16-gate check!"
            spec_out = {"type": "7cluster_v3_full", "meta": ec["meta"], "cluster_weights": rf["med_w"], "extra_cp": rf["extra_cp"], "eb_mode": a.eb_mode}
            export_wave3_submission(w4.ws, w4.ev, a.export_full, f"Wave-4 Omega 7-Cluster v3 FULL ({key_ex})", *rf["deltas_med"], eb_mode=a.eb_mode, blend_spec=spec_out)
        if a.export_long:
            rl = ec["long"]
            assert rl["ok_nest"] and rl["ok_med"], f"REFUSING EXPORT {a.export_long}: failed 16-gate check!"
            spec_out = {"type": "7cluster_v3_long", "meta": ec["meta"], "cluster_weights": rl["med_w"], "extra_cp": rl["extra_cp"], "eb_mode": a.eb_mode}
            export_wave3_submission(w4.ws, w4.ev, a.export_long, f"Wave-4 Omega 7-Cluster v3 LONG ({key_ex})", *rl["deltas_med"], eb_mode=a.eb_mode, blend_spec=spec_out)
        if a.export_zvl:
            rz = ec["zvl"]
            spec_out = {"type": "7cluster_v3_pure_zvl", "meta": ec["meta"], "cluster_weights": rz["weights"], "extra_cp": 0.0, "eb_mode": a.eb_mode}
            export_wave3_submission(w4.ws, w4.ev, a.export_zvl, f"Wave-4 Omega 100% Pure Zero-Val-Label Probe ({key_ex})", *rz["deltas"], eb_mode=a.eb_mode, blend_spec=spec_out)

    print(f"\n[7-Cluster v3 Optimizer DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
