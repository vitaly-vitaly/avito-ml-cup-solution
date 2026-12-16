#!/usr/bin/env python3
"""v090 GEN-13 WAVE-5 & WAVE-6 GRAND OPTIMIZER (`optimize_gen13_wave5_omega.py`)!

Key Gen-13 innovations built cleanly on top of our 16/16-PASS v3 Submit #1 architecture:
  1. STRICT-SC FRESH-BOOSTED ZVL (`g_fr >= 1.0` on pure `(feed, cat, is_fresh)` sub-cell `SC` of `C1+C2+C7` ONLY!):
     - Mathematically ZERO fresh/warm mean shift (`dfr` invariant!).
     - Fitted STRICTLY inside 5-Fold Nested QSM + Honest FWD (1 scalar param `g_fr in [1.0, 1.65]`, ZERO NDCG leakage!).
     - Targets TEST's 46.2% fresh item share (vs 34.6% VAL) where LIVE lacks item popularity/f5 history -> `par -> ~98%`!
  2. Clean A/B switches for every Gen-13 Wave-5 & Wave-6 family (only enabled AFTER standalone audit PASS):
     - `--use-278k-rh`  : adds `rh_278k_sddcn` & `rh_278k_tx` to `C1` & `C9`
     - `--use-496k-rh`  : adds `rh_496k_sddcn_d256_L5` to `C1` & `C9`
     - `--use-mid50`    : adds `C1M_MID50_ZVL` (pure ZVL sub-cell on `M=50..99` ONLY, 24% of feeds!)
     - `--use-cp4`      : adds `CatPrior-v4-278K-UltraPure` (`lgb + cb6`) into `C9`
     - `--use-m6`       : adds `C10_META_V6_FULLFEED` (`m5e_allm + m6_fwcp0` across ALL `M >= 0`!)
     - `--use-ft-dual`  : adds `FT_Dual_ALLM` (`WC` into `C3`, `CP` into `C9` / `C11`)
  3. Full 16-Gate Gatekeeper on BOTH Strict Nested 5-Fold OOF AND Median Weights + Validated Submission Export!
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
from tools.v090.optimize_wave4_omega_7cluster import _cp_mask_m_only, _load_raw_norm
from tools.v090.optimize_wave4_v3_omega import _orth_catprior


def fit_weights_and_fresh_gate(
    live, cp, extra_cp, y, m, mask_f, deltas, is_zvl_sc, bounds, init_w,
    fr_row, late_mask, fit_gfr: bool = True, fixed_gfr: float = 1.0,
    late_w: float = 0.25, l2_reg: float = 4e-4, n_rounds: int = 4,
):
    """Joint smooth QSM likelihood fit of cluster weights `w` AND optional 1-scalar fresh SC boost `g_fr in [1.0, 1.65]`!"""
    w = list(init_w)
    gfr = float(fixed_gfr)
    mk_l = (mask_f & late_mask) if (late_mask is not None and (mask_f & late_mask).sum() > 200) else None

    def _compose(wv, g):
        d_sc = np.zeros_like(live)
        d_ot = extra_cp * cp.copy()
        for wi, di, flg in zip(wv, deltas, is_zvl_sc):
            if flg:
                d_sc += wi * di
            else:
                d_ot += wi * di
        if g != 1.0:
            return np.where(fr_row, g * d_sc, d_sc) + d_ot
        return d_sc + d_ot

    def obj(wv, g):
        sc = live + _compose(wv, g)
        q = float(qsm_loss_np(sc, y, m, mask_f))
        if mk_l is not None and late_w > 0.0:
            q = late_w * float(qsm_loss_np(sc, y, m, mk_l)) + (1.0 - late_w) * q
        pen_w = l2_reg * sum(((wv[i] - init_w[i]) / max(bounds[i][1] - bounds[i][0], 1e-4)) ** 2 for i in range(len(wv)))
        pen_g = 2e-4 * (((g - 1.25) / 0.35) ** 2) if fit_gfr else 0.0
        return q + pen_w + pen_g

    best = obj(w, gfr)
    for rnd in range(n_rounds):
        frac = (0.20, 0.12, 0.06, 0.03)[rnd]
        # 1. Update cluster weights
        for i in range(len(w)):
            lo, hi = bounds[i]
            step = (hi - lo) * frac
            cands = sorted(set([lo, hi, w[i]] + [float(np.clip(w[i] + k * step, lo, hi)) for k in (-2, -1, 1, 2)]))
            wb = w[i]
            for cw in cands:
                wt = list(w); wt[i] = cw
                val = obj(wt, gfr)
                if val < best - 1e-8:
                    best = val; wb = cw
            w[i] = wb
        # 2. Update single scalar fresh-boost `g_fr` strictly on ZVL_SC!
        if fit_gfr:
            g_step = 0.20 * frac * 3.0
            gcands = sorted(set([1.0, 1.65, gfr] + [float(np.clip(gfr + k * g_step, 1.0, 1.65)) for k in (-2, -1, 1, 2)]))
            gb = gfr
            for cg in gcands:
                val = obj(w, cg)
                if val < best - 1e-8:
                    best = val; gb = cg
            gfr = gb

    return w, gfr


def run_gen13_nested(
    w4: Wave4Workspace, C: dict, spec: list[tuple[str, tuple[float, float], float, bool]],
    extra_cp: float, tag: str, late_w: float, fit_gfr: bool = True, fixed_gfr: float = 1.0,
):
    """Strict Nested 5-Fold OOF + Honest FWD with optional ZVL_SC Fresh-Boost!
    Note: each element of `C[k]` is `(dv, df, dt)` OR `(dv_sc, df_sc, dt_sc, dv_rem, df_rem, dt_rem)` when `is_zvl_sc=True`!
    """
    ws = w4.ws
    y_v = ws.y_v.astype(np.float64)
    active = [x for x in spec if x[0] in C]
    keys = [x[0] for x in active]
    bounds = [x[1] for x in active]
    init_w = [x[2] for x in active]
    # Expand any split (sc, rem) cluster so g_fr ONLY touches exact SC while sharing weight w_i!
    # We keep weights per cluster `i`, and pass separate `d_sc` and `d_rem` for each cluster!
    cp_v, cp_t = ws.ls2["cpv"], ws.ls2["cpt"]
    fr_v, fr_t = ws.fr_v, ws.fr_t

    d_sc_v, d_sc_f, d_sc_t = [], [], []
    d_rm_v, d_rm_f, d_rm_t = [], [], []
    for k, _, _, is_sc in active:
        val = C[k]
        if is_sc and len(val) == 6:
            d_sc_v.append(val[0]); d_sc_f.append(val[1]); d_sc_t.append(val[2])
            d_rm_v.append(val[3]); d_rm_f.append(val[4]); d_rm_t.append(val[5])
        elif is_sc:
            d_sc_v.append(val[0]); d_sc_f.append(val[1]); d_sc_t.append(val[2])
            z_v = np.zeros_like(ws.live_v); z_t = np.zeros_like(ws.live_t)
            d_rm_v.append(z_v); d_rm_f.append(z_v); d_rm_t.append(z_t)
        else:
            z_v = np.zeros_like(ws.live_v); z_t = np.zeros_like(ws.live_t)
            d_sc_v.append(z_v); d_sc_f.append(z_v); d_sc_t.append(z_t)
            d_rm_v.append(val[0]); d_rm_f.append(val[1]); d_rm_t.append(val[2])

    def _fit_one(live, cp, mask_f, scs, rms, late_mask):
        w = list(init_w)
        gfr = float(fixed_gfr)
        mk_l = (mask_f & late_mask) if (late_mask is not None and (mask_f & late_mask).sum() > 200) else None
        s_sc = np.zeros_like(live)
        s_rm = extra_cp * cp.copy()
        for wi, sc_i, rm_i in zip(w, scs, rms):
            if wi != 0.0:
                s_sc += wi * sc_i
                s_rm += wi * rm_i

        def obj(wv, g, sc_sum, rm_sum):
            sc = live + (np.where(fr_v, g * sc_sum, sc_sum) if g != 1.0 else sc_sum) + rm_sum
            q = float(qsm_loss_np(sc, y_v, ws.m_v, mask_f))
            if mk_l is not None and late_w > 0.0:
                q = late_w * float(qsm_loss_np(sc, y_v, ws.m_v, mk_l)) + (1.0 - late_w) * q
            pen_w = 4e-4 * sum(((wv[i] - init_w[i]) / max(bounds[i][1] - bounds[i][0], 1e-4)) ** 2 for i in range(len(wv)))
            pen_g = 3e-5 * (((g - 1.00) / 0.50) ** 2) if fit_gfr else 0.0
            return q + pen_w + pen_g

        is_sc_arr = [x[3] for x in active]
        has_rm_arr = [(not x[3]) or (len(C[x[0]]) == 6) for x in active]
        best = obj(w, gfr, s_sc, s_rm)
        for rnd in range(3):
            frac = (0.20, 0.10, 0.04)[rnd]
            for i in range(len(w)):
                lo, hi = bounds[i]
                step = (hi - lo) * frac
                cands = sorted(set([lo, hi] + [float(np.clip(w[i] + k * step, lo, hi)) for k in (-2, -1, 1, 2)]))
                cands = [cw for cw in cands if abs(cw - w[i]) > 1e-9]
                sc0 = (s_sc - w[i] * scs[i]) if is_sc_arr[i] else s_sc
                rm0 = (s_rm - w[i] * rms[i]) if has_rm_arr[i] else s_rm
                wb = w[i]
                for cw in cands:
                    wt = list(w); wt[i] = cw
                    sc_t = (sc0 + cw * scs[i]) if is_sc_arr[i] else sc0
                    rm_t = (rm0 + cw * rms[i]) if has_rm_arr[i] else rm0
                    val = obj(wt, gfr, sc_t, rm_t)
                    if val < best - 1e-8:
                        best = val; wb = cw
                if wb != w[i]:
                    w[i] = wb
                    if is_sc_arr[i]:
                        s_sc = sc0 + wb * scs[i]
                    if has_rm_arr[i]:
                        s_rm = rm0 + wb * rms[i]
            if fit_gfr:
                g_step = 0.60 * frac
                gcands = [cg for cg in sorted(set([1.0, 1.60] + [float(np.clip(gfr + k * g_step, 1.0, 1.60)) for k in (-2, -1, 1, 2)])) if abs(cg - gfr) > 1e-9]
                gb = gfr
                for cg in gcands:
                    val = obj(w, cg, s_sc, s_rm)
                    if val < best - 1e-8:
                        best = val; gb = cg
                gfr = gb
        return w, gfr

    def _compose_split(wv, g, scs, rms, cp_arr, fr_arr):
        s_sc = np.zeros_like(cp_arr)
        s_rm = extra_cp * cp_arr.copy()
        for wi, sc_i, rm_i in zip(wv, scs, rms):
            if wi != 0.0:
                s_sc += wi * sc_i
                s_rm += wi * rm_i
        return (np.where(fr_arr, g * s_sc, s_sc) if g != 1.0 else s_sc) + s_rm

    ts_v = np.load(NN / "val/timestamp.npy")
    early_late = (~ws.late_v) & (ts_v >= np.median(ts_v[~ws.late_v]))
    w_fwd, g_fwd = _fit_one(ws.live_f, cp_v, ~ws.late_v, d_sc_f, d_rm_f, early_late)
    df_oof = _compose_split(w_fwd, g_fwd, d_sc_f, d_rm_f, cp_v, fr_v)

    dv_oof = np.zeros_like(ws.live_v)
    dt_5f = np.zeros_like(ws.live_t)
    fold_ws, fold_gs = [], []
    for k in range(5):
        wk, gk = _fit_one(ws.live_v, cp_v, ws.folds != k, d_sc_v, d_rm_v, ws.late_v)
        fold_ws.append(wk); fold_gs.append(gk)
        rm = np.repeat(ws.folds == k, ws.m_v)
        dk = _compose_split(wk, gk, d_sc_v, d_rm_v, cp_v, fr_v)
        dv_oof[rm] = dk[rm]
        dt_5f += _compose_split(wk, gk, d_sc_t, d_rm_t, cp_t, fr_t) / 5.0

    med_w = [float(np.median([fw[i] for fw in fold_ws])) for i in range(len(keys))]
    med_g = float(np.median(fold_gs))
    print(f"\n[{tag}] Weights (extra_cp={extra_cp}, late_w={late_w}, med_gfr={med_g:.3f}, fwd_gfr={g_fwd:.3f}, fold_gs={[round(x,3) for x in fold_gs]}):", flush=True)
    for k, mw, wf in zip(keys, med_w, w_fwd):
        print(f"    {k:22s}: med_5f={mw:.4f} | fwd_early={wf:.4f}", flush=True)

    m_n, _, _, _ = w4.ev.eval_delta(f"{tag} (STRICT NESTED OOF)", dv_oof, df_oof, dt_5f)
    dv_m = _compose_split(med_w, med_g, d_sc_v, d_rm_v, cp_v, fr_v)
    df_m = _compose_split(med_w, med_g, d_sc_f, d_rm_f, cp_v, fr_v)
    dt_m = _compose_split(med_w, med_g, d_sc_t, d_rm_t, cp_t, fr_t)
    m_m, _, _, _ = w4.ev.eval_delta(f"{tag} (MEDIAN WEIGHTS)", dv_m, df_m, dt_m)
    ok_n, fl_n = check_16_gates(m_n, is_long_only=False)
    ok_m, fl_m = check_16_gates(m_m, is_long_only=False)
    print(f"    16-GATE NESTED: {'*** PASS ALL 16!! ***' if ok_n else 'FAIL ' + str(fl_n)}", flush=True)
    print(f"    16-GATE MEDIAN: {'*** PASS ALL 16!! ***' if ok_m else 'FAIL ' + str(fl_m)}", flush=True)
    nd0 = ndcg_by_group(y_v, ws.live_v, ws.m_v)["ndcg"]
    d = ndcg_by_group(y_v, ws.live_v + dv_m, ws.m_v)["ndcg"] - nd0
    co_v = np.r_[0, np.cumsum(ws.m_v, dtype=np.int64)]
    fr_only = np.array([bool((ws.fr_v[co_v[f]:co_v[f+1]] & (ws.y_v[co_v[f]:co_v[f+1]] > 0)).any()) and not bool(((~ws.fr_v[co_v[f]:co_v[f+1]]) & (ws.y_v[co_v[f]:co_v[f+1]] > 0)).any()) for f in range(len(ws.m_v))])
    wm_only = np.array([bool(((~ws.fr_v[co_v[f]:co_v[f+1]]) & (ws.y_v[co_v[f]:co_v[f+1]] > 0)).any()) and not bool((ws.fr_v[co_v[f]:co_v[f+1]] & (ws.y_v[co_v[f]:co_v[f+1]] > 0)).any()) for f in range(len(ws.m_v))])
    f_a, w_a = float(d[fr_only].mean()), float(d[wm_only].mean())
    f_l, w_l = float(d[fr_only & ws.late_v].mean()), float(d[wm_only & ws.late_v].mean())
    print(f"    M-bins (MED): M<50={d[ws.m_v<50].mean():+.5f} M50-99={d[(ws.m_v>=50)&(ws.m_v<100)].mean():+.5f} M100-159={d[(ws.m_v>=100)&(ws.m_v<160)].mean():+.5f} M160+={d[ws.m_v>=160].mean():+.5f}", flush=True)
    print(f"    FW-clk (MED): FR={f_a:+.5f}(LA={f_l:+.5f}) WM={w_a:+.5f}(LA={w_l:+.5f}) TEST45={0.45*f_a+0.55*w_a:+.5f} LA_T45={0.45*f_l+0.55*w_l:+.5f}", flush=True)
    return dict(
        keys=keys, med_w=dict(zip(keys, med_w)), fwd_w=dict(zip(keys, w_fwd)),
        med_gfr=med_g, fwd_gfr=g_fwd, fold_gs=fold_gs, extra_cp=extra_cp,
        m_nest=m_n, m_med=m_m, ok_nest=ok_n, ok_med=ok_m, deltas_med=(dv_m, df_m, dt_m),
    )


def build_gen13_components(
    w4: Wave4Workspace,
    c1_sc_w: float = 0.65,
    c2_sc_w: float = 0.50,
    c11_sc_w: float = 0.70,
    use_278k_rh: bool = True,
    use_496k_rh: bool = False,
    skip_496k_tx: bool = False,
    use_mid50: bool = False,
    use_cp4: bool = True,
    use_m6: bool = False,
    use_ft_dual: bool = False,
    skip_ft_278k_tx: bool = False,
    skip_ft_496k_tx: bool = False,
    use_bilin246m: bool = False,
    use_unified_c11: bool = False,
    use_grand_c11: bool = False,
    use_slate_diff: bool = False,
    use_behav256_bilin: bool = False,
    use_zvl_gbdt: bool = False,
    clean_c5: bool = False,
    skip_m5f_pair: bool = False,
    skip_m5f_wc: bool = False,
    skip_m5g: bool = False,
    skip_m5h: bool = False,
):
    ws = w4.ws
    P = w4.build_pillars(cp_protect_m100=False, skip_zvl_orth=True)
    m = w4.models

    def _avg_p(keys_w):
        avail = [(k, wt) for k, wt in keys_w if k in P]
        tot = sum(wt for _, wt in avail)
        dv = np.zeros_like(ws.live_v); df = np.zeros_like(ws.live_f); dt = np.zeros_like(ws.live_t)
        for k, wt in avail:
            v0, f0, t0 = P[k]
            dv += (wt / tot) * v0; df += (wt / tot) * f0; dt += (wt / tot) * t0
        return (dv, df, dt), [(k, wt / tot) for k, wt in avail]

    def _proj_split(raw_list, w_list, m_min=100, sc_w=0.65):
        """Returns 6-tuple `(sc_v, sc_f, sc_t, rem_v, rem_f, rem_t)` where `sc + rem = sc_w*SC + (1-sc_w)*WC`,
        AND `sc` is STRICTLY zero-mean inside `(feed, cat, is_fresh)` AFTER CP0 masking!"""
        tot = sum(w_list)
        vr = sum((w / tot) * r[0] for r, w in zip(raw_list, w_list))
        tr = sum((w / tot) * r[1] for r, w in zip(raw_list, w_list))
        sc = w4.cp_mask_subcell(*w4.live_orth_subcell(vr, tr, m_min=m_min, do_cp=True), m_min=m_min)
        wc = w4.cp_mask_wcat(*w4.live_orth_wcat(vr, tr, m_min=m_min, do_cp=True), m_min=m_min)
        mix = tuple(sc_w * sc[i] + (1.0 - sc_w) * wc[i] for i in range(3))
        # Exact orthogonal split of `mix` into strict SC + pure remainder (zero mean shift when scaling SC!)
        mix_sc = w4.cp_mask_subcell(*w4.subcell_cp(mix[0], mix[1], mix[2], m_min=m_min, do_cp=True), m_min=m_min)
        mix_rm = tuple(mix[i] - mix_sc[i] for i in range(3))
        return (*mix_sc, *mix_rm)

    # --- C1: 128K + 150K + 278K Ultra-Pure + 496K MEGA 256-Hist Neural ---
    rh_dir = ROOT / "runs/v090/rawhist_whitecat_128k"
    sm_dir = ROOT / "runs/v090/rawhist_shortmid_150k"
    u278_dir = ROOT / "runs/v090/rawhist_278k_ultrapure"
    m496_dir = ROOT / "runs/v090/rawhist_496k_mega"
    c1_specs = [
        ("rh_d128",          rh_dir / "rh_wc_128k_d128_s42/val_zeroshot.npy",               rh_dir / "rh_wc_128k_d128_s42/test_zeroshot.npy",               1.0),
        ("rh_d160",          rh_dir / "rh_wc_128k_d160_s101/val_zeroshot.npy",              rh_dir / "rh_wc_128k_d160_s101/test_zeroshot.npy",              1.0),
        ("rh_d160_last",     rh_dir / "rh_wc_128k_d160_s101/val_zeroshot_last.npy",         rh_dir / "rh_wc_128k_d160_s101/test_zeroshot_last.npy",         1.5),
        ("rh_dcn",           rh_dir / "rh_sd_dcn_128k_s777/val_zeroshot.npy",               rh_dir / "rh_sd_dcn_128k_s777/test_zeroshot.npy",               1.1),
        ("rh_dcn_c100",      rh_dir / "rh_sd_dcn_128k_click100_s999/val_zeroshot.npy",      rh_dir / "rh_sd_dcn_128k_click100_s999/test_zeroshot.npy",      1.3),
        ("rh_dcn_c100_last", rh_dir / "rh_sd_dcn_128k_click100_s999/val_zeroshot_last.npy", rh_dir / "rh_sd_dcn_128k_click100_s999/test_zeroshot_last.npy", 1.3),
        ("rh_d160_c100",     rh_dir / "rh_wc_128k_d160_click100_s888/val_zeroshot.npy",     rh_dir / "rh_wc_128k_d160_click100_s888/test_zeroshot.npy",     2.0),
        ("rh_sm160",         sm_dir / "rh_sm_150k_d160_s2026/val_zeroshot.npy",             sm_dir / "rh_sm_150k_d160_s2026/test_zeroshot.npy",             2.0),
        ("rh_sm192",         sm_dir / "rh_sm_150k_d192_s7777/val_zeroshot.npy",             sm_dir / "rh_sm_150k_d192_s7777/test_zeroshot.npy",             2.0),
    ]
    mid50_specs = []
    if use_278k_rh:
        s278 = [
            ("rh_278k_sddcn",      u278_dir / "rh_278k_sddcn_d192_s303/val_zeroshot.npy",      u278_dir / "rh_278k_sddcn_d192_s303/test_zeroshot.npy",      3.2),
            ("rh_278k_tx",         u278_dir / "rh_278k_tx_d192_s404/val_zeroshot.npy",         u278_dir / "rh_278k_tx_d192_s404/test_zeroshot.npy",         2.8),
            ("rh_278k_tx_last",    u278_dir / "rh_278k_tx_d192_s404/val_zeroshot_last.npy",    u278_dir / "rh_278k_tx_d192_s404/test_zeroshot_last.npy",    2.0),
        ]
        c1_specs += s278
        mid50_specs += s278
    if use_496k_rh:
        s496 = [
            ("rh_496k_sddcn", m496_dir / "rh_496k_sddcn_d256_L5_s808/val_zeroshot.npy", m496_dir / "rh_496k_sddcn_d256_L5_s808/test_zeroshot.npy", 4.0),
        ]
        if not skip_496k_tx:
            s496.append(("rh_496k_tx_last", m496_dir / "rh_496k_tx_d224_L4_s909/val_zeroshot_last.npy", m496_dir / "rh_496k_tx_d224_L4_s909/test_zeroshot_last.npy", 4.0))
        c1_specs += s496
        mid50_specs += s496

    n_raws, n_ws, n_names = [], [], []
    for nm, vp, tp, wt in c1_specs:
        r = _load_raw_norm(vp, tp)
        if r is not None:
            n_raws.append(r); n_ws.append(wt); n_names.append(nm)
    c1_split = _proj_split(n_raws, n_ws, m_min=100, sc_w=c1_sc_w)

    # Optional C1M_MID50_ZVL (strictly M=50..99 ONLY, pure sub-cell SC + CP0!)
    c1m_mid50 = None; mid50_names = []
    if use_mid50 and mid50_specs:
        mr, mw = [], []
        for nm, vp, tp, wt in mid50_specs:
            r = _load_raw_norm(vp, tp)
            if r is not None:
                mr.append(r); mw.append(wt); mid50_names.append(nm)
        if mr:
            tot = sum(mw)
            vr = sum((w / tot) * r[0] for r, w in zip(mr, mw))
            tr = sum((w / tot) * r[1] for r, w in zip(mr, mw))
            sc50 = w4.cp_mask_subcell(*w4.live_orth_subcell(vr, tr, m_min=50, do_cp=True), m_min=50)
            g50_v = ((w4.proj_v.m_row >= 50) & (w4.proj_v.m_row < 100)).astype(np.float64)
            g50_t = ((w4.proj_t.m_row >= 50) & (w4.proj_t.m_row < 100)).astype(np.float64)
            c1m_mid50 = (g50_v * sc50[0], g50_v * sc50[1], g50_t * sc50[2])

    # --- C2: 278K Ultra-Pure + 292K Deconf Trees + Deep Tabular Neural ---
    tree_specs = [
        ("c278k_up_lgb",     ROOT / "runs/v090/click100_278k_ultrapure/lgb_deconf_278k_ultrapure_l127",    2.0),
        ("c278k_up_xgb",     ROOT / "runs/v090/click100_278k_ultrapure/xgb_deconf_278k_ultrapure_d7",      1.8),
        ("c278k_up_cb",      ROOT / "runs/v090/click100_278k_ultrapure/cb_deconf_278k_ultrapure_d7",       1.8),
        ("c278k_up_et",      ROOT / "runs/v090/click100_278k_ultrapure/lgb_et_deconf_278k_ultrapure_l127", 1.5),
        ("c292k_deconf_lgb", ROOT / "runs/v090/click100_292k_titan/lgb_deconf_pure_l127",        1.5),
        ("c292k_deconf_xgb", ROOT / "runs/v090/click100_292k_titan/xgb_deconf_pure_d7",          1.1),
        ("c292k_qsm8",       ROOT / "runs/v090/click100_292k_titan/ens8_click100_292k_qsm",      2.4),
        ("c100k_grand",      ROOT / "runs/v090/godkd_60k_v2/ens8_click100_100k_grand",           1.2),
        ("gk60k_grand",      ROOT / "runs/v090/godkd_60k_v2/ens8_godkd60k_grand",                0.9),
        ("gk40k_super",      ROOT / "runs/v090/treesniper_40k_godkd/ens11_godkd35k_super",       0.9),
        ("c278k_up_setdcn",  ROOT / "runs/v090/set_dcnv3_278k_ultrapure",  2.2),
        ("c278k_up_tabm",    ROOT / "runs/v090/tabm_278k_ultrapure",       1.8),
        ("c292k_tabm",       ROOT / "runs/v090/tabm_click100_292k",        1.8),
        ("c292k_setdcn_s70", ROOT / "runs/v090/set_dcnv3_strict70_292k",   1.6),
        ("c292k_setdcn_all", ROOT / "runs/v090/set_dcnv3_click100_292k",   0.8),
    ]
    c2_raws, c2_ws, c2_names = [], [], []
    for nm, d, wt in tree_specs:
        r = _load_raw_norm(d / "val_raw.npy", d / "test_raw.npy")
        if r is not None:
            c2_raws.append(r); c2_ws.append(wt); c2_names.append(nm)
    c2_split = _proj_split(c2_raws, c2_ws, m_min=100, sc_w=c2_sc_w)

    # --- C3 FT Long (+ optional FT_Dual_ALLM WC head!) ---
    c3_raw, m3 = _avg_p([("FT_RH128K_M100", 1.0), ("FT_RH160_M100", 1.2)])
    c3_v, c3_f, c3_t = c3_raw[0].copy(), c3_raw[1].copy(), c3_raw[2].copy()
    c3_tot = 1.0
    if use_ft_dual:
        ft_list = [
            (ROOT / "runs/v090/rawhist_496k_mega/ft_dual_allm_496k_sddcn_d256", "ft_dual_496k_sddcn_wc", 1.1),
        ]
        if not skip_ft_496k_tx:
            ft_list.append((ROOT / "runs/v090/rawhist_496k_mega/ft_dual_allm_496k_tx_d224", "ft_dual_496k_tx_wc", 1.1))
        if not skip_ft_278k_tx:
            ft_list.append((ROOT / "runs/v090/rawhist_496k_mega/ft_dual_allm_278k_tx", "ft_dual_278k_tx_wc", 0.8))
        for ft_d, nm, wt in ft_list:
            if (ft_d / "val_oof_wc.npy").exists() and (ft_d / "test_pred_wc.npy").exists():
                v0, f0, t0 = w4.subcell_cp(
                    np.load(ft_d / "val_oof_wc.npy").astype(np.float64),
                    np.load(ft_d / "val_fwd_wc.npy").astype(np.float64),
                    np.load(ft_d / "test_pred_wc.npy").astype(np.float64),
                    m_min=100, do_cp=True,
                )
                c3_v += wt * v0; c3_f += wt * f0; c3_t += wt * t0; c3_tot += wt; m3.append((nm, wt))
    c3_cp0 = w4.cp_mask_subcell(c3_v / c3_tot, c3_f / c3_tot, c3_t / c3_tot, m_min=100)

    # --- C4 Meta-v5 + ALL 3 Meta-v5e-OMEGA ---
    c4_items = [("M5D_TX_M100", 1.3), ("M5C_TX_M100", 1.1), ("M5_SC", 1.0)]
    c4_v = np.zeros_like(ws.live_v); c4_f = np.zeros_like(ws.live_f); c4_t = np.zeros_like(ws.live_t)
    c4_tot = 0.0; m4 = []
    for k, wt in c4_items:
        if k in P:
            v0, f0, t0 = P[k]
            c4_v += wt * v0; c4_f += wt * f0; c4_t += wt * t0; c4_tot += wt; m4.append((k, wt))
    m5e_dir = ROOT / "runs/v090/meta_v5e_omega"
    m5f_dir = ROOT / "runs/v090/meta_v5f_496k_omega"
    m5g_dir = ROOT / "runs/v090/meta_v5g_grand"
    c4_extra_specs = [
        (m5e_dir, "m5e_k160_wcat_tx_subcell_omega_m100", 1.8),
        (m5f_dir, "m5f_k160_wcat_tx_subcell_496k_m100",  2.4),
    ]
    if not skip_m5f_pair:
        c4_extra_specs.append((m5f_dir, "m5f_k160_pair_tx_subcell_496k_m100", 2.0))
    if not skip_m5f_wc:
        c4_extra_specs.append((m5f_dir, "m5f_k160_wcat_tx_wc_496k_m100", 1.8))
    if not skip_m5g:
        c4_extra_specs += [
            (m5g_dir, "m5g_k160_wcat_tx_subcell_grand_m100",      1.4),
            (m5g_dir, "m5g_k192_wcat_tx_subcell_grand_d112_m100", 1.8),
            (m5g_dir, "m5g_k160_wcat_tx_wc_grand_m100",           1.4),
        ]
    m5h_dir = ROOT / "runs/v090/meta_v5h_ultra"
    if not skip_m5h:
        c4_extra_specs += [
            (m5h_dir, "m5h_k160_wcat_tx_subcell_ultra_m100", 1.5),
        ]
    for base_d, nm, wt in c4_extra_specs:
        d = base_d / nm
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

    # --- C5 TS ALL & C6 TS LONG ---
    c5_specs_all = [
        ("ts18:xgb_qsm_d3_v18_all", 2.2), ("ts18:lgb_qsm_d3_v18_all", 1.8),
        ("ts17:xgb_qsm_d3_v17_all", 1.8), ("ts17:lgb_qsm_d3_v17_all", 1.5),
        ("ts17:xgb_hyb_d3_v17_all", 1.0), ("ts15:xgb_hyb_d3_clean255_all", 0.9),
        ("ts15:xgb_qsm_d3_clean255_all", 0.9), ("ts11:xgb_qsm_whitecat_all", 0.6),
    ]
    if clean_c5:
        # Audited clean C5: drop ts11 (ALL=-3bps, FR=-93bps) and keep ts18 strictly on M50-99 (+56bps) NOT M>=100 (-23bps)!
        c5_lo_s = [np.zeros_like(ws.live_v), np.zeros_like(ws.live_f), np.zeros_like(ws.live_t)]
        c5_mid_s = [np.zeros_like(ws.live_v), np.zeros_like(ws.live_f), np.zeros_like(ws.live_t)]
        c5_hi_s = [np.zeros_like(ws.live_v), np.zeros_like(ws.live_f), np.zeros_like(ws.live_t)]
        t_lo = t_mid = t_hi = 0.0
        for mk, wt in c5_specs_all:
            if mk not in m or mk.startswith("ts11:"):
                continue
            v0, f0, t0 = w4.subcell_cp(*m[mk][:3], m_min=0, do_cp=True)
            c5_mid_s[0] += wt * v0; c5_mid_s[1] += wt * f0; c5_mid_s[2] += wt * t0; t_mid += wt
            if not mk.startswith("ts18:"):
                c5_lo_s[0] += wt * v0; c5_lo_s[1] += wt * f0; c5_lo_s[2] += wt * t0; t_lo += wt
                c5_hi_s[0] += wt * v0; c5_hi_s[1] += wt * f0; c5_hi_s[2] += wt * t0; t_hi += wt
        mv50 = w4.proj_v.m_row >= 50; mt50 = w4.proj_t.m_row >= 50
        mv100 = w4.proj_v.m_row >= 100; mt100 = w4.proj_t.m_row >= 100
        c5_cp0 = _cp_mask_m_only(
            w4,
            np.where(mv100, c5_hi_s[0] / t_hi, np.where(mv50, c5_mid_s[0] / t_mid, c5_lo_s[0] / t_lo)),
            np.where(mv100, c5_hi_s[1] / t_hi, np.where(mv50, c5_mid_s[1] / t_mid, c5_lo_s[1] / t_lo)),
            np.where(mt100, c5_hi_s[2] / t_hi, np.where(mt50, c5_mid_s[2] / t_mid, c5_lo_s[2] / t_lo)),
            m_lo=50, tau_lo=0.35,
        )
    else:
        c5_hi = [np.zeros_like(ws.live_v), np.zeros_like(ws.live_f), np.zeros_like(ws.live_t)]
        c5_lo = [np.zeros_like(ws.live_v), np.zeros_like(ws.live_f), np.zeros_like(ws.live_t)]
        t5_hi = 0.0; t5_lo = 0.0
        for mk, wt in c5_specs_all:
            if mk in m:
                v0, f0, t0 = w4.subcell_cp(*m[mk][:3], m_min=0, do_cp=True)
                c5_hi[0] += wt * v0; c5_hi[1] += wt * f0; c5_hi[2] += wt * t0; t5_hi += wt
                if not mk.startswith("ts18:"):
                    c5_lo[0] += wt * v0; c5_lo[1] += wt * f0; c5_lo[2] += wt * t0; t5_lo += wt
        mv50 = w4.proj_v.m_row >= 50; mt50 = w4.proj_t.m_row >= 50
        c5_cp0 = _cp_mask_m_only(
            w4,
            np.where(mv50, c5_hi[0] / t5_hi, c5_lo[0] / t5_lo),
            np.where(mv50, c5_hi[1] / t5_hi, c5_lo[1] / t5_lo),
            np.where(mt50, c5_hi[2] / t5_hi, c5_lo[2] / t5_lo),
            m_lo=50, tau_lo=0.35,
        )
    c6_hi, _ = _avg_p([("PC10_M100", 1.5), ("V15B_M100", 1.2)])
    c6_mid, _ = _avg_p([("V18_ZL_M50", 1.2), ("V17_ZL_M50", 0.8)])
    mv_mid = (w4.proj_v.m_row >= 50) & (w4.proj_v.m_row < 100)
    mt_mid = (w4.proj_t.m_row >= 50) & (w4.proj_t.m_row < 100)
    c6_cp0 = _cp_mask_m_only(
        w4,
        np.where(mv_mid, 0.40 * c6_mid[0], c6_hi[0]),
        np.where(mv_mid, 0.40 * c6_mid[1], c6_hi[1]),
        np.where(mt_mid, 0.40 * c6_mid[2], c6_hi[2]),
        m_lo=50,
    )

    # --- C7 Analytical (+ WeightedCos8) — PURE SC! ---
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
    wcv = np.load(ROOT / "runs/v090/eb/val_weighted_cos8.npy").astype(np.float64)
    wct = np.load(ROOT / "runs/v090/eb/test_weighted_cos8.npy").astype(np.float64)
    wm_v = 0.30 * wcv[:, 3] + 0.25 * wcv[:, 2] + 0.20 * wcv[:, 4] + 0.15 * wcv[:, 5] + 0.10 * wcv[:, 7]
    wm_t = 0.30 * wct[:, 3] + 0.25 * wct[:, 2] + 0.20 * wct[:, 4] + 0.15 * wct[:, 5] + 0.10 * wct[:, 7]
    wc7 = w4.cp_mask_subcell(*w4.live_orth_subcell(wm_v, wm_t, m_min=100, do_cp=True), m_min=100)
    c7_cp0 = tuple(0.55 * c7_base[i] + 0.20 * sa7[i] + 0.25 * wc7[i] for i in range(3))

    # --- C8 M4_TX ---
    c8 = P["M4_TX"]

    # --- C9 XCAT CatPrior (v1 + optional cp4_278k + Neural 256-Hist CatPrior!) ---
    gbdt_cp_parts = []
    for nm, vp, tp, wt in [
        ("cp1_cb",  ROOT / "runs/v090/catprior_v1/val_S1_v090_CatPrior243k_CB_item.npy",  ROOT / "runs/v090/catprior_v1/test_S1_v090_CatPrior243k_CB_item.npy",  1.5),
        ("cp1_lgb", ROOT / "runs/v090/catprior_v1/val_S1_v090_CatPrior243k_LGB_item.npy", ROOT / "runs/v090/catprior_v1/test_S1_v090_CatPrior243k_LGB_item.npy", 1.0),
    ] + ([
        ("cp4_278k_lgb", ROOT / "runs/v090/catprior_v4_278k/val_cp4_278k_lgb_item.npy", ROOT / "runs/v090/catprior_v4_278k/test_cp4_278k_lgb_item.npy", 1.5),
        ("cp4_278k_cb6", ROOT / "runs/v090/catprior_v4_278k/val_cp4_278k_cb6_item.npy", ROOT / "runs/v090/catprior_v4_278k/test_cp4_278k_cb6_item.npy", 1.8),
    ] if use_cp4 else []):
        r = _load_raw_norm(vp, tp)
        if r is not None:
            gbdt_cp_parts.append((nm, r, wt))
    tg = sum(x[2] for x in gbdt_cp_parts)
    gbdt_r = (sum((x[2] / tg) * x[1][0] for x in gbdt_cp_parts), sum((x[2] / tg) * x[1][1] for x in gbdt_cp_parts))

    neu_cp_specs = [
        ("rh_sm160_cp",      sm_dir / "rh_sm_150k_d160_s2026/val_catprior.npy",      sm_dir / "rh_sm_150k_d160_s2026/test_catprior.npy",      1.0),
        ("rh_sm160_cp_last", sm_dir / "rh_sm_150k_d160_s2026/val_catprior_last.npy", sm_dir / "rh_sm_150k_d160_s2026/test_catprior_last.npy", 0.8),
        ("rh_sm192_cp",      sm_dir / "rh_sm_150k_d192_s7777/val_catprior.npy",      sm_dir / "rh_sm_150k_d192_s7777/test_catprior.npy",      1.2),
    ]
    if use_278k_rh:
        neu_cp_specs += [
            ("rh_278k_tx_cp", u278_dir / "rh_278k_tx_d192_s404/val_catprior.npy", u278_dir / "rh_278k_tx_d192_s404/test_catprior.npy", 2.0),
        ]
    if use_496k_rh:
        neu_cp_specs += [
            ("rh_496k_sddcn_cp",      m496_dir / "rh_496k_sddcn_d256_L5_s808/val_catprior.npy",      m496_dir / "rh_496k_sddcn_d256_L5_s808/test_catprior.npy",      2.5),
            ("rh_496k_sddcn_cp_last", m496_dir / "rh_496k_sddcn_d256_L5_s808/val_catprior_last.npy", m496_dir / "rh_496k_sddcn_d256_L5_s808/test_catprior_last.npy", 2.2),
        ]
    neu_cp_parts = []
    for nm, vp, tp, wt in neu_cp_specs:
        r = _load_raw_norm(vp, tp)
        if r is not None:
            neu_cp_parts.append((nm, r, wt))
    tn = sum(x[2] for x in neu_cp_parts)
    neu_r = (sum((x[2] / tn) * x[1][0] for x in neu_cp_parts), sum((x[2] / tn) * x[1][1] for x in neu_cp_parts))
    c9_bv = 0.55 * gbdt_r[0] + 0.45 * neu_r[0]
    c9_bt = 0.55 * gbdt_r[1] + 0.45 * neu_r[1]
    c9_o = _orth_catprior(c9_bv, c9_bt, ws)
    gv160 = np.where(w4.proj_v.m_row < 160, 1.0, 0.50)
    gt160 = np.where(w4.proj_t.m_row < 160, 1.0, 0.50)
    c9_soft160 = (gv160 * c9_o[0], gv160 * c9_o[1], gt160 * c9_o[2])

    # --- Optional C10_META_V6_FULLFEED (ALL M>=0 with strict CP0 shield!) ---
    c10_m6 = None; m10 = []
    if use_m6:
        d6 = ROOT / "runs/v090/meta_v6_fullfeed"
        m_cp0_v = (np.abs(ws.ls2["cpv"]) <= 1e-5).astype(np.float64)
        m_cp0_t = (np.abs(ws.ls2["cpt"]) <= 1e-5).astype(np.float64)
        v6, f6, t6 = np.zeros_like(ws.live_v), np.zeros_like(ws.live_f), np.zeros_like(ws.live_t)
        tot6 = 0.0
        for nm, wt in [
            ("m5e_allm_wcat_tx_subcell_omega", 1.2),
            ("m6_fullfeed_wcat_tx_fwcp0_omega", 1.5),
            ("m6_fullfeed_pair_tx_fwcp0_omega", 1.5),
        ]:
            sub = d6 / nm
            if (sub / "val_oof_delta.npy").exists() and (sub / "test_pred_delta.npy").exists():
                dv6 = np.load(sub / "val_oof_delta.npy").astype(np.float64)
                df6 = np.load(sub / "val_fwd_delta.npy").astype(np.float64)
                dt6 = np.load(sub / "test_pred_delta.npy").astype(np.float64)
            elif (sub / "val_oof.npy").exists() and (sub / "test_pred.npy").exists():
                dv6 = np.load(sub / "val_oof.npy").astype(np.float64) - ws.live_v
                df6 = (np.load(sub / "val_fwd_late.npy").astype(np.float64) - ws.live_f) if (sub / "val_fwd_late.npy").exists() else dv6.copy()
                dt6 = np.load(sub / "test_pred.npy").astype(np.float64) - ws.live_t
            else:
                continue
            v6 += wt * m_cp0_v * dv6; f6 += wt * m_cp0_v * df6; t6 += wt * m_cp0_t * dt6
            tot6 += wt; m10.append((nm, wt))
        if tot6 > 0:
            c10_m6 = (v6 / tot6, f6 / tot6, t6 / tot6)

    # --- Optional C11_BILIN246M (ENS_ASYM_V4_OMEGA: v4 Double-Centered + v3 Centered + v2 EpisodeReturn + v1!) ---
    c11_bilin = None; m11 = []
    if use_bilin246m:
        bd = ROOT / "runs/v090/collab_proxy_246m"
        p_as_v, p_as_t = bd / "val_asym_hist_attn10.npy", bd / "test_asym_hist_attn10.npy"
        p_v2_v, p_v2_t = bd / "val_asym_hist_attn_v2_12.npy", bd / "test_asym_hist_attn_v2_12.npy"
        p_v3_v, p_v3_t = bd / "val_asym_v3_centered10.npy", bd / "test_asym_v3_centered10.npy"
        p_v4_v, p_v4_t = bd / "val_asym_v4_dblcent10.npy", bd / "test_asym_v4_dblcent10.npy"
        p_b_v,  p_b_t  = bd / "val_behav256_dblcent12.npy", bd / "test_behav256_dblcent12.npy"
        p_j_v,  p_j_t  = bd / "val_joint384_dblcent10.npy", bd / "test_joint384_dblcent10.npy"
        p_fd_v, p_fd_t = bd / "val_bilin6_fd_gold.npy", bd / "test_bilin6_fd_gold.npy"
        p_cp_v, p_cp_t = bd / "val_collab_proxy12.npy", bd / "test_collab_proxy12.npy"
        if p_as_v.exists() and p_fd_v.exists() and p_cp_v.exists():
            asv = np.load(p_as_v).astype(np.float64); ast = np.load(p_as_t).astype(np.float64)
            fdv = np.load(p_fd_v).astype(np.float64); fdt = np.load(p_fd_t).astype(np.float64)
            cpv = np.load(p_cp_v)[:, 11].astype(np.float64); cpt = np.load(p_cp_t)[:, 11].astype(np.float64)
            if use_grand_c11 and (bd / "val_es_et_6way_14.npy").exists() and (bd / "val_prodres_es_14.npy").exists() and (bd / "val_truechron_384d_16.npy").exists():
                v3v = np.load(p_v3_v).astype(np.float64); v3t = np.load(p_v3_t).astype(np.float64)
                v4v = np.load(p_v4_v).astype(np.float64); v4t = np.load(p_v4_t).astype(np.float64)
                bv_a = np.load(p_b_v).astype(np.float64); bt_a = np.load(p_b_t).astype(np.float64)
                jv_a = np.load(p_j_v).astype(np.float64); jt_a = np.load(p_j_t).astype(np.float64)
                pr_v = np.load(bd / "val_prodres_es_14.npy").astype(np.float64); pr_t = np.load(bd / "test_prodres_es_14.npy").astype(np.float64)
                w6_v = np.load(bd / "val_es_et_6way_14.npy").astype(np.float64); w6_t = np.load(bd / "test_es_et_6way_14.npy").astype(np.float64)
                t2_v = np.load(bd / "val_es_et_6way_top2_10.npy").astype(np.float64); t2_t = np.load(bd / "test_es_et_6way_top2_10.npy").astype(np.float64)
                tc_v = np.load(bd / "val_truechron_384d_16.npy").astype(np.float64); tc_t = np.load(bd / "test_truechron_384d_16.npy").astype(np.float64)
                parts = [
                    # Axis 1: 6-Way / 3-Way (es x et) Production-Residual CCA (46% — ALL-TIME +36..+40 bps, +3.7σ 5/5, r4=0.07..0.20!)
                    ("w3_j384_cat_top3",        w6_v[:, 13], w6_t[:, 13], 0.10),
                    ("es_r128_combined_top3",   pr_v[:, 13], pr_t[:, 13], 0.08),
                    ("w6_r128_dbl_top2",        w6_v[:, 1],  w6_t[:, 1],  0.07),
                    ("w6_b256_cat_top3",        w6_v[:, 7],  w6_t[:, 7],  0.07),
                    ("w3_j384_dbl_top2",        t2_v[:, 3],  t2_t[:, 3],  0.05),
                    ("w6_j384_vcent_top2",      t2_v[:, 7],  t2_t[:, 7],  0.05),
                    ("w3_r128_dbl_top2",        t2_v[:, 8],  t2_t[:, 8],  0.04),
                    # Axis 2: 584M Behav-256 + Joint-384 Double-Centered CCA (26% — ALL-TIME dQ=-18, M100-159=+57, LA=+65!)
                    ("b256_w_dbl_all_top3",     bv_a[:, 6],  bt_a[:, 6],  0.07),
                    ("b256_w_dbl_deep_top3",    bv_a[:, 8],  bt_a[:, 8],  0.05),
                    ("j384_dbl_rec_mid",        jv_a[:, 3],  jt_a[:, 3],  0.07),
                    ("j384_dbl_rec_sharp",      jv_a[:, 2],  jt_a[:, 2],  0.04),
                    ("b256_w_vcent_rec_sharp",  bv_a[:, 10], bt_a[:, 10], 0.03),
                    # Axis 3: Raw-128 v3/v4 Double-Centered + Parameter-Free Cosine + r4=0.00 w3_r128_cat (18%)
                    ("v4_dblcent_deep_top3",    v4v[:, 1],   v4t[:, 1],   0.05),
                    ("v4_dblcent_cos_top3",     v4v[:, 8],   v4t[:, 8],   0.04),
                    ("v3_vcent_rec_sharp",      v3v[:, 3],   v3t[:, 3],   0.04),
                    ("v3_catcent_all_top3",     v3v[:, 6],   v3t[:, 6],   0.03),
                    ("w3_r128_cat_top3",        w6_v[:, 5],  w6_t[:, 5],  0.02),
                    # Axis 4: True-Chronology (0=NEWEST!) Surgical Complements (dQlf=-88, FR_LA=+53!) + H15 anchor (10%)
                    ("tc_b256_vcent_rec_sharp", tc_v[:, 9],  tc_t[:, 9],  0.05),
                    ("tc_r128_rec16_top3",      tc_v[:, 2],  tc_t[:, 2],  0.03),
                    ("asym_rec_lse",            asv[:, 3],   ast[:, 3],   0.02),
                ]
            elif use_unified_c11 and p_j_v.exists() and p_b_v.exists() and p_v4_v.exists() and p_v3_v.exists():
                v3v = np.load(p_v3_v).astype(np.float64); v3t = np.load(p_v3_t).astype(np.float64)
                v4v = np.load(p_v4_v).astype(np.float64); v4t = np.load(p_v4_t).astype(np.float64)
                bv_a = np.load(p_b_v).astype(np.float64); bt_a = np.load(p_b_t).astype(np.float64)
                jv_a = np.load(p_j_v).astype(np.float64); jt_a = np.load(p_j_t).astype(np.float64)
                parts = [
                    # 1. Raw-128d Double-Centered v3/v4 (46% — proven +78bps Submit #3 core!)
                    ("v4_dblcent_deep_top3",   v4v[:, 1],   v4t[:, 1],   0.10),
                    ("v4_dblcent_rec_sharp",   v4v[:, 0],   v4t[:, 0],   0.07),
                    ("v4_dblcent_hi_top2",     v4v[:, 2],   v4t[:, 2],   0.06),
                    ("v4_dblcent_cos_top3",    v4v[:, 8],   v4t[:, 8],   0.05),
                    ("v3_vcent_rec_sharp",     v3v[:, 3],   v3t[:, 3],   0.08),
                    ("v3_dblcent_all_top3",    v3v[:, 9],   v3t[:, 9],   0.06),
                    ("v3_catcent_all_top3",    v3v[:, 6],   v3t[:, 6],   0.04),
                    # 2. Joint 384-d [Raw128+Behav256] Whitened CCA (28% — ALL-TIME dQ=-18bps, par=97.4%, H15=+10bps!)
                    ("j384_dbl_rec_mid",       jv_a[:, 3],  jt_a[:, 3],  0.09),
                    ("j384_dbl_rec_sharp",     jv_a[:, 2],  jt_a[:, 2],  0.08),
                    ("j384_dbl_cat_deep3",     jv_a[:, 7],  jt_a[:, 7],  0.06),
                    ("j384_dbl_sc_lse",        jv_a[:, 9],  jt_a[:, 9],  0.05),
                    # 3. 584M Behav-256d Double-Centered CCA (22% — ALL-TIME +35bps 5/5, LA=+65bps, M160+=+149bps!)
                    ("b256_w_dbl_all_top3",    bv_a[:, 6],  bt_a[:, 6],  0.07),
                    ("b256_w_dbl_deep_top3",   bv_a[:, 8],  bt_a[:, 8],  0.06),
                    ("b256_w_dbl_cat_top3",    bv_a[:, 11], bt_a[:, 11], 0.05),
                    ("b256_w_vcent_rec_sharp", bv_a[:, 10], bt_a[:, 10], 0.04),
                    # 4. v1 Disjoint + H15=+45bps anchor (4%)
                    ("asym_rec_lse",           asv[:, 3],   ast[:, 3],   0.04),
                ]
            elif p_v4_v.exists() and p_v3_v.exists() and p_v2_v.exists():
                v2v = np.load(p_v2_v).astype(np.float64); v2t = np.load(p_v2_t).astype(np.float64)
                v3v = np.load(p_v3_v).astype(np.float64); v3t = np.load(p_v3_t).astype(np.float64)
                v4v = np.load(p_v4_v).astype(np.float64); v4t = np.load(p_v4_t).astype(np.float64)
                parts = [
                    # v4 Double-Centered ALL-TIME RECORDS (5/5 folds, M160+=+143bps, r=0.02..0.19 vs 496K!)
                    ("v4_dblcent_deep_top3", v4v[:, 1],  v4t[:, 1],  0.14),
                    ("v4_dblcent_rec_sharp", v4v[:, 0],  v4t[:, 0],  0.11),
                    ("v4_dblcent_hi_top2",   v4v[:, 2],  v4t[:, 2],  0.09),
                    ("v4_dblcent_cos_top3",  v4v[:, 8],  v4t[:, 8],  0.08),
                    ("v4_dblcent_sc_lse",    v4v[:, 7],  v4t[:, 7],  0.05),
                    ("v4_dblcent_cat_top3",  v4v[:, 4],  v4t[:, 4],  0.05),
                    # v3 Centered 5/5-Fold Champions (ALL=+32bps +3.0σ 5/5!)
                    ("v3_vcent_rec_sharp",   v3v[:, 3],  v3t[:, 3],  0.12),
                    ("v3_dblcent_all_top3",  v3v[:, 9],  v3t[:, 9],  0.09),
                    ("v3_catcent_all_top3",  v3v[:, 6],  v3t[:, 6],  0.07),
                    ("v3_vcent_deep_top3",   v3v[:, 1],  v3t[:, 1],  0.05),
                    ("v3_vcent_hi_top2",     v3v[:, 2],  v3t[:, 2],  0.04),
                    # v1+v2 Uncentered Diversity + H15=+45bps
                    ("asym_rec_lse",         asv[:, 3],  ast[:, 3],  0.06),
                    ("v2_deep_top3",         v2v[:, 7],  v2t[:, 7],  0.03),
                    ("hrec16_fd",            fdv[:, 1],  fdt[:, 1],  0.02),
                ]
            elif p_v3_v.exists() and p_v2_v.exists():
                v2v = np.load(p_v2_v).astype(np.float64); v2t = np.load(p_v2_t).astype(np.float64)
                v3v = np.load(p_v3_v).astype(np.float64); v3t = np.load(p_v3_t).astype(np.float64)
                parts = [
                    # v3 Final 5/5-Fold Centered Champions (ALL=+32bps +3.0σ 5/5, r=0.10..0.24 vs 496K!)
                    ("v3_vcent_rec_sharp",  v3v[:, 3],  v3t[:, 3],  0.17),
                    ("v3_dblcent_all_top3", v3v[:, 9],  v3t[:, 9],  0.16),
                    ("v3_dblcent_rec_lse",  v3v[:, 8],  v3t[:, 8],  0.12),
                    ("v3_catcent_all_top3", v3v[:, 6],  v3t[:, 6],  0.10),
                    ("v3_vcent_deep_top3",  v3v[:, 1],  v3t[:, 1],  0.09),
                    ("v3_vcent_hi_top2",    v3v[:, 2],  v3t[:, 2],  0.07),
                    ("v3_catcent_rec_lse",  v3v[:, 5],  v3t[:, 5],  0.05),
                    # v2 Stars (uncentered contrast diversity)
                    ("v2_deep_top3",        v2v[:, 7],  v2t[:, 7],  0.05),
                    ("v2_all_top3",         v2v[:, 1],  v2t[:, 1],  0.04),
                    # v1 Stars (disjoint 1-in-4 odd-offset feed sample + H15=+45bps!)
                    ("asym_rec_lse",        asv[:, 3],  ast[:, 3],  0.08),
                    ("asym_max256",         asv[:, 0],  ast[:, 0],  0.03),
                    # Orthogonal FD User/Recent Bilinear
                    ("hrec16_fd",           fdv[:, 1],  fdt[:, 1],  0.02),
                    ("u_fd",                fdv[:, 5],  fdt[:, 5],  0.01),
                    ("bilin_glob",          cpv,        cpt,        0.01),
                ]
            elif p_v2_v.exists() and p_v2_t.exists():
                v2v = np.load(p_v2_v).astype(np.float64); v2t = np.load(p_v2_t).astype(np.float64)
                parts = [
                    ("v2_vcent_rec_lse", v2v[:, 11], v2t[:, 11], 0.20),
                    ("v2_rec_lse_sharp", v2v[:, 3],  v2t[:, 3],  0.12),
                    ("v2_deep_top3",     v2v[:, 7],  v2t[:, 7],  0.12),
                    ("v2_all_top3",      v2v[:, 1],  v2t[:, 1],  0.10),
                    ("v2_hi_top2",       v2v[:, 8],  v2t[:, 8],  0.06),
                    ("v2_et_split_lse",  v2v[:, 9],  v2t[:, 9],  0.04),
                    ("asym_rec_lse",     asv[:, 3],  ast[:, 3],  0.16),
                    ("asym_max256",      asv[:, 0],  ast[:, 0],  0.07),
                    ("asym_top3_256",    asv[:, 1],  ast[:, 1],  0.05),
                    ("hrec16_fd",        fdv[:, 1],  fdt[:, 1],  0.04),
                    ("u_fd",             fdv[:, 5],  fdt[:, 5],  0.02),
                    ("bilin_glob",       cpv,        cpt,        0.02),
                ]
            else:
                parts = [
                    ("asym_max256",   asv[:, 0], ast[:, 0], 0.22),
                    ("asym_top3_256", asv[:, 1], ast[:, 1], 0.18),
                    ("asym_rec_lse",  asv[:, 3], ast[:, 3], 0.18),
                    ("asym_hi_max",   asv[:, 7], ast[:, 7], 0.12),
                    ("asym_sc_max",   asv[:, 5], ast[:, 5], 0.08),
                    ("hrec16_fd",     fdv[:, 1], fdt[:, 1], 0.10),
                    ("u_fd",          fdv[:, 5], fdt[:, 5], 0.06),
                    ("bilin_glob",    cpv,       cpt,       0.06),
                ]
            bv = np.zeros_like(ws.live_v); bt = np.zeros_like(ws.live_t)
            for nm, av, at, wt in parts:
                sd = max(float(av.std()), 1e-6)
                bv += wt * (av / sd); bt += wt * (at / sd); m11.append((nm, wt))
            if use_grand_c11 and (bd / "val_es_et_6way_14.npy").exists() and (bd / "val_truechron_384d_16.npy").exists():
                hv_r = np.repeat(np.load(NN / "val/h.npy"), ws.m_v)
                ht_r = np.repeat(np.load(NN / "test/h.npy"), ws.m_t)
                # High-SNR strictly-positive H<=15 recency shield (ALL 5 signals +5..+45 bps on H<=15!)
                s_rec_v = (0.30 * (asv[:, 3] / max(float(asv[:, 3].std()), 1e-6))
                           + 0.20 * (t2_v[:, 1] / max(float(t2_v[:, 1].std()), 1e-6))
                           + 0.20 * (jv_a[:, 2] / max(float(jv_a[:, 2].std()), 1e-6))
                           + 0.15 * (v3v[:, 6] / max(float(v3v[:, 6].std()), 1e-6))
                           + 0.15 * (t2_v[:, 7] / max(float(t2_v[:, 7].std()), 1e-6)))
                s_rec_t = (0.30 * (ast[:, 3] / max(float(asv[:, 3].std()), 1e-6))
                           + 0.20 * (t2_t[:, 1] / max(float(t2_v[:, 1].std()), 1e-6))
                           + 0.20 * (jt_a[:, 2] / max(float(jv_a[:, 2].std()), 1e-6))
                           + 0.15 * (v3t[:, 6] / max(float(v3v[:, 6].std()), 1e-6))
                           + 0.15 * (t2_t[:, 7] / max(float(t2_v[:, 7].std()), 1e-6)))
                bv = np.where(hv_r <= 15, s_rec_v, bv)
                bt = np.where(ht_r <= 15, s_rec_t, bt)
            elif use_unified_c11 and p_j_v.exists() and p_v3_v.exists():
                hv_r = np.repeat(np.load(NN / "val/h.npy"), ws.m_v)
                ht_r = np.repeat(np.load(NN / "test/h.npy"), ws.m_t)
                s_rec_v = (0.30 * (asv[:, 3] / max(float(asv[:, 3].std()), 1e-6))
                           + 0.25 * (jv_a[:, 2] / max(float(jv_a[:, 2].std()), 1e-6))
                           + 0.20 * (jv_a[:, 3] / max(float(jv_a[:, 3].std()), 1e-6))
                           + 0.15 * (v3v[:, 6] / max(float(v3v[:, 6].std()), 1e-6))
                           + 0.10 * (v3v[:, 3] / max(float(v3v[:, 3].std()), 1e-6)))
                s_rec_t = (0.30 * (ast[:, 3] / max(float(asv[:, 3].std()), 1e-6))
                           + 0.25 * (jt_a[:, 2] / max(float(jv_a[:, 2].std()), 1e-6))
                           + 0.20 * (jt_a[:, 3] / max(float(jv_a[:, 3].std()), 1e-6))
                           + 0.15 * (v3t[:, 6] / max(float(v3v[:, 6].std()), 1e-6))
                           + 0.10 * (v3t[:, 3] / max(float(v3v[:, 3].std()), 1e-6)))
                bv = np.where(hv_r <= 15, s_rec_v, bv)
                bt = np.where(ht_r <= 15, s_rec_t, bt)
            elif p_v3_v.exists() and p_v2_v.exists():
                hv_r = np.repeat(np.load(NN / "val/h.npy"), ws.m_v)
                ht_r = np.repeat(np.load(NN / "test/h.npy"), ws.m_t)
                s_rec_v = (0.40 * (asv[:, 3] / max(float(asv[:, 3].std()), 1e-6))
                           + 0.25 * (v3v[:, 3] / max(float(v3v[:, 3].std()), 1e-6))
                           + 0.20 * (v3v[:, 6] / max(float(v3v[:, 6].std()), 1e-6))
                           + 0.15 * (v3v[:, 8] / max(float(v3v[:, 8].std()), 1e-6)))
                s_rec_t = (0.40 * (ast[:, 3] / max(float(asv[:, 3].std()), 1e-6))
                           + 0.25 * (v3t[:, 3] / max(float(v3v[:, 3].std()), 1e-6))
                           + 0.20 * (v3t[:, 6] / max(float(v3v[:, 6].std()), 1e-6))
                           + 0.15 * (v3t[:, 8] / max(float(v3v[:, 8].std()), 1e-6)))
                bv = np.where(hv_r <= 15, s_rec_v, bv)
                bt = np.where(ht_r <= 15, s_rec_t, bt)
            elif p_v2_v.exists() and p_v2_t.exists():
                hv_r = np.repeat(np.load(NN / "val/h.npy"), ws.m_v)
                ht_r = np.repeat(np.load(NN / "test/h.npy"), ws.m_t)
                s_rec_v = (0.55 * (asv[:, 3] / max(float(asv[:, 3].std()), 1e-6))
                           + 0.30 * (v2v[:, 11] / max(float(v2v[:, 11].std()), 1e-6))
                           + 0.15 * (v2v[:, 3] / max(float(v2v[:, 3].std()), 1e-6)))
                s_rec_t = (0.55 * (ast[:, 3] / max(float(asv[:, 3].std()), 1e-6))
                           + 0.30 * (v2t[:, 11] / max(float(v2v[:, 11].std()), 1e-6))
                           + 0.15 * (v2t[:, 3] / max(float(v2v[:, 3].std()), 1e-6)))
                bv = np.where(hv_r <= 15, s_rec_v, bv)
                bt = np.where(ht_r <= 15, s_rec_t, bt)
            c11_bilin = _proj_split([(bv, bt)], [1.0], m_min=100, sc_w=c11_sc_w)

    # --- Optional C12_SLATE_DIFF (246.7M In-Session Multi-Click Candidate<->Candidate Difblend, r~0.15 vs C11!) ---
    c12_slate = None; m12 = []
    if use_slate_diff:
        bd = ROOT / "runs/v090/collab_proxy_246m"
        p_s_v, p_s_t = bd / "val_slate_diffusion10.npy", bd / "test_slate_diffusion10.npy"
        if p_s_v.exists() and p_s_t.exists():
            sv_a = np.load(p_s_v).astype(np.float64); st_a = np.load(p_s_t).astype(np.float64)
            s_parts = [
                ("diff_live_raw_w", sv_a[:, 1], st_a[:, 1], 0.45),  # 5/5 folds, ALL=+18bps, FWD=+78bps, M160+=+91bps!
                ("rival_max_cos_b", sv_a[:, 7], st_a[:, 7], 0.30),  # 5/5 SC, H15=+36bps, FWD=+63bps, FR=+27bps!
                ("diff_zvl_beh_w",  sv_a[:, 3], st_a[:, 3], 0.25),  # par=98.6%, dQ=-9bps, 108h=+94bps, H15=+12bps!
            ]
            s2v = np.zeros_like(ws.live_v); s2t = np.zeros_like(ws.live_t)
            for nm, av, at, wt in s_parts:
                sd = max(float(av.std()), 1e-6)
                s2v += wt * (av / sd); s2t += wt * (at / sd); m12.append((nm, wt))
            # Strictly zero on H<=15 so C12 never disturbs C11's H<=15 recency shield!
            hv_r = np.repeat(np.load(NN / "val/h.npy"), ws.m_v)
            ht_r = np.repeat(np.load(NN / "test/h.npy"), ws.m_t)
            s2v = np.where(hv_r <= 15, 0.0, s2v)
            s2t = np.where(ht_r <= 15, 0.0, s2t)
            c12_slate = _proj_split([(s2v, s2t)], [1.0], m_min=100, sc_w=0.45)

    members = dict(
        C1=list(zip(n_names, n_ws)), C1M_mid50=mid50_names, C2=list(zip(c2_names, c2_ws)),
        C3=m3, C4=m4, C9_gbdt=[x[0] for x in gbdt_cp_parts], C9_neu=[x[0] for x in neu_cp_parts],
        C10_m6=m10, C11_bilin=m11, C12_slate=m12,
    )
    return dict(
        c1=c1_split, c1m=c1m_mid50, c2=c2_split, c3=c3_cp0, c4=c4_cp0,
        c5=c5_cp0, c6=c6_cp0, c7=c7_cp0, c8=c8, c9=c9_soft160, c10=c10_m6, c11=c11_bilin, c12=c12_slate, members=members,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1-sc-w", type=float, default=0.65)
    ap.add_argument("--c2-sc-w", type=float, default=0.50)
    ap.add_argument("--c11-sc-w", type=float, default=0.70)
    ap.add_argument("--c11-max-w", type=float, default=0.015)
    ap.add_argument("--c11-init", type=float, default=0.006)
    ap.add_argument("--no-278k-rh", action="store_true")
    ap.add_argument("--use-496k-rh", action="store_true")
    ap.add_argument("--skip-496k-tx", action="store_true")
    ap.add_argument("--use-mid50", action="store_true")
    ap.add_argument("--no-cp4", action="store_true")
    ap.add_argument("--use-m6", action="store_true")
    ap.add_argument("--use-ft-dual", action="store_true")
    ap.add_argument("--skip-ft-278k-tx", action="store_true")
    ap.add_argument("--skip-ft-496k-tx", action="store_true")
    ap.add_argument("--use-bilin246m", action="store_true")
    ap.add_argument("--use-unified-c11", action="store_true")
    ap.add_argument("--use-grand-c11", action="store_true")
    ap.add_argument("--use-slate-diff", action="store_true")
    ap.add_argument("--use-behav256-bilin", action="store_true")
    ap.add_argument("--use-zvl-gbdt", action="store_true")
    ap.add_argument("--clean-c5", action="store_true")
    ap.add_argument("--skip-m5f-pair", action="store_true")
    ap.add_argument("--skip-m5f-wc", action="store_true")
    ap.add_argument("--skip-m5g", action="store_true")
    ap.add_argument("--skip-m5h", action="store_true")
    ap.add_argument("--use-fresh-cluster", action="store_true")
    ap.add_argument("--no-c9", action="store_true")
    ap.add_argument("--c5-warm-only", action="store_true")
    ap.add_argument("--c5-m100-warm-only", action="store_true")
    ap.add_argument("--c3c4-fr", type=float, default=1.0)
    ap.add_argument("--c8-fr", type=float, default=1.0)
    ap.add_argument("--modes", nargs="+", default=["uniform", "nested_gfr", "fixed_gfr145"],
                    choices=["uniform", "nested_gfr", "fixed_gfr135", "fixed_gfr145", "fixed_gfr150", "fixed_gfr160"])
    ap.add_argument("--extra-cp", type=float, default=0.003)
    ap.add_argument("--late-w", type=float, default=0.25)
    ap.add_argument("--save-json", type=str, default="runs/v090/opt_gen13_wave5.json")
    ap.add_argument("--export-mode", type=str, default=None)
    ap.add_argument("--export-name", type=str, default=None)
    ap.add_argument("--eb-mode", type=str, default="flat_v049", choices=["flat_v049", "flat_v049_plus_vhfr"])
    a = ap.parse_args()

    t0 = time.time()
    w4 = Wave4Workspace()
    sh = build_gen13_components(
        w4, c1_sc_w=a.c1_sc_w, c2_sc_w=a.c2_sc_w, c11_sc_w=a.c11_sc_w,
        use_278k_rh=not a.no_278k_rh, use_496k_rh=a.use_496k_rh, skip_496k_tx=a.skip_496k_tx,
        use_mid50=a.use_mid50, use_cp4=not a.no_cp4, use_m6=a.use_m6, use_ft_dual=a.use_ft_dual,
        skip_ft_278k_tx=a.skip_ft_278k_tx, skip_ft_496k_tx=a.skip_ft_496k_tx,
        use_bilin246m=a.use_bilin246m, use_unified_c11=a.use_unified_c11, use_grand_c11=a.use_grand_c11, use_slate_diff=a.use_slate_diff, use_behav256_bilin=a.use_behav256_bilin, use_zvl_gbdt=a.use_zvl_gbdt, clean_c5=a.clean_c5,
        skip_m5f_pair=a.skip_m5f_pair, skip_m5f_wc=a.skip_m5f_wc, skip_m5g=a.skip_m5g, skip_m5h=a.skip_m5h,
    )
    print(f"[Gen-13 Components built in {time.time()-t0:.1f}s] c1_sc_w={a.c1_sc_w} c2_sc_w={a.c2_sc_w}", flush=True)
    for k, v in sh["members"].items():
        print(f"  {k}: {v}", flush=True)

    fr_v, fr_t = w4.ws.fr_v, w4.ws.fr_t
    c3_use = sh["c3"]
    c4_use = sh["c4"]
    if abs(a.c3c4_fr - 1.0) > 1e-6:
        c3_use = tuple(np.where(fr_v if i < 2 else fr_t, a.c3c4_fr * sh["c3"][i], sh["c3"][i]) for i in range(3))
        c4_use = tuple(np.where(fr_v if i < 2 else fr_t, a.c3c4_fr * sh["c4"][i], sh["c4"][i]) for i in range(3))
    c5_use = sh["c5"]
    if a.c5_warm_only:
        c5_use = tuple(np.where(fr_v if i < 2 else fr_t, 0.0, sh["c5"][i]) for i in range(3))
    elif a.c5_m100_warm_only:
        mv100 = w4.proj_v.m_row >= 100
        mt100 = w4.proj_t.m_row >= 100
        c5_use = tuple(np.where((fr_v & mv100) if i < 2 else (fr_t & mt100), 0.0, sh["c5"][i]) for i in range(3))
    c8_use = sh["c8"]
    if abs(a.c8_fr - 1.0) > 1e-6:
        c8_use = tuple(np.where(fr_v if i < 2 else fr_t, a.c8_fr * sh["c8"][i], sh["c8"][i]) for i in range(3))

    C = {
        "C1_NEURAL_ZVL": sh["c1"],
        "C2_DECONF_ZVL": sh["c2"],
        "C3_FT_LONG":    c3_use,
        "C4_META_V5":    c4_use,
        "C5_TS_ALL":     c5_use,
        "C6_TS_LONG":    sh["c6"],
        "C7_ANALYTICAL": sh["c7"],
        "C8_M4_TX":      c8_use,
    }
    if not a.no_c9:
        C["C9_CATPRIOR"] = sh["c9"]
    spec = [
        ("C1_NEURAL_ZVL", (0.012, 0.034), 0.018, True),
        ("C2_DECONF_ZVL", (0.014, 0.038), 0.024, True),
        ("C3_FT_LONG",    (0.00, 1.00),   0.60,  False),
        ("C4_META_V5",    (0.30, 1.30),   0.90,  False),
        ("C5_TS_ALL",     (0.35, 1.10),   0.85,  False),
        ("C6_TS_LONG",    (0.15, 1.00),   0.60,  False),
        ("C7_ANALYTICAL", (0.008, 0.028), 0.016, True),
        ("C8_M4_TX",      (0.12, 0.19),   0.18,  False),
        ("C9_CATPRIOR",   (0.004, 0.028), 0.014, False),
    ]
    if a.use_fresh_cluster:
        fr_v, fr_t = w4.ws.fr_v, w4.ws.fr_t
        fv = np.where(fr_v, 0.35 * sh["c1"][0] + 0.45 * sh["c2"][0] + 0.20 * sh["c7"][0], 0.0)
        ff = np.where(fr_v, 0.35 * sh["c1"][1] + 0.45 * sh["c2"][1] + 0.20 * sh["c7"][1], 0.0)
        ft = np.where(fr_t, 0.35 * sh["c1"][2] + 0.45 * sh["c2"][2] + 0.20 * sh["c7"][2], 0.0)
        C["C_FRESH_ZVL_SC"] = (fv, ff, ft)
        spec.insert(2, ("C_FRESH_ZVL_SC", (0.000, 0.028), 0.012, False))
    if sh["c1m"] is not None:
        C["C1M_MID50_ZVL"] = sh["c1m"]
        spec.insert(1, ("C1M_MID50_ZVL", (0.000, 0.028), 0.010, True))
    if sh["c10"] is not None:
        C["C10_META_V6"] = sh["c10"]
        spec.append(("C10_META_V6", (0.00, 1.00), 0.35, False))
    if sh["c11"] is not None:
        C["C11_BILIN246M"] = sh["c11"]
        spec.append(("C11_BILIN246M", (0.000, a.c11_max_w), a.c11_init, True))
    if sh["c12"] is not None:
        C["C12_SLATE_DIFF"] = sh["c12"]
        spec.append(("C12_SLATE_DIFF", (0.000, 0.010), 0.004, True))

    mode_cfg = {
        "uniform":      (False, 1.00),
        "nested_gfr":   (True,  1.25),
        "fixed_gfr135": (False, 1.35),
        "fixed_gfr145": (False, 1.45),
        "fixed_gfr150": (False, 1.50),
        "fixed_gfr160": (False, 1.60),
    }
    results, cache = {}, {}
    for mk in a.modes:
        fit_g, fix_g = mode_cfg[mk]
        print(f"\n================ [GEN13:{mk}] ================", flush=True)
        rf = run_gen13_nested(w4, C, spec, extra_cp=a.extra_cp, tag=f"G13_{mk}", late_w=a.late_w, fit_gfr=fit_g, fixed_gfr=fix_g)
        cache[mk] = rf
        results[mk] = {k: v for k, v in rf.items() if k != "deltas_med"}

    p = Path(a.save_json); p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(args=vars(a), members=sh["members"], results=results), indent=2, default=float))
    print(f"\nSaved Gen-13 results -> {p} ({time.time()-t0:.1f}s)", flush=True)

    if a.export_mode and a.export_name:
        rf = cache[a.export_mode]
        assert rf["ok_nest"] and rf["ok_med"], f"REFUSING EXPORT {a.export_name}: failed 16-gate check!"
        spec_out = {
            "type": "gen13_wave5_omega", "mode": a.export_mode, "args": vars(a),
            "members": sh["members"], "cluster_weights": rf["med_w"],
            "med_gfr": rf["med_gfr"], "fwd_gfr": rf["fwd_gfr"], "extra_cp": rf["extra_cp"], "eb_mode": a.eb_mode,
        }
        export_wave3_submission(
            w4.ws, w4.ev, a.export_name, f"Gen-13 Wave-5 ({a.export_mode}, gfr={rf['med_gfr']:.3f}, eb={a.eb_mode})",
            *rf["deltas_med"], eb_mode=a.eb_mode, blend_spec=spec_out,
        )


if __name__ == "__main__":
    main()
