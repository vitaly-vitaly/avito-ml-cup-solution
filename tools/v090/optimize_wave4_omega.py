#!/usr/bin/env python3
"""v090 WAVE-4 OMEGA GRAND BLEND OPTIMIZER & 16-GATE VERIFIER.

Features:
  1. Pairwise Correlation Matrix across all orthogonal Wave-4 pillars.
  2. Strict Nested 5-Fold + Honest FWD Coordinate Ascent over Pillar Weights (ZERO val overfitting!).
  3. Smooth 3-Parameter Feed/Category Context Gate test (`M, H, cat_sz`, strictly nested OOF + FWD verified!).
  4. Automated 16-Gate Pass/Fail Scorecard for BOTH Full-Feed Omega AND Long-Only (`M50 == +0.00000`) Omega.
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
from tools.v090.build_wave4_omega_blend import Wave4Workspace


def check_16_gates(m: dict, is_long_only: bool = False) -> tuple[bool, list[str]]:
    fails = []
    if m["dALL"] <= 0.00020:
        fails.append(f"dALL={m['dALL']:+.5f}")
    if m["fpos"] < 4:
        fails.append(f"fpos={m['fpos']}/5")
    if m["dLA"] <= 0.00020:
        fails.append(f"dLA={m['dLA']:+.5f}")
    if m["dFWD"] <= 0.00010:
        fails.append(f"dFWD={m['dFWD']:+.5f}")
    if is_long_only:
        if abs(m["dM50"]) > 1e-7:
            fails.append(f"dM50={m['dM50']:+.5f}!=0")
    else:
        if m["dM50"] < 0.00015:
            fails.append(f"dM50={m['dM50']:+.5f}")
    if m["dM160"] < 0.00045:
        fails.append(f"dM160={m['dM160']:+.5f}")
    if m["mb_pos"] < 3:
        fails.append(f"mb_pos={m['mb_pos']}/4")
    if m["dH15"] < 0.0:
        fails.append(f"dH15={m['dH15']:+.5f}")
    if m["dQ"] >= -0.00010:
        fails.append(f"dQ={m['dQ']:+.5f}")
    if m["dQl"] >= -0.00040:
        fails.append(f"dQl={m['dQl']:+.5f}")
    if m["dQlf"] >= -0.00020:
        fails.append(f"dQlf={m['dQlf']:+.5f}")
    if m["d108h"] < -0.00020:
        fails.append(f"108h={m['d108h']:+.5f}")
    if m["par"] < 90.0 or m["par"] > 110.0:
        fails.append(f"par={m['par']:.1f}%")
    if m["dcp"] < -0.025:
        fails.append(f"dcp={m['dcp']:+.3f}")
    if abs(m["dfr"]) > 3.5:
        fails.append(f"dfr={m['dfr']:+.2f}%")
    return (len(fails) == 0), fails


def print_corr_matrix(P: dict, keys: list[str], m_v: np.ndarray):
    m100 = np.repeat(m_v >= 100, m_v)
    print("\n=== PAIRWISE PILLAR CORRELATION MATRIX (M>=100 active rows) ===", flush=True)
    hdr = f"{'':20s}" + "".join(f"{k[:9]:>10s}" for k in keys)
    print(hdr, flush=True)
    mats = [P[k][0][m100] for k in keys]
    for i, ki in enumerate(keys):
        row = f"{ki:20s}"
        for j, kj in enumerate(keys):
            a, b = mats[i], mats[j]
            nz = (np.abs(a) > 1e-8) | (np.abs(b) > 1e-8)
            c = float(np.corrcoef(a[nz], b[nz])[0, 1]) if nz.sum() > 100 else 0.0
            row += f"{c:+10.3f}"
        print(row, flush=True)


def fit_qsm_weights(base: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray,
                    deltas: list[np.ndarray], bounds: list[tuple[float, float]], init_w: list[float],
                    late_mask: np.ndarray | None = None, late_w: float = 0.65,
                    l2_reg: float = 1e-4, n_rounds: int = 3) -> list[float]:
    """Fast coordinate descent minimizing Late-Weighted QSM loss (`late_w*Q_late + (1-late_w)*Q_all`)
    on `mask_f` with mild L2 shrinkage toward `init_w` (prevents early-val LIVE bias from zeroing ZVL pillars!)."""
    w = list(init_w)
    cur = base.copy()
    for wi, di in zip(w, deltas):
        if abs(wi) > 1e-12:
            cur = cur + wi * di
    mk_l = (mask_f & late_mask) if (late_mask is not None and (mask_f & late_mask).sum() > 200) else None

    def obj(sc: np.ndarray, wv: list[float]) -> float:
        q_all = float(qsm_loss_np(sc, y, m, mask_f))
        if mk_l is not None and late_w > 0.0:
            q_lat = float(qsm_loss_np(sc, y, m, mk_l))
            q = late_w * q_lat + (1.0 - late_w) * q_all
        else:
            q = q_all
        pen = l2_reg * sum(((wv[i] - init_w[i]) / max(bounds[i][1] - bounds[i][0], 1e-4)) ** 2 for i in range(len(wv)))
        return q + pen

    best_val = obj(cur, w)
    for rnd in range(n_rounds):
        for i in range(len(w)):
            lo, hi = bounds[i]
            if hi <= lo:
                continue
            step = (hi - lo) * (0.20 if rnd == 0 else (0.10 if rnd == 1 else 0.05))
            cands = sorted(set(
                [lo, hi, w[i]]
                + [float(np.clip(w[i] + k * step, lo, hi)) for k in (-2, -1, 1, 2)]
            ))
            base_no_i = cur - w[i] * deltas[i]
            wi_best = w[i]
            for cw in cands:
                w_try = list(w); w_try[i] = cw
                val = obj(base_no_i + cw * deltas[i], w_try)
                if val < best_val - 1e-8:
                    best_val = val
                    wi_best = cw
            w[i] = wi_best
            cur = base_no_i + wi_best * deltas[i]
    return w


def nested_cv_pillar_search(w4: Wave4Workspace, P: dict, keys: list[str],
                            bounds: list[tuple[float, float]], init_w: list[float],
                            extra_cp: float = 0.0, tag: str = "NESTED_OPT", late_w: float = 0.50,
                            run_ctx3: bool = False):
    """STRICT Nested 5-Fold CV + Honest Early->Late FWD optimization of pillar weights (0 val leakage!)."""
    ws = w4.ws
    y_v = ws.y_v.astype(np.float64)
    dvs = [P[k][0] for k in keys]
    dfs = [P[k][1] for k in keys]
    dts = [P[k][2] for k in keys]
    cp_v, cp_t = ws.ls2["cpv"], ws.ls2["cpt"]

    # 1. Honest FWD: fit strictly on ~late_v (using the later half of ~late_v as late_mask!), evaluate on late_v!
    ts_v = np.load(NN / "val/timestamp.npy")
    early_late = (~ws.late_v) & (ts_v >= np.median(ts_v[~ws.late_v]))
    w_fwd = fit_qsm_weights(ws.live_f + extra_cp * cp_v, y_v, ws.m_v, ~ws.late_v, dfs, bounds, init_w, late_mask=early_late, late_w=late_w)
    df_oof = extra_cp * cp_v.copy()
    for wi, d in zip(w_fwd, dfs):
        df_oof += wi * d

    # 2. Strict 5-fold Nested OOF: fold k weights fit ONLY on folds != k (late-weighted to match test regime!)
    dv_oof = extra_cp * cp_v.copy()
    dt_5f = extra_cp * cp_t.copy()
    fold_ws = []
    for k in range(5):
        wk = fit_qsm_weights(ws.live_v + extra_cp * cp_v, y_v, ws.m_v, ws.folds != k, dvs, bounds, init_w, late_mask=ws.late_v, late_w=late_w)
        fold_ws.append(wk)
        rm = np.repeat(ws.folds == k, ws.m_v)
        dk_v = np.zeros_like(ws.live_v)
        for wi, d in zip(wk, dvs):
            dk_v += wi * d
        dv_oof[rm] = extra_cp * cp_v[rm] + dk_v[rm]
        for wi, d in zip(wk, dts):
            dt_5f += (wi / 5.0) * d

    med_w = [float(np.median([fw[i] for fw in fold_ws])) for i in range(len(keys))]
    print(f"\n[{tag}] Nested 5-fold median weights (extra_cp={extra_cp}):", flush=True)
    for k, mw, wf in zip(keys, med_w, w_fwd):
        print(f"    {k:22s}: med_5f={mw:.4f} | fwd_early={wf:.4f}", flush=True)

    # Evaluate STRICT Nested OOF + Median-Weight Clean Spec
    m_nest, _, _, _ = w4.ev.eval_delta(f"{tag} (STRICT NESTED OOF)", dv_oof, df_oof, dt_5f)
    dv_m, df_m, dt_m = w4.combine(P, {k: mw for k, mw in zip(keys, med_w)}, extra_cp=extra_cp)
    m_med, _, _, _ = w4.ev.eval_delta(f"{tag} (MEDIAN WEIGHTS)", dv_m, df_m, dt_m)
    is_lo = all(("M100" in k or "M160" in k or "R60" in k or "M50" in k) for k in keys)
    ok_n, fl_n = check_16_gates(m_nest, is_long_only=is_lo)
    ok_m, fl_m = check_16_gates(m_med, is_long_only=is_lo)
    print(f"    16-GATE NESTED: {'PASS' if ok_n else 'FAIL ' + str(fl_n)}", flush=True)
    print(f"    16-GATE MEDIAN: {'PASS' if ok_m else 'FAIL ' + str(fl_m)}", flush=True)

    gate_res = nested_cv_context_gate(w4, dv_m, df_m, dt_m, is_long_only=is_lo, tag=f"{tag}_CTX3") if run_ctx3 else None
    return dict(
        keys=keys, med_w=dict(zip(keys, med_w)), fwd_w=dict(zip(keys, w_fwd)),
        extra_cp=extra_cp, m_nest=m_nest, m_med=m_med, ctx_gate=gate_res,
    )


def _ctx3_feats(w4: Wave4Workspace):
    """3 pure, zero-leak, 100%-parity context features: standardized log1p(M), log1p(H), log1p(cat_sz)."""
    ws = w4.ws
    h_v = np.load(NN / "val/h.npy").astype(np.float64)
    h_t = np.load(NN / "test/h.npy").astype(np.float64)
    cat_t = np.load(NN / "test/category_id.npy").astype(np.int32)
    fidx_v = np.repeat(np.arange(len(ws.m_v), dtype=np.int64), ws.m_v)
    fidx_t = np.repeat(np.arange(len(ws.m_t), dtype=np.int64), ws.m_t)
    _, inv_v, cnt_v = np.unique(fidx_v * 100000 + ws.vcat.astype(np.int64), return_inverse=True, return_counts=True)
    _, inv_t, cnt_t = np.unique(fidx_t * 100000 + cat_t.astype(np.int64), return_inverse=True, return_counts=True)
    Zv = np.column_stack([
        np.log1p(w4.proj_v.m_row.astype(np.float64)),
        np.log1p(np.repeat(h_v, ws.m_v)),
        np.log1p(cnt_v[inv_v].astype(np.float64)),
    ])
    Zt = np.column_stack([
        np.log1p(w4.proj_t.m_row.astype(np.float64)),
        np.log1p(np.repeat(h_t, ws.m_t)),
        np.log1p(cnt_t[inv_t].astype(np.float64)),
    ])
    mu = Zv.mean(axis=0, keepdims=True)
    sd = np.maximum(Zv.std(axis=0, keepdims=True), 1e-6)
    return (Zv - mu) / sd, (Zt - mu) / sd


def _fit_ctx3(base: np.ndarray, delta: np.ndarray, Z: np.ndarray, y: np.ndarray, m: np.ndarray,
              mask_f: np.ndarray, late_mask: np.ndarray | None = None, late_w: float = 0.65,
              l2: float = 5e-4) -> list[float]:
    a = [0.0, 0.0, 0.0]
    mk_l = (mask_f & late_mask) if (late_mask is not None and (mask_f & late_mask).sum() > 200) else None

    def obj(av: list[float]) -> float:
        g = np.exp(np.clip(av[0] * Z[:, 0] + av[1] * Z[:, 1] + av[2] * Z[:, 2], -0.45, 0.45))
        sc = base + delta * g
        q = float(qsm_loss_np(sc, y, m, mask_f))
        if mk_l is not None and late_w > 0.0:
            q = late_w * float(qsm_loss_np(sc, y, m, mk_l)) + (1.0 - late_w) * q
        return q + l2 * (av[0] ** 2 + av[1] ** 2 + av[2] ** 2)

    best = obj(a)
    for step in (0.12, 0.06, 0.03):
        for j in range(3):
            for sgn in (-1.0, 1.0):
                cand = list(a); cand[j] = float(np.clip(a[j] + sgn * step, -0.35, 0.35))
                val = obj(cand)
                if val < best - 1e-8:
                    best = val; a = cand
    return a


def nested_cv_context_gate(w4: Wave4Workspace, dv: np.ndarray, df: np.ndarray, dt: np.ndarray,
                           is_long_only: bool = False, tag: str = "CTX3"):
    ws = w4.ws
    y_v = ws.y_v.astype(np.float64)
    Zv, Zt = _ctx3_feats(w4)
    ts_v = np.load(NN / "val/timestamp.npy")
    early_late = (~ws.late_v) & (ts_v >= np.median(ts_v[~ws.late_v]))
    af = _fit_ctx3(ws.live_f, df, Zv, y_v, ws.m_v, ~ws.late_v, late_mask=early_late, late_w=0.65)
    df_g = df * np.exp(np.clip(af[0] * Zv[:, 0] + af[1] * Zv[:, 1] + af[2] * Zv[:, 2], -0.45, 0.45))

    dv_g = np.zeros_like(dv)
    fold_as = []
    for k in range(5):
        ak = _fit_ctx3(ws.live_v, dv, Zv, y_v, ws.m_v, ws.folds != k, late_mask=ws.late_v, late_w=0.65)
        fold_as.append(ak)
        rm = np.repeat(ws.folds == k, ws.m_v)
        gk = np.exp(np.clip(ak[0] * Zv[rm, 0] + ak[1] * Zv[rm, 1] + ak[2] * Zv[rm, 2], -0.45, 0.45))
        dv_g[rm] = dv[rm] * gk
    med_a = [float(np.median([fa[j] for fa in fold_as])) for j in range(3)]
    dt_g = dt * np.exp(np.clip(med_a[0] * Zt[:, 0] + med_a[1] * Zt[:, 1] + med_a[2] * Zt[:, 2], -0.45, 0.45))
    print(f"    [{tag}] med_a=(logM={med_a[0]:+.3f}, logH={med_a[1]:+.3f}, logC={med_a[2]:+.3f}) | fwd_a=({af[0]:+.3f},{af[1]:+.3f},{af[2]:+.3f})", flush=True)
    m_g, _, _, _ = w4.ev.eval_delta(f"{tag} (STRICT NESTED GATE)", dv_g, df_g, dt_g)
    ok_g, fl_g = check_16_gates(m_g, is_long_only=is_long_only)
    print(f"    16-GATE CTX3: {'PASS' if ok_g else 'FAIL ' + str(fl_g)}", flush=True)
    return dict(med_a=med_a, fwd_a=af, m_gate=m_g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("full", "long", "both"), default="both")
    ap.add_argument("--use-r60", action="store_true", help="Use smooth M60..160 ramp for GodKD/RawHist instead of M100 step")
    ap.add_argument("--use-wcat-orth", action="store_true", help="Use WCAT (feed, cat) LIVE-orth for ZVL GodKD/RawHist (allows fresh vs warm pure-content!)")
    ap.add_argument("--zvl-suf", type=str, default=None, choices=("ORTH_M100", "ORTH_M50", "WCAT_ORTH_M100", "WCAT_ORTH_M50", "ORTH_R60"),
                    help="Explicit ZVL projection suffix (overrides --use-wcat-orth / --use-r60)")
    ap.add_argument("--late-w", type=float, default=0.50, help="Weight on late QSM in coordinate search (0.50 balances dQ and dQl)")
    ap.add_argument("--cp-protect-m100", action="store_true", help="Zero pure-content deltas on |cp|>1e-5 for M>=100 cp-blind pillars (protects Counter-Physics & 108h!)")
    ap.add_argument("--test-ctx3", action="store_true", help="Also evaluate rejected CTX3 gate")
    ap.add_argument("--save-json", type=str, default=None)
    a = ap.parse_args()

    t0 = time.time()
    w4 = Wave4Workspace()
    P = w4.build_pillars(cp_protect_m100=a.cp_protect_m100)
    all_keys = list(P.keys())
    print(f"\n[Wave-4 Optimizer] cp_protect_m100={a.cp_protect_m100} | Available Pillars ({len(all_keys)}): {all_keys}", flush=True)
    print_corr_matrix(P, all_keys, w4.ws.m_v)

    # Standalone audit of EVERY pillar
    print("\n=== STANDALONE AUDIT OF ALL AVAILABLE WAVE-4 PILLARS ===", flush=True)
    for k in all_keys:
        dv, df, dt = P[k]
        w = 0.030 if ("ORTH" in k or "ZVL3" in k or "GEO4" in k) else (0.20 if k == "M4_TX" else 0.70)
        w4.ev.eval_delta(f"{k:24s} (w={w:.3f})", w * dv, w * df, w * dt)

    suf = a.zvl_suf if a.zvl_suf else ("WCAT_ORTH_M100" if a.use_wcat_orth else ("ORTH_R60" if a.use_r60 else "ORTH_M100"))
    out_summary = {}

    if a.mode in ("long", "both"):
        long_spec = [
            (f"RH128K_D128_{suf}", (0.0, 0.06), 0.020),
            (f"RH128K_D160_{suf}", (0.0, 0.06), 0.020),
            (f"RH128K_DCN_{suf}", (0.0, 0.06), 0.020),
            (f"RH128K_DCN_C100_{suf}", (0.0, 0.06), 0.020),
            ("FT_RH128K_M100", (0.0, 1.00), 0.50),
            ("FT_RH160_M100", (0.0, 1.00), 0.50),
            ("FT_RHDCN_M100", (0.0, 1.00), 0.50),
            ("FT_RHDCN_C100_M100", (0.0, 1.00), 0.50),
            (f"CLICK100_292K_{suf}", (0.0, 0.06), 0.025),
            (f"CLICK100_292K_F3_{suf}", (0.0, 0.06), 0.022),
            (f"CLICK100_100K_{suf}", (0.0, 0.06), 0.022),
            (f"CLICK100_60K_{suf}", (0.0, 0.06), 0.020),
            (f"CLICK100_40K_{suf}", (0.0, 0.06), 0.018),
            (f"GODKD60K_ENS8_{suf}", (0.0, 0.06), 0.025),
            (f"GODKD60K_CLICK80_{suf}", (0.0, 0.06), 0.020),
            (f"GODKD60K_V2_{suf}", (0.0, 0.06), 0.020),
            (f"GODKD40K_ENS11_{suf}", (0.0, 0.06), 0.020),
            (f"GODKD40K_CLICK80_{suf}", (0.0, 0.06), 0.020),
            (f"GODKD40K_ENS7_{suf}", (0.0, 0.06), 0.020),
            (f"GODKD40K_ENS4_{suf}", (0.0, 0.06), 0.020),
            (f"CB_GODKD40K_D6_{suf}", (0.0, 0.05), 0.015),
            ("M5D_TX_M100", (0.0, 1.00), 0.55),
            ("M5D_TX_M50", (0.0, 1.00), 0.55),
            ("M5C_TX_M100", (0.0, 1.00), 0.55),
            ("M5C_MLP_M100", (0.0, 0.80), 0.20),
            ("V17_ZL_M50", (0.0, 1.00), 0.55),
            ("V17_ZL_M100", (0.0, 1.00), 0.50),
            ("V16_ZL_M100", (0.0, 1.00), 0.50),
            ("V15B_M100", (0.0, 0.80), 0.35),
            ("PC10_M100", (0.0, 0.90), 0.50),
            ("ZVL3_M100", (0.0, 0.030), 0.014),
            ("GEO4_M160", (0.0, 0.020), 0.008),
        ]
        # Avoid duplicating super-ensembles with their subsets
        if f"CLICK100_292K_{suf}" in P:
            long_spec = [x for x in long_spec if x[0] != f"CLICK100_292K_F3_{suf}"]
        if f"CLICK100_100K_{suf}" in P:
            long_spec = [x for x in long_spec if x[0] not in (f"CLICK100_60K_{suf}", f"CLICK100_40K_{suf}")]
        if f"GODKD60K_ENS8_{suf}" in P:
            long_spec = [x for x in long_spec if x[0] != f"GODKD60K_V2_{suf}"]
        if f"GODKD40K_ENS11_{suf}" in P:
            long_spec = [x for x in long_spec if x[0] not in (f"GODKD40K_ENS7_{suf}", f"GODKD40K_ENS4_{suf}", f"CB_GODKD40K_D6_{suf}")]
        elif f"GODKD40K_ENS7_{suf}" in P:
            long_spec = [x for x in long_spec if x[0] not in (f"GODKD40K_ENS4_{suf}", f"CB_GODKD40K_D6_{suf}")]
        sel = [x for x in long_spec if x[0] in P]
        out_summary["long"] = nested_cv_pillar_search(
            w4, P, [x[0] for x in sel], [x[1] for x in sel], [x[2] for x in sel],
            extra_cp=0.0, tag=f"OMEGA_LONG_{suf}", late_w=a.late_w, run_ctx3=a.test_ctx3,
        )

    if a.mode in ("full", "both"):
        full_spec = [
            ("M4_TX", (0.0, 0.20), 0.18),
            ("M5_SC", (0.0, 0.85), 0.50),
            ("M5D_TX_M100", (0.0, 0.95), 0.50),
            ("M5D_TX_M50", (0.0, 0.95), 0.50),
            ("M5C_TX_M100", (0.0, 0.90), 0.45),
            ("M5C_MLP_M100", (0.0, 0.70), 0.15),
            ("M5C_TX_ALL", (0.0, 0.90), 0.45),
            (f"RH128K_D128_{suf}", (0.0, 0.05), 0.018),
            (f"RH128K_D160_{suf}", (0.0, 0.05), 0.018),
            (f"RH128K_DCN_{suf}", (0.0, 0.05), 0.018),
            (f"RH128K_DCN_C100_{suf}", (0.0, 0.05), 0.018),
            ("FT_RH128K_M100", (0.0, 1.00), 0.55),
            ("FT_RH128K_ALL", (0.0, 1.00), 0.55),
            ("FT_RH160_M100", (0.0, 1.00), 0.55),
            ("FT_RH160_ALL", (0.0, 1.00), 0.55),
            ("FT_RHDCN_M100", (0.0, 1.00), 0.55),
            ("FT_RHDCN_ALL", (0.0, 1.00), 0.55),
            ("FT_RHDCN_C100_M100", (0.0, 1.00), 0.55),
            ("FT_RHDCN_C100_ALL", (0.0, 1.00), 0.55),
            (f"CLICK100_292K_{suf}", (0.0, 0.05), 0.022),
            (f"CLICK100_292K_F3_{suf}", (0.0, 0.05), 0.020),
            (f"CLICK100_100K_{suf}", (0.0, 0.05), 0.020),
            (f"CLICK100_60K_{suf}", (0.0, 0.05), 0.018),
            (f"CLICK100_40K_{suf}", (0.0, 0.05), 0.016),
            (f"GODKD60K_ENS8_{suf}", (0.0, 0.05), 0.022),
            (f"GODKD60K_CLICK80_{suf}", (0.0, 0.05), 0.018),
            (f"GODKD60K_V2_{suf}", (0.0, 0.05), 0.018),
            (f"GODKD40K_ENS11_{suf}", (0.0, 0.05), 0.018),
            (f"GODKD40K_CLICK80_{suf}", (0.0, 0.05), 0.018),
            (f"GODKD40K_ENS7_{suf}", (0.0, 0.05), 0.018),
            (f"GODKD40K_ENS4_{suf}", (0.0, 0.05), 0.018),
            (f"CB_GODKD40K_D6_{suf}", (0.0, 0.04), 0.012),
            ("V17_ZL_ALL", (0.0, 1.00), 0.60),
            ("V17_ZL_M50", (0.0, 1.00), 0.55),
            ("V16_ZL_ALL", (0.0, 1.00), 0.55),
            ("V16_ZL_M100", (0.0, 0.85), 0.40),
            ("ALL2_SC", (0.0, 0.90), 0.55),
            ("V15_ALL", (0.0, 0.90), 0.45),
            ("PC10_M100", (0.0, 0.80), 0.40),
            ("ZVL3_M100", (0.0, 0.025), 0.012),
            ("GEO4_M160", (0.0, 0.015), 0.006),
        ]
        if f"CLICK100_292K_{suf}" in P:
            full_spec = [x for x in full_spec if x[0] != f"CLICK100_292K_F3_{suf}"]
        if f"CLICK100_100K_{suf}" in P:
            full_spec = [x for x in full_spec if x[0] not in (f"CLICK100_60K_{suf}", f"CLICK100_40K_{suf}")]
        if f"GODKD60K_ENS8_{suf}" in P:
            full_spec = [x for x in full_spec if x[0] != f"GODKD60K_V2_{suf}"]
        if f"GODKD40K_ENS11_{suf}" in P:
            full_spec = [x for x in full_spec if x[0] not in (f"GODKD40K_ENS7_{suf}", f"GODKD40K_ENS4_{suf}", f"CB_GODKD40K_D6_{suf}")]
        elif f"GODKD40K_ENS7_{suf}" in P:
            full_spec = [x for x in full_spec if x[0] not in (f"GODKD40K_ENS4_{suf}", f"CB_GODKD40K_D6_{suf}")]
        sel = [x for x in full_spec if x[0] in P]
        out_summary["full"] = nested_cv_pillar_search(
            w4, P, [x[0] for x in sel], [x[1] for x in sel], [x[2] for x in sel],
            extra_cp=0.004, tag=f"OMEGA_FULL_{suf}", late_w=a.late_w, run_ctx3=a.test_ctx3,
        )

    if a.save_json:
        p = Path(a.save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out_summary, indent=2, default=float))
        print(f"  Saved optimization summary -> {p}", flush=True)

    print(f"\n[Wave-4 Optimizer DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
