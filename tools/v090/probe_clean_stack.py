#!/usr/bin/env python3
"""v090 Track D.1: Clean Cross-Fitted Simple Linear-QSM & Ridge Stack Challenger.

Fits strictly 5-fold user-grouped OOF (val_folds42.npy, excluding hit_feeds in fit)
over ~25 top diverse components (train-only S1 + fold42-OOF FT_reg + residuals + CP + live + LUPI + BLG24).
Evaluates apples-to-apples against LIVE Stage-2 OOF (runs/v090/repro/val_v090_repro_solo.npy).
Accepts as candidate ONLY if OOF >= +0.0008 ALL over LIVE Stage-2 OOF AND positive LATE.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
V45 = Path("/data/avito_v045")
SCRATCH = ROOT / "scratch/gpu_v060"
SCR = SCRATCH / "outputs"
OUT80 = ROOT / "scratch/v080"
GPU_OUT = OUT80 / "gpu_outputs"
REPRO = ROOT / "runs/v090/repro"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc
from tools.plateau_lib import offsets, paired


def feed_z_vec(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    co = offsets(m)
    st = co[:-1]
    mu = np.repeat(np.add.reduceat(x, st) / m, m)
    xc = x - mu
    var = np.repeat(np.add.reduceat(xc * xc, st) / np.maximum(m, 1), m)
    sd = np.sqrt(var)
    return np.where(sd > 1e-6, xc / np.maximum(sd, 1e-6), 0.0)


def fit_qsm_linear(
    X: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray,
    reg_l2: float, nonneg: bool = False, offset: np.ndarray | None = None,
) -> np.ndarray:
    co = offsets(m)
    pos_f = np.add.reduceat(y, co[:-1])
    keep_f = mask_f & (pos_f > 0)
    keep_r = np.repeat(keep_f, m)
    Xk = np.ascontiguousarray(X[keep_r], dtype=np.float64)
    yk = y[keep_r].astype(np.float64)
    mk = m[keep_f]
    st_k = offsets(mk)[:-1]
    pf_k = np.add.reduceat(yk, st_k)
    yw = yk / np.repeat(pf_k, mk)
    n_f = float(len(mk))
    off_k = offset[keep_r].astype(np.float64) if offset is not None else None
    d = Xk.shape[1]
    w0 = np.full(d, 1.0 / d, dtype=np.float64)

    def fun_grad(w: np.ndarray):
        s = Xk @ w
        if off_k is not None:
            s = s + off_k
        mx = np.repeat(np.maximum.reduceat(s, st_k), mk)
        ex = np.exp(s - mx)
        se = np.add.reduceat(ex, st_k)
        p = ex / np.repeat(se, mk)
        loss = (np.sum(np.log(se) + mx[st_k]) - np.dot(yw, s)) / n_f + 0.5 * reg_l2 * float(np.dot(w, w)) / n_f
        grad = (Xk.T @ (p - yw)) / n_f + (reg_l2 / n_f) * w
        return float(loss), grad

    bounds = [(0.0, None)] * d if nonneg else None
    res = minimize(fun_grad, w0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 250, "ftol": 1e-10})
    return res.x


def fit_ridge_soft_ndcg(X: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray, reg_l2: float) -> np.ndarray:
    co = offsets(m)
    st = co[:-1]
    pos_f = np.add.reduceat(y, st)
    # exact 1/IDCG(K) soft target per feed
    max_k = int(pos_f.max()) + 1
    idcg = np.zeros(max_k + 1, dtype=np.float64)
    acc = 0.0
    for k in range(1, max_k + 1):
        acc += 1.0 / np.log2(k + 1.0)
        idcg[k] = acc
    inv_idcg_f = np.where(pos_f > 0, 1.0 / idcg[np.clip(pos_f.astype(int), 0, max_k)], 0.0)
    tgt = y * np.repeat(inv_idcg_f, m)
    # Center target per feed
    tgt = fc(tgt, m)
    keep_r = np.repeat(mask_f & (pos_f > 0), m)
    Xk = X[keep_r]
    tk = tgt[keep_r]
    A = Xk.T @ Xk + reg_l2 * np.eye(Xk.shape[1])
    b = Xk.T @ tk
    return np.linalg.solve(A, b)


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    co_v = offsets(m_v)
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0
    folds42 = np.load(OUT80 / "stage2_anchors/val_folds42.npy")
    hit_feed = np.add.reduceat(A["hits_v"].astype(np.float64), co_v[:-1]) > 0.5
    neg_v_pen = -3.0 * A["neg_v"].astype(np.float64)

    # Reference baselines
    live_s2_v = np.load(REPRO / "val_v090_repro_solo.npy").astype(np.float64)
    live_g3_v = np.load(REPRO / "val_v090_repro_g3.npy").astype(np.float64)
    nd_s2 = ndcg_by_group(y_v, live_s2_v, m_v, (None,))["ndcg"]
    nd_g3 = ndcg_by_group(y_v, live_g3_v, m_v, (None,))["ndcg"]
    q_s2 = float(qsm_loss_np(live_s2_v, y_v, m_v, all_v))
    ql_s2 = float(qsm_loss_np(live_s2_v, y_v, m_v, late_v))
    print(f"[REF] LIVE S2 OOF : ALL={nd_s2.mean():.5f} LATE={nd_s2[late_v].mean():.5f} Q={q_s2:.5f} Ql={ql_s2:.5f}", flush=True)
    print(f"[REF] LIVE G3 Full: ALL={nd_g3.mean():.5f} LATE={nd_g3[late_v].mean():.5f} Q={qsm_loss_np(live_g3_v,y_v,m_v,all_v):.5f} Ql={qsm_loss_np(live_g3_v,y_v,m_v,late_v):.5f}", flush=True)

    # Top ~25 genuinely diverse components (train-only S1 + fold42-OOF FT + non-S1 pillars)
    s1_specs = [
        # Top train-only zero-val-label neural models
        ("MT20_tr",        V45 / "MT20_full_g16_v2_d256_3L_g6_s982/val_scores_qsm.npy"),
        ("NI2_E60_tr",     SCR / "ni2_full_g4_e60/val_scores_qsm.npy"),
        ("MT5_tr",         V45 / "MT5_full_g16_knots_g2_s955/val_scores_qsm.npy"),
        ("MT26_CleanKD",   GPU_OUT / "mt26_d384_6l_cleankd_full/val_scores_qsm.npy"),
        ("NI2_512_tr",     GPU_OUT / "ni2_v512_full/val_scores_qsm.npy"),
        ("MT22_pop",       V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_scores_qsm.npy"),
        ("MT10_pop",       V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/val_scores_qsm.npy"),
        ("NI2_POP_tr",     SCR / "gen9_ni2_poplight/val_scores_qsm.npy"),
        ("DCN_E60_tr",     SCR / "dcn_v2_g4_e60/val_scores_qsm.npy"),
        ("SLATE_E52_tr",   SCR / "slatepair_v2_g4_e52/val_scores_qsm.npy"),
        ("SIM_E34_tr",     SCR / "sim_qsm_g4_e34/val_scores_qsm.npy"),
        # Non-neural / TabM Stage-1
        ("S1_TabM420_KD",  OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_KD_ens2.npy"),
        ("S1_LGB_KD420",   OUT80 / "s1_trees_kd_420/val_S1_LGB_KD420_Full.npy"),
        ("S1_XGB_KD420",   OUT80 / "s1_trees_kd_420/val_S1_XGB_KD420_Full.npy"),
        ("S1_CB_KD420",    OUT80 / "s1_trees_kd_420/val_S1_CB_KD420_Full.npy"),
        # Top fold42-OOF FT_reg flagships
        ("G6_NI2_E60",     GPU_OUT / "ftreg_gold6/ftreg_gold6_ni2_e60/val_ft_scores.npy"),
        ("G6_NI2_POP",     GPU_OUT / "ftreg_gold6/ftreg_gold6_ni2_pop/val_ft_scores.npy"),
        ("G6_NI2_512_F",   GPU_OUT / "ftreg_gold6/ftreg_gold6_ni2_v512_full/val_ft_scores.npy"),
        ("G6_NI2_512_P",   GPU_OUT / "ftreg_gold6/ftreg_gold6_ni2_v512_pop/val_ft_scores.npy"),
        ("G6_DCN_E60",     GPU_OUT / "ftreg_gold6/ftreg_gold6_dcn_e60/val_ft_scores.npy"),
        ("G6_SLATE_E52",   GPU_OUT / "ftreg_gold6/ftreg_gold6_slate_e52/val_ft_scores.npy"),
        ("G6_MT18",        GPU_OUT / "ftreg_gold6/ftreg_gold6_mt18/val_ft_scores.npy"),
        ("NI4_FTreg",      V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_ft_scores.npy"),
        # LUPI4
        ("LUPI4_NI2_512",  GPU_OUT / "lupi4_ni2_v512_full/val_scores.npy"),
        ("LUPI4_NI2_E60",  GPU_OUT / "lupi4_ni2_e60/val_scores.npy"),
    ]

    # Non-S1 pillars already in stage2_anchors / ctx
    cp_v = np.load(REPRO / "val_v090_repro_cp.npy").astype(np.float64)
    rv0_v = ctx["rv0"][0].astype(np.float64)
    live_v = (0.45 * ctx["live"]["LG_ENS3"][0] + 0.35 * ctx["live"]["SLG_all"][0]).astype(np.float64)
    blg_dir = SCR / "blg_v060/models"
    has_v_m = A["has_v"] > 0.5
    blgq_v = np.where(~has_v_m, fc(0.5 * (np.load(blg_dir / "val_BLG24_LGB_QSM.npy") + np.load(blg_dir / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)

    names = []
    cols_fz = []   # per-feed z-scored
    cols_gs = []   # feed-centered / global std
    for nm, p in s1_specs:
        if not p.exists():
            print(f"  [SKIP] {nm}: {p}")
            continue
        v = np.load(p).astype(np.float64)
        vc = fc(v, m_v)
        names.append(nm)
        cols_fz.append(feed_z_vec(v, m_v))
        cols_gs.append(vc / max(float(vc.std()), 1e-8))

    for nm, v in [("RV0", rv0_v), ("CP_gen11", cp_v), ("LIVE_graph", live_v), ("BLG24_nh", blgq_v)]:
        vc = fc(v, m_v)
        names.append(nm)
        # Note: sparse pillars (CP, BLG24) get both global-std in cols_gs and feed-z in cols_fz
        cols_fz.append(feed_z_vec(vc, m_v))
        cols_gs.append(vc / max(float(vc.std()), 1e-8))

    X_fz = np.column_stack(cols_fz)
    X_gs = np.column_stack(cols_gs)
    # Hybrid scaling: per-feed z-score for dense Stage-1, global-std for sparse pillars (RV/CP/LIVE/BLG)
    X_hyb = np.column_stack(cols_fz[:-4] + cols_gs[-4:])
    print(f"[DATA] Loaded {len(names)} components ({len(names)-4} S1 + 4 pillars) in {time.time()-t0:.1f}s", flush=True)

    results = []
    configs = [
        ("fz_qsm_l2_100",     X_fz,  "qsm",   100.0, False),
        ("fz_qsm_l2_500",     X_fz,  "qsm",   500.0, False),
        ("fz_qsm_nn_100",     X_fz,  "qsm",   100.0, True),
        ("fz_qsm_nn_500",     X_fz,  "qsm",   500.0, True),
        ("hyb_qsm_l2_100",    X_hyb, "qsm",   100.0, False),
        ("hyb_qsm_nn_100",    X_hyb, "qsm",   100.0, True),
        ("hyb_qsm_nn_500",    X_hyb, "qsm",   500.0, True),
        ("gs_qsm_l2_100",     X_gs,  "qsm",   100.0, False),
        ("gs_qsm_nn_100",     X_gs,  "qsm",   100.0, True),
        ("gs_qsm_nn_500",     X_gs,  "qsm",   500.0, True),
        ("hyb_ridge_1e4",     X_hyb, "ridge", 1e4,   False),
        ("hyb_ridge_1e5",     X_hyb, "ridge", 1e5,   False),
        ("gs_ridge_1e5",      X_gs,  "ridge", 1e5,   False),
    ]

    print("\n=== 5-FOLD USER-GROUPED (folds42) OOF RESULTS vs LIVE STAGE-2 OOF ===", flush=True)
    for tag, X, mode, reg, nn in configs:
        oof = np.zeros(len(y_v), dtype=np.float64)
        ws = []
        for k in range(5):
            tr_m = (folds42 != k) & (~hit_feed)
            if mode == "qsm":
                wk = fit_qsm_linear(X, y_v, m_v, tr_m, reg_l2=reg, nonneg=nn, offset=neg_v_pen)
            else:
                wk = fit_ridge_soft_ndcg(X, y_v, m_v, tr_m, reg_l2=reg)
            ws.append(wk)
            pk = X @ wk
            for f in np.flatnonzero(folds42 == k):
                oof[co_v[f]:co_v[f + 1]] = pk[co_v[f]:co_v[f + 1]]
        oof = fc(oof, m_v)
        nd = ndcg_by_group(y_v, oof, m_v, (None,))["ndcg"]
        d_all, se_all = paired(nd - nd_s2, cl)
        d_late, se_late = paired((nd - nd_s2)[late_v], cl[late_v])
        qa = float(qsm_loss_np(oof, y_v, m_v, all_v))
        ql = float(qsm_loss_np(oof, y_v, m_v, late_v))
        w_mu = np.mean(ws, axis=0)
        top5 = ", ".join(f"{names[i]}:{w_mu[i]:.3f}" for i in np.argsort(-np.abs(w_mu))[:5])
        verdict = "PASS_CAND" if (d_all >= 0.0008 and d_late > 0.0) else "KILL"
        print(
            f"  {tag:18s} | ALL={nd.mean():.5f} ({d_all:+.5f}±{se_all:.5f}) LATE={nd[late_v].mean():.5f} ({d_late:+.5f}±{se_late:.5f}) "
            f"| Q={qa:.5f} ({qa-q_s2:+.5f}) Ql={ql:.5f} ({ql-ql_s2:+.5f}) | {verdict:9s} | {top5}",
            flush=True,
        )
        results.append(dict(tag=tag, ALL=float(nd.mean()), dALL=float(d_all), seALL=float(se_all),
                            LATE=float(nd[late_v].mean()), dLATE=float(d_late), Q=qa, Ql=ql, verdict=verdict))

    out_p = ROOT / "runs/v090/probe_clean_stack.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\n[DONE in {time.time()-t0:.1f}s] Saved {out_p}", flush=True)


if __name__ == "__main__":
    main()
