#!/usr/bin/env python3
"""Low-RAM A/B Audit: X-defined Test-Distribution Importance Weighting on Stage-1 Simplex Stacking!

Hypothesis (from Forensic Audit):
  - Fresh rate & slate size drift monotonically forward in time:
      val EARLY: fresh=40.4%, m=96.4 -> val LATE: fresh=46.7%, m=99.1 -> TEST: fresh=53.2%, m=101.6
  - Every old-teacher model DECAYS forward in time (LATE - EARLY = -0.0013 to -0.0028).
  - Every 100% Pure Scroll-MLE v2 model RISES forward in time (LATE - EARLY = +0.0015 to +0.0030).
  - Uniform val stacking (72% early) systematically under-weights Pure Scroll-MLE v2 models.

Method (100% ZERO val/test labels!):
  - Fit a regularized logistic density-ratio classifier p(TEST | X_feed) / p(TRAIN_VAL | X_feed)
    using ONLY observable feed-level covariates X_feed = [fresh_frac, log1p(m), log1p(h), has_cp_frac, h==0].
  - Clip weights to [1/cap, cap], raise to power gamma in {0.0, 0.5, 1.0, 1.5}, normalize mean=1.0.
  - Evaluate STRICTLY on chronological EARLY -> LATE (FWD) AND 5-fold OOF (ALL, EARLY, LATE, Q, Ql, Qlf, XCOLD, dfr)!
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
V45 = Path("/data/avito_v045")
SCRATCH = ROOT / "scratch/gpu_v060"
SCR = SCRATCH / "outputs"
ASSETS = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc
from tools.v070.build_v070_clean_stage2_anchors import make_exact_fold42


def build_feed_covariates(m: np.ndarray, h: np.ndarray, fr_row: np.ndarray, has_row: np.ndarray) -> np.ndarray:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)][:-1]
    fr_f = np.add.reduceat(fr_row.astype(np.float64), co) / np.maximum(m, 1)
    has_f = np.add.reduceat(has_row.astype(np.float64), co) / np.maximum(m, 1)
    return np.column_stack([
        fr_f,
        np.log1p(m.astype(np.float64)),
        np.log1p(h.astype(np.float64)),
        has_f,
        (h == 0).astype(np.float64),
    ])


def fit_density_ratio(X_src: np.ndarray, X_tgt: np.ndarray, l2: float = 10.0) -> np.ndarray:
    """Fit logistic p(tgt|x)/p(src|x) * (N_src/N_tgt) using only observable feed covariates."""
    mu = np.vstack([X_src, X_tgt]).mean(axis=0)
    sd = np.maximum(np.vstack([X_src, X_tgt]).std(axis=0), 1e-6)
    Xs = (X_src - mu) / sd
    Xt = (X_tgt - mu) / sd
    X = np.vstack([Xs, Xt])
    y = np.concatenate([np.zeros(len(Xs)), np.ones(len(Xt))])
    # Balance classes so intercept ~ 0
    w_cls = np.where(y > 0.5, 0.5 / len(Xt), 0.5 / len(Xs))
    Xa = np.column_stack([X, np.ones(len(X))])

    def fg(theta):
        z = np.clip(Xa @ theta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        loss = np.sum(w_cls * (np.logaddexp(0.0, z) - y * z)) + 0.5 * l2 * np.dot(theta[:-1], theta[:-1]) / len(X)
        g = Xa.T @ (w_cls * (p - y))
        g[:-1] += l2 * theta[:-1] / len(X)
        return loss, g

    res = minimize(fg, np.zeros(Xa.shape[1]), jac=True, method="L-BFGS-B")
    th = res.x
    log_r = np.clip(np.column_stack([Xs, np.ones(len(Xs))]) @ th, -3.0, 3.0)
    return np.exp(log_r)


def fit_weighted_simplex_qsm(
    S: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray,
    w_feed_all: np.ndarray, w_prior: np.ndarray, is_pop: np.ndarray, pop_tgt: float,
    reg_l2: float = 220.0, offset: np.ndarray | None = None,
) -> np.ndarray:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    fids = np.flatnonzero(mask_f)
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    mf = m[fids]
    Sf = S[rows].astype(np.float64)
    yf = y[rows].astype(np.float64)
    off = np.zeros(len(rows), dtype=np.float64) if offset is None else offset[rows].astype(np.float64)
    st = np.r_[0, np.cumsum(mf, dtype=np.int64)][:-1]
    K = np.add.reduceat(yf, st)
    ok = K > 0
    wf = np.where(ok, w_feed_all[fids], 0.0)
    # Normalize sum(wf) to count(ok) so regularization strength is invariant to weighting!
    wf *= ok.sum() / max(wf.sum(), 1e-8)
    wf_r = np.repeat(wf, mf)
    y_w = np.where(np.repeat(ok, mf), wf_r * yf / np.maximum(np.repeat(K, mf), 1.0), 0.0)
    w0 = w_prior.astype(np.float64)
    pop_mask = is_pop.astype(np.float64)

    def lg(w):
        s = off + Sf @ w
        mx = np.repeat(np.maximum.reduceat(s, st), mf)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mf)
        p = ex / np.maximum(sm, 1e-12)
        lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
        diff = w - w0
        wsum = max(w.sum(), 1e-8)
        ps = np.dot(w, pop_mask) / wsum
        dp = ps - pop_tgt
        loss = (np.sum(wf * lse) - np.sum(y_w * s)) + 0.5 * reg_l2 * np.dot(diff, diff) + 8000.0 * dp * dp
        grad = Sf.T @ (wf_r * p - y_w) + reg_l2 * diff + 16000.0 * dp * (pop_mask - ps) / wsum
        return loss, grad

    bounds = [(0.0, None)] * Sf.shape[1]
    return minimize(lg, w0.copy(), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 140}).x


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A = ctx["A"]
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    fr_t = (np.load(NN / "test/st_ic.npy") == 0)
    uid_v = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    folds42 = make_exact_fold42(uid_v, fid_v, 5)
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0
    late_row_mask = np.repeat(late_v, m_v)

    Xv_cov = build_feed_covariates(m_v, h_v, fr_v, A["has_v"] > 0.5)
    Xt_cov = build_feed_covariates(m_t, h_t, fr_t, A["has_t"] > 0.5)
    print(f"[COVARIATES] EARLY fresh={Xv_cov[early_v,0].mean():.4f} m={m_v[early_v].mean():.1f} | "
          f"LATE fresh={Xv_cov[late_v,0].mean():.4f} m={m_v[late_v].mean():.1f} | "
          f"TEST fresh={Xt_cov[:,0].mean():.4f} m={m_t.mean():.1f}", flush=True)

    # Fit density ratios: (A) val->test (for 5-fold), (B) early->test (for FWD), (C) early->late (oracle-free X-only!)
    r_v2t = fit_density_ratio(Xv_cov, Xt_cov)
    r_e2t = np.ones(len(m_v), dtype=np.float64)
    r_e2t[early_v] = fit_density_ratio(Xv_cov[early_v], Xt_cov)
    r_e2l = np.ones(len(m_v), dtype=np.float64)
    r_e2l[early_v] = fit_density_ratio(Xv_cov[early_v], Xv_cov[late_v])
    print(f"[DENSITY RATIO v->t] p10={np.quantile(r_v2t,0.1):.2f} med={np.median(r_v2t):.2f} p90={np.quantile(r_v2t,0.9):.2f} | "
          f"mean(early)={r_v2t[early_v].mean():.3f} mean(late)={r_v2t[late_v].mean():.3f}", flush=True)

    # Load Stage-1 catalog (same exact clean models as build_v080_gen12_anchors.py!)
    GPU_OUT = OUT80 / "gpu_outputs"
    COLAB_OUT = OUT80 / "colab_outputs"
    def _ft(d: Path):
        tp = (d / "test_ft_fullval_scores.npy") if (d / "test_ft_fullval_scores.npy").exists() else (d / "test_ft_scores.npy")
        return (d / "val_ft_scores.npy", d / "val_fwd_scores.npy", tp)
    def _g6(nm: str):
        gd = GPU_OUT / f"ftreg_gold6/ftreg_gold6_{nm}"
        cd = OUT80 / f"ftreg_gold6_{nm}"
        return _ft(gd if (gd / "val_ft_scores.npy").exists() else cd)

    catalog = [
        ("G8_MT24_QSM",      False, 0.145, *_ft(COLAB_OUT / "ftreg_gold8_mt24_qsm")),
        ("G8_MT24_LUPI4",    False, 0.110, *_ft(COLAB_OUT / "ftreg_gold8_mt24_lupi4")),
        ("G8_MT24_SWA",      False, 0.090, *_ft(COLAB_OUT / "ftreg_gold8_mt24_swa")),
        ("G8_GEN9_NI2_FULL", False, 0.095, *_ft(COLAB_OUT / "ftreg_gold8_gen9_ni2_full")),
        ("MT24_QSM_tr",      False, 0.085, GPU_OUT / "mt24_d320_full_g16_purescroll/val_scores_qsm.npy", None, GPU_OUT / "mt24_d320_full_g16_purescroll/test_scores_qsm.npy"),
        ("MT24_SWA_tr",      False, 0.045, GPU_OUT / "mt24_d320_full_g16_purescroll/val_scores_swa.npy", None, GPU_OUT / "mt24_d320_full_g16_purescroll/test_scores_swa.npy"),
        ("JAX_SF_v6_FULL",   False, 0.100, COLAB_OUT / "jax_sf_v6_full_posaux/val_pred.npy", None, COLAB_OUT / "jax_sf_v6_full_posaux/test_pred.npy"),
        ("JAX_SF_v6_POP",    True,  0.095, COLAB_OUT / "jax_sf_v6_pop_posaux/val_pred.npy", None, COLAB_OUT / "jax_sf_v6_pop_posaux/test_pred.npy"),
        ("JAX_SF_v5_FULL",   False, 0.045, COLAB_OUT / "jax_sf_v5_full_ndcg15/val_pred.npy", None, COLAB_OUT / "jax_sf_v5_full_ndcg15/test_pred.npy"),
        ("G6_NI2_512_FULL",  False, 0.055, *_g6("ni2_v512_full")),
        ("G6_NI2_512_POP",   True,  0.060, *_g6("ni2_v512_pop")),
        ("LUPI4_NI2_512_F",  False, 0.045, GPU_OUT / "lupi4_ni2_v512_full/val_scores.npy", None, GPU_OUT / "lupi4_ni2_v512_full/test_scores.npy"),
        ("LUPI4_NI2_512_P",  True,  0.040, GPU_OUT / "lupi4_ni2_v512_pop/val_scores.npy", None, GPU_OUT / "lupi4_ni2_v512_pop/test_scores.npy"),
        ("LUPI4_NI2_E60",    False, 0.045, GPU_OUT / "lupi4_ni2_e60/val_scores.npy", None, GPU_OUT / "lupi4_ni2_e60/test_scores.npy"),
        ("LUPI4_NI2_POP",    True,  0.045, GPU_OUT / "lupi4_ni2_pop/val_scores.npy", None, GPU_OUT / "lupi4_ni2_pop/test_scores.npy"),
        ("G6_MT18",          False, 0.055, *_g6("mt18")),
        ("G6_MT17",          False, 0.040, *_g6("mt17")),
        ("G6_DCN_E60",       False, 0.060, *_g6("dcn_e60")),
        ("G6_DCN_W1",        False, 0.050, *_g6("dcn_w1")),
        ("G6_SLATE_E52",     False, 0.060, *_g6("slate_e52")),
        ("G6_SIM_E34",       False, 0.050, *_g6("sim_e34")),
        ("G6_NI2_POP",       True,  0.100, *_g6("ni2_pop")),
        ("G6_NI2_E60",       False, 0.105, *_g6("ni2_e60")),
        ("S1_LGB_v2_ScrFull",False, 0.055, OUT80 / "s1_trees_v2_scrollmle/val_S1_LGB_v2_CleanScroll_Full.npy", None, OUT80 / "s1_trees_v2_scrollmle/test_S1_LGB_v2_CleanScroll_Full.npy"),
        ("S1_LGB_v2_HardScr",False, 0.035, OUT80 / "s1_trees_v2_scrollmle/val_S1_LGB_v2_PureHardScroll_Full.npy", None, OUT80 / "s1_trees_v2_scrollmle/test_S1_LGB_v2_PureHardScroll_Full.npy"),
        ("S1_XGB_v2_ScrFull",False, 0.045, OUT80 / "s1_trees_v2_scrollmle/val_S1_XGB_v2_CleanScroll_Full.npy", None, OUT80 / "s1_trees_v2_scrollmle/test_S1_XGB_v2_CleanScroll_Full.npy"),
        ("S1_LGB_v2_TruePop",True,  0.055, OUT80 / "s1_trees_v2_scrollmle/val_S1_LGB_v2_CleanScroll_TruePop.npy", None, OUT80 / "s1_trees_v2_scrollmle/test_S1_LGB_v2_CleanScroll_TruePop.npy"),
        ("NI2_E60_FTg4",     False, 0.055, SCR / "ftreg_gold4_ni2_e60/val_ft_scores.npy", SCR / "ftreg_gold4_ni2_e60/val_fwd_scores.npy", SCR / "ftreg_gold4_ni2_e60/test_ft_scores.npy"),
        ("NI4_FTreg",        False, 0.045, V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_ft_scores.npy", V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_fwd_scores.npy", V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/test_ft_scores.npy"),
        ("MT22_pop",         True,  0.070, V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_scores.npy", None, V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/test_scores.npy"),
        ("MT10_pop",         True,  0.045, V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/val_scores.npy", None, V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/test_scores.npy"),
        ("MT8_pop",          True,  0.045, V45 / "MT8_poplight_pseudo_g2_s958/val_scores.npy", None, V45 / "MT8_poplight_pseudo_g2_s958/test_scores.npy"),
        ("MT20_tr",          False, 0.065, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/val_scores.npy", None, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/test_scores.npy"),
    ]
    names, is_pop, p_hints, Sv_c, Sw_c = [], [], [], [], []
    g12_pref = ("G8_", "MT24_", "JAX_SF_", "S1_LGB_v2_", "S1_XGB_v2_")
    for nm, ip, ph, vp, fp, tp in catalog:
        if not (vp.exists() and tp.exists()):
            continue
        vv_r = np.load(vp).astype(np.float64)
        vv = fc(vv_r, m_v)
        vw = fc(np.where(late_row_mask, np.load(fp).astype(np.float64), vv_r), m_v) if (fp and fp.exists()) else vv
        sd = max(float(vv.std()), 1e-8)
        names.append(nm); is_pop.append(ip); p_hints.append(ph)
        Sv_c.append(vv / sd); Sw_c.append(vw / sd)
    s44_v = ctx["s1_44_v"]
    names.append("s1_44a"); is_pop.append(False); p_hints.append(0.06)
    Sv_c.append(s44_v / max(float(s44_v.std()), 1e-8)); Sw_c.append(s44_v / max(float(s44_v.std()), 1e-8))
    Sv = np.column_stack(Sv_c); Sw = np.column_stack(Sw_c)
    is_pop = np.array(is_pop); p_hints = np.array(p_hints)

    s1_std = float(ctx["s1_std"])
    pop_tgt = 0.35
    w_pr = p_hints.copy()
    w_pr[is_pop] *= pop_tgt / w_pr[is_pop].sum()
    w_pr[~is_pop] *= (1.0 - pop_tgt) / w_pr[~is_pop].sum()
    w_pr *= s1_std

    # Fixed non-S1 offset (use exact Gen-12 proto cp + rv0 + live_phys + neg)
    rv0_v = ctx["rv0"][0]
    wcp0_v = ctx["wcp0"][0]
    live_v = 0.45 * ctx["live"]["LG_ENS3"][0] + 0.35 * ctx["live"]["SLG_all"][0]
    off_v = rv0_v + wcp0_v + live_v - 3.0 * A["neg_v"].astype(np.float64)
    all_v = m_v > 0
    fresh_heavy = Xv_cov[:, 0] >= 0.50

    print(f"\nLoaded {len(names)} models. Running X-defined importance-weight ablation (strict FWD + 5-fold OOF)...", flush=True)
    configs = [
        ("UNIFORM (gamma=0.0)",     np.ones(len(m_v)), np.ones(len(m_v))),
        ("X_v2t gamma=0.5 cap=2.0", np.clip(r_v2t, 0.5, 2.0) ** 0.5, np.clip(r_e2t, 0.5, 2.0) ** 0.5),
        ("X_v2t gamma=1.0 cap=2.5", np.clip(r_v2t, 0.4, 2.5) ** 1.0, np.clip(r_e2t, 0.4, 2.5) ** 1.0),
        ("X_v2t gamma=1.5 cap=3.0", np.clip(r_v2t, 0.33, 3.0) ** 1.5, np.clip(r_e2t, 0.33, 3.0) ** 1.5),
        ("X_e2l gamma=1.0 cap=2.5", np.clip(r_v2t, 0.4, 2.5) ** 1.0, np.clip(r_e2l, 0.4, 2.5) ** 1.0),
        ("FRESH_LIN (0.5+1.5*fr)",  0.5 + 1.5 * Xv_cov[:, 0], 0.5 + 1.5 * Xv_cov[:, 0]),
    ]
    base_metrics = None
    for lab, wf_oof, wf_fwd in configs:
        s1_oof = np.zeros(len(y_v), dtype=np.float64)
        ws = []
        for k in range(5):
            wk = fit_weighted_simplex_qsm(Sv, y_v, m_v, (folds42 != k) & (~hit_feed), wf_oof, w_pr, is_pop, pop_tgt, 220.0, off_v)
            ws.append(wk)
            pk = Sv @ wk
            for f in np.flatnonzero(folds42 == k):
                s1_oof[co_v[f]:co_v[f + 1]] = pk[co_v[f]:co_v[f + 1]]
        w_fw = fit_weighted_simplex_qsm(Sw, y_v, m_v, early_v & (~hit_feed), wf_fwd, w_pr, is_pop, pop_tgt, 220.0, off_v)
        w_mu = np.mean(ws, axis=0)
        s1_oof = fc(s1_oof * (s1_std / max(float(s1_oof.std()), 1e-8)), m_v)
        s1_fwd = fc((Sw @ w_fw) * (s1_std / max(float((Sw @ w_fw).std()), 1e-8)), m_v)
        tot_o = fc(s1_oof + rv0_v + wcp0_v + live_v, m_v)
        tot_f = fc(s1_fwd + rv0_v + wcp0_v + live_v, m_v)
        nd_o = ndcg_by_group(y_v, tot_o, m_v, (None,))["ndcg"]
        nd_f = ndcg_by_group(y_v, tot_f, m_v, (None,))["ndcg"]
        m_all = float(nd_o.mean()); m_la = float(nd_o[late_v].mean()); m_fw = float(nd_f[late_v].mean())
        m_fr50 = float(nd_f[late_v & fresh_heavy].mean())
        q_all = float(qsm_loss_np(tot_o, y_v, m_v, all_v))
        q_la = float(qsm_loss_np(tot_o, y_v, m_v, late_v))
        q_fw = float(qsm_loss_np(tot_f, y_v, m_v, late_v))
        q_fr50 = float(qsm_loss_np(tot_f, y_v, m_v, late_v & fresh_heavy))
        g12_sh = sum(w_mu[i] for i, nm in enumerate(names) if nm.startswith(g12_pref)) / max(w_mu.sum(), 1e-8)
        g12_fw = sum(w_fw[i] for i, nm in enumerate(names) if nm.startswith(g12_pref)) / max(w_fw.sum(), 1e-8)
        if base_metrics is None:
            base_metrics = (m_all, m_la, m_fw, m_fr50, q_all, q_la, q_fw, q_fr50)
        print(
            f"  {lab:24s} | ALL={m_all:.5f}({m_all-base_metrics[0]:+.5f}) LA={m_la:.5f}({m_la-base_metrics[1]:+.5f}) "
            f"FWD={m_fw:.5f}({m_fw-base_metrics[2]:+.5f}) FR50={m_fr50:.5f}({m_fr50-base_metrics[3]:+.5f}) | "
            f"dQ={q_all-base_metrics[4]:+.5f} dQl={q_la-base_metrics[5]:+.5f} dQlf={q_fw-base_metrics[6]:+.5f} dQfr50={q_fr50-base_metrics[7]:+.5f} | "
            f"g12={100*g12_sh:.1f}%/{100*g12_fw:.1f}%",
            flush=True,
        )
    print(f"\n[DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
