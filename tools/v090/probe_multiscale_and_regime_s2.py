#!/usr/bin/env python3
"""v090 Local Breakthrough Lab:
  1. Audit Multi-Scale TreeSniper v6 Pyramid (`K=32 m_pow=0.0` + `K=256 m_pow=0.20`) on `v090_wave1_temp`!
  2. Build & strictly audit Convex Paradigm-SVD Regime-Gated Stage-2 Residual (`RegimeS2`)
     using unsupervised SVD(panel - solo) x 6 zero-leak regimes (h==0, h<=15, h==256, log_m, is_fresh, has_fut)
     + BehavMetric-256 history + user_trfeed8 — ALL strictly `(feed, fresh)` zero-mean aligned!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
OUT80 = ROOT / "scratch/v080"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc
from tools.v070.build_v070_clean_stage2_anchors import make_exact_fold42
from tools.v080.build_v080_stage2_anchors import compute_unbiased_witnesses
from tools.v090.finalize_live_repro import load_meta4, load_sniper5, per_feed_spearman_and_top1
from tools.v090.finalize_v090_omega_sub import fresh_warm_zero_mean


def fw_align_matrix(X: np.ndarray, m: np.ndarray, is_fr: np.ndarray) -> np.ndarray:
    """Vectorized per-(feed, is_fresh) zero-mean alignment on [N, D] matrix!"""
    out = X.astype(np.float64, copy=True)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for i in range(len(m)):
        a, b = int(co[i]), int(co[i + 1])
        f = is_fr[a:b]
        blk = out[a:b]
        if f.any():
            blk[f] -= blk[f].mean(axis=0, keepdims=True)
        if (~f).any():
            blk[~f] -= blk[~f].mean(axis=0, keepdims=True)
    return out.astype(np.float32)


def fit_convex_qsm_residual(
    X: np.ndarray, offset: np.ndarray, y: np.ndarray, m: np.ndarray,
    mask_f: np.ndarray, reg_l2: float = 1500.0,
) -> np.ndarray:
    """Strictly convex L2-regularized equal-feed QSM residual solver: s = offset + X @ w."""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    fids = np.flatnonzero(mask_f)
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    mf = m[fids]
    Xf = X[rows].astype(np.float64)
    off = offset[rows].astype(np.float64)
    yf = y[rows].astype(np.float64)
    st = np.r_[0, np.cumsum(mf, dtype=np.int64)][:-1]
    K = np.add.reduceat(yf, st)
    ok = K > 0
    wf = np.where(ok, 1.0, 0.0)
    y_w = np.where(np.repeat(ok, mf), yf / np.maximum(np.repeat(K, mf), 1.0), 0.0)
    wf_r = np.repeat(wf, mf)
    w0 = np.zeros(X.shape[1], dtype=np.float64)

    def lg(w):
        s = off + Xf @ w
        mx = np.repeat(np.maximum.reduceat(s, st), mf)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mf)
        p = ex / np.maximum(sm, 1e-12)
        lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
        loss = (np.sum(wf * lse) - np.sum(y_w * s)) + 0.5 * reg_l2 * float(np.dot(w, w))
        grad = Xf.T @ (wf_r * p - y_w) + reg_l2 * w
        return loss, grad

    return minimize(lg, w0, jac=True, method="L-BFGS-B", options={"maxiter": 120}).x


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    fr_t = (np.load(NN / "test/st_ic.npy") == 0)
    uid_v = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    fit_v, tune_v, late_v = val_splits(str(NN))
    folds = make_exact_fold42(uid_v, fid_v)
    all_v = m_v > 0
    short_v = m_v < 50
    long_v = m_v > 160
    h256_v = (h_v == 256)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    xcold_v = (np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)) >= 0.50

    live_v = np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64)
    live_t = np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64)
    live_cp_v = np.load(OUT80 / "stage2_anchors/val_v080_gen11_fullval_cp.npy").astype(np.float64)
    live_nocp_v = live_v - 1.05 * live_cp_v
    nd_l = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]
    q_l0 = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql_l0 = float(qsm_loss_np(live_v, y_v, m_v, late_v))

    # =========================================================================
    # PART 1: CONVEX PARADIGM-SVD REGIME-GATED STAGE-2 RESIDUAL (`RegimeS2`)
    # =========================================================================
    print("=== PART 1: CONVEX PARADIGM-SVD REGIME-GATED STAGE-2 RESIDUAL ===", flush=True)
    s2d = ROOT / "runs/v090/stage2_omega"
    wf_v = fc(np.load(s2d / "val_v090_wave1f_solo.npy").astype(np.float64), m_v)
    wf_f = fc(np.load(s2d / "val_v090_wave1f_solo_fwd.npy").astype(np.float64), m_v)
    wf_t = fc(np.load(s2d / "test_v090_wave1f_solo.npy").astype(np.float64), m_t)
    pv = np.load(s2d / "val_v090_wave1f_panel.npy").astype(np.float32)
    pt = np.load(s2d / "test_v090_wave1f_panel.npy").astype(np.float32)

    # Disagreement matrix D = panel - solo (strictly zero-label SVD on subsampled val+test!)
    Dv = pv - wf_v.astype(np.float32)[:, None]
    Dt = pt - wf_t.astype(np.float32)[:, None]
    col_sd = np.maximum(Dv.std(axis=0, keepdims=True), 1e-3)
    Dv /= col_sd
    Dt /= col_sd
    # Unsupervised SVD on val disagreement (no target y used!)
    rng = np.random.default_rng(42)
    sub = rng.choice(len(Dv), size=200_000, replace=False)
    _, S_svd, Vt = np.linalg.svd(Dv[sub], full_matrices=False)
    K_pc = 10
    V_k = Vt[:K_pc].T.astype(np.float32)  # [100, 10]
    Zv_raw = (Dv @ V_k)
    Zt_raw = (Dt @ V_k)
    z_sd = np.maximum(Zv_raw.std(axis=0, keepdims=True), 1e-4)
    Zv_raw = np.clip(Zv_raw / z_sd, -4.0, 4.0)
    Zt_raw = np.clip(Zt_raw / z_sd, -4.0, 4.0)
    print(f"  SVD top-{K_pc} singular values: {np.round(S_svd[:K_pc], 1)}", flush=True)

    # Add BehavMetric-256 (cols 0,6,9,10,16,17) + user_trfeed8 (cols 0,3,5)
    eb_d = ROOT / "runs/v090/eb"
    b256_v = np.load(eb_d / "val_v090_behav256_hist18.npy")[:, [0, 6, 9, 10, 16, 17]].astype(np.float32)
    b256_t = np.load(eb_d / "test_v090_behav256_hist18.npy")[:, [0, 6, 9, 10, 16, 17]].astype(np.float32)
    utr_v = np.load(eb_d / "val_v090_user_trfeed8.npy")[:, [0, 3, 5]].astype(np.float32)
    utr_t = np.load(eb_d / "test_v090_user_trfeed8.npy")[:, [0, 3, 5]].astype(np.float32)

    base_v = np.hstack([Zv_raw, b256_v, utr_v])
    base_t = np.hstack([Zt_raw, b256_t, utr_t])
    bs_sd = np.maximum(base_v.std(axis=0, keepdims=True), 1e-4)
    base_v = fw_align_matrix(np.clip(base_v / bs_sd, -4.0, 4.0), m_v, fr_v)
    base_t = fw_align_matrix(np.clip(base_t / bs_sd, -4.0, 4.0), m_t, fr_t)

    def build_regime_feats(B_mat, sp_m, sp_h, sp_fr, sp_has):
        h_r = np.repeat(sp_h, sp_m)
        m_r = np.repeat(sp_m, sp_m).astype(np.float32)
        g0 = (h_r == 0).astype(np.float32)
        g1 = ((h_r >= 1) & (h_r <= 15)).astype(np.float32)
        g2 = (h_r == 256).astype(np.float32)
        g3 = np.clip((np.log(np.maximum(m_r, 1.0)) - np.log(96.0)) / 0.8, -2.5, 2.5)
        g4 = sp_fr.astype(np.float32)
        g5 = sp_has.astype(np.float32)
        # Main effect + 6 regime interactions (all strictly fw-aligned because B_mat is fw-aligned!)
        parts = [B_mat]
        for g in (g0, g1, g2, g3, g4, g5):
            parts.append(B_mat * g[:, None])
        return np.hstack(parts).astype(np.float32)

    Xv_reg = build_regime_feats(base_v, m_v, h_v, fr_v, A["has_v"])
    Xt_reg = build_regime_feats(base_t, m_t, h_t, fr_t, A["has_t"])
    print(f"  RegimeS2 design matrix: Xv={Xv_reg.shape} Xt={Xt_reg.shape} (built in {time.time()-t0:.1f}s)", flush=True)

    nd_wf = ndcg_by_group(y_v, wf_v, m_v, (None,))["ndcg"]
    q_wf = float(qsm_loss_np(wf_v, y_v, m_v, all_v))
    ql_wf = float(qsm_loss_np(wf_v, y_v, m_v, late_v))
    print(f"  [BASE wave1f_solo] ALL={nd_wf.mean():.5f} LA={nd_wf[late_v].mean():.5f} M<50={nd_wf[short_v].mean():.5f} M>160={nd_wf[long_v].mean():.5f} H256={nd_wf[h256_v].mean():.5f} Q={q_wf:.5f} Ql={ql_wf:.5f}", flush=True)

    best_reg_oof = None
    best_reg_fwd = None
    best_reg_test = None
    best_qlf = 999.0
    for reg_l2 in (600.0, 1500.0, 3500.0, 8000.0):
        # Chronological FWD (fit+tune -> late)
        w_fwd = fit_convex_qsm_residual(Xv_reg, wf_v, y_v, m_v, fit_v | tune_v, reg_l2=reg_l2)
        d_fwd = fresh_warm_zero_mean(fc(Xv_reg @ w_fwd, m_v), m_v, fr_v)
        # 5-fold OOF
        d_oof = np.zeros(len(y_v), dtype=np.float64)
        d_te_5f = np.zeros(len(fr_t), dtype=np.float64)
        for k in range(5):
            wk = fit_convex_qsm_residual(Xv_reg, wf_v, y_v, m_v, folds != k, reg_l2=reg_l2)
            va_rows = np.concatenate([np.arange(co_v[f], co_v[f + 1], dtype=np.int64) for f in np.flatnonzero(folds == k)])
            d_oof[va_rows] = Xv_reg[va_rows] @ wk
            d_te_5f += (Xt_reg @ wk) / 5.0
        w_full = fit_convex_qsm_residual(Xv_reg, wf_v, y_v, m_v, all_v, reg_l2=reg_l2)
        d_te = fresh_warm_zero_mean(fc(0.50 * d_te_5f + 0.50 * (Xt_reg @ w_full), m_t), m_t, fr_t)
        d_oof = fresh_warm_zero_mean(fc(d_oof, m_v), m_v, fr_v)

        sv = wf_v + d_oof
        sf = wf_v + d_fwd
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, sf, m_v, (None,))["ndcg"]
        qa = float(qsm_loss_np(sv, y_v, m_v, all_v))
        ql = float(qsm_loss_np(sv, y_v, m_v, late_v))
        qlf = float(qsm_loss_np(sf, y_v, m_v, late_v))
        par = 100.0 * d_te.std() / max(d_oof.std(), 1e-8)
        print(
            f"  [RegimeS2 reg={reg_l2:6.0f}] dALL={nd.mean()-nd_wf.mean():+.5f} dLA={nd[late_v].mean()-nd_wf[late_v].mean():+.5f} "
            f"FWD={ndf[late_v].mean()-nd_wf[late_v].mean():+.5f} dM<50={nd[short_v].mean()-nd_wf[short_v].mean():+.5f} "
            f"dM>160={nd[long_v].mean()-nd_wf[long_v].mean():+.5f} dH256={nd[h256_v].mean()-nd_wf[h256_v].mean():+.5f} "
            f"| dQ={qa-q_wf:+.5f} dQl={ql-ql_wf:+.5f} dQlf={qlf-ql_wf:+.5f} | sd={d_oof.std():.4f} par={par:.1f}%",
            flush=True,
        )
        if qlf < best_qlf:
            best_qlf = qlf
            best_reg_oof, best_reg_fwd, best_reg_test = d_oof, d_fwd, d_te

    out_r = ROOT / "runs/v090/regime_s2_wave1f"
    out_r.mkdir(parents=True, exist_ok=True)
    np.save(out_r / "val_regime_oof.npy", best_reg_oof.astype(np.float32))
    np.save(out_r / "val_regime_fwd.npy", best_reg_fwd.astype(np.float32))
    np.save(out_r / "test_regime_pred.npy", best_reg_test.astype(np.float32))

    # =========================================================================
    # PART 2: MULTI-SCALE TREESNIPER V6 (K=32 + K=256) + REGIME-S2 ON WAVE1!
    # =========================================================================
    print("\n=== PART 2: MULTI-SCALE TREESNIPER V6 (K=32 + K=256) + REGIME-S2 VS LIVE ===", flush=True)
    wc_v = fc(np.load(s2d / "val_v090_wave1c_solo.npy").astype(np.float64), m_v)
    wc_f = fc(np.load(s2d / "val_v090_wave1c_solo_fwd.npy").astype(np.float64), m_v)
    wc_t = fc(np.load(s2d / "test_v090_wave1c_solo.npy").astype(np.float64), m_t)
    wf_nc = np.load(s2d / "val_v090_wave1f_solo_nocp.npy").astype(np.float64)
    wc_nc = np.load(s2d / "val_v090_wave1c_solo_nocp.npy").astype(np.float64)
    wf_cp_v = np.load(s2d / "val_v090_wave1f_cp.npy").astype(np.float64)
    wc_cp_v = np.load(s2d / "val_v090_wave1c_cp.npy").astype(np.float64)
    wf_cp_t = np.load(s2d / "test_v090_wave1f_cp.npy").astype(np.float64)
    wc_cp_t = np.load(s2d / "test_v090_wave1c_cp.npy").astype(np.float64)

    s2a_orig = OUT80 / "stage2_anchors"
    ls2_v = fc(np.load(s2a_orig / "val_v080_gen11_fullval_solo.npy").astype(np.float64), m_v)
    ls2_f = fc(np.load(s2a_orig / "val_v080_gen11_fullval_solo_fwd.npy").astype(np.float64), m_v)
    ls2_t = fc(np.load(s2a_orig / "test_v080_gen11_fullval_solo.npy").astype(np.float64), m_t)
    ls2_nc = np.load(s2a_orig / "val_v080_gen11_fullval_solo_nocp.npy").astype(np.float64)
    ls2_cp_v = live_cp_v
    ls2_cp_t = np.load(s2a_orig / "test_v080_gen11_fullval_cp.npy").astype(np.float64)

    # K=256 and K=32 TreeSniper v6
    sn256 = ROOT / "runs/v090/tree_sniper_v6_v090_wave1f_k256"
    t256_v = fresh_warm_zero_mean(fc(np.load(sn256 / "tree_v6_ens_val_oof.npy").astype(np.float64) - wf_v, m_v), m_v, fr_v)
    t256_f = fresh_warm_zero_mean(fc(np.load(sn256 / "tree_v6_ens_val_fwd_late.npy").astype(np.float64) - wf_v, m_v), m_v, fr_v)
    t256_t = fresh_warm_zero_mean(fc(np.load(sn256 / "tree_v6_ens_test_pred.npy").astype(np.float64) - wf_t, m_t), m_t, fr_t)

    sn32 = ROOT / "runs/v090/tree_sniper_v6_v090_wave1f_k32"
    t32_v = fresh_warm_zero_mean(fc(np.load(sn32 / "tree_v6_ens_val_oof.npy").astype(np.float64) - wf_v, m_v), m_v, fr_v)
    t32_f = fresh_warm_zero_mean(fc(np.load(sn32 / "tree_v6_ens_val_fwd_late.npy").astype(np.float64) - wf_v, m_v), m_v, fr_v)
    t32_t = fresh_warm_zero_mean(fc(np.load(sn32 / "tree_v6_ens_test_pred.npy").astype(np.float64) - wf_t, m_t), m_t, fr_t)

    m7d = ROOT / "runs/v090/gpu2/meta_v7_k256_gen11_solo"
    m7_v = fresh_warm_zero_mean(fc(np.load(m7d / "val_meta_v7_oof.npy").astype(np.float64), m_v), m_v, fr_v)
    m7_f = fresh_warm_zero_mean(fc(np.load(m7d / "val_meta_v7_fwd.npy").astype(np.float64), m_v), m_v, fr_v)
    m7_t = fresh_warm_zero_mean(fc(0.50 * np.load(m7d / "test_meta_v7_5f.npy").astype(np.float64) + 0.50 * np.load(m7d / "test_meta_v7_fullval.npy").astype(np.float64), m_t), m_t, fr_t)

    orig_solo_v = np.load(s2a_orig / "val_v080_gen11_final_solo.npy").astype(np.float64)
    orig_solo_t = np.load(s2a_orig / "test_v080_gen11_final_solo.npy").astype(np.float64)
    orig_priv_v = np.load(s2a_orig / "val_v080_gen11_final_priv.npy").astype(np.float64)
    orig_priv_t = np.load(s2a_orig / "test_v080_gen11_final_priv.npy").astype(np.float64)
    v60_s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    v60_s2_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    dS3_v60_v = fc(v60_v - v60_s2_v, m_v)
    dS3_v60_t = fc(v60_t - v60_s2_t, m_t)
    meta_v, meta_t, meta_f = load_meta4(orig_solo_v, orig_solo_t, m_v, m_t)
    s64 = load_sniper5("gen11_final", 64, orig_solo_v, orig_solo_t, m_v, m_t)
    s24 = load_sniper5("gen11_final", 24, orig_solo_v, orig_solo_t, m_v, m_t)
    s128 = load_sniper5("gen11_final", 128, orig_solo_v, orig_solo_t, m_v, m_t)
    sp64 = load_sniper5("gen11_final_priv", 64, orig_priv_v, orig_priv_t, m_v, m_t)
    tv_use = 0.75 * (0.40 * s64[0] + 0.35 * s24[0] + 0.25 * s128[0]) + 0.25 * (0.50 * sp64[0] + 0.30 * s24[0] + 0.20 * s128[0])
    tt_use = 0.75 * (0.40 * s64[1] + 0.35 * s24[1] + 0.25 * s128[1]) + 0.25 * (0.50 * sp64[1] + 0.30 * s24[1] + 0.20 * s128[1])
    tf_use = 0.75 * (0.40 * s64[2] + 0.35 * s24[2] + 0.25 * s128[2]) + 0.25 * (0.50 * sp64[2] + 0.30 * s24[2] + 0.20 * s128[2])
    leg_v = fresh_warm_zero_mean(fc(0.80 * meta_v + 0.50 * tv_use + 0.50 * dS3_v60_v, m_v), m_v, fr_v)
    leg_f = fresh_warm_zero_mean(fc(0.80 * meta_f + 0.50 * tf_use + 0.50 * dS3_v60_v, m_v), m_v, fr_v)
    leg_t = fresh_warm_zero_mean(fc(0.80 * meta_t + 0.50 * tt_use + 0.50 * dS3_v60_t, m_t), m_t, fr_t)

    md = SCRATCH / "outputs/blg_v060/models"
    blg_v = np.where(~A["has_v"], fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blg_t = np.where(~A["has_t"], fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)
    hg_v = np.repeat(np.where(h_v == 0, 0.0, np.where(h_v <= 15, 0.30, 1.0)), m_v)
    hg_t = np.repeat(np.where(h_t == 0, 0.0, np.where(h_t <= 15, 0.30, 1.0)), m_t)

    a_v = fc(0.375 * wf_v + 0.375 * wc_v + 0.25 * ls2_v, m_v)
    a_f = fc(0.375 * wf_f + 0.375 * wc_f + 0.25 * ls2_f, m_v)
    a_t = fc(0.375 * wf_t + 0.375 * wc_t + 0.25 * ls2_t, m_t)
    nc_v = 0.375 * wf_nc + 0.375 * wc_nc + 0.25 * ls2_nc
    cp_v = 0.375 * wf_cp_v + 0.375 * wc_cp_v + 0.25 * ls2_cp_v
    cp_t = 0.375 * wf_cp_t + 0.375 * wc_cp_t + 0.25 * ls2_cp_t

    for nm, w256, w32, wreg, wm7, wleg in [
        ("v090_wave1_temp (ref)", 0.80, 0.00, 0.00, 0.40, 0.75),
        ("+K32(0.55) + K256(0.55)", 0.55, 0.55, 0.00, 0.40, 0.75),
        ("+K32(0.75) + K256(0.55)", 0.55, 0.75, 0.00, 0.40, 0.75),
        ("+K32(0.70) + K256(0.60) + RegimeS2(0.60)", 0.60, 0.70, 0.60, 0.40, 0.75),
        ("+K32(0.80) + K256(0.60) + RegimeS2(0.85)", 0.60, 0.80, 0.85, 0.40, 0.75),
        ("+K32(0.85) + K256(0.60) + RegimeS2(1.00)", 0.60, 0.85, 1.00, 0.40, 0.75),
    ]:
        s3v = wm7 * m7_v + w256 * t256_v + w32 * t32_v + wleg * leg_v
        s3f = wm7 * m7_f + w256 * t256_f + w32 * t32_f + wleg * leg_f
        s3t = wm7 * m7_t + w256 * t256_t + w32 * t32_t + wleg * leg_t
        sv = fc(a_v + wreg * best_reg_oof + hg_v * s3v + 0.08 * blg_v + 0.075 * cp_v, m_v)
        sf = fc(a_f + wreg * best_reg_fwd + hg_v * s3f + 0.08 * blg_v + 0.075 * cp_v, m_v)
        st = fc(a_t + wreg * best_reg_test + hg_t * s3t + 0.08 * blg_t + 0.075 * cp_t, m_t)
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, sf, m_v, (None,))["ndcg"]
        qa = float(qsm_loss_np(sv, y_v, m_v, all_v))
        ql = float(qsm_loss_np(sv, y_v, m_v, late_v))
        qlf = float(qsm_loss_np(sf, y_v, m_v, late_v))
        wl = compute_unbiased_witnesses(sv, sf, nc_v + wreg * best_reg_oof + hg_v * s3v + 0.08 * blg_v, 1.075 * cp_v, st, live_v, live_t, live_nocp_v, live_cp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        print(
            f"{nm:44s} | ALL={nd.mean():.5f}({nd.mean()-nd_l.mean():+.5f}) LA={nd[late_v].mean():.5f}({nd[late_v].mean()-nd_l[late_v].mean():+.5f}) "
            f"FWD={ndf[late_v].mean():.5f}({ndf[late_v].mean()-nd_l[late_v].mean():+.5f}) "
            f"M<50={nd[short_v].mean()-nd_l[short_v].mean():+.5f} M>160={nd[long_v].mean()-nd_l[long_v].mean():+.5f} H256={nd[h256_v].mean()-nd_l[h256_v].mean():+.5f} "
            f"| Q={qa:.5f}({qa-q_l0:+.5f}) Ql={ql:.5f}({ql-ql_l0:+.5f}) Qlf={qlf:.5f}({qlf-ql_l0:+.5f}) "
            f"| par={wl['par']:.2f}% dfr={wl['dfr']:+.2f}% dcp={wl['dcp']:+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
