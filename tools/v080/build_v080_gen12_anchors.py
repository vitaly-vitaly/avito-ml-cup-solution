#!/usr/bin/env python3
"""v080 GEN-12 STAGE-2 SUPER-ANCHOR BUILDER:
Unifies ALL Pure Scroll-MLE v2 + Round-2 CleanKD Multi-Paradigm Engines + 5-Pillar Joint OOF Calibration!

Hard Competition Invariants Strictly Enforced:
  1. BANNED `MT19` strictly excluded (asserted!).
  2. BANNED `CLEAN75` collider metric strictly NOT used!
  3. STRICT `(fresh, warm)` Mean & Std Alignment (`align_cp_freshness`) on ALL CP models (`wcp0, v13, v14, v17, v18+v19, v20b LGB+XGB+CB`).
  4. STRICTLY PURGES old leaked `S1_TabM420` / `S1_Trees_KD420` by default (`--drop-leaked-s1` default True).
  5. AUTOMATICALLY ingests every landed Gen-12 Pure Scroll-MLE v2 & Round-2 CleanKD engine:
       - `MT24_PureScroll` (`tr` + `FT_reg_GOLD8` qsm / lupi4 / swa `--chrono-full-val`!)
       - `FT_reg_GOLD8 Gen9_NI2_Full` (`--chrono-full-val`!)
       - `JAX-SlateFormer-v5 FULL`, `JAX-SlateFormer-v6 FULL + POPLIGHT`, `JAX-SF-v6-d512-CleanKD FULL + POPLIGHT`
       - `S1_GPU1M_PureScroll` (`400k` pos feeds GPU CatBoost + XGBoost Full + Pop) + `S1_GPU1M_CleanKD`
       - `OneTrans-v3 (d=256)` Full + Pop + `OneTrans-v4-CleanKD` Full + Pop
       - `MT26-d384-6L-CleanKD` Full + Pop + `NI3-v512-CleanKD` (+ their `FT_reg_GOLD8`!)
       - `R15_MT24_PureScroll` (`LGB + XGB + CB + TruePop`, 100% Pure Scroll-MLE v2 residuals!)
       - `TransGraph-Net v2.4 (3-seed bf16 Scroll-MLE v2)` in Stage-3 panel!
  6. 5-Pillar Joint OOF QSM Calibration (`a_s1, a_rv, a_cp, a_live, a_hg`) — strictly OOF + `early -> late` FWD!
  7. Compares directly against `v060_S2`, `v060_FINAL (0.40357 LB)`, AND `LIVE Gen-11 (0.40386078 LB)`!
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
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
V45 = Path("/data/avito_v045")
SCRATCH = ROOT / "scratch/gpu_v060"
SCR = SCRATCH / "outputs"
ASSETS = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"
OUT = OUT80 / "stage2_anchors"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc
from tools.v070.build_v070_clean_stage2_anchors import cv_unified_s2_dual, feed_z, make_exact_fold42
from tools.v080.build_v080_stage2_anchors import (
    align_cp_freshness,
    compute_unbiased_witnesses,
    feed_fresh_z,
    fit_nonneg_simplex_qsm,
)


def fit_pillar_scales_qsm(
    P: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray,
    neg_pen: np.ndarray, reg_l2: float = 1200.0,
) -> np.ndarray:
    """Fit 5 bounded positive pillar scalars (a_s1, a_rv, a_cp, a_live, a_hg) with L2 prior at 1.0 on exact equal-feed QSM."""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    fids = np.flatnonzero(mask_f)
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    mf = m[fids]
    Pf = P[rows].astype(np.float64)
    yf = y[rows].astype(np.float64)
    off = neg_pen[rows].astype(np.float64)
    st = np.r_[0, np.cumsum(mf, dtype=np.int64)][:-1]
    K = np.add.reduceat(yf, st)
    ok = K > 0
    wf = np.where(ok, 1.0, 0.0)
    y_w = np.where(np.repeat(ok, mf), yf / np.maximum(np.repeat(K, mf), 1.0), 0.0)
    wf_r = np.repeat(wf, mf)
    w0 = np.ones(Pf.shape[1], dtype=np.float64)

    def lg(w):
        s = off + Pf @ w
        mx = np.repeat(np.maximum.reduceat(s, st), mf)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mf)
        p = ex / np.maximum(sm, 1e-12)
        lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
        diff = w - w0
        loss = (np.sum(wf * lse) - np.sum(y_w * s)) + 0.5 * reg_l2 * np.dot(diff, diff)
        grad = Pf.T @ (wf_r * p - y_w) + reg_l2 * diff
        return loss, grad

    bounds = [(0.55, 1.85), (0.30, 1.60), (0.60, 1.50), (0.40, 1.50), (0.20, 1.60)]
    return minimize(lg, w0.copy(), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 80}).x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v080_gen12_r1")
    ap.add_argument("--obj", default="qsm", choices=["qsm", "idcg", "sum_sm"])
    ap.add_argument("--use-fullval-test", action="store_true", default=True)
    ap.add_argument("--keep-leaked-s1", action="store_true", help="Keep old leaked S1_Trees_KD420/TabM420 (default: purged!)")
    ap.add_argument("--purge-luo-leak", action="store_true", help="Purge old v045/luo5-leaked Stage-1 models (NI4_FTreg, MT11/12/17)!")
    ap.add_argument("--pillar-calib", action="store_true", help="Enable 5-pillar OOF QSM scale calibration (default: fixed 1.0 like v080_gen115)")
    ap.add_argument("--solo-pop", type=float, default=0.30, help="Target poplight share for solo mode (default: 0.30)")
    ap.add_argument("--reg-s1", type=float, default=120.0, help="L2 prior regularization on Stage-1 simplex weights (default: 120.0)")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = str(a.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(a.threads)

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
    folds42 = make_exact_fold42(uid_v, fid_v, 5)
    np.save(OUT / "val_folds42.npy", folds42)
    np.save(OUT / "val_hits.npy", A["hits_v"].astype(np.float32))
    np.save(OUT / "val_neg.npy", A["neg_v"].astype(np.float32))

    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0
    late_row_mask = np.repeat(late_v, m_v)

    s2_ref_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    s2_ref_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    s3_ref_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    ref_wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_nocp_v = s2_ref_v - ref_wcp_v

    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)
    live_t = fc(np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64), m_t)

    GPU_OUT = OUT80 / "gpu_outputs"
    COLAB_OUT = OUT80 / "colab_outputs"

    def _ft_paths(d: Path):
        tp = (d / "test_ft_fullval_scores.npy") if (a.use_fullval_test and (d / "test_ft_fullval_scores.npy").exists()) else (d / "test_ft_scores.npy")
        return (d / "val_ft_scores.npy", d / "val_fwd_scores.npy", tp)

    def _g6_paths(nm: str):
        gd = GPU_OUT / f"ftreg_gold6/ftreg_gold6_{nm}"
        cd = OUT80 / f"ftreg_gold6_{nm}"
        return _ft_paths(gd if (gd / "val_ft_scores.npy").exists() else cd)

    # =========================================================================
    # PILLAR 1: GEN-12 PURE SCROLL-MLE v2 + CLEAN-KD MULTI-PARADIGM STAGE-1
    # =========================================================================
    s1_catalog = [
        # --- GEN-12 OMEGA BREAKTHROUGHS (380k pure-random deconfounded + PLR-Omega + TPU v7 + LambdaRank!) ---
        ("MT27_PLR_OMEGA_F",   False, 0.165, COLAB_OUT / "mt27_d320_4l_plr_omega_full/val_scores_qsm.npy", None, COLAB_OUT / "mt27_d320_4l_plr_omega_full/test_scores_qsm.npy"),
        ("MT27_PLR_OMEGA_SWA", False, 0.100, COLAB_OUT / "mt27_d320_4l_plr_omega_full/val_scores_swa.npy", None, COLAB_OUT / "mt27_d320_4l_plr_omega_full/test_scores_swa.npy"),
        ("JAX_SF_v7_OMEGA_F",  False, 0.135, COLAB_OUT / "jax_sf_v7_d512_omega_full/val_pred.npy",         None, COLAB_OUT / "jax_sf_v7_d512_omega_full/test_pred.npy"),
        # Direct-NDCG LambdaRank Zero-Teacher Stage-1 Paradigm (validated +0.00102 LATE Z=+2.32σ above LIVE!)
        ("S1_LGB_LAM_HARD",    False, 0.055, OUT80 / "s1_omega_lambdarank/val_S1_LGB_LambdaNDCG_PureHard.npy", None, OUT80 / "s1_omega_lambdarank/test_S1_LGB_LambdaNDCG_PureHard.npy"),
        ("S1_LGB_LAM_POP",     True,  0.055, OUT80 / "s1_omega_lambdarank/val_S1_LGB_LambdaNDCG_TruePop.npy",  None, OUT80 / "s1_omega_lambdarank/test_S1_LGB_LambdaNDCG_TruePop.npy"),
        ("S1_XGB_RNDCG_HARD",  False, 0.060, OUT80 / "s1_omega_lambdarank/val_S1_XGB_RankNDCG_PureHard.npy",   None, OUT80 / "s1_omega_lambdarank/test_S1_XGB_RankNDCG_PureHard.npy"),
        ("S1_XGB_RNDCG_D7",    False, 0.070, OUT80 / "s1_omega_lambdarank/val_S1_XGB_RankNDCG_d7_Full243k.npy", None, OUT80 / "s1_omega_lambdarank/test_S1_XGB_RankNDCG_d7_Full243k.npy"),
        ("S1_XGB_RNDCG_T10",   False, 0.055, OUT80 / "s1_omega_lambdarank/val_S1_XGB_RankNDCG_d6_Top10.npy",   None, OUT80 / "s1_omega_lambdarank/test_S1_XGB_RankNDCG_d6_Top10.npy"),
        ("S1_LGB_LAM_ET",      False, 0.060, OUT80 / "s1_omega_lambdarank/val_S1_LGB_LambdaNDCG_ET_Full243k.npy", None, OUT80 / "s1_omega_lambdarank/test_S1_LGB_LambdaNDCG_ET_Full243k.npy"),
        ("S1_XGB_RNDCG_POP243",True,  0.060, OUT80 / "s1_omega_lambdarank/val_S1_XGB_RankNDCG_TruePop243k.npy", None, OUT80 / "s1_omega_lambdarank/test_S1_XGB_RankNDCG_TruePop243k.npy"),
        ("S1_XGB_POSDISTILL",  False, 0.060, OUT80 / "s1_omega_lambdarank/val_S1_XGB_PosDistill_243k.npy",     None, OUT80 / "s1_omega_lambdarank/test_S1_XGB_PosDistill_243k.npy"),
        ("S1_XGB_GRADED_NDCG", True,  0.065, OUT80 / "s1_omega_lambdarank/val_S1_XGB_GradedNDCG_243k.npy",     None, OUT80 / "s1_omega_lambdarank/test_S1_XGB_GradedNDCG_243k.npy"),
        # --- GEN-12 ROUND-2 CLEAN-KD FLAGSHIPS (auto-ingested when landed!) ---
        ("G8_MT26_CKD_FULL",   False, 0.160, *_ft_paths(COLAB_OUT / "ftreg_gold8_mt26_ckd_full")),
        ("G8_MT26_CKD_SWA",    False, 0.120, *_ft_paths(COLAB_OUT / "ftreg_gold8_mt26_ckd_full_swa")),
        ("G8_MT26_CKD_POP",    True,  0.145, *_ft_paths(COLAB_OUT / "ftreg_gold8_mt26_ckd_pop")),
        ("G8_NI2_512_CKD_F",   False, 0.155, *_ft_paths(COLAB_OUT / "ftreg_gold8_ni2_v512_ckd_full")),
        ("G8_NI2_512_CKD_P",   True,  0.140, *_ft_paths(COLAB_OUT / "ftreg_gold8_ni2_v512_ckd_pop")),
        ("G8_NI3_512_CKD",     False, 0.140, *_ft_paths(COLAB_OUT / "ftreg_gold8_ni3_512_ckd")),
        ("MT26_CKD_FULL_tr",   False, 0.100, GPU_OUT / "mt26_d384_6l_cleankd_full/val_scores_qsm.npy", None, GPU_OUT / "mt26_d384_6l_cleankd_full/test_scores_qsm.npy"),
        ("MT26_CKD_FULL_swa",  False, 0.085, GPU_OUT / "mt26_d384_6l_cleankd_full/val_scores_swa.npy", None, GPU_OUT / "mt26_d384_6l_cleankd_full/test_scores_swa.npy"),
        ("MT26_CKD_POP_tr",    True,  0.095, GPU_OUT / "mt26_d384_6l_cleankd_pop/val_scores_qsm.npy",  None, GPU_OUT / "mt26_d384_6l_cleankd_pop/test_scores_qsm.npy"),
        ("NI2_512_CKD_F_tr",   False, 0.095, GPU_OUT / "ni2_v512_cleankd_full/val_scores_qsm.npy",     None, GPU_OUT / "ni2_v512_cleankd_full/test_scores_qsm.npy"),
        ("NI2_512_CKD_P_tr",   True,  0.090, GPU_OUT / "ni2_v512_cleankd_pop/val_scores_qsm.npy",      None, GPU_OUT / "ni2_v512_cleankd_pop/test_scores_qsm.npy"),
        ("NI3_512_CKD_tr",     False, 0.085, GPU_OUT / "ni3_v512_cleankd_full/val_scores_qsm.npy",    None, GPU_OUT / "ni3_v512_cleankd_full/test_scores_qsm.npy"),
        ("JAX_SF_v6_d512_CKD", False, 0.115, COLAB_OUT / "jax_sf_v6_d512_cleankd_full/val_pred.npy",  None, COLAB_OUT / "jax_sf_v6_d512_cleankd_full/test_pred.npy"),
        ("JAX_SF_v6_d512_POP", True,  0.105, COLAB_OUT / "jax_sf_v6_d512_cleankd_pop/val_pred.npy",   None, COLAB_OUT / "jax_sf_v6_d512_cleankd_pop/test_pred.npy"),
        ("OT4_CKD_FULL_tr",    False, 0.090, COLAB_OUT / "onetrans_v4_cleankd_full/val_scores_qsm.npy", None, COLAB_OUT / "onetrans_v4_cleankd_full/test_scores_qsm.npy"),
        ("OT4_CKD_POP_tr",     True,  0.085, COLAB_OUT / "onetrans_v4_cleankd_pop/val_scores_qsm.npy",  None, COLAB_OUT / "onetrans_v4_cleankd_pop/test_scores_qsm.npy"),
        ("S1_GPU1M_CKD_F_CB",  False, 0.065, COLAB_OUT / "s1_gbdt_1m_cleankd_full/val_S1_GPU1M_CleanKD_Full_CB.npy",  None, COLAB_OUT / "s1_gbdt_1m_cleankd_full/test_S1_GPU1M_CleanKD_Full_CB.npy"),
        ("S1_GPU1M_CKD_F_XGB", False, 0.060, COLAB_OUT / "s1_gbdt_1m_cleankd_full/val_S1_GPU1M_CleanKD_Full_XGB.npy", None, COLAB_OUT / "s1_gbdt_1m_cleankd_full/test_S1_GPU1M_CleanKD_Full_XGB.npy"),
        ("S1_GPU1M_CKD_P_CB",  True,  0.060, COLAB_OUT / "s1_gbdt_1m_cleankd_pop/val_S1_GPU1M_CleanKD_Pop_CB.npy",    None, COLAB_OUT / "s1_gbdt_1m_cleankd_pop/test_S1_GPU1M_CleanKD_Pop_CB.npy"),
        ("S1_GPU1M_CKD_P_XGB", True,  0.055, COLAB_OUT / "s1_gbdt_1m_cleankd_pop/val_S1_GPU1M_CleanKD_Pop_XGB.npy",   None, COLAB_OUT / "s1_gbdt_1m_cleankd_pop/test_S1_GPU1M_CleanKD_Pop_XGB.npy"),
        # --- GEN-12 ROUND-1 100% PURE SCROLL-MLE v2 FLAGSHIPS ---
        ("G8_MT24_QSM",        False, 0.145, *_ft_paths(COLAB_OUT / "ftreg_gold8_mt24_qsm")),
        ("G8_MT24_LUPI4",      False, 0.110, *_ft_paths(COLAB_OUT / "ftreg_gold8_mt24_lupi4")),
        ("G8_MT24_SWA",        False, 0.090, *_ft_paths(COLAB_OUT / "ftreg_gold8_mt24_swa")),
        ("G8_GEN9_NI2_FULL",   False, 0.095, *_ft_paths(COLAB_OUT / "ftreg_gold8_gen9_ni2_full")),
        ("G8_GEN9_NI2_LUPI4",  False, 0.095, *_ft_paths(COLAB_OUT / "ftreg_gold8_gen9_ni2_lupi4")),
        ("G8_NI2_512_FULL_G12",False, 0.115, *_ft_paths(COLAB_OUT / "ftreg_gold8_ni2_v512_full_g12")),
        ("G8_NI2_512_POP_G12", True,  0.110, *_ft_paths(COLAB_OUT / "ftreg_gold8_ni2_v512_pop_g12")),
        ("MT24_QSM_tr",        False, 0.085, GPU_OUT / "mt24_d320_full_g16_purescroll/val_scores_qsm.npy", None, GPU_OUT / "mt24_d320_full_g16_purescroll/test_scores_qsm.npy"),
        ("MT24_SWA_tr",        False, 0.045, GPU_OUT / "mt24_d320_full_g16_purescroll/val_scores_swa.npy", None, GPU_OUT / "mt24_d320_full_g16_purescroll/test_scores_swa.npy"),
        ("JAX_SF_v6_FULL",     False, 0.100, COLAB_OUT / "jax_sf_v6_full_posaux/val_pred.npy", None, COLAB_OUT / "jax_sf_v6_full_posaux/test_pred.npy"),
        ("JAX_SF_v6_POP",      True,  0.095, COLAB_OUT / "jax_sf_v6_pop_posaux/val_pred.npy",  None, COLAB_OUT / "jax_sf_v6_pop_posaux/test_pred.npy"),
        ("JAX_SF_v5_FULL",     False, 0.045, COLAB_OUT / "jax_sf_v5_full_ndcg15/val_pred.npy", None, COLAB_OUT / "jax_sf_v5_full_ndcg15/test_pred.npy"),
        ("OT3_FULL_tr",        False, 0.080, COLAB_OUT / "onetrans_v3_full_scrollmle/val_scores_qsm.npy", None, COLAB_OUT / "onetrans_v3_full_scrollmle/test_scores_qsm.npy"),
        ("OT3_POP_tr",         True,  0.075, COLAB_OUT / "onetrans_v3_pop_scrollmle/val_scores_qsm.npy",  None, COLAB_OUT / "onetrans_v3_pop_scrollmle/test_scores_qsm.npy"),
        ("S1_GPU1M_Scr_F_CB",  False, 0.055, COLAB_OUT / "s1_gbdt_1m_purescroll_full/val_S1_GPU1M_PureScroll_Full_CB.npy",  None, COLAB_OUT / "s1_gbdt_1m_purescroll_full/test_S1_GPU1M_PureScroll_Full_CB.npy"),
        ("S1_GPU1M_Scr_F_XGB", False, 0.055, COLAB_OUT / "s1_gbdt_1m_purescroll_full/val_S1_GPU1M_PureScroll_Full_XGB.npy", None, COLAB_OUT / "s1_gbdt_1m_purescroll_full/test_S1_GPU1M_PureScroll_Full_XGB.npy"),
        ("S1_GPU1M_Scr_P_CB",  True,  0.050, COLAB_OUT / "s1_gbdt_1m_purescroll_pop/val_S1_GPU1M_PureScroll_Pop_CB.npy",    None, COLAB_OUT / "s1_gbdt_1m_purescroll_pop/test_S1_GPU1M_PureScroll_Pop_CB.npy"),
        ("S1_GPU1M_Scr_P_XGB", True,  0.050, COLAB_OUT / "s1_gbdt_1m_purescroll_pop/val_S1_GPU1M_PureScroll_Pop_XGB.npy",   None, COLAB_OUT / "s1_gbdt_1m_purescroll_pop/test_S1_GPU1M_PureScroll_Pop_XGB.npy"),
        # --- GEN-11 GPU FLAGSHIPS (`NextItem-v2.5-RoPE-512` Full + Poplight + LUPI4 + FT_reg_GOLD6/7) ---
        ("G6_NI2_512_FULL",    False, 0.055, *_g6_paths("ni2_v512_full")),
        ("G6_NI2_512_POP",     True,  0.060, *_g6_paths("ni2_v512_pop")),
        ("LUPI4_NI2_512_F",    False, 0.045, GPU_OUT / "lupi4_ni2_v512_full/val_scores.npy", None, GPU_OUT / "lupi4_ni2_v512_full/test_scores.npy"),
        ("LUPI4_NI2_512_P",    True,  0.040, GPU_OUT / "lupi4_ni2_v512_pop/val_scores.npy",  None, GPU_OUT / "lupi4_ni2_v512_pop/test_scores.npy"),
        ("LUPI4_NI2_E60",      False, 0.045, GPU_OUT / "lupi4_ni2_e60/val_scores.npy",       None, GPU_OUT / "lupi4_ni2_e60/test_scores.npy"),
        ("LUPI4_NI2_POP",      True,  0.045, GPU_OUT / "lupi4_ni2_pop/val_scores.npy",       None, GPU_OUT / "lupi4_ni2_pop/test_scores.npy"),
        ("NI2_512_FULL_tr",    False, 0.030, GPU_OUT / "ni2_v512_full/val_scores_qsm.npy",   None, GPU_OUT / "ni2_v512_full/test_scores_qsm.npy"),
        ("NI2_512_POP_tr",     True,  0.025, GPU_OUT / "ni2_v512_pop/val_scores_qsm.npy",    None, GPU_OUT / "ni2_v512_pop/test_scores_qsm.npy"),
        ("G6_MT18",            False, 0.055, *_g6_paths("mt18")),
        ("G6_MT17",            False, 0.040, *_g6_paths("mt17")),
        ("G6_DCN_E60",         False, 0.060, *_g6_paths("dcn_e60")),
        ("G6_DCN_W1",          False, 0.050, *_g6_paths("dcn_w1")),
        ("G6_SLATE_E52",       False, 0.060, *_g6_paths("slate_e52")),
        ("G6_SIM_E34",         False, 0.050, *_g6_paths("sim_e34")),
        ("G6_NI2_POP",         True,  0.100, *_g6_paths("ni2_pop")),
        ("G6_NI2_E60",         False, 0.105, *_g6_paths("ni2_e60")),
        # --- CLEAN SCROLL-MLE v2 STAGE-1 TREES (v3 CleanKD + v2) ---
        ("S1_LGB_v3_CKD_Full", False, 0.065, OUT80 / "s1_trees_v3_cleankd/val_S1_LGB_v2_CleanScroll_Full.npy", None, OUT80 / "s1_trees_v3_cleankd/test_S1_LGB_v2_CleanScroll_Full.npy"),
        ("S1_XGB_v3_CKD_Full", False, 0.055, OUT80 / "s1_trees_v3_cleankd/val_S1_XGB_v2_CleanScroll_Full.npy", None, OUT80 / "s1_trees_v3_cleankd/test_S1_XGB_v2_CleanScroll_Full.npy"),
        ("S1_LGB_v3_CKD_Pop",  True,  0.065, OUT80 / "s1_trees_v3_cleankd/val_S1_LGB_v2_CleanScroll_TruePop.npy", None, OUT80 / "s1_trees_v3_cleankd/test_S1_LGB_v2_CleanScroll_TruePop.npy"),
        ("S1_LGB_v2_ScrFull",  False, 0.055, OUT80 / "s1_trees_v2_scrollmle/val_S1_LGB_v2_CleanScroll_Full.npy", None, OUT80 / "s1_trees_v2_scrollmle/test_S1_LGB_v2_CleanScroll_Full.npy"),
        ("S1_LGB_v2_HardScr",  False, 0.035, OUT80 / "s1_trees_v2_scrollmle/val_S1_LGB_v2_PureHardScroll_Full.npy", None, OUT80 / "s1_trees_v2_scrollmle/test_S1_LGB_v2_PureHardScroll_Full.npy"),
        ("S1_XGB_v2_ScrFull",  False, 0.045, OUT80 / "s1_trees_v2_scrollmle/val_S1_XGB_v2_CleanScroll_Full.npy", None, OUT80 / "s1_trees_v2_scrollmle/test_S1_XGB_v2_CleanScroll_Full.npy"),
        ("S1_LGB_v2_TruePop",  True,  0.055, OUT80 / "s1_trees_v2_scrollmle/val_S1_LGB_v2_CleanScroll_TruePop.npy", None, OUT80 / "s1_trees_v2_scrollmle/test_S1_LGB_v2_CleanScroll_TruePop.npy"),
        # --- PROVEN GEN-7/9/10 COMPLEMENTARY BACKBONE (NO MT19!) ---
        ("NI2_E60_FTg4",       False, 0.055, SCR / "ftreg_gold4_ni2_e60/val_ft_scores.npy", SCR / "ftreg_gold4_ni2_e60/val_fwd_scores.npy", SCR / "ftreg_gold4_ni2_e60/test_ft_scores.npy"),
        ("NI4_FTreg",          False, 0.045, V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_ft_scores.npy", V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_fwd_scores.npy", V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/test_ft_scores.npy"),
        ("NI1_FTreg",          False, 0.025, V45 / "Gen7_flagships/FT_reg_NI1_full_g16_next/val_ft_scores.npy", V45 / "Gen7_flagships/FT_reg_NI1_full_g16_next/val_fwd_scores.npy", V45 / "Gen7_flagships/FT_reg_NI1_full_g16_next/test_ft_scores.npy"),
        ("NI3_FTreg",          False, 0.020, V45 / "Gen7_flagships/FT_reg_NI3_full_g16_next_deep/val_ft_scores.npy", V45 / "Gen7_flagships/FT_reg_NI3_full_g16_next_deep/val_fwd_scores.npy", V45 / "Gen7_flagships/FT_reg_NI3_full_g16_next_deep/test_ft_scores.npy"),
        ("MT18_FTlive",        False, 0.030, SCR / "ftreg_live_mt18/val_ft_scores.npy", SCR / "ftreg_live_mt18/val_fwd_scores.npy", SCR / "ftreg_live_mt18/test_ft_scores.npy"),
        ("NI2_POP_FTlive",     True,  0.035, SCR / "ftreg_live_ni2_poplight/val_ft_scores.npy", SCR / "ftreg_live_ni2_poplight/val_fwd_scores.npy", SCR / "ftreg_live_ni2_poplight/test_ft_scores.npy"),
        ("NI2_POP_FTbase",     True,  0.035, SCR / "ftreg_base_ni2_poplight/val_ft_scores.npy", SCR / "ftreg_base_ni2_poplight/val_fwd_scores.npy", SCR / "ftreg_base_ni2_poplight/test_ft_scores.npy"),
        ("DCN_W1_FTlive",      False, 0.020, SCR / "ftreg_live_dcn_v2_full_g16/val_ft_scores.npy", SCR / "ftreg_live_dcn_v2_full_g16/val_fwd_scores.npy", SCR / "ftreg_live_dcn_v2_full_g16/test_ft_scores.npy"),
        ("DCN_E60_FTlive",     False, 0.020, SCR / "ftreg_live_dcn_v2_g4_e60/val_ft_scores.npy", SCR / "ftreg_live_dcn_v2_g4_e60/val_fwd_scores.npy", SCR / "ftreg_live_dcn_v2_g4_e60/test_ft_scores.npy"),
        ("SLATE_FTg4",         False, 0.025, SCR / "ftreg_gold4_slate_e52/val_ft_scores.npy", SCR / "ftreg_gold4_slate_e52/val_fwd_scores.npy", SCR / "ftreg_gold4_slate_e52/test_ft_scores.npy"),
        ("MT22_pop",           True,  0.070, V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_scores_qsm.npy", None, V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/test_scores_qsm.npy"),
        ("MT10_pop",           True,  0.045, V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/val_scores.npy", None, V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/test_scores.npy"),
        ("MT8_pop",            True,  0.045, V45 / "MT8_poplight_pseudo_g2_s958/val_scores.npy", None, V45 / "MT8_poplight_pseudo_g2_s958/test_scores.npy"),
        ("LUPI3_NI2_pop",      True,  0.025, SCR / "lupi3_ni2_poplight/val_scores.npy", None, SCR / "lupi3_ni2_poplight/test_scores.npy"),
        ("NI5_pop",            True,  0.020, V45 / "Gen7_flagships/NI5_poplight_next2_d320/val_scores_qsm.npy", None, V45 / "Gen7_flagships/NI5_poplight_next2_d320/test_scores_qsm.npy"),
        ("NI2_pop_fm",         True,  0.020, V45 / "Gen7_flagships/NI2_poplight_next_fm/val_scores_qsm.npy", None, V45 / "Gen7_flagships/NI2_poplight_next_fm/test_scores_qsm.npy"),
        ("NI2_E60_tr",         False, 0.035, SCR / "ni2_full_g4_e60/val_scores_qsm.npy", None, SCR / "ni2_full_g4_e60/test_scores_qsm.npy"),
        ("NI2_POP_tr",         True,  0.035, SCR / "gen9_ni2_poplight/val_scores_qsm.npy", None, SCR / "gen9_ni2_poplight/test_scores_qsm.npy"),
        ("DCN_E60_tr",         False, 0.015, SCR / "dcn_v2_g4_e60/val_scores_qsm.npy", None, SCR / "dcn_v2_g4_e60/test_scores_qsm.npy"),
        ("SLATE_E52_tr",       False, 0.015, SCR / "slatepair_v2_g4_e52/val_scores_qsm.npy", None, SCR / "slatepair_v2_g4_e52/test_scores_qsm.npy"),
        ("SIM_E34_tr",         False, 0.015, SCR / "sim_qsm_g4_e34/val_scores_qsm.npy", None, SCR / "sim_qsm_g4_e34/test_scores_qsm.npy"),
        ("MT20_qsm",           False, 0.125, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/val_scores_qsm.npy", None, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/test_scores_qsm.npy"),
        ("MT20_tr",            False, 0.045, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/val_scores.npy", None, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/test_scores.npy"),
        ("MT5_tr",             False, 0.030, V45 / "MT5_full_g16_knots_g2_s955/val_scores.npy", None, V45 / "MT5_full_g16_knots_g2_s955/test_scores.npy"),
        ("LUPI_MT5",           False, 0.020, V45 / "LUPI_MT5_full_g16_knots_g2_s955/val_scores.npy", None, V45 / "LUPI_MT5_full_g16_knots_g2_s955/test_scores.npy"),
        ("MT12_tr",            False, 0.020, V45 / "MT12_full_luo_g16_pre2_knots_g3_s962/val_scores.npy", None, V45 / "MT12_full_luo_g16_pre2_knots_g3_s962/test_scores.npy"),
        ("MT11_tr",            False, 0.015, V45 / "MT11_full_luo_pre2_histaux_pseudo_g3_s961/val_scores.npy", None, V45 / "MT11_full_luo_pre2_histaux_pseudo_g3_s961/test_scores.npy"),
        ("MT17_tr",            False, 0.015, V45 / "MT17_edge_luo_g16_clean_s971/val_scores.npy", None, V45 / "MT17_edge_luo_g16_clean_s971/test_scores.npy"),
        ("DCN1_tr",            False, 0.015, V45 / "DCN1_full_g16_d256_tabm16_g6_s991/val_scores.npy", None, V45 / "DCN1_full_g16_d256_tabm16_g6_s991/test_scores.npy"),
        ("LUPI3_DCN_e60",      False, 0.015, SCR / "lupi3_dcn_v2_g4_e60/val_scores.npy", None, SCR / "lupi3_dcn_v2_g4_e60/test_scores.npy"),
        ("LUPI3_SLATE",        False, 0.015, SCR / "lupi3_slatepair_v2_g4_e52/val_scores.npy", None, SCR / "lupi3_slatepair_v2_g4_e52/test_scores.npy"),
        ("S1_LGB_384_Full",    False, 0.020, ASSETS / "s1_gbdt_384/val_S1_LGB_384_Full_g16v3.npy", None, ASSETS / "s1_gbdt_384/test_S1_LGB_384_Full_g16v3.npy"),
        ("S1_XGB_384_Full",    False, 0.015, ASSETS / "s1_gbdt_384/val_S1_XGB_384_Full_g16v3.npy", None, ASSETS / "s1_gbdt_384/test_S1_XGB_384_Full_g16v3.npy"),
        ("S1_LGB_274_Pop",     True,  0.015, ASSETS / "s1_gbdt_384/val_S1_LGB_274_Poplight.npy", None, ASSETS / "s1_gbdt_384/test_S1_LGB_274_Poplight.npy"),
    ]
    if a.keep_leaked_s1:
        s1_catalog.extend([
            ("S1_TabM420_KD",  False, 0.040, OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_KD_ens2.npy", None, OUT80 / "s1_tabm_dcn_kd/test_S1_TabM420_Full_KD_ens2.npy"),
            ("S1_TabM310_Pop", True,  0.035, OUT80 / "s1_tabm_dcn_kd/val_S1_TabM310_Pop_KD_ens2.npy", None, OUT80 / "s1_tabm_dcn_kd/test_S1_TabM310_Pop_KD_ens2.npy"),
            ("S1_LGB_KD420",   False, 0.035, OUT80 / "s1_trees_kd_420/val_S1_LGB_KD420_Full.npy", None, OUT80 / "s1_trees_kd_420/test_S1_LGB_KD420_Full.npy"),
            ("S1_CB_KD420",    False, 0.030, OUT80 / "s1_trees_kd_420/val_S1_CB_KD420_Full.npy", None, OUT80 / "s1_trees_kd_420/test_S1_CB_KD420_Full.npy"),
        ])

    names, is_pop, p_hints = [], [], []
    Sv_cols, Sw_cols, St_cols = [], [], []
    by_name = {}
    gen12_prefixes = ("G8_", "MT24_", "MT26_", "MT27_", "NI2_512_CKD", "NI2_512_RAND", "NI3_512_", "JAX_SF_", "OT3_", "OT4_", "S1_GPU1M_", "S1_LGB_v2_", "S1_XGB_v2_", "S1_LGB_v3_", "S1_XGB_v3_", "S1_LGB_LAM_", "S1_XGB_RNDCG_")
    luo_leak_names = {"NI4_FTreg", "MT11_tr", "MT12_tr", "MT17_tr"}
    for nm, ip, ph, vp, fp, tp in s1_catalog:
        assert "MT19" not in nm and "MT19" not in str(vp), f"BAN-LIST VIOLATION: {nm}"
        if a.purge_luo_leak and nm in luo_leak_names:
            continue
        if not (vp.exists() and tp.exists()):
            continue
        vv_raw = np.load(vp).astype(np.float64)
        vt_raw = np.load(tp).astype(np.float64)
        if not (np.isfinite(vv_raw).all() and np.isfinite(vt_raw).all()):
            print(f"  [WARN SKIP NON-FINITE] {nm}", flush=True)
            continue
        vv = fc(vv_raw, m_v)
        vt = fc(vt_raw, m_t)
        if fp is not None and fp.exists():
            fw_raw = np.load(fp).astype(np.float64)
            vw = fc(np.where(late_row_mask, fw_raw, vv_raw), m_v)
        else:
            vw = vv
        sd = max(float(vv.std()), 1e-8)
        names.append(nm); is_pop.append(ip); p_hints.append(ph)
        Sv_cols.append(vv / sd); Sw_cols.append(vw / sd); St_cols.append(vt / sd)
        by_name[nm] = (vv, vw, vt)

    s44_v, s44_t = ctx["s1_44_v"], ctx["s1_44_t"]
    sd44 = max(float(s44_v.std()), 1e-8)
    names.append("s1_44a"); is_pop.append(False); p_hints.append(0.06)
    Sv_cols.append(s44_v / sd44); Sw_cols.append(s44_v / sd44); St_cols.append(s44_t / sd44)
    by_name["s1_44a"] = (s44_v, s44_v, s44_t)

    Sv = np.column_stack(Sv_cols); Sw = np.column_stack(Sw_cols); St = np.column_stack(St_cols)
    is_pop = np.array(is_pop); p_hints = np.array(p_hints, dtype=np.float64)
    g12_loaded = [nm for nm in names if nm.startswith(gen12_prefixes)]
    print(f"[PILLAR 1 S1] Loaded {len(names)} clean Stage-1 models ({is_pop.sum()} Pop, {len(g12_loaded)} GEN-12 Pure-ScrollMLE/CleanKD!)", flush=True)
    print(f"  [GEN-12 ACTIVE]: {', '.join(g12_loaded)}", flush=True)

    # =========================================================================
    # PILLAR 2: 292K ORTHOGONAL RESIDUALS (NOW WITH R15_MT24_PureScroll!!)
    # =========================================================================
    ni2_tr_ref = fc(np.load(SCR / "ni2_full_g4_e60/val_scores_qsm.npy").astype(np.float64), m_v)
    def pick_r11(base_nm: str):
        p3v, p3t = ASSETS / f"r11_v070_orth/val_{base_nm}_g16v3.npy", ASSETS / f"r11_v070_orth/test_{base_nm}_g16v3.npy"
        pov, pot = ASSETS / f"r11_v070_orth/val_{base_nm}_oldg16.npy", ASSETS / f"r11_v070_orth/test_{base_nm}_oldg16.npy"
        if not p3v.exists(): return None, None
        if pov.exists():
            q3 = qsm_loss_np(ni2_tr_ref + 0.25 * fc(np.load(p3v).astype(np.float64), m_v), y_v, m_v, late_v)
            qo = qsm_loss_np(ni2_tr_ref + 0.25 * fc(np.load(pov).astype(np.float64), m_v), y_v, m_v, late_v)
            return (pov, pot) if qo < q3 else (p3v, p3t)
        return p3v, p3t

    res_specs = [
        # NEW GEN-12 OMEGA: 4-Family Exact-QSM Residuals directly above 0.40201 gen11_super_teacher (scroll=0.65)!
        # R17_Omega_* removed (falsified: in-sample gen11_super_teacher residual on train_292k regressed VAL QSM +0.02779)
        # NEW GEN-12: 100% Pure Scroll-MLE v2 MT24 Residuals (modest RV weight so we don't dilute NI2-residuals; full signal goes to Stage-3 Panel!)
        ("R16_CS_LGB",       0.060, False, OUT80 / "r16_cleansuper_orth/val_R16_CS_LGB_Full.npy",    OUT80 / "r16_cleansuper_orth/test_R16_CS_LGB_Full.npy"),
        ("R16_CS_XGB",       0.060, False, OUT80 / "r16_cleansuper_orth/val_R16_CS_XGB_Full.npy",    OUT80 / "r16_cleansuper_orth/test_R16_CS_XGB_Full.npy"),
        ("R16_CS_CB",        0.055, False, OUT80 / "r16_cleansuper_orth/val_R16_CS_CB_Full.npy",     OUT80 / "r16_cleansuper_orth/test_R16_CS_CB_Full.npy"),
        ("R16_CS_TruePop",   0.055, True,  OUT80 / "r16_cleansuper_orth/val_R16_CS_LGB_TruePop.npy", OUT80 / "r16_cleansuper_orth/test_R16_CS_LGB_TruePop.npy"),
        ("R15_MT24_LGB",     0.035, False, OUT80 / "r15_mt24_purescroll/val_R15_MT24_LGB_Full.npy", OUT80 / "r15_mt24_purescroll/test_R15_MT24_LGB_Full.npy"),
        ("R15_MT24_XGB",     0.035, False, OUT80 / "r15_mt24_purescroll/val_R15_MT24_XGB_Full.npy", OUT80 / "r15_mt24_purescroll/test_R15_MT24_XGB_Full.npy"),
        ("R15_MT24_CB",      0.035, False, OUT80 / "r15_mt24_purescroll/val_R15_MT24_CB_Full.npy",  OUT80 / "r15_mt24_purescroll/test_R15_MT24_CB_Full.npy"),
        ("R15_MT24_TruePop", 0.035, True,  OUT80 / "r15_mt24_purescroll/val_R15_MT24_LGB_TruePop.npy", OUT80 / "r15_mt24_purescroll/test_R15_MT24_LGB_TruePop.npy"),
        # Proven v080/v070/v060 residuals
        ("R14_LGB_Full",     0.12, False, OUT80 / "r14_422_orth/val_R14_LGB_422_Full.npy", OUT80 / "r14_422_orth/test_R14_LGB_422_Full.npy"),
        ("R14_XGB_Full",     0.10, False, OUT80 / "r14_422_orth/val_R14_XGB_422_Full.npy", OUT80 / "r14_422_orth/test_R14_XGB_422_Full.npy"),
        ("R14_CB_Full",      0.09, False, OUT80 / "r14_422_orth/val_R14_CB_422_Full.npy",  OUT80 / "r14_422_orth/test_R14_CB_422_Full.npy"),
        ("R14_POP",          0.09, True,  OUT80 / "r14_422_orth/val_R14_LGB_312_Pop.npy",  OUT80 / "r14_422_orth/test_R14_LGB_312_Pop.npy"),
        ("R11_LGB_Full",     0.10, False, *pick_r11("R11_LGB_Full")),
        ("R12_XGB_Full",     0.09, False, *pick_r11("R12_XGB_Full")),
        ("R12_CB_Full",      0.07, False, *pick_r11("R12_CB_Full")),
        ("R11_POP",          0.08, True,  ASSETS / "r11_v070_orth/val_R11_LGB_Poplight.npy", ASSETS / "r11_v070_orth/test_R11_LGB_Poplight.npy"),
        ("R7_LGB",           0.08, False, SCR / "r7_v060_orth/val_R7_LGB_ExactQSM.npy", SCR / "r7_v060_orth/test_R7_LGB_ExactQSM.npy"),
        ("R7_XGB",           0.06, False, SCR / "r7_v060_orth/val_R7_XGB_ExactQSM_d6.npy", SCR / "r7_v060_orth/test_R7_XGB_ExactQSM_d6.npy"),
        ("R7_CB",            0.07, False, SCR / "r7_v060_orth/val_R7_CB_QSM_d7.npy", SCR / "r7_v060_orth/test_R7_CB_QSM_d7.npy"),
        ("R7_POP",           0.05, True,  SCR / "r7_v060_orth/val_R7_POPLIGHT_LGB_QSM.npy", SCR / "r7_v060_orth/test_R7_POPLIGHT_LGB_QSM.npy"),
        ("R8_ET",            0.05, False, SCR / "r8_v060_ndcg/val_R8_LGB_ExtraTrees_QSM.npy", SCR / "r8_v060_ndcg/test_R8_LGB_ExtraTrees_QSM.npy"),
        ("R8_XGB_LG",        0.04, False, SCR / "r8_v060_ndcg/val_R8_XGB_LossGuide_QSM.npy", SCR / "r8_v060_ndcg/test_R8_XGB_LossGuide_QSM.npy"),
        ("R9_POP_ET",        0.03, True,  SCR / "r9_v060_poplight_et/val_R9_POPLIGHT_ExtraTrees_QSM.npy", SCR / "r9_v060_poplight_et/test_R9_POPLIGHT_ExtraTrees_QSM.npy"),
        ("R9_POP_CB",        0.03, True,  SCR / "r9_v060_poplight_et/val_R9_POPLIGHT_CB_QSM.npy", SCR / "r9_v060_poplight_et/test_R9_POPLIGHT_CB_QSM.npy"),
    ]
    rv0_v, rv0_t = ctx["rv0"]
    rv0_sd = float(rv0_v.std())
    r_solo_v = np.zeros_like(rv0_v); r_solo_t = np.zeros_like(rv0_t); ws_s = 0.0
    r_priv_v = np.zeros_like(rv0_v); r_priv_t = np.zeros_like(rv0_t); ws_p = 0.0
    r_loaded = []
    for nm, wt, ip, vp, tp in res_specs:
        if vp is None or not (vp.exists() and tp.exists()):
            continue
        vv = fc(np.load(vp).astype(np.float64), m_v); vt = fc(np.load(tp).astype(np.float64), m_t)
        c_rv = float(np.corrcoef(vv, rv0_v)[0, 1])
        if c_rv < 0.05:
            print(f"  [PILLAR 2 SKIP WEAK] {nm}: corr(rv0)={c_rv:+.4f}", flush=True)
            continue
        sc = 1.0 / max(float(vv.std()), 1e-8)
        by_name[nm] = (vv, vv, vt)
        r_loaded.append(nm)
        r_solo_v += wt * vv * sc; r_solo_t += wt * vt * sc; ws_s += wt
        wp = wt * (1.8 if ip else 0.75)
        r_priv_v += wp * vv * sc; r_priv_t += wp * vt * sc; ws_p += wp
    r_solo_v /= ws_s; r_solo_t /= ws_s; r_priv_v /= ws_p; r_priv_t /= ws_p
    rv_solo_v = rv0_v + 0.35 * (r_solo_v * (rv0_sd / max(float(r_solo_v.std()), 1e-8)))
    rv_solo_t = rv0_t + 0.35 * (r_solo_t * (rv0_sd / max(float(r_solo_v.std()), 1e-8)))
    rv_priv_v = rv0_v + 0.35 * (r_priv_v * (rv0_sd / max(float(r_priv_v.std()), 1e-8)))
    rv_priv_t = rv0_t + 0.35 * (r_priv_t * (rv0_sd / max(float(r_priv_v.std()), 1e-8)))
    print(f"[PILLAR 2 RV] Loaded {len(r_loaded)} residuals | R15_MT24={[x for x in r_loaded if x.startswith('R15_')]}", flush=True)

    # =========================================================================
    # PILLAR 3: FRESHNESS-NEUTRALIZED CP (wcp0 + v13 + v14 + v17 + v18/v19 + v20b LGB/XGB/CB!)
    # =========================================================================
    has_v_m, has_t_m = A["has_v"] > 0.5, A["has_t"] > 0.5
    wcp0_v, wcp0_t = ctx["wcp0"]
    wcp0_sd = float(ctx["wcp0_sd"])
    v13_v = np.load(SCR / "counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCR / "counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v14_v = 0.55 * np.load(SCR / "counter_v14_gen10/val_V13_LGB_ExactQSM.npy").astype(np.float64) + 0.45 * np.load(SCR / "counter_v14_gen10/val_V13_CB_QSM.npy").astype(np.float64)
    v14_t = 0.55 * np.load(SCR / "counter_v14_gen10/test_V13_LGB_ExactQSM.npy").astype(np.float64) + 0.45 * np.load(SCR / "counter_v14_gen10/test_V13_CB_QSM.npy").astype(np.float64)
    v17_v = np.load(ASSETS / "cplg_v17_bp2_ens3/val_v17_bp2_ens3.npy").astype(np.float64)
    v17_t = np.load(ASSETS / "cplg_v17_bp2_ens3/test_v17_bp2_ens3.npy").astype(np.float64)

    v13_hv, v13_ht = align_cp_freshness(v13_v, v13_t, wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd)
    v14_hv, v14_ht = align_cp_freshness(v14_v, v14_t, wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd)
    v17_hv, v17_ht = align_cp_freshness(v17_v, v17_t, wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd)

    d18, d19, d20 = GPU_OUT / "cplg_v18_gpu", GPU_OUT / "cplg_v19_gpu", OUT80 / "cplg_v20b_scrollmle"
    lgb_raw_v = 0.35 * np.load(d18 / "val_v18_lgb_qsm.npy").astype(np.float64) + 0.65 * np.load(d19 / "val_v18_lgb_qsm.npy").astype(np.float64)
    lgb_raw_t = 0.35 * np.load(d18 / "test_v18_lgb_qsm.npy").astype(np.float64) + 0.65 * np.load(d19 / "test_v18_lgb_qsm.npy").astype(np.float64)
    xgb_raw_v = 0.35 * np.load(d18 / "val_v18_xgb_qsm.npy").astype(np.float64) + 0.65 * np.load(d19 / "val_v18_xgb_qsm.npy").astype(np.float64)
    xgb_raw_t = 0.35 * np.load(d18 / "test_v18_xgb_qsm.npy").astype(np.float64) + 0.65 * np.load(d19 / "test_v18_xgb_qsm.npy").astype(np.float64)
    v18l_hv, v18l_ht = align_cp_freshness(lgb_raw_v, lgb_raw_t, wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd)
    v18x_hv, v18x_ht = align_cp_freshness(xgb_raw_v, xgb_raw_t, wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd)
    v18_hv = 0.74 * v18l_hv + 0.26 * v18x_hv
    v18_ht = 0.74 * v18l_ht + 0.26 * v18x_ht

    # v20b, v22_MT24 & v23_Round2 (TransGraph v2!) Scroll-MLE v2 3-paradigm CP (LGB + XGB + CB Oblivious!)
    d22 = COLAB_OUT / "cplg_v22_mt24_purescroll"
    d23 = COLAB_OUT / "cplg_v23_round2_tgv2"
    def _load_3p(d_dir: Path):
        pv, pt = [], []
        for fn, wt in [("v18_lgb_qsm.npy", 0.45), ("v18_xgb_qsm.npy", 0.30), ("v18_cb_qsm.npy", 0.25)]:
            if (d_dir / f"val_{fn}").exists():
                av, at = align_cp_freshness(
                    np.load(d_dir / f"val_{fn}").astype(np.float64),
                    np.load(d_dir / f"test_{fn}").astype(np.float64),
                    wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd,
                )
                pv.append(wt * av); pt.append(wt * at)
        return (np.sum(pv, axis=0), np.sum(pt, axis=0)) if pv else None
    p20, p22, p23 = _load_3p(d20), _load_3p(d22), _load_3p(d23)
    v20_parts_v = [1] if p20 is not None else []
    cp_new = [(w, p) for w, p in [(0.30, p20), (0.35, p22), (0.55, p23)] if p is not None]
    if cp_new:
        wt_n = sum(w for w, _ in cp_new)
        v20_hv = sum(w * p[0] for w, p in cp_new) / wt_n
        v20_ht = sum(w * p[1] for w, p in cp_new) / wt_n
        mix_new = 0.65 if p23 is not None else 0.55
        v18_hv = (1.0 - mix_new) * v18_hv + mix_new * v20_hv
        v18_ht = (1.0 - mix_new) * v18_ht + mix_new * v20_ht

    cp_raw_v = 0.33 * wcp0_v + 0.14 * v13_hv + 0.14 * v14_hv + 0.11 * v17_hv + 0.28 * v18_hv
    cp_raw_t = 0.33 * wcp0_t + 0.14 * v13_ht + 0.14 * v14_ht + 0.11 * v17_ht + 0.28 * v18_ht
    cp_v, cp_t = align_cp_freshness(cp_raw_v, cp_raw_t, wcp0_v, wcp0_t, has_v_m, has_t_m, fr_v, fr_t, wcp0_sd)

    # Load TransGraph-Net v2.5 (Round-2 TGv2) + v2.4 (Scroll-MLE v2) + v2.3 strictly for Stage-3 Panel!
    tg_v_list, tg_t_list = [], []
    for pdir in (COLAB_OUT / "tgv25_round2", COLAB_OUT / "tgv24_l4_scrollmle_r2", GPU_OUT / "tgv23_gpu"):
        if (pdir / "val_tgv2.npy").exists() and (pdir / "test_tgv2.npy").exists():
            tg_v_list.append(np.load(pdir / "val_tgv2.npy").astype(np.float64))
            tg_t_list.append(np.load(pdir / "test_tgv2.npy").astype(np.float64))
    has_tg = len(tg_v_list) > 0
    if has_tg:
        tg_v = np.mean(tg_v_list, axis=0); tg_t = np.mean(tg_t_list, axis=0)
    print(f"[PILLAR 3 CP ] v20b_3paradigm={len(v20_parts_v)} | TG_panel={len(tg_v_list)} | val_fr_gap={cp_v[has_v_m&fr_v].mean()-cp_v[has_v_m&(~fr_v)].mean():+.4f} test_fr_gap={cp_t[has_t_m&fr_t].mean()-cp_t[has_t_m&(~fr_t)].mean():+.4f}", flush=True)

    # =========================================================================
    # PILLAR 4: LIVE PHYSICS + BLG24/LIVE4 + LUPI
    # =========================================================================
    live_phys_v = 0.45 * ctx["live"]["LG_ENS3"][0] + 0.35 * ctx["live"]["SLG_all"][0]
    live_phys_t = 0.45 * ctx["live"]["LG_ENS3"][1] + 0.35 * ctx["live"]["SLG_all"][1]
    blg_dir = SCR / "blg_v060/models"
    blgq_v = np.where(~has_v_m, fc(0.5 * (np.load(blg_dir / "val_BLG24_LGB_QSM.npy") + np.load(blg_dir / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blgq_t = np.where(~has_t_m, fc(0.5 * (np.load(blg_dir / "test_BLG24_LGB_QSM.npy") + np.load(blg_dir / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)
    lv4_v = np.where(~has_v_m, fc(np.load(blg_dir / "val_LIVE4_LGB_QSM.npy").astype(np.float64), m_v), 0.0)
    lv4_t = np.where(~has_t_m, fc(np.load(blg_dir / "test_LIVE4_LGB_QSM.npy").astype(np.float64), m_t), 0.0)
    lupi_v = fc(
        0.35 * fc(np.load(SCR / "lupi3_ni2_full_g4_e60/val_dz.npy").astype(np.float64), m_v)
        + 0.30 * fc(np.load(SCR / "lupi_mt18/val_dz.npy").astype(np.float64), m_v)
        + 0.20 * fc(np.load(SCR / "lupi3_slatepair_v2_g4_e52/val_dz.npy").astype(np.float64), m_v)
        + 0.15 * fc(np.load(SCR / "lupi3_ni2_poplight/val_dz.npy").astype(np.float64), m_v),
        m_v,
    )
    lupi_t = fc(
        0.35 * fc(np.load(SCR / "lupi3_ni2_full_g4_e60/test_dz.npy").astype(np.float64), m_t)
        + 0.30 * fc(np.load(SCR / "lupi_mt18/test_dz.npy").astype(np.float64), m_t)
        + 0.20 * fc(np.load(SCR / "lupi3_slatepair_v2_g4_e52/test_dz.npy").astype(np.float64), m_t)
        + 0.15 * fc(np.load(SCR / "lupi3_ni2_poplight/test_dz.npy").astype(np.float64), m_t),
        m_t,
    )
    lupi4_parts_v, lupi4_parts_t = [], []
    for lnm in ("lupi4_ni2_v512_full", "lupi4_ni2_v512_pop", "lupi4_ni2_e60", "lupi4_ni2_pop"):
        pv_dz = GPU_OUT / f"{lnm}/val_dz.npy"; pt_dz = GPU_OUT / f"{lnm}/test_dz.npy"
        if pv_dz.exists() and pt_dz.exists():
            lupi4_parts_v.append(fc(np.load(pv_dz).astype(np.float64), m_v))
            lupi4_parts_t.append(fc(np.load(pt_dz).astype(np.float64), m_t))
    if lupi4_parts_v:
        lupi_v = fc(0.45 * lupi_v + 0.55 * fc(np.mean(lupi4_parts_v, axis=0), m_v), m_v)
        lupi_t = fc(0.45 * lupi_t + 0.55 * fc(np.mean(lupi4_parts_t, axis=0), m_t), m_t)

    # =========================================================================
    # PILLAR 5: HIGH-PARITY STAGE-2 FEATURE MATRIX (exact clean cols)
    # =========================================================================
    pack_specs = [
        (SCRATCH / "v060_feats_fp16/val_ind_ex10.npy", SCRATCH / "v060_feats_fp16/test_ind_ex10.npy", None),
        (SCRATCH / "v060_feats_fp16/val_behav_ind.npy", SCRATCH / "v060_feats_fp16/test_behav_ind.npy", None),
        (SCRATCH / "v060_feats_fp16/val_cat_horizon6.npy", SCRATCH / "v060_feats_fp16/test_cat_horizon6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_ui_ind6.npy", SCRATCH / "v060_feats_fp16/test_ui_ind6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_sem_markov.npy", SCRATCH / "v060_feats_fp16/test_sem_markov.npy", None),
        (SCRATCH / "v060_feats_fp16/val_fdecomp6.npy", SCRATCH / "v060_feats_fp16/test_fdecomp6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_markov4.npy", SCRATCH / "v060_feats_fp16/test_markov4.npy", None),
        (SCRATCH / "v060_feats_fp16/val_slatephys11.npy", SCRATCH / "v060_feats_fp16/test_slatephys11.npy", None),
        (SCR / "foundation_rope_584m/val_found12.npy", SCR / "foundation_rope_584m/test_found12.npy", [0, 1, 4, 6, 8]),
        (SCR / "behav_metric/val_behav12.npy", SCR / "behav_metric/test_behav12.npy", [6, 7, 8]),
        (GPU_OUT / "foundation_v2_512/val_found12.npy", GPU_OUT / "foundation_v2_512/test_found12.npy", [0, 1, 2, 3, 4, 6, 8, 9]),
        (GPU_OUT / "behav_metric_256/val_behav12.npy", GPU_OUT / "behav_metric_256/test_behav12.npy", [1, 2, 6, 7, 8, 9]),
        (SCRATCH / "r7_v060_feats/val_v060_40c.npy", SCRATCH / "r7_v060_feats/test_v060_40c.npy", list(range(33, 40))),
        (SCRATCH / "v060_feats_fp16/val_pos_coec10.npy", SCRATCH / "v060_feats_fp16/test_pos_coec10.npy", [0, 1, 2, 3, 4, 5, 6, 9]),
        (ASSETS / "crowd_f15_v1/val_crowd8.npy", ASSETS / "crowd_f15_v1/test_crowd8.npy", [0, 1, 2, 3, 4, 5, 6]),
        (ASSETS / "transgraph_v1/val_lgv3_48.npy", ASSETS / "transgraph_v1/test_lgv3_48.npy", [1, 2, 3, 5, 6, 12, 13, 21, 22, 23, 25, 26, 42, 43]),
        (ASSETS / "hgran20_v1/val_hgran20.npy", ASSETS / "hgran20_v1/test_hgran20.npy", [0, 1, 3, 6, 8, 11, 15, 19]),
        (FRESH / "val_emb_drift14.npy", FRESH / "test_emb_drift14.npy", [1, 2, 3, 4, 5, 6, 7, 10, 12]),
        (FRESH / "val_freshpack_v2_20.npy", FRESH / "test_freshpack_v2_20.npy", [8, 9, 10, 11, 13, 19]),
        (FRESH / "val_edrift_v3_10.npy", FRESH / "test_edrift_v3_10.npy", [2, 3, 4, 5, 6, 7]),
        (FRESH / "val_bdrift10.npy", FRESH / "test_bdrift10.npy", [0, 2, 3, 5, 7]),
        (FRESH / "val_repost_sem20.npy", FRESH / "test_repost_sem20.npy", [5, 8, 11, 13, 16, 17, 19]),
        # Strictly purge hist_taste16[8..11]!
        (FRESH / "val_hist_taste16.npy", FRESH / "test_hist_taste16.npy", [0, 1, 2, 3, 7, 13, 14, 15]),
        (FRESH / "val_ih583_18.npy", FRESH / "test_ih583_18_tronly.npy", [1, 11]),
        (FRESH / "val_tr2cur_f_drift6.npy", FRESH / "test_tr2cur_f_drift6.npy", [1, 2, 3]),
        (FRESH / "val_seen_train2.npy", FRESH / "test_seen_train2.npy", [0, 1]),
        (FRESH / "val_dup_micro4.npy", FRESH / "test_dup_micro4.npy", [0, 1, 2, 3]),
        (FRESH / "val_live_ctr_v7.npy", FRESH / "test_live_ctr_v7.npy", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]),
        (FRESH / "val_hist583m_stats8.npy", FRESH / "test_hist583m_stats8.npy", [0, 1, 2, 3, 4, 5, 6, 7]),
        # Brand-new 246.7M Scroll-MLE Neural-Residual ItemEB, UserEB & Kriging (strictly feed_fresh_z, ZERO val labels!)
        (FRESH / "val_scrollmle_itemeb8.npy", FRESH / "test_scrollmle_itemeb8.npy", [0, 1, 2, 4, 5, 6, 7]),
        (FRESH / "val_scrollmle_krig14.npy", FRESH / "test_scrollmle_krig14.npy", [5, 10, 11, 13]),
        (FRESH / "val_scrollmle_usereb6.npy", FRESH / "test_scrollmle_usereb6.npy", [0, 1, 2, 3]),
        # Brand-new TransGraph-v2 (`lgv4_64`): fixed col 41 exp_away_comp + 16 forensic CP cols (4d test-density!)
        (OUT80 / "transgraph_v2/val_lgv4_64.npy", OUT80 / "transgraph_v2/test_lgv4_64.npy", [41] + list(range(48, 64))),
        # Note: tr583m_clicker_uemb10 audited & excluded from linear Ridge (hurt Qlf +0.00128 due to val/test cov 57%->51%).
    ]
    ex_v, ex_t = [], []
    g16_dv = np.clip(np.load(ASSETS / "g16_v3_clean/val_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/val_g16.npy").astype(np.float32), -5.0, 5.0)
    g16_dt = np.clip(np.load(ASSETS / "g16_v3_clean/test_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/test_g16.npy").astype(np.float32), -5.0, 5.0)
    xp_dv = np.clip(np.load(ASSETS / "g16_v3_clean/val_xp_imp_c50_ref.npy").astype(np.float32) - np.load("/data/avito_v049_cpu/hfeat/val/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
    xp_dt = np.clip(np.load(ASSETS / "g16_v3_clean/test_xp_imp_c50_ref.npy").astype(np.float32) - np.load("/data/avito_v049_cpu/hfeat/test/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
    ex_v.append(feed_fresh_z(np.hstack([g16_dv, xp_dv]), m_v, fr_v))
    ex_t.append(feed_fresh_z(np.hstack([g16_dt, xp_dt]), m_t, fr_t))
    rs_v = np.load(FRESH / "val_repost_sem20.npy"); rs_t = np.load(FRESH / "test_repost_sem20.npy")
    surge_v = (rs_v[:, 13] - rs_v[:, 8])[:, None]; surge_t = (rs_t[:, 13] - rs_t[:, 8])[:, None]
    base_ex_v = [surge_v, blgq_v[:, None].astype(np.float32), lv4_v[:, None].astype(np.float32), lupi_v[:, None].astype(np.float32)]
    base_ex_t = [surge_t, blgq_t[:, None].astype(np.float32), lv4_t[:, None].astype(np.float32), lupi_t[:, None].astype(np.float32)]
    ex_v.append(feed_z(np.hstack(base_ex_v), m_v)); ex_t.append(feed_z(np.hstack(base_ex_t), m_t))
    drift_keywords = ("emb_drift", "freshpack_v2", "edrift_v3", "bdrift", "ih583", "hist583m", "scrollmle", "tr583m_clicker", "same_split_recency", "tr2cur_f_drift", "behav_metric_256", "lgv4_64")
    for vp, tp, cols in pack_specs:
        if not (vp.exists() and tp.exists()): continue
        av, at = np.load(vp).astype(np.float32), np.load(tp).astype(np.float32)
        if cols is not None:
            av, at = av[:, cols], at[:, cols]
        if any(kw in str(vp) for kw in drift_keywords):
            ex_v.append(feed_fresh_z(av, m_v, fr_v)); ex_t.append(feed_fresh_z(at, m_t, fr_t))
        else:
            ex_v.append(feed_z(av, m_v)); ex_t.append(feed_z(at, m_t))
    XQv = np.hstack([A["XQv"]] + ex_v).astype(np.float32)
    XQt = np.hstack([A["XQt"]] + ex_t).astype(np.float32)
    print(f"[PILLAR 5 S2 ] XQv={XQv.shape} XQt={XQt.shape}", flush=True)

    # Structural H-Gating
    sl_v, _, sl_t = by_name.get("G6_SLATE_E52", by_name["SLATE_FTg4"])
    dc_v, _, dc_t = by_name.get("G6_DCN_E60", by_name["DCN_W1_FTlive"])
    si_v, _, si_t = by_name.get("G6_SIM_E34", by_name["SIM_E34_tr"])
    ni2_v, _, ni2_t = by_name.get("G6_NI2_E60", by_name["NI2_E60_FTg4"])
    m20_v, _, m20_t = by_name["MT20_tr"]
    mh0_v = np.repeat((h_v == 0).astype(np.float64), m_v); mh0_t = np.repeat((h_t == 0).astype(np.float64), m_t)
    mh1_v = np.repeat(((h_v >= 1) & (h_v <= 15)).astype(np.float64), m_v); mh1_t = np.repeat(((h_t >= 1) & (h_t <= 15)).astype(np.float64), m_t)
    hg_v = fc(0.32 * mh0_v * (0.50 * sl_v + 0.25 * dc_v + 0.15 * si_v + 0.10 * s44_v - ni2_v) + 0.10 * mh1_v * (0.65 * m20_v + 0.35 * si_v - ni2_v), m_v)
    hg_t = fc(0.32 * mh0_t * (0.50 * sl_t + 0.25 * dc_t + 0.15 * si_t + 0.10 * s44_t - ni2_t) + 0.10 * mh1_t * (0.65 * m20_t + 0.35 * si_t - ni2_t), m_t)

    s1_std_tgt = float(ctx["s1_std"])
    neg_v_pen = -3.0 * A["neg_v"].astype(np.float64)
    summary = {}

    for mode, pop_tgt, reg_s1, rv_v, rv_t in [
        (f"{a.tag}_solo", a.solo_pop, a.reg_s1, rv_solo_v, rv_solo_t),
        (f"{a.tag}_priv", max(a.solo_pop + 0.12, 0.44), a.reg_s1 * 1.6, rv_priv_v, rv_priv_t),
    ]:
        w_pr = p_hints.copy()
        w_pr[is_pop] *= pop_tgt / max(w_pr[is_pop].sum(), 1e-8)
        w_pr[~is_pop] *= (1.0 - pop_tgt) / max(w_pr[~is_pop].sum(), 1e-8)
        w_pr *= s1_std_tgt

        s1_oof = np.zeros(len(y_v), dtype=np.float64)
        ws = []
        off_v = rv_v + cp_v + live_phys_v + neg_v_pen
        for k in range(5):
            wk = fit_nonneg_simplex_qsm(Sv, y_v, m_v, (folds42 != k) & (~hit_feed), w_pr, is_pop, pop_tgt, reg_l2=reg_s1, offset=off_v, obj=a.obj)
            ws.append(wk)
            pk = Sv @ wk
            for f in np.flatnonzero(folds42 == k):
                s1_oof[co_v[f]:co_v[f + 1]] = pk[co_v[f]:co_v[f + 1]]
        w_fw = fit_nonneg_simplex_qsm(Sw, y_v, m_v, early_v & (~hit_feed), w_pr, is_pop, pop_tgt, reg_l2=reg_s1, offset=off_v, obj=a.obj)
        w_mu = np.mean(ws, axis=0)
        fac_s1 = s1_std_tgt / max(float(s1_oof.std()), 1e-8)
        s1_oof = fc(s1_oof * fac_s1, m_v)
        s1_fwd = fc((Sw @ w_fw) * (s1_std_tgt / max(float((Sw @ w_fw).std()), 1e-8)), m_v)
        s1_tst = fc((St @ w_mu) * fac_s1, m_t)

        pop_sh = w_mu[is_pop].sum() / max(w_mu.sum(), 1e-8)
        g12_sh = sum(w_mu[i] for i, nm in enumerate(names) if nm.startswith(gen12_prefixes)) / max(w_mu.sum(), 1e-8)

        # Optional 5-Pillar Joint OOF Calibration (a_s1, a_rv, a_cp, a_live, a_hg)!
        if a.pillar_calib:
            Pv = np.column_stack([s1_oof, rv_v, cp_v, live_phys_v, hg_v])
            Pf = np.column_stack([s1_fwd, rv_v, cp_v, live_phys_v, hg_v])
            Pt = np.column_stack([s1_tst, rv_t, cp_t, live_phys_t, hg_t])
            bvo = np.zeros(len(y_v), dtype=np.float64)
            ps = []
            for k in range(5):
                pk_w = fit_pillar_scales_qsm(Pv, y_v, m_v, (folds42 != k) & (~hit_feed), neg_v_pen, reg_l2=1200.0)
                ps.append(pk_w)
                bk = Pv @ pk_w
                for f in np.flatnonzero(folds42 == k):
                    bvo[co_v[f]:co_v[f + 1]] = bk[co_v[f]:co_v[f + 1]]
            p_fw = fit_pillar_scales_qsm(Pf, y_v, m_v, early_v & (~hit_feed), neg_v_pen, reg_l2=1200.0)
            p_mu = np.mean(ps, axis=0)
            bvf = Pf @ p_fw
            bto = Pt @ p_mu
            hg_eff_v = np.zeros_like(hg_v); hg_eff_t = np.zeros_like(hg_t)
            nocp_pre_v = bvo - p_mu[2] * cp_v
            nocp_pre_t = bto - p_mu[2] * cp_t
            cp_eff_v = p_mu[2] * cp_v
            p_str = f"calib(s1={p_mu[0]:.3f}, rv={p_mu[1]:.3f}, cp={p_mu[2]:.3f}, live={p_mu[3]:.3f}, hg={p_mu[4]:.3f})"
        else:
            bvo = s1_oof + rv_v + cp_v + live_phys_v
            bvf = s1_fwd + rv_v + cp_v + live_phys_v
            bto = s1_tst + rv_t + cp_t + live_phys_t
            hg_eff_v = hg_v; hg_eff_t = hg_t
            nocp_pre_v = s1_oof + rv_v + live_phys_v
            nocp_pre_t = s1_tst + rv_t + live_phys_t
            cp_eff_v = cp_v
            p_str = "fixed(1.0)"

        s2_regs = (65000.0, 110000.0) if a.obj == "sum_sm" else (45000.0, 70000.0)
        ds_o, ds_f, ds_t = cv_unified_s2_dual(bvo + neg_v_pen, bvf + neg_v_pen, XQv, XQt, y_v, m_v, folds42, hit_feed, early_v, regs=s2_regs, obj=("sum_sm" if a.obj == "sum_sm" else "qsm"))
        ds_t = fc(ds_t, m_t)

        anc_v = fc(bvo + ds_o + hg_eff_v, m_v)
        anc_f = fc(bvf + ds_f + hg_eff_v, m_v)
        anc_t = fc(bto + ds_t + hg_eff_t, m_t)
        nocp_v = fc(nocp_pre_v + ds_o + hg_eff_v, m_v)
        nocp_t = fc(nocp_pre_t + ds_t + hg_eff_t, m_t)

        w_vs_s2 = compute_unbiased_witnesses(
            anc_v, anc_f, nocp_v, cp_eff_v, anc_t, s2_ref_v, s2_ref_t, ref_nocp_v, ref_wcp_v,
            y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"],
        )
        w_vs_live = compute_unbiased_witnesses(
            anc_v, anc_f, nocp_v, cp_eff_v, anc_t, live_v, live_t, ref_nocp_v, ref_wcp_v,
            y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"],
        )
        w_norm = w_mu / max(w_mu.sum(), 1e-8)
        top_w = ", ".join(f"{nm}:{100*w:.1f}%" for nm, w in sorted(zip(names, w_norm), key=lambda x: -x[1])[:14])
        print(f"\n[{mode:18s} pop={100*pop_sh:4.1f}% gen12={100*g12_sh:4.1f}% | {p_str}]", flush=True)
        print(f"  TOP-W  : {top_w}", flush=True)
        print(f"  vs S2  : ALL={w_vs_s2['ALL']:.5f} ({w_vs_s2['dALL']:+.5f}±{w_vs_s2['seALL']:.5f}) PUB={w_vs_s2['dPUB']:+.5f} PRV={w_vs_s2['dPRV']:+.5f} LA={w_vs_s2['LATE']:.5f} ({w_vs_s2['dLATE']:+.5f}) FWD={w_vs_s2['FWD']:.5f} ({w_vs_s2['dFWD']:+.5f})", flush=True)
        print(f"  vs LIVE: ALL={w_vs_live['dALL']:+.5f}±{w_vs_live['seALL']:.5f} PUB={w_vs_live['dPUB']:+.5f} PRV={w_vs_live['dPRV']:+.5f} LA={w_vs_live['dLATE']:+.5f} FWD={w_vs_live['dFWD']:+.5f} M80={w_vs_live['dM80']:+.5f} H15={w_vs_live['dH15']:+.5f} ~FUT={w_vs_live['dNOFUT']:+.5f} XC={w_vs_live['dXCOLD']:+.5f}", flush=True)
        print(f"  QSM/PUB: Q={w_vs_s2['Q']:.5f} Ql={w_vs_s2['Ql']:.5f} Qlf={w_vs_s2['Qlf']:.5f} H1={w_vs_s2['H1']:.5f} | pD3={w_vs_s2['pD3']:+.5f} | df5={w_vs_s2['df5']:+.4f} dcp60={w_vs_s2['dcp']:+.4f} dfr60={w_vs_s2['dfr']:+.2f}% par={w_vs_s2['par']:.1f}%", flush=True)

        np.save(OUT / f"val_{mode}.npy", anc_v.astype(np.float32))
        np.save(OUT / f"val_{mode}_fwd.npy", anc_f.astype(np.float32))
        np.save(OUT / f"val_{mode}_nocp.npy", nocp_v.astype(np.float32))
        np.save(OUT / f"test_{mode}_nocp.npy", nocp_t.astype(np.float32))
        np.save(OUT / f"test_{mode}.npy", anc_t.astype(np.float32))
        summary[mode] = dict(vs_s2=w_vs_s2, vs_live=w_vs_live, pop_share=float(pop_sh), gen12_share=float(g12_sh), pillars=p_str)

    np.save(OUT / f"val_{a.tag}_cp.npy", cp_v.astype(np.float32))
    np.save(OUT / f"test_{a.tag}_cp.npy", cp_t.astype(np.float32))

    # Export clean rich Gen-12 Panel for Stage-3!
    panel_keys = [nm for nm in names if nm in by_name] + [k for k in r_loaded if k in by_name]
    pv_list = [by_name[k][0] for k in panel_keys] + [rv0_v, wcp0_v, v14_hv, v17_hv, cp_v, live_phys_v]
    pt_list = [by_name[k][2] for k in panel_keys] + [rv0_t, wcp0_t, v14_ht, v17_ht, cp_t, live_phys_t]
    if has_tg:
        pv_list.append(tg_v); pt_list.append(tg_t)
    np.save(OUT / f"val_{a.tag}_panel.npy", np.column_stack(pv_list).astype(np.float32))
    np.save(OUT / f"test_{a.tag}_panel.npy", np.column_stack(pt_list).astype(np.float32))
    (OUT / f"{a.tag}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[DONE {a.tag} in {time.time()-t0:.1f}s! Saved to {OUT}]", flush=True)


if __name__ == "__main__":
    main()
