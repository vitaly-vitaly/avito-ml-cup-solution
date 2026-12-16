#!/usr/bin/env python3
"""v090 Rapid Forensic Probe #2:
  (A) Probability-Space Bayesian Model Averaging (Mixture-of-Softmax / Power-Softmax / Rankit) vs Linear Logit Averaging
      across diverse paradigm families (Neural Sequence, Tree, Meta-v7, CP, LIVE)!
  (B) Individual Audit of ALL Existing High-Diversity Gen-12 Models (JAX TPU v6/v7, MT27-PLR-Omega, MT26, OneTrans-v4,
      S1 Omega LambdaRank/GradedNDCG) strictly ABOVE full 3-stage LIVE (`0.40819`)!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group

NN = ROOT / "artifacts/nn"
OUT80 = ROOT / "scratch/v080"
GPU_OUT = OUT80 / "gpu_outputs"
COLAB_OUT = OUT80 / "colab_outputs"


def fc(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    mu = np.add.reduceat(x, co[:-1]) / np.maximum(m, 1)
    return x - np.repeat(mu, m)


def feed_softmax(x: np.ndarray, m: np.ndarray, temp: float = 1.0) -> np.ndarray:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    s = x / temp
    mx = np.repeat(np.maximum.reduceat(s, st), m)
    ex = np.exp(np.clip(s - mx, -50.0, 0.0))
    sm = np.repeat(np.maximum(np.add.reduceat(ex, st), 1e-12), m)
    return ex / sm


def feed_rankit(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    out = np.empty_like(x, dtype=np.float64)
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        n = e - s
        ord_i = np.argsort(x[s:e], kind="mergesort")
        rk = np.empty(n, dtype=np.float64)
        rk[ord_i] = (np.arange(n, dtype=np.float64) + 0.5) / n
        out[s:e] = norm.ppf(rk)
    return out


def main():
    m = np.load(NN / "val/m.npy").astype(np.int32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    y = np.load(NN / "val/target.npy").astype(np.float64)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    fit_v, tune_v, late_v = val_splits(str(NN))
    all_v = m > 0
    long_v = m > 160
    xcold_v = (np.add.reduceat(fr_v.astype(np.float64), co[:-1]) / m) >= 0.50

    live = fc(np.load(ROOT / "runs/v090/repro/val_v090_repro_g3.npy").astype(np.float64), m)
    live_sd = float(live.std())
    nd0 = ndcg_by_group(y, live, m, (None,))["ndcg"]
    a0, l0, m160_0, xc0 = float(nd0.mean()), float(nd0[late_v].mean()), float(nd0[long_v].mean()), float(nd0[xcold_v].mean())
    q0, ql0 = float(qsm_loss_np(live, y, m, all_v)), float(qsm_loss_np(live, y, m, late_v))
    print(f"[LIVE REF] ALL={a0:.5f} LA={l0:.5f} M>160={m160_0:.5f} XC={xc0:.5f} | Q={q0:.5f} Ql={ql0:.5f}\n", flush=True)

    # -------------------------------------------------------------------------
    # PART A: Individual Audit of Existing Gen-12 + v090 Models Above LIVE!
    # -------------------------------------------------------------------------
    cands = [
        ("MT27_PLR_OMEGA_F",    COLAB_OUT / "mt27_d320_4l_plr_omega_full/val_scores_qsm.npy", COLAB_OUT / "mt27_d320_4l_plr_omega_full/test_scores_qsm.npy"),
        ("JAX_SF_v7_OMEGA_F",   COLAB_OUT / "jax_sf_v7_d512_omega_full/val_pred.npy",         COLAB_OUT / "jax_sf_v7_d512_omega_full/test_pred.npy"),
        ("JAX_SF_v6_d512_CKD",  COLAB_OUT / "jax_sf_v6_d512_cleankd_full/val_pred.npy",       COLAB_OUT / "jax_sf_v6_d512_cleankd_full/test_pred.npy"),
        ("JAX_SF_v6_d512_POP",  COLAB_OUT / "jax_sf_v6_d512_cleankd_pop/val_pred.npy",        COLAB_OUT / "jax_sf_v6_d512_cleankd_pop/test_pred.npy"),
        ("MT26_CKD_FULL_tr",    GPU_OUT / "mt26_d384_6l_cleankd_full/val_scores_qsm.npy",     GPU_OUT / "mt26_d384_6l_cleankd_full/test_scores_qsm.npy"),
        ("MT26_CKD_POP_tr",     GPU_OUT / "mt26_d384_6l_cleankd_pop/val_scores_qsm.npy",      GPU_OUT / "mt26_d384_6l_cleankd_pop/test_scores_qsm.npy"),
        ("G8_MT26_CKD_FULL",    COLAB_OUT / "ftreg_gold8_mt26_ckd_full/val_ft_scores.npy",    COLAB_OUT / "ftreg_gold8_mt26_ckd_full/test_ft_fullval_scores.npy"),
        ("G8_MT26_CKD_POP",     COLAB_OUT / "ftreg_gold8_mt26_ckd_pop/val_ft_scores.npy",     COLAB_OUT / "ftreg_gold8_mt26_ckd_pop/test_ft_fullval_scores.npy"),
        ("G8_NI2_512_CKD_F",    COLAB_OUT / "ftreg_gold8_ni2_v512_ckd_full/val_ft_scores.npy",COLAB_OUT / "ftreg_gold8_ni2_v512_ckd_full/test_ft_fullval_scores.npy"),
        ("G8_NI2_512_CKD_P",    COLAB_OUT / "ftreg_gold8_ni2_v512_ckd_pop/val_ft_scores.npy", COLAB_OUT / "ftreg_gold8_ni2_v512_ckd_pop/test_ft_fullval_scores.npy"),
        ("OT4_CKD_FULL_tr",     COLAB_OUT / "onetrans_v4_cleankd_full/val_scores_qsm.npy",    COLAB_OUT / "onetrans_v4_cleankd_full/test_scores_qsm.npy"),
        ("OT4_CKD_POP_tr",      COLAB_OUT / "onetrans_v4_cleankd_pop/val_scores_qsm.npy",     COLAB_OUT / "onetrans_v4_cleankd_pop/test_scores_qsm.npy"),
        ("S1_XGB_GRADED_NDCG",  OUT80 / "s1_omega_lambdarank/val_S1_XGB_GradedNDCG_243k.npy", OUT80 / "s1_omega_lambdarank/test_S1_XGB_GradedNDCG_243k.npy"),
        ("S1_XGB_RNDCG_D7",     OUT80 / "s1_omega_lambdarank/val_S1_XGB_RankNDCG_d7_Full243k.npy", OUT80 / "s1_omega_lambdarank/test_S1_XGB_RankNDCG_d7_Full243k.npy"),
        ("S1_XGB_RNDCG_POP243", OUT80 / "s1_omega_lambdarank/val_S1_XGB_RankNDCG_TruePop243k.npy", OUT80 / "s1_omega_lambdarank/test_S1_XGB_RankNDCG_TruePop243k.npy"),
        ("V90_MetaV7_K256",     ROOT / "runs/v090/gpu2/meta_v7_k256_gen11_solo/val_meta_v7_oof.npy", ROOT / "runs/v090/gpu2/meta_v7_k256_gen11_solo/test_meta_v7.npy"),
        ("V90_S1_LGB_DeconfL",  ROOT / "runs/v090/s1_trees_v090/val_S1_v090_LGB_DeconfLambda_Full.npy", ROOT / "runs/v090/s1_trees_v090/test_S1_v090_LGB_DeconfLambda_Full.npy"),
        ("V90_S1_XGB_DeconfN",  ROOT / "runs/v090/s1_trees_v090/val_S1_v090_XGB_DeconfNDCG_Full.npy", ROOT / "runs/v090/s1_trees_v090/test_S1_v090_XGB_DeconfNDCG_Full.npy"),
        ("V90_S1_CB_GodKD",     ROOT / "runs/v090/s1_trees_v090/val_S1_v090_CB_GodKD_WCat_Full.npy", ROOT / "runs/v090/s1_trees_v090/test_S1_v090_CB_GodKD_WCat_Full.npy"),
    ]
    print(f"{'Model':20s} | {'ALL':>7s} {'LA':>7s} {'Q':>7s} {'par':>5s} {'corr':>6s} | {'@5% dALL':>8s} {'dLA':>8s} {'dM160':>8s} {'dXC':>8s} {'dQ':>8s} {'dQl':>8s}", flush=True)
    print("-" * 116, flush=True)
    loaded = {}
    for nm, vp, tp in cands:
        if not vp.exists():
            continue
        vv = fc(np.load(vp).astype(np.float64), m)
        par = 100.0 * float(fc(np.load(tp).astype(np.float64), m_t).std()) / max(float(vv.std()), 1e-8) if tp.exists() else 0.0
        corr = float(np.corrcoef(vv, live)[0, 1])
        nd_s = ndcg_by_group(y, vv, m, (None,))["ndcg"]
        q_s = float(qsm_loss_np(vv, y, m, all_v))
        vv_sc = vv * (live_sd / max(float(vv.std()), 1e-8))
        sc5 = 0.95 * live + 0.05 * vv_sc
        nd5 = ndcg_by_group(y, sc5, m, (None,))["ndcg"]
        q5, ql5 = float(qsm_loss_np(sc5, y, m, all_v)), float(qsm_loss_np(sc5, y, m, late_v))
        print(f"{nm:20s} | {nd_s.mean():7.5f} {nd_s[late_v].mean():7.5f} {q_s:7.5f} {par:4.1f}% {corr:6.4f} | {nd5.mean()-a0:+8.5f} {nd5[late_v].mean()-l0:+8.5f} {nd5[long_v].mean()-m160_0:+8.5f} {nd5[xcold_v].mean()-xc0:+8.5f} {q5-q0:+8.5f} {ql5-ql0:+8.5f}", flush=True)
        loaded[nm] = vv_sc

    # -------------------------------------------------------------------------
    # PART B: LOGIT-SPACE vs PROBABILITY-SPACE BMA (Mixture-of-Softmax) vs RANKIT!
    # Combine LIVE + diverse orthogonal families (`V90_S1_Trees`, `JAX_SF_v7`, `MT27_PLR`, `V90_MetaV7`)!
    # -------------------------------------------------------------------------
    print("\n=== PART B: LOGIT-AVERAGING vs PROBABILITY-SPACE BMA (MIXTURE-OF-SOFTMAX) vs RANKIT ===", flush=True)
    # Build a clean 5-model diverse pool if present
    pool = [("LIVE", live, 0.78)]
    for nm, wt in [("V90_MetaV7_K256", 0.08), ("MT27_PLR_OMEGA_F", 0.05), ("JAX_SF_v7_OMEGA_F", 0.04), ("V90_S1_XGB_DeconfN", 0.025), ("V90_S1_CB_GodKD", 0.025)]:
        if nm in loaded:
            pool.append((nm, loaded[nm], wt))
    wsum = sum(w for _, _, w in pool)
    pool = [(nm, sc, w / wsum) for nm, sc, w in pool]
    print("Pool:", [(nm, round(w, 3)) for nm, _, w in pool], flush=True)

    # 1. Standard Linear Logit Average
    s_lin = sum(w * sc for _, sc, w in pool)
    # 2. Pure Mixture-of-Softmax BMA (log(sum w_m * softmax(s_m / T))) for T in [0.7, 0.85, 1.0, 1.25, 1.5]
    # 3. Hybrid Logit + BMA
    # 4. Pure Rankit Average
    def report(tag, sc):
        nd = ndcg_by_group(y, sc, m, (None,))["ndcg"]
        qa = float(qsm_loss_np(sc, y, m, all_v))
        ql = float(qsm_loss_np(sc, y, m, late_v))
        print(f"  {tag:24s} | ALL={nd.mean():.5f} ({nd.mean()-a0:+.5f}) LA={nd[late_v].mean():.5f} ({nd[late_v].mean()-l0:+.5f}) M160={nd[long_v].mean()-m160_0:+.5f} XC={nd[xcold_v].mean()-xc0:+.5f} | Q={qa:.5f} ({qa-q0:+.5f}) Ql={ql:.5f} ({ql-ql0:+.5f})", flush=True)

    report("Linear Logit Avg", s_lin)
    for T in (0.75, 0.90, 1.00, 1.15, 1.35):
        p_mix = sum(w * feed_softmax(sc, m, temp=T) for _, sc, w in pool)
        s_bma = np.log(np.maximum(p_mix, 1e-12)) * T
        report(f"Prob-BMA (T={T:.2f})", s_bma)
    s_rk = sum(w * feed_rankit(sc, m) for _, sc, w in pool)
    report("Rankit Avg", s_rk)
    # Also test LIVE + BMA(50/50 with Linear)
    p_mix1 = sum(w * feed_softmax(sc, m, temp=1.0) for _, sc, w in pool)
    s_bma1 = fc(np.log(np.maximum(p_mix1, 1e-12)), m)
    s_hyb = 0.5 * s_lin + 0.5 * s_bma1
    report("50/50 Linear+BMA(T=1)", s_hyb)


if __name__ == "__main__":
    main()
