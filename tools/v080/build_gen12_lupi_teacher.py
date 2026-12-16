#!/usr/bin/env python3
"""v080 GEN-12: Build 100% Zero-Val-Label Privileged LUPI Teacher on `val` for Round-2 `FT_reg_GOLD8 + LUPI4`!

HARD INVARIANTS:
  - ZERO validation labels (`val/target.npy`) are used in ANY constituent model or weight!
  - BANNED `MT19` and leaked `S1_TabM420_KD / S1_Trees_KD420` strictly EXCLUDED!
  - Automatically ingests EVERY landed Gen-12 Pure `Scroll-MLE v2` & Round-2 `CleanKD` zero-val-label flagship:
      * Round-2 CleanKD: `MT26-d384-6L-CleanKD (Full+Pop)`, `NI2-v512-CleanKD (Full+Pop)`, `JAX-SF-v6-d512-CleanKD (Full+Pop)`
      * Round-1 Pure Scroll-MLE v2: `MT24_PureScroll`, `JAX-SF-v6 (Full+Pop)`, `OneTrans-v3 (Full+Pop)`, `S1_GPU1M_PureScroll (Full+Pop CB+XGB)`
      * Clean v080/v060 Backbone: `NI2_v512 (Full+Pop)`, `NI2_e60`, `NI2_pop`, `MT20_tr`, `MT22_pop`, `MT10_pop`, `MT8_pop`, `DCN`, `SLATE`, `SIM`
      * Residuals + Live Physics: `R15_MT24_PureScroll`, `R14`, `R11/12`, `R7`, `LG_ENS3`, `SLG`
      * Privileged Future CP (LUPI variant): `wcp0 + v14 + v17 + v18/19 + v20b + CP_LG_v22_MT24 + TransGraph-Net v2.4`!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
V45 = Path("/data/avito_v045")
SCR60 = ROOT / "scratch/gpu_v060"
SCR = SCR60 / "outputs"
ASSETS = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
GPU = OUT80 / "gpu_outputs"
CO = OUT80 / "colab_outputs"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc


def main():
    ctx = load_all_assets()
    A = ctx["A"]
    y_v, m_v = A["y_v"], A["m_v"]
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0

    s1_specs = [
        # --- GEN-12 ROUND-2 CLEAN-KD (zero val labels! Principled capacity-tiered weights!) ---
        ("MT26_CKD_FULL",     0.32, GPU / "mt26_d384_6l_cleankd_full/val_scores_qsm.npy"),
        ("MT26_CKD_SWA",      0.16, GPU / "mt26_d384_6l_cleankd_full/val_scores_swa.npy"),
        ("MT26_CKD_POP",      0.18, GPU / "mt26_d384_6l_cleankd_pop/val_scores_qsm.npy"),
        ("NI2_512_CKD_FULL",  0.30, GPU / "ni2_v512_cleankd_full/val_scores_qsm.npy"),
        ("NI2_512_CKD_POP",   0.18, GPU / "ni2_v512_cleankd_pop/val_scores_qsm.npy"),
        ("JAX_SF_v6_d512_F",  0.11, CO / "jax_sf_v6_d512_cleankd_full/val_pred.npy"),
        ("JAX_SF_v6_d512_P",  0.09, CO / "jax_sf_v6_d512_cleankd_pop/val_pred.npy"),
        ("OT4_CKD_FULL",      0.10, CO / "onetrans_v4_cleankd_full/val_scores_qsm.npy"),
        ("OT4_CKD_POP",       0.08, CO / "onetrans_v4_cleankd_pop/val_scores_qsm.npy"),
        # --- GEN-12 ROUND-1 PURE SCROLL-MLE v2 (zero val labels!) ---
        ("MT24_PureScroll",   0.10, GPU / "mt24_d320_full_g16_purescroll/val_scores_qsm.npy"),
        ("JAX_SF_v6_FULL",    0.06, CO / "jax_sf_v6_full_posaux/val_pred.npy"),
        ("JAX_SF_v6_POP",     0.06, CO / "jax_sf_v6_pop_posaux/val_pred.npy"),
        ("OT3_FULL",          0.05, CO / "onetrans_v3_full_scrollmle/val_scores_qsm.npy"),
        ("OT3_POP",           0.05, CO / "onetrans_v3_pop_scrollmle/val_scores_qsm.npy"),
        ("S1_LGB_v3_CKD_F",   0.04, OUT80 / "s1_trees_v3_cleankd/val_S1_LGB_v2_CleanScroll_Full.npy"),
        ("S1_XGB_v3_CKD_F",   0.04, OUT80 / "s1_trees_v3_cleankd/val_S1_XGB_v2_CleanScroll_Full.npy"),
        ("S1_LGB_v3_CKD_P",   0.04, OUT80 / "s1_trees_v3_cleankd/val_S1_LGB_v2_CleanScroll_TruePop.npy"),
        ("S1_GPU1M_F_XGB",    0.03, CO / "s1_gbdt_1m_purescroll_full/val_S1_GPU1M_PureScroll_Full_XGB.npy"),
        ("S1_GPU1M_F_CB",     0.03, CO / "s1_gbdt_1m_purescroll_full/val_S1_GPU1M_PureScroll_Full_CB.npy"),
        ("S1_GPU1M_P_XGB",    0.03, CO / "s1_gbdt_1m_purescroll_pop/val_S1_GPU1M_PureScroll_Pop_XGB.npy"),
        ("S1_GPU1M_P_CB",     0.03, CO / "s1_gbdt_1m_purescroll_pop/val_S1_GPU1M_PureScroll_Pop_CB.npy"),
        # --- CLEAN GEN-11/10/7 ZERO-VAL-LABEL BACKBONE (NO MT19, NO KD420!) ---
        ("NI2_512_FULL_tr",   0.18, GPU / "ni2_v512_full/val_scores_qsm.npy"),
        ("NI2_512_POP_tr",    0.12, GPU / "ni2_v512_pop/val_scores_qsm.npy"),
        ("NI2_e60_tr",        0.10, SCR / "ni2_full_g4_e60/val_scores_qsm.npy"),
        ("NI2_pop_tr",        0.08, SCR / "gen9_ni2_poplight/val_scores_qsm.npy"),
        ("MT20_qsm",          0.28, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/val_scores_qsm.npy"),
        ("MT22_pop",          0.14, V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_scores_qsm.npy"),
        ("MT10_pop",          0.05, V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/val_scores.npy"),
        ("MT8_pop",           0.04, V45 / "MT8_poplight_pseudo_g2_s958/val_scores.npy"),
        ("DCN_e60_tr",        0.04, SCR / "dcn_v2_g4_e60/val_scores_qsm.npy"),
        ("SLATE_e52_tr",      0.04, SCR / "slatepair_v2_g4_e52/val_scores_qsm.npy"),
        ("SIM_e34_tr",        0.04, SCR / "sim_qsm_g4_e34/val_scores_qsm.npy"),
    ]
    s1_acc = np.zeros(len(y_v), dtype=np.float64)
    w_tot = 0.0
    used_s1 = []
    for nm, wt, vp in s1_specs:
        assert "MT19" not in nm and "MT19" not in str(vp) and "KD420" not in nm
        if not vp.exists():
            continue
        v = fc(np.load(vp).astype(np.float64), m_v)
        if not np.isfinite(v).all():
            continue
        s1_acc += wt * (v / max(float(v.std()), 1e-8))
        w_tot += wt
        used_s1.append(nm)
    s1_std_tgt = float(ctx["s1_std"])
    s1_v = fc((s1_acc / w_tot) * (s1_std_tgt / max(float((s1_acc / w_tot).std()), 1e-8)), m_v)

    # Zero-val-label residuals + live physics
    rv0_v = ctx["rv0"][0]
    rv0_sd = float(rv0_v.std())
    r_specs = [
        (0.14, OUT80 / "r16_cleansuper_orth/val_R16_CS_LGB_Full.npy"),
        (0.12, OUT80 / "r16_cleansuper_orth/val_R16_CS_XGB_Full.npy"),
        (0.10, OUT80 / "r16_cleansuper_orth/val_R16_CS_CB_Full.npy"),
        (0.10, OUT80 / "r15_mt24_purescroll/val_R15_MT24_LGB_Full.npy"),
        (0.08, OUT80 / "r15_mt24_purescroll/val_R15_MT24_XGB_Full.npy"),
        (0.08, OUT80 / "r15_mt24_purescroll/val_R15_MT24_CB_Full.npy"),
        (0.16, OUT80 / "r14_422_orth/val_R14_LGB_422_Full.npy"),
        (0.14, OUT80 / "r14_422_orth/val_R14_XGB_422_Full.npy"),
        (0.12, OUT80 / "r14_422_orth/val_R14_CB_422_Full.npy"),
        (0.12, ASSETS / "r11_v070_orth/val_R11_LGB_Full_g16v3.npy"),
        (0.10, SCR / "r7_v060_orth/val_R7_LGB_ExactQSM.npy"),
        (0.10, SCR / "r7_v060_orth/val_R7_CB_QSM_d7.npy"),
    ]
    r_acc = np.zeros(len(y_v), dtype=np.float64); rw = 0.0
    for wt, vp in r_specs:
        if not vp.exists():
            continue
        v = fc(np.load(vp).astype(np.float64), m_v)
        r_acc += wt * (v / max(float(v.std()), 1e-8)); rw += wt
    rv_v = rv0_v + 0.30 * (r_acc / max(rw, 1e-8)) * (rv0_sd / max(float((r_acc / max(rw, 1e-8)).std()), 1e-8)) if rw > 0 else rv0_v
    live_v = 0.45 * ctx["live"]["LG_ENS3"][0] + 0.35 * ctx["live"]["SLG_all"][0]
    teacher_nocp = fc(s1_v + rv_v + live_v, m_v)

    # Zero-val-label LUPI future CP component (wcp0 + v14 + v17 + v20b + CP_LG_v22_MT24 + TG_v24!)
    has_v = A["has_v"] > 0.5
    wcp0_v = ctx["wcp0"][0]
    wcp0_sd = float(ctx["wcp0_sd"])
    cp_parts = [wcp0_v]
    cp_wts = [0.32]
    for wt, p1, p2, p3 in [
        (0.12, SCR / "counter_v14_gen10/val_V13_LGB_ExactQSM.npy", SCR / "counter_v14_gen10/val_V13_CB_QSM.npy", None),
        (0.10, ASSETS / "cplg_v17_bp2_ens3/val_v17_bp2_ens3.npy", None, None),
        (0.16, OUT80 / "cplg_v20b_scrollmle/val_v18_lgb_qsm.npy", OUT80 / "cplg_v20b_scrollmle/val_v18_xgb_qsm.npy", OUT80 / "cplg_v20b_scrollmle/val_v18_cb_qsm.npy"),
        (0.20, CO / "cplg_v22_mt24_purescroll/val_v18_lgb_qsm.npy", CO / "cplg_v22_mt24_purescroll/val_v18_xgb_qsm.npy", CO / "cplg_v22_mt24_purescroll/val_v18_cb_qsm.npy"),
        (0.25, CO / "cplg_v23_round2_tgv2/val_v18_lgb_qsm.npy", CO / "cplg_v23_round2_tgv2/val_v18_xgb_qsm.npy", CO / "cplg_v23_round2_tgv2/val_v18_cb_qsm.npy"),
        (0.10, CO / "tgv24_l4_scrollmle_r2/val_tgv2.npy", None, None),
        (0.14, CO / "tgv25_round2/val_tgv2.npy", None, None),
    ]:
        arrs = [np.load(p).astype(np.float64) for p in (p1, p2, p3) if p is not None and p.exists()]
        if not arrs:
            continue
        v_cp = np.where(has_v, np.mean(arrs, axis=0), 0.0)
        cp_parts.append(v_cp * (wcp0_sd / max(float(v_cp[has_v].std()), 1e-8)))
        cp_wts.append(wt)
    cp_blend = sum(w * p for w, p in zip(cp_wts, cp_parts)) / sum(cp_wts)
    cp_blend = np.where(has_v, cp_blend * (wcp0_sd / max(float(cp_blend[has_v].std()), 1e-8)), 0.0)
    teacher_lupi = fc(teacher_nocp + cp_blend, m_v)

    for nm, sc in [("gen12_zero_val_leak_teacher_nocp", teacher_nocp), ("gen12_zero_val_leak_teacher_lupi", teacher_lupi)]:
        nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(sc, y_v, m_v, all_v))
        ql = float(qsm_loss_np(sc, y_v, m_v, late_v))
        np.save(OUT80 / f"{nm}.npy", sc.astype(np.float32))
        print(f"  [SAVED {nm:34s}] ZERO-SHOT VAL: ALL={nd.mean():.5f} LATE={nd[late_v].mean():.5f} Q={q:.5f} Ql={ql:.5f}", flush=True)
    print(f"  Used {len(used_s1)} zero-val-label S1 models + {len(cp_parts)} CP paradigms.", flush=True)


if __name__ == "__main__":
    main()
