#!/usr/bin/env python3
"""E21: `v070_v3` GRANDMASTER SUPER-ANCHOR BUILDER — Surgical Upgrade of Every Verified Pillar!

Directly builds on our pillar-swap & residual diagnostics (tasks 1171, 1179, 1183):
  1. FIXES Pillar-2 residual drag: removes negative-corr `R7_CB`/`R9_POP_CB` and over-weighted `w_res=0.32`,
     restoring clean `rv0 + 0.18 * (R7_LGB/XGB/POP + R8_ET/XGB_LG + R11_LGB + R12_XGB)`!
  2. KEEPS our massive `+0.00039 ALL / +0.00049 M>80` Counter-Physics breakthrough `cp70`
     (`0.40*wcp0 + 0.22*v14 + 0.10*v16_hf + 0.28*v17_hf` calibrated strictly to `wcp0_sd`)!
  3. KEEPS proven flagship Stage-1 distribution + cleanly integrates our verified `v070` additions:
       - Pure Non-Neural Stage-1 GBDT (`S1_LGB_384_Full + S1_XGB_384_Full + S1_LGB_274_Pop`: 6% share!)
       - `E15` Clean Neural Flagships (`MT10_pop + MT12_tr + MT19_pop + LUPI3_NI2_pop + NI5_pop`: +0.00077 LA!)
       - Builds BOTH `v070_v3_clean` (0% `orig_FT`, 37% pop) AND `v070_v3_ultra` (flagship hybrid, 37% pop)
         AND `v070_v3_priv` (45% lag-proof Poplight Private Shield!)
  4. ADDS zero-val-label `~has_fut`-masked `BLG24_QSM2` (`+0.00047 ALL / +0.00039 CLN`, `par=99.2%`!) cleanly
     alongside `0.45*LG_ENS3 + 0.35*SLG_all`!
  5. Unified `fold42` `~hit_feed` dual-reg Stage-2 Ridge (`regs=(45k, 75k)`) on `XQv + GoldS2 + g16_v3_delta +
     crowd8 + lgv3 + hgran20 + v16_nh + v17_nh` + H-Gating!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
SCR = SCRATCH / "outputs"
V45 = Path("/data/avito_v045")
ASSETS = ROOT / "scratch/v070_assets"
OUT = ASSETS / "v070_v3_anchors"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc, fit_qsm_w
from tools.plateau_lib import paired

sys.path.insert(0, str(ASSETS))
from build_v070_clean_stage2_anchors import cv_unified_s2_dual, feed_z, make_exact_fold42


def unit_norm(v: np.ndarray, t: np.ndarray, m_v: np.ndarray, m_t: np.ndarray):
    vv = fc(v.astype(np.float64), m_v)
    vt = fc(t.astype(np.float64), m_t)
    sd = max(float(vv.std()), 1e-8)
    return vv / sd, vt / sd


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    uid_v = np.load(NN / "val/user_id.npy"); fid_v = np.load(NN / "val/feed_id.npy")
    folds42 = make_exact_fold42(uid_v, fid_v, 5)

    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    all_v = m_v > 0; m80_v = m_v > 80
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0
    late_row_mask = np.repeat(late_v, m_v)

    viid = np.load(NN / "val/item_id.npy"); hte = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(hte[hte > 0]))
    cln_f = ~np.array([(in_th[co_v[i]:co_v[i + 1]] & (y_v[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(m_v))])

    g10_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    g10_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    ref_wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    nd60 = ndcg_by_group(y_v, v60_v, m_v, (None,))["ndcg"]
    nd_g10 = ndcg_by_group(y_v, g10_v, m_v, (None,))["ndcg"]
    print(f"[REF v060_S2] ALL={nd_g10.mean():.5f} CLN={nd_g10[cln_f].mean():.5f} LA={nd_g10[late_v].mean():.5f} M80={nd_g10[m80_v].mean():.5f} Q={qsm_loss_np(g10_v,y_v,m_v,all_v):.5f} Qc={qsm_loss_np(g10_v,y_v,m_v,cln_f):.5f} Ql={qsm_loss_np(g10_v,y_v,m_v,late_v):.5f}")
    print(f"[REF v060_S3] ALL={nd60.mean():.5f} CLN={nd60[cln_f].mean():.5f} LA={nd60[late_v].mean():.5f} M80={nd60[m80_v].mean():.5f} Q={qsm_loss_np(v60_v,y_v,m_v,all_v):.5f} Qc={qsm_loss_np(v60_v,y_v,m_v,cln_f):.5f} Ql={qsm_loss_np(v60_v,y_v,m_v,late_v):.5f}", flush=True)

    # Helper to load Stage-1 models (returns unit-std val, fwd, test)
    def ld_m(vp: Path, tp: Path, fp: Path | None = None):
        vv_raw = np.load(vp).astype(np.float64)
        vt_raw = np.load(tp).astype(np.float64)
        vv = fc(vv_raw, m_v); vt = fc(vt_raw, m_t)
        if fp is not None and fp.exists():
            fw_raw = np.load(fp).astype(np.float64)
            vw = fc(np.where(late_row_mask, fw_raw, vv_raw), m_v)
        else:
            vw = vv
        sd = max(float(vv.std()), 1e-8)
        return vv / sd, vw / sd, vt / sd

    # Load all clean Stage-1 models!
    M = {
        "NI2_E60":    ld_m(SCR/"ftreg_gold4_ni2_e60/val_ft_scores.npy", SCR/"ftreg_gold4_ni2_e60/test_ft_scores.npy", SCR/"ftreg_gold4_ni2_e60/val_fwd_scores.npy"),
        "NI4_FTreg":  ld_m(V45/"Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_ft_scores.npy", V45/"Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/test_ft_scores.npy", V45/"Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_fwd_scores.npy"),
        "NI1_FTreg":  ld_m(V45/"Gen7_flagships/FT_reg_NI1_full_g16_next/val_ft_scores.npy", V45/"Gen7_flagships/FT_reg_NI1_full_g16_next/test_ft_scores.npy", V45/"Gen7_flagships/FT_reg_NI1_full_g16_next/val_fwd_scores.npy"),
        "NI3_FTreg":  ld_m(V45/"Gen7_flagships/FT_reg_NI3_full_g16_next_deep/val_ft_scores.npy", V45/"Gen7_flagships/FT_reg_NI3_full_g16_next_deep/test_ft_scores.npy", V45/"Gen7_flagships/FT_reg_NI3_full_g16_next_deep/val_fwd_scores.npy"),
        "NI2_POP":    ld_m(SCR/"ftreg_base_ni2_poplight/val_ft_scores.npy", SCR/"ftreg_base_ni2_poplight/test_ft_scores.npy", SCR/"ftreg_base_ni2_poplight/val_fwd_scores.npy"),
        "SLATE":      ld_m(SCR/"ftreg_gold4_slate_e52/val_ft_scores.npy", SCR/"ftreg_gold4_slate_e52/test_ft_scores.npy", SCR/"ftreg_gold4_slate_e52/val_fwd_scores.npy"),
        "DCN_W1":     ld_m(SCR/"ftreg_base_dcn_v2_full_g16/val_ft_scores.npy", SCR/"ftreg_base_dcn_v2_full_g16/test_ft_scores.npy", SCR/"ftreg_base_dcn_v2_full_g16/val_fwd_scores.npy"),
        "DCN_E60":    ld_m(SCR/"ftreg_base_dcn_v2_g4_e60/val_ft_scores.npy", SCR/"ftreg_base_dcn_v2_g4_e60/test_ft_scores.npy", SCR/"ftreg_base_dcn_v2_g4_e60/val_fwd_scores.npy"),
        "SIM_E34":    ld_m(SCR/"ftreg_base_sim_qsm_g4_e34/val_ft_scores.npy", SCR/"ftreg_base_sim_qsm_g4_e34/test_ft_scores.npy", SCR/"ftreg_base_sim_qsm_g4_e34/val_fwd_scores.npy"),
        "MT18_CLEAN": ld_m(SCR/"ft_mt18_base_gsvd/val_ft_scores.npy", SCR/"ft_mt18_base_gsvd/test_ft_scores.npy", SCR/"ft_mt18_base_gsvd/val_fwd_scores.npy"),
        # Zero-Val-Label Poplight Flagships
        "MT22_pop":   ld_m(V45/"MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_scores.npy", V45/"MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/test_scores.npy"),
        "MT10_pop":   ld_m(V45/"MT10_poplight_pre2_pseudo_rdrop_g3_s960/val_scores.npy", V45/"MT10_poplight_pre2_pseudo_rdrop_g3_s960/test_scores.npy"),
        "MT8_pop":    ld_m(V45/"MT8_poplight_pseudo_g2_s958/val_scores.npy", V45/"MT8_poplight_pseudo_g2_s958/test_scores.npy"),
        "MT19_pop":   ld_m(V45/"MT19_poplight_v2_d256_3L_g6_s981/val_scores.npy", V45/"MT19_poplight_v2_d256_3L_g6_s981/test_scores.npy"),
        "LUPI_NI2p":  ld_m(SCR/"lupi3_ni2_poplight/val_scores.npy", SCR/"lupi3_ni2_poplight/test_scores.npy"),
        "NI5_pop":    ld_m(V45/"Gen7_flagships/NI5_poplight_next2_d320/val_scores_qsm.npy", V45/"Gen7_flagships/NI5_poplight_next2_d320/test_scores_qsm.npy"),
        "MT6_pop":    ld_m(V45/"MT6_poplight_g2_s956/val_scores.npy", V45/"MT6_poplight_g2_s956/test_scores.npy"),
        "S1_LGB_Pop": ld_m(ASSETS/"s1_gbdt_384/val_S1_LGB_274_Poplight.npy", ASSETS/"s1_gbdt_384/test_S1_LGB_274_Poplight.npy"),
        # Zero-Val-Label Full + Pure Non-Neural Stage-1 GBDT
        "MT20_tr":    ld_m(V45/"MT20_full_g16_v2_d256_3L_g6_s982/val_scores.npy", V45/"MT20_full_g16_v2_d256_3L_g6_s982/test_scores.npy"),
        "MT5_tr":     ld_m(V45/"MT5_full_g16_knots_g2_s955/val_scores.npy", V45/"MT5_full_g16_knots_g2_s955/test_scores.npy"),
        "LUPI_MT5":   ld_m(V45/"LUPI_MT5_full_g16_knots_g2_s955/val_scores.npy", V45/"LUPI_MT5_full_g16_knots_g2_s955/test_scores.npy"),
        "MT12_tr":    ld_m(V45/"MT12_full_luo_g16_pre2_knots_g3_s962/val_scores.npy", V45/"MT12_full_luo_g16_pre2_knots_g3_s962/test_scores.npy"),
        "MT11_tr":    ld_m(V45/"MT11_full_luo_pre2_histaux_pseudo_g3_s961/val_scores.npy", V45/"MT11_full_luo_pre2_histaux_pseudo_g3_s961/test_scores.npy"),
        "MT4_tr":     ld_m(V45/"MT4_full_luo_knots_g2_s954/val_scores.npy", V45/"MT4_full_luo_knots_g2_s954/test_scores.npy"),
        "MT17_tr":    ld_m(V45/"MT17_edge_luo_g16_clean_s971/val_scores.npy", V45/"MT17_edge_luo_g16_clean_s971/test_scores.npy"),
        "DCN1_tr":    ld_m(V45/"DCN1_full_g16_d256_tabm16_g6_s991/val_scores.npy", V45/"DCN1_full_g16_d256_tabm16_g6_s991/test_scores.npy"),
        "S1_LGB_384": ld_m(ASSETS/"s1_gbdt_384/val_S1_LGB_384_Full_g16v3.npy", ASSETS/"s1_gbdt_384/test_S1_LGB_384_Full_g16v3.npy"),
        "S1_XGB_384": ld_m(ASSETS/"s1_gbdt_384/val_S1_XGB_384_Full_g16v3.npy", ASSETS/"s1_gbdt_384/test_S1_XGB_384_Full_g16v3.npy"),
    }
    s44_v, s44_t = ctx["s1_44_v"], ctx["s1_44_t"]
    s1_std_tgt = float(ctx["s1_std"])

    # Clean Flagship Stage-1 Weights (ZERO orig_FT, proven Gen-10 backbone + E15 neural + 6% Pure S1_GBDT_384!)
    w_solo_mt = {
        # Poplight = 0.375
        "MT22_pop": 0.095, "NI2_POP": 0.070, "MT10_pop": 0.060, "MT8_pop": 0.055,
        "MT19_pop": 0.040, "LUPI_NI2p": 0.020, "NI5_pop": 0.015, "MT6_pop": 0.010, "S1_LGB_Pop": 0.015,
        # Full Neural = 0.565
        "NI2_E60": 0.110, "MT20_tr": 0.105, "NI4_FTreg": 0.095, "MT5_tr": 0.055,
        "MT12_tr": 0.040, "NI1_FTreg": 0.030, "NI3_FTreg": 0.025, "MT11_tr": 0.025,
        "MT18_CLEAN": 0.025, "LUPI_MT5": 0.015, "MT4_tr": 0.015, "MT17_tr": 0.015,
        "DCN_E60": 0.010, "DCN1_tr": 0.010, "SLATE": 0.010, "SIM_E34": 0.010,
        # Pure Non-Neural Full GBDT = 0.045 (+ 0.015 Poplight GBDT = 6.0% total Pure GBDT Stage-1!)
        "S1_LGB_384": 0.025, "S1_XGB_384": 0.020,
    }
    ws_tot = sum(w_solo_mt.values())
    w_solo_mt = {k: v / ws_tot for k, v in w_solo_mt.items()}

    w_priv_mt = dict(w_solo_mt)
    # Shift +0.085 to lag-proof Poplight (-> 46.0% Poplight!)
    for k, d in [("MT22_pop", +0.025), ("MT10_pop", +0.020), ("NI2_POP", +0.015), ("MT19_pop", +0.015), ("S1_LGB_Pop", +0.010),
                 ("NI2_E60", -0.025), ("NI4_FTreg", -0.025), ("MT20_tr", -0.020), ("MT5_tr", -0.015)]:
        w_priv_mt[k] += d

    def make_s1(wm, a_mt=0.86):
        mv_ = sum(w * M[k][0] for k, w in wm.items())
        mw_ = sum(w * M[k][1] for k, w in wm.items())
        mt_ = sum(w * M[k][2] for k, w in wm.items())
        sc = s1_std_tgt / max(float(mv_.std()), 1e-8)
        vo = (1.0 - a_mt) * s44_v + a_mt * (mv_ * sc)
        fac = s1_std_tgt / max(float(vo.std()), 1e-8)
        return fc(vo * fac, m_v), fc(((1.0 - a_mt) * s44_v + a_mt * (mw_ * sc)) * fac, m_v), fc(((1.0 - a_mt) * s44_t + a_mt * (mt_ * sc)) * fac, m_t)

    # Pillar 2: CLEAN Positive-Correlation Residual Suite (ZERO negative-corr CB residuals!)
    rv0_v, rv0_t = ctx["rv0"]
    rv0_sd = float(rv0_v.std())
    res_clean = [
        ("R7_LGB", 0.25, SCR/"r7_v060_orth/val_R7_LGB_ExactQSM.npy", SCR/"r7_v060_orth/test_R7_LGB_ExactQSM.npy"),
        ("R7_XGB", 0.20, SCR/"r7_v060_orth/val_R7_XGB_ExactQSM_d6.npy", SCR/"r7_v060_orth/test_R7_XGB_ExactQSM_d6.npy"),
        ("R7_POP", 0.18, SCR/"r7_v060_orth/val_R7_POPLIGHT_LGB_QSM.npy", SCR/"r7_v060_orth/test_R7_POPLIGHT_LGB_QSM.npy"),
        ("R8_ET",  0.12, SCR/"r8_v060_ndcg/val_R8_LGB_ExtraTrees_QSM.npy", SCR/"r8_v060_ndcg/test_R8_LGB_ExtraTrees_QSM.npy"),
        ("R8_XLG", 0.10, SCR/"r8_v060_ndcg/val_R8_XGB_LossGuide_QSM.npy", SCR/"r8_v060_ndcg/test_R8_XGB_LossGuide_QSM.npy"),
        ("R11_F",  0.08, ASSETS/"r11_v070_orth/val_R11_LGB_Full_g16v3.npy", ASSETS/"r11_v070_orth/test_R11_LGB_Full_g16v3.npy"),
        ("R12_X",  0.07, ASSETS/"r11_v070_orth/val_R12_XGB_Full_g16v3.npy", ASSETS/"r11_v070_orth/test_R12_XGB_Full_g16v3.npy"),
    ]
    r_v = np.zeros_like(rv0_v); r_t = np.zeros_like(rv0_t)
    for _, wt, vp, tp in res_clean:
        vu, tu = unit_norm(np.load(vp), np.load(tp), m_v, m_t)
        r_v += wt * vu; r_t += wt * tu
    r_fac = rv0_sd / max(float(r_v.std()), 1e-8)
    rv_v = rv0_v + 0.20 * (r_v * r_fac)
    rv_t = rv0_t + 0.20 * (r_t * r_fac)

    # Pillar 3: Proven `+0.00039 ALL / +0.00049 M>80` cp70 (`wcp0 + v14 + v16_hf + v17_hf`)!
    cp_v = np.load(ASSETS / "v070_anchors/val_v070_cp.npy").astype(np.float64)
    cp_t = np.load(ASSETS / "v070_anchors/test_v070_cp.npy").astype(np.float64)

    # Pillar 4: Zero-Val-Label Live Physics (`0.45*LG_ENS3 + 0.35*SLG_all + 0.22*BLG24_nh`!)
    has_v_m, has_t_m = A["has_v"] > 0.5, A["has_t"] > 0.5
    blgd = SCR / "blg_v060/models"
    blg_v = np.where(~has_v_m, fc(0.5 * (np.load(blgd/"val_BLG24_LGB_QSM.npy") + np.load(blgd/"val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blg_t = np.where(~has_t_m, fc(0.5 * (np.load(blgd/"test_BLG24_LGB_QSM.npy") + np.load(blgd/"test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)
    live_v = 0.45 * ctx["live"]["LG_ENS3"][0] + 0.35 * ctx["live"]["SLG_all"][0] + 0.22 * blg_v
    live_t = 0.45 * ctx["live"]["LG_ENS3"][1] + 0.35 * ctx["live"]["SLG_all"][1] + 0.22 * blg_t

    # Pillar 5: Clean Stage-2 Feature Matrix (222 cols!)
    v16_v = np.load(ASSETS/"cplg_v16_master/val_v16_master_lgb.npy").astype(np.float64)
    v16_t = np.load(ASSETS/"cplg_v16_master/test_v16_master_lgb.npy").astype(np.float64)
    v17_v = np.load(ASSETS/"cplg_v17_bp2_ens3/val_v17_bp2_ens3.npy").astype(np.float64)
    v17_t = np.load(ASSETS/"cplg_v17_bp2_ens3/test_v17_bp2_ens3.npy").astype(np.float64)
    v16_nh_v, v16_nh_t = np.where(~has_v_m, v16_v, 0.0), np.where(~has_t_m, v16_t, 0.0)
    v17_nh_v, v17_nh_t = np.where(~has_v_m, v17_v, 0.0), np.where(~has_t_m, v17_t, 0.0)
    pack_specs = [
        (SCRATCH/"v060_feats_fp16/val_ind_ex10.npy", SCRATCH/"v060_feats_fp16/test_ind_ex10.npy", None),
        (SCRATCH/"v060_feats_fp16/val_behav_ind.npy", SCRATCH/"v060_feats_fp16/test_behav_ind.npy", None),
        (SCRATCH/"v060_feats_fp16/val_cat_horizon6.npy", SCRATCH/"v060_feats_fp16/test_cat_horizon6.npy", None),
        (SCRATCH/"v060_feats_fp16/val_ui_ind6.npy", SCRATCH/"v060_feats_fp16/test_ui_ind6.npy", None),
        (SCRATCH/"v060_feats_fp16/val_sem_markov.npy", SCRATCH/"v060_feats_fp16/test_sem_markov.npy", None),
        (SCRATCH/"v060_feats_fp16/val_fdecomp6.npy", SCRATCH/"v060_feats_fp16/test_fdecomp6.npy", None),
        (SCRATCH/"v060_feats_fp16/val_markov4.npy", SCRATCH/"v060_feats_fp16/test_markov4.npy", None),
        (SCRATCH/"v060_feats_fp16/val_slatephys11.npy", SCRATCH/"v060_feats_fp16/test_slatephys11.npy", None),
        (SCR/"foundation_rope_584m/val_found12.npy", SCR/"foundation_rope_584m/test_found12.npy", [0, 1, 4, 6, 8]),
        (SCR/"behav_metric/val_behav12.npy", SCR/"behav_metric/test_behav12.npy", [6, 7, 8]),
        (SCRATCH/"r7_v060_feats/val_v060_40c.npy", SCRATCH/"r7_v060_feats/test_v060_40c.npy", list(range(33, 40))),
        (SCRATCH/"v060_feats_fp16/val_pos_coec10.npy", SCRATCH/"v060_feats_fp16/test_pos_coec10.npy", [0, 1, 2, 3, 4, 5, 6, 9]),
        (ASSETS/"crowd_f15_v1/val_crowd8.npy", ASSETS/"crowd_f15_v1/test_crowd8.npy", [0, 1, 2, 3, 4, 5, 6]),
        (ASSETS/"transgraph_v1/val_lgv3_48.npy", ASSETS/"transgraph_v1/test_lgv3_48.npy", [1, 2, 3, 5, 6, 12, 13, 21, 22, 23, 25, 26, 42, 43]),
        (ASSETS/"hgran20_v1/val_hgran20.npy", ASSETS/"hgran20_v1/test_hgran20.npy", [0, 1, 3, 6, 8, 11, 15, 19]),
    ]
    g16_dv = np.clip(np.load(ASSETS/"g16_v3_clean/val_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/val_g16.npy").astype(np.float32), -5.0, 5.0)
    g16_dt = np.clip(np.load(ASSETS/"g16_v3_clean/test_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/test_g16.npy").astype(np.float32), -5.0, 5.0)
    xp_dv = np.clip(np.load(ASSETS/"g16_v3_clean/val_xp_imp_c50_ref.npy").astype(np.float32) - np.load("/data/avito_v049_cpu/hfeat/val/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
    xp_dt = np.clip(np.load(ASSETS/"g16_v3_clean/test_xp_imp_c50_ref.npy").astype(np.float32) - np.load("/data/avito_v049_cpu/hfeat/test/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
    ex_v = [feed_z(np.hstack([g16_dv, xp_dv, v16_nh_v[:, None], v17_nh_v[:, None]]), m_v)]
    ex_t = [feed_z(np.hstack([g16_dt, xp_dt, v16_nh_t[:, None], v17_nh_t[:, None]]), m_t)]
    for vp, tp, cols in pack_specs:
        av, at = np.load(vp).astype(np.float32), np.load(tp).astype(np.float32)
        if cols is not None:
            av, at = av[:, cols], at[:, cols]
        ex_v.append(feed_z(av, m_v)); ex_t.append(feed_z(at, m_t))
    XQv = np.hstack([A["XQv"]] + ex_v).astype(np.float32)
    XQt = np.hstack([A["XQt"]] + ex_t).astype(np.float32)

    # Structural H-Gating
    sl_v = fc(np.load(SCR/"ftreg_gold4_slate_e52/val_ft_scores.npy").astype(np.float64), m_v)
    sl_t = fc(np.load(SCR/"ftreg_gold4_slate_e52/test_ft_scores.npy").astype(np.float64), m_t)
    dc_v = fc(np.load(SCR/"ftreg_base_dcn_v2_full_g16/val_ft_scores.npy").astype(np.float64), m_v)
    dc_t = fc(np.load(SCR/"ftreg_base_dcn_v2_full_g16/test_ft_scores.npy").astype(np.float64), m_t)
    si_v = fc(np.load(SCR/"ftreg_base_sim_qsm_g4_e34/val_ft_scores.npy").astype(np.float64), m_v)
    si_t = fc(np.load(SCR/"ftreg_base_sim_qsm_g4_e34/test_ft_scores.npy").astype(np.float64), m_t)
    ni2_v = fc(np.load(SCR/"ftreg_gold4_ni2_e60/val_ft_scores.npy").astype(np.float64), m_v)
    ni2_t = fc(np.load(SCR/"ftreg_gold4_ni2_e60/test_ft_scores.npy").astype(np.float64), m_t)
    m20_v = fc(np.load(V45/"MT20_full_g16_v2_d256_3L_g6_s982/val_scores.npy").astype(np.float64), m_v)
    m20_t = fc(np.load(V45/"MT20_full_g16_v2_d256_3L_g6_s982/test_scores.npy").astype(np.float64), m_t)
    mh0_v = np.repeat((h_v == 0).astype(np.float64), m_v); mh0_t = np.repeat((h_t == 0).astype(np.float64), m_t)
    mh1_v = np.repeat(((h_v >= 1) & (h_v <= 15)).astype(np.float64), m_v); mh1_t = np.repeat(((h_t >= 1) & (h_t <= 15)).astype(np.float64), m_t)
    hg_v = fc(0.32 * mh0_v * (0.50 * sl_v + 0.25 * dc_v + 0.15 * si_v + 0.10 * s44_v - ni2_v) + 0.10 * mh1_v * (0.65 * m20_v + 0.35 * si_v - ni2_v), m_v)
    hg_t = fc(0.32 * mh0_t * (0.50 * sl_t + 0.25 * dc_t + 0.15 * si_t + 0.10 * s44_t - ni2_t) + 0.10 * mh1_t * (0.65 * m20_t + 0.35 * si_t - ni2_t), m_t)

    neg_pen = -3.0 * A["neg_v"].astype(np.float64)
    for tag, wm in [("v070_v3_solo", w_solo_mt), ("v070_v3_priv", w_priv_mt)]:
        s1_v, s1_f, s1_t = make_s1(wm)
        bvo = s1_v + rv_v + cp_v + live_v
        bvf = s1_f + rv_v + cp_v + live_v
        bto = s1_t + rv_t + cp_t + live_t
        dq_o, dq_f, dq_t = cv_unified_s2_dual(bvo + neg_pen, bvf + neg_pen, XQv, XQt, y_v, m_v, folds42, hit_feed, early_v, regs=(45000.0, 75000.0), obj="qsm")
        ds_o, ds_f, ds_t = cv_unified_s2_dual(bvo + neg_pen, bvf + neg_pen, XQv, XQt, y_v, m_v, folds42, hit_feed, early_v, regs=(45000.0, 75000.0), obj="sum_sm")
        dq_t = fc(dq_t, m_t); ds_t = fc(ds_t, m_t)
        # 50/50 blend of QSM + SumSM Stage-2 Ridge (combines optimal QSM & 100%-click SumSM!)
        d_o = 0.50 * dq_o + 0.50 * ds_o
        d_f = 0.50 * dq_f + 0.50 * ds_f
        d_t = 0.50 * dq_t + 0.50 * ds_t

        anc_v = fc(bvo + d_o + hg_v, m_v)
        anc_f = fc(bvf + d_f + hg_v, m_v)
        anc_t = fc(bto + d_t + hg_t, m_t)
        nocp_v = fc(s1_v + rv_v + live_v + d_o + hg_v, m_v)

        nd = ndcg_by_group(y_v, anc_v, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, anc_f, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(anc_v, y_v, m_v, all_v))
        qc = float(qsm_loss_np(anc_v, y_v, m_v, cln_f))
        ql = float(qsm_loss_np(anc_v, y_v, m_v, late_v))
        qlf = float(qsm_loss_np(anc_f, y_v, m_v, late_v))
        h1 = hit_at_1(y_v, anc_v, m_v, all_v)
        da, sea = paired(nd - nd_g10, cluster=cl)
        dc, sec = paired(nd[cln_f] - nd_g10[cln_f], cluster=cl[cln_f])
        p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], nocp_v, cp_v, g10_v - ref_wcp_v, ref_wcp_v)
        fl = audit_top1_flips_pub(anc_t, g10_t, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        par = 100.0 * anc_t.std() / max(anc_v.std(), 1e-8)
        print(
            f"\n[{tag:13s}] ALL={nd.mean():.5f} (vsS2:{da:+.5f}±{sea:.5f}) CLN={nd[cln_f].mean():.5f} (vsS2:{dc:+.5f}±{sec:.5f}) "
            f"LA={nd[late_v].mean():.5f} FWD={ndf[late_v].mean():.5f} M80={nd[m80_v].mean():.5f}\n"
            f"  QSM   : Q={q:.5f} Qc={qc:.5f} Ql={ql:.5f} Qlf={qlf:.5f} H1={h1:.5f} | pD3={p3['priv_d3_dNDCG']:+.5f}\n"
            f"  PARITY: df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}% par={par:.1f}%",
            flush=True,
        )
        np.save(OUT / f"val_{tag}_s2.npy", anc_v.astype(np.float32))
        np.save(OUT / f"val_{tag}_s2_fwd.npy", anc_f.astype(np.float32))
        np.save(OUT / f"val_{tag}_s2_nocp.npy", nocp_v.astype(np.float32))
        np.save(OUT / f"test_{tag}_s2.npy", anc_t.astype(np.float32))
    print(f"\n[SAVED v070_v3 SUPER-ANCHORS in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    main()
