#!/usr/bin/env python3
"""30-second exact leave-one-group-out ablation between m10_eqqsm (0.40776) and w2a_found2 (0.40749)!"""
import os
os.environ["OMP_NUM_THREADS"] = "16"
os.environ["OPENBLAS_NUM_THREADS"] = "16"
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
V45 = Path("/data/avito_v045")
SCRATCH = ROOT / "scratch/gpu_v060"
SCR = SCRATCH / "outputs"
ASSETS = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
GPU = OUT80 / "gpu_outputs"
S2A = OUT80 / "stage2_anchors"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc
from tools.v070.build_v070_clean_stage2_anchors import cv_unified_s2_dual, make_exact_fold42
from tools.v080.build_v080_stage2_anchors import fit_nonneg_simplex_qsm

ctx = load_all_assets()
A = ctx["A"]
y_v, m_v = A["y_v"], A["m_v"]
fit_v, tune_v, late_v = val_splits(str(NN))
early_v = fit_v | tune_v
co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0
folds42 = make_exact_fold42(np.load(NN / "val/user_id.npy"), np.load(NN / "val/feed_id.npy"), 5)
neg_v_pen = -3.0 * A["neg_v"].astype(np.float64)
s1_std_tgt = float(ctx["s1_std"])

# Load exact rv_solo, cp, live from w2a / m10
w2_cp = np.load(S2A / "val_v080_w2a_found2_cp.npy").astype(np.float64)
m10_cp = np.load(S2A / "val_v080_m10_eqqsm_solo.npy").astype(np.float64) - np.load(S2A / "val_v080_m10_eqqsm_solo_nocp.npy").astype(np.float64)
live_v = 0.45 * ctx["live"]["LG_ENS3"][0] + 0.35 * ctx["live"]["SLG_all"][0]
rv0_v = ctx["rv0"][0]

# Load ALL 56 S1 models just like build_v080_stage2_anchors.py
def _g6(nm):
    return GPU / f"ftreg_gold6/ftreg_gold6_{nm}/val_ft_scores.npy"

catalog = [
    ("G6_MT18", False, 0.060, _g6("mt18")),
    ("G6_DCN_E60", False, 0.055, _g6("dcn_e60")),
    ("G6_DCN_W1", False, 0.045, _g6("dcn_w1")),
    ("G6_SLATE_E52", False, 0.050, _g6("slate_e52")),
    ("G6_SIM_E34", False, 0.040, _g6("sim_e34")),
    ("G6_NI2_POP", True, 0.095, _g6("ni2_pop")),
    ("G6_NI2_E60", False, 0.095, _g6("ni2_e60")),
    ("NI2_E60_FTg4", False, 0.080, SCR / "ftreg_gold4_ni2_e60/val_ft_scores.npy"),
    ("NI4_FTreg", False, 0.060, V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_ft_scores.npy"),
    ("NI1_FTreg", False, 0.030, V45 / "Gen7_flagships/FT_reg_NI1_full_g16_next/val_ft_scores.npy"),
    ("NI3_FTreg", False, 0.025, V45 / "Gen7_flagships/FT_reg_NI3_full_g16_next_deep/val_ft_scores.npy"),
    ("MT18_FTlive", False, 0.040, SCR / "ftreg_live_mt18/val_ft_scores.npy"),
    ("MT18_FTbase", False, 0.020, SCR / "ft_mt18_base_gsvd/val_ft_scores.npy"),
    ("NI2_POP_FTlive", True, 0.045, SCR / "ftreg_live_ni2_poplight/val_ft_scores.npy"),
    ("NI2_POP_FTbase", True, 0.045, SCR / "ftreg_base_ni2_poplight/val_ft_scores.npy"),
    ("DCN_W1_FTlive", False, 0.025, SCR / "ftreg_live_dcn_v2_full_g16/val_ft_scores.npy"),
    ("DCN_W1_FTbase", False, 0.015, SCR / "ftreg_base_dcn_v2_full_g16/val_ft_scores.npy"),
    ("DCN_E60_FTlive", False, 0.025, SCR / "ftreg_live_dcn_v2_g4_e60/val_ft_scores.npy"),
    ("DCN_E60_FTbase", False, 0.020, SCR / "ftreg_base_dcn_v2_g4_e60/val_ft_scores.npy"),
    ("SIM_E34_FTbase", False, 0.015, SCR / "ftreg_base_sim_qsm_g4_e34/val_ft_scores.npy"),
    ("SLATE_FTg4", False, 0.030, SCR / "ftreg_gold4_slate_e52/val_ft_scores.npy"),
    ("MT22_pop", True, 0.080, V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_scores.npy"),
    ("MT10_pop", True, 0.055, V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/val_scores.npy"),
    ("MT8_pop", True, 0.055, V45 / "MT8_poplight_pseudo_g2_s958/val_scores.npy"),
    ("LUPI3_NI2_pop", True, 0.030, SCR / "lupi3_ni2_poplight/val_scores.npy"),
    ("NI5_pop", True, 0.025, V45 / "Gen7_flagships/NI5_poplight_next2_d320/val_scores_qsm.npy"),
    ("NI2_pop_fm", True, 0.025, V45 / "Gen7_flagships/NI2_poplight_next_fm/val_scores_qsm.npy"),
    ("MT6_pop", True, 0.015, V45 / "MT6_poplight_g2_s956/val_scores.npy"),
    ("MT2_pop", True, 0.010, V45 / "MT2_poplight_s952/val_scores.npy"),
    ("NI2_E60_tr", False, 0.045, SCR / "ni2_full_g4_e60/val_scores_qsm.npy"),
    ("NI2_POP_tr", True, 0.045, SCR / "gen9_ni2_poplight/val_scores_qsm.npy"),
    ("DCN_E60_tr", False, 0.020, SCR / "dcn_v2_g4_e60/val_scores_qsm.npy"),
    ("SLATE_E52_tr", False, 0.020, SCR / "slatepair_v2_g4_e52/val_scores_qsm.npy"),
    ("SIM_E34_tr", False, 0.015, SCR / "sim_qsm_g4_e34/val_scores_qsm.npy"),
    ("MT20_tr", False, 0.080, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/val_scores.npy"),
    ("MT5_tr", False, 0.040, V45 / "MT5_full_g16_knots_g2_s955/val_scores.npy"),
    ("LUPI_MT5", False, 0.025, V45 / "LUPI_MT5_full_g16_knots_g2_s955/val_scores.npy"),
    ("MT12_tr", False, 0.025, V45 / "MT12_full_luo_g16_pre2_knots_g3_s962/val_scores.npy"),
    ("MT11_tr", False, 0.020, V45 / "MT11_full_luo_pre2_histaux_pseudo_g3_s961/val_scores.npy"),
    ("MT9_tr", False, 0.015, V45 / "MT9_full_luo_pre2_knots_rdrop_g3_s959/val_scores.npy"),
    ("MT4_tr", False, 0.015, V45 / "MT4_full_luo_knots_g2_s954/val_scores.npy"),
    ("MT3_tr", False, 0.010, V45 / "MT3_full_luo_pseudo_g2_s953/val_scores.npy"),
    ("MT17_tr", False, 0.015, V45 / "MT17_edge_luo_g16_clean_s971/val_scores.npy"),
    ("DCN1_tr", False, 0.015, V45 / "DCN1_full_g16_d256_tabm16_g6_s991/val_scores.npy"),
    ("LUPI3_DCN_e60", False, 0.020, SCR / "lupi3_dcn_v2_g4_e60/val_scores.npy"),
    ("LUPI3_SLATE", False, 0.015, SCR / "lupi3_slatepair_v2_g4_e52/val_scores.npy"),
    ("S1_TabM420_KD", False, 0.060, OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_KD_ens2.npy"),
    ("S1_TabM420_Hard", False, 0.020, OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_Hard_s42.npy"),
    ("S1_TabM310_Pop", True, 0.045, OUT80 / "s1_tabm_dcn_kd/val_S1_TabM310_Pop_KD_ens2.npy"),
    ("S1_LGB_KD420", False, 0.045, OUT80 / "s1_trees_kd_420/val_S1_LGB_KD420_Full.npy"),
    ("S1_XGB_KD420", False, 0.035, OUT80 / "s1_trees_kd_420/val_S1_XGB_KD420_Full.npy"),
    ("S1_CB_KD420", False, 0.035, OUT80 / "s1_trees_kd_420/val_S1_CB_KD420_Full.npy"),
    ("S1_LGB_KD310_P", True, 0.030, OUT80 / "s1_trees_kd_420/val_S1_LGB_KD310_Pop.npy"),
    ("S1_CB_KD310_P", True, 0.025, OUT80 / "s1_trees_kd_420/val_S1_CB_KD310_Pop.npy"),
    ("S1_LGB_384_Full", False, 0.025, ASSETS / "s1_gbdt_384/val_S1_LGB_384_Full_g16v3.npy"),
    ("S1_XGB_384_Full", False, 0.020, ASSETS / "s1_gbdt_384/val_S1_XGB_384_Full_g16v3.npy"),
    ("S1_LGB_274_Pop", True, 0.015, ASSETS / "s1_gbdt_384/val_S1_LGB_274_Poplight.npy"),
]
loaded = []
for nm, ip, ph, vp in catalog:
    if vp.exists():
        v = fc(np.load(vp).astype(np.float64), m_v)
        loaded.append((nm, ip, ph, v / max(v.std(), 1e-8)))
s44 = ctx["s1_44_v"]
loaded.append(("s1_44a", False, 0.09, s44 / max(s44.std(), 1e-8)))

def eval_s1_subset(tag, keep_fn, reg_l2=250.0, cp_use=w2_cp):
    sub = [x for x in loaded if keep_fn(x[0])]
    Sv = np.column_stack([x[3] for x in sub])
    is_pop = np.array([x[1] for x in sub])
    w_pr = np.array([x[2] for x in sub], dtype=np.float64)
    w_pr[is_pop] *= 0.35 / w_pr[is_pop].sum()
    w_pr[~is_pop] *= 0.65 / w_pr[~is_pop].sum()
    w_pr *= s1_std_tgt
    off_v = rv0_v + cp_use + live_v + neg_v_pen
    oof = np.zeros(len(y_v), dtype=np.float64)
    for k in range(5):
        wk = fit_nonneg_simplex_qsm(Sv, y_v, m_v, (folds42 != k) & (~hit_feed), w_pr, is_pop, 0.35, reg_l2=reg_l2, offset=off_v, obj="qsm")
        pk = Sv @ wk
        for f in np.flatnonzero(folds42 == k):
            oof[co_v[f]:co_v[f+1]] = pk[co_v[f]:co_v[f+1]]
    oof = fc(oof * (s1_std_tgt / oof.std()), m_v)
    tot = fc(oof + rv0_v + cp_use + live_v, m_v)
    nd = ndcg_by_group(y_v, tot, m_v, (None,))["ndcg"]
    print(f"{tag:34s} (n={len(sub):2d}) | ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} | Q={qsm_loss_np(tot,y_v,m_v,m_v>0):.5f} Ql={qsm_loss_np(tot,y_v,m_v,late_v):.5f}", flush=True)

eval_s1_subset("A. ALL 56 (w2a default, reg=250)", lambda n: True, 250.0, w2_cp)
eval_s1_subset("B. NO G6_* (m10-like S1)", lambda n: not n.startswith("G6_"), 250.0, w2_cp)
eval_s1_subset("C. NO S1_KD420 trees", lambda n: not n.startswith(("S1_LGB_KD","S1_XGB_KD","S1_CB_KD")), 250.0, w2_cp)
eval_s1_subset("D. NO TabM420/310", lambda n: not n.startswith("S1_TabM"), 250.0, w2_cp)
eval_s1_subset("E. ALL 56 (reg=80, less prior)", lambda n: True, 80.0, w2_cp)
eval_s1_subset("F. ALL 56 (reg=600, more prior)", lambda n: True, 600.0, w2_cp)
eval_s1_subset("G. NO G6_* + m10_cp", lambda n: not n.startswith("G6_"), 250.0, m10_cp)
eval_s1_subset("H. ONLY G6_NI2_E60 + G6_NI2_POP", lambda n: (not n.startswith("G6_")) or n in ("G6_NI2_E60","G6_NI2_POP"), 250.0, w2_cp)
