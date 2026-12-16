#!/usr/bin/env python3
"""v080: Build 100% Zero-Val-Label Privileged KD Teachers on `val` for CPU `FT_reg_GOLD6`!

HARD INVARIANT:
  - ZERO validation labels (`val/target.npy`) are used in ANY constituent model or weight!
  - BANNED `MT19` strictly excluded (asserted!).
  - Combines 4 completely orthogonal zero-val-label model paradigms using fixed prior weights:
      1. 3.15M-feed 7-Architecture Neural Sequence Flagships (NI2/NI5/MT20/MT22/MT10/MT8/MT5/DCN/SLATE/SIM)
      2. NEW v080 Tabular FeedCatSet-DCN-TabM8 Hybrid-KD (`S1_TabM420_KD`, `S1_TabM310_Pop`)
      3. NEW v080 3-Paradigm Hybrid-KD Trees (`S1_LGB_KD420`, `S1_XGB_KD420`, `S1_CB_KD420`, `Pop`)
      4. Zero-Val-Label 292k Orthogonal Residuals (`R14`, `R11/R12`, `R7`) + Live Physics (`LG_ENS3`, `SLG`)
      5. (LUPI variant only) Zero-Val-Label Future Cross-Feed Physics (`wcp0 + v14 + v17 + TransGraph-Net v2.2`)!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse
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

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tg-tag", default="tgv22_exactnull_s42")
    a = ap.parse_args()

    ctx = load_all_assets()
    A = ctx["A"]
    y_v, m_v = A["y_v"], A["m_v"]
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0

    # STRICTLY ZERO-VAL-LABEL models with fixed prior weights (no fitting on val!)
    s1_specs = [
        ("NI2_e60_tr",    0.16, SCR / "ni2_full_g4_e60/val_scores_qsm.npy"),
        ("NI2_pop_tr",    0.11, SCR / "gen9_ni2_poplight/val_scores_qsm.npy"),
        ("NI5_pop_tr",    0.07, V45 / "Gen7_flagships/NI5_poplight_next2_d320/val_scores_qsm.npy"),
        ("MT20_tr",       0.12, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/val_scores.npy"),
        ("MT22_pop",      0.11, V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_scores.npy"),
        ("MT10_pop",      0.07, V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/val_scores.npy"),
        ("MT8_pop",       0.06, V45 / "MT8_poplight_pseudo_g2_s958/val_scores.npy"),
        ("MT5_tr",        0.06, V45 / "MT5_full_g16_knots_g2_s955/val_scores.npy"),
        ("DCN_e60_tr",    0.06, SCR / "dcn_v2_g4_e60/val_scores_qsm.npy"),
        ("SLATE_e52_tr",  0.05, SCR / "slatepair_v2_g4_e52/val_scores_qsm.npy"),
        ("SIM_e34_tr",    0.04, SCR / "sim_qsm_g4_e34/val_scores_qsm.npy"),
        ("LUPI3_NI2_p",   0.05, SCR / "lupi3_ni2_poplight/val_scores.npy"),
        ("LUPI3_DCN",     0.04, SCR / "lupi3_dcn_v2_g4_e60/val_scores.npy"),
        # New v080 zero-val-label paradigms (auto-loaded when available!)
        ("TabM420_KD",    0.07,
         OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_KD_ens2.npy" if (OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_KD_ens2.npy").exists()
         else OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_KD_s101.npy"),
        ("TabM420_Hard",  0.05, OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_Hard_s42.npy"),
        ("TabM310_Pop",   0.06,
         OUT80 / "s1_tabm_dcn_kd/val_S1_TabM310_Pop_KD_ens2.npy" if (OUT80 / "s1_tabm_dcn_kd/val_S1_TabM310_Pop_KD_ens2.npy").exists()
         else OUT80 / "s1_tabm_dcn_kd/val_S1_TabM310_Pop_KD_s301.npy"),
        ("LGB_KD420",     0.04, OUT80 / "s1_trees_kd_420/val_S1_LGB_KD420_Full.npy"),
        ("XGB_KD420",     0.04, OUT80 / "s1_trees_kd_420/val_S1_XGB_KD420_Full.npy"),
        ("CB_KD420",      0.03, OUT80 / "s1_trees_kd_420/val_S1_CB_KD420_Full.npy"),
        ("LGB_KD310_P",   0.04, OUT80 / "s1_trees_kd_420/val_S1_LGB_KD310_Pop.npy"),
        ("CB_KD310_P",    0.04, OUT80 / "s1_trees_kd_420/val_S1_CB_KD310_Pop.npy"),
    ]
    s1_acc = np.zeros(len(y_v), dtype=np.float64)
    w_tot = 0.0
    used_s1 = []
    for nm, wt, vp in s1_specs:
        assert "MT19" not in nm and "MT19" not in str(vp)
        if not vp.exists():
            continue
        v = fc(np.load(vp).astype(np.float64), m_v)
        s1_acc += wt * (v / max(float(v.std()), 1e-8))
        w_tot += wt
        used_s1.append(nm)
    s1_std_tgt = float(ctx["s1_std"])
    s1_v = fc((s1_acc / w_tot) * (s1_std_tgt / max(float((s1_acc / w_tot).std()), 1e-8)), m_v)

    # Zero-val-label residuals + live physics
    rv0_v = ctx["rv0"][0]
    rv0_sd = float(rv0_v.std())
    r_specs = [
        (0.20, OUT80 / "r14_422_orth/val_R14_LGB_422_Full.npy"),
        (0.16, OUT80 / "r14_422_orth/val_R14_XGB_422_Full.npy"),
        (0.14, OUT80 / "r14_422_orth/val_R14_CB_422_Full.npy"),
        (0.14, ASSETS / "r11_v070_orth/val_R11_LGB_Full_g16v3.npy"),
        (0.12, ASSETS / "r11_v070_orth/val_R12_XGB_Full_g16v3.npy"),
        (0.12, SCR / "r7_v060_orth/val_R7_LGB_ExactQSM.npy"),
        (0.12, SCR / "r7_v060_orth/val_R7_CB_QSM_d7.npy"),
    ]
    r_acc = np.zeros(len(y_v), dtype=np.float64); rw = 0.0
    for wt, vp in r_specs:
        if not vp.exists(): continue
        v = fc(np.load(vp).astype(np.float64), m_v)
        r_acc += wt * (v / max(float(v.std()), 1e-8)); rw += wt
    rv_v = rv0_v + 0.30 * (r_acc / max(rw, 1e-8)) * (rv0_sd / max(float((r_acc / max(rw, 1e-8)).std()), 1e-8)) if rw > 0 else rv0_v
    live_v = 0.45 * ctx["live"]["LG_ENS3"][0] + 0.35 * ctx["live"]["SLG_all"][0]

    teacher_nocp = fc(s1_v + rv_v + live_v, m_v)

    # Zero-val-label LUPI future CP component (wcp0 + v14 + v17 + TransGraph-Net v2.2!)
    has_v = A["has_v"] > 0.5
    wcp0_v = ctx["wcp0"][0]
    wcp0_sd = float(ctx["wcp0_sd"])
    cp_parts = [wcp0_v]
    cp_wts = [0.45]
    v14_p1, v14_p2 = SCR / "counter_v14_gen10/val_V13_LGB_ExactQSM.npy", SCR / "counter_v14_gen10/val_V13_CB_QSM.npy"
    if v14_p1.exists() and v14_p2.exists():
        v14 = np.where(has_v, 0.55 * np.load(v14_p1).astype(np.float64) + 0.45 * np.load(v14_p2).astype(np.float64), 0.0)
        cp_parts.append(v14 * (wcp0_sd / max(float(v14[has_v].std()), 1e-8))); cp_wts.append(0.18)
    v17_p = ASSETS / "cplg_v17_bp2_ens3/val_v17_bp2_ens3.npy"
    if v17_p.exists():
        v17 = np.where(has_v, np.load(v17_p).astype(np.float64), 0.0)
        cp_parts.append(v17 * (wcp0_sd / max(float(v17[has_v].std()), 1e-8))); cp_wts.append(0.15)
    tg_p = OUT80 / a.tg_tag / "val_tgv2.npy"
    if tg_p.exists():
        tg = np.load(tg_p).astype(np.float64)
        tg_h = np.where(has_v, tg, 0.0)
        cp_parts.append(tg_h * (wcp0_sd / max(float(tg_h[has_v].std()), 1e-8))); cp_wts.append(0.22)
    cp_blend = sum(w * p for w, p in zip(cp_wts, cp_parts)) / sum(cp_wts)
    cp_blend = np.where(has_v, cp_blend * (wcp0_sd / max(float(cp_blend[has_v].std()), 1e-8)), 0.0)
    teacher_lupi = fc(teacher_nocp + cp_blend, m_v)

    for nm, sc in [("zero_val_leak_teacher_val_nocp", teacher_nocp), ("zero_val_leak_teacher_val_lupi", teacher_lupi)]:
        nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(sc, y_v, m_v, all_v))
        ql = float(qsm_loss_np(sc, y_v, m_v, late_v))
        np.save(OUT80 / f"{nm}.npy", sc.astype(np.float32))
        print(f"  [SAVED {nm:32s}] ZERO-SHOT VAL: ALL={nd.mean():.5f} LATE={nd[late_v].mean():.5f} Q={q:.5f} Ql={ql:.5f}", flush=True)
    print(f"  Used {len(used_s1)} zero-val-label S1 models: {', '.join(used_s1)}", flush=True)


if __name__ == "__main__":
    main()
