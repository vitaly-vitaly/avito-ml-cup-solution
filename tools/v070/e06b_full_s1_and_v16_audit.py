#!/usr/bin/env python3
"""E06b: Immediate audit of CP_LG_v16_Master + v14 + Pure-Clean Stage-1 (Zero-luo11 + LUPI3_DCN + LUPI3_SLATE)!"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import json
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_stage1_model
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired


def main():
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    viid = np.load(NN / "val/item_id.npy")
    vuid = np.load(NN / "val/user_id.npy")
    vfid = np.load(NN / "val/feed_id.npy")
    cl = np.where(vuid > 0, vuid, -1 - vfid)
    _, _, late_v = val_splits(str(NN))
    all_v = vm > 0
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]

    h_te = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(h_te[h_te > 0]))
    thlk_f = np.array([(in_th[co_v[i]:co_v[i + 1]] & (vy[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])
    cln_f = ~thlk_f

    # 1. CP_LG_v16_Master vs v14_ens vs orig wcp on Gen10_S2 NO-CP!
    s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    nocp_v = fc(s2_v - wcp_v, vm)
    v14_lgb = np.load(SCRATCH / "outputs/counter_v14_gen10/val_V13_LGB_ExactQSM.npy").astype(np.float64)
    v14_cb = np.load(SCRATCH / "outputs/counter_v14_gen10/val_V13_CB_QSM.npy").astype(np.float64)
    v14_ens = 0.55 * v14_lgb + 0.45 * v14_cb
    v16_v = np.load(ASSETS / "cplg_v16_master/val_v16_master_lgb.npy").astype(np.float64)
    v16_t = np.load(ASSETS / "cplg_v16_master/test_v16_master_lgb.npy").astype(np.float64)
    lg_v = np.load(ASSETS / "transgraph_v1/val_lgv3_48.npy", mmap_mode="r")
    act_v = (lg_v[:, 44] > 0.5) | (lg_v[:, 45] > 0.5)
    pure_prop = ~act_v

    print("=== PART 1: CP_LG_v16_MASTER AUDIT ===")
    print(f"  corr(v16, v14_ens) on active = {np.corrcoef(v16_v[act_v], v14_ens[act_v])[0,1]:.4f} | par={100*v16_t.std()/max(v16_v.std(),1e-8):.1f}%")
    nd_s2 = ndcg_by_group(vy, s2_v, vm, (None,))["ndcg"]
    for nm, dv in [
        ("Gen10_S2 NO-CP", np.zeros_like(v16_v)),
        ("Gen10_S2 orig wcp0+v13", s2_v - nocp_v),
        ("NO-CP + v14_ens (a=1.0)", v14_ens),
        ("NO-CP + v16_master (a=1.0)", v16_v),
        ("NO-CP + v16_master (a=1.25)", 1.25 * v16_v),
        ("NO-CP + 0.50*v14 + 0.50*v16", 0.50 * v14_ens + 0.50 * v16_v),
        ("NO-CP + 0.55*v14 + 0.65*v16", 0.55 * v14_ens + 0.65 * v16_v),
        ("NO-CP + 0.65*v14 + 0.55*v16", 0.65 * v14_ens + 0.55 * v16_v),
        ("NO-CP + v16 PROP-ONLY (~fut)", np.where(pure_prop, v16_v, 0.0)),
    ]:
        sc = nocp_v + dv
        nd = ndcg_by_group(vy, sc, vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sc, vy, vm, all_v))
        ql = float(qsm_loss_np(sc, vy, vm, late_v))
        qc = float(qsm_loss_np(sc, vy, vm, cln_f))
        h1 = hit_at_1(vy, sc, vm, all_v)
        dm, se = paired(nd - nd_s2, cluster=cl)
        print(f"  {nm:30s} | ALL={nd.mean():.5f} ({dm:+.5f}±{se:.5f}) CLN={nd[cln_f].mean():.5f} LA={nd[late_v].mean():.5f} | Q={q:.5f} Ql={ql:.5f} Qc={qc:.5f} H1={h1:.5f}", flush=True)

    # 2. Check Stage-1 with ALL luo11 purged (incl. NI1/NI3/NI4 -> tr!) + LUPI3_DCN + LUPI3_SLATE!
    print("\n=== PART 2: STAGE-1 ZERO-luo11 (incl. NI1/3/4 -> tr) + LUPI3_DCN + LUPI3_SLATE ===")
    keys_old = [
        "MT2_poplight_s952", "MT3_full_luo_pseudo_g2_s953", "MT4_full_luo_knots_g2_s954",
        "MT5_full_g16_knots_g2_s955", "MT6_poplight_g2_s956", "MT8_poplight_pseudo_g2_s958",
        "MT17_edge_luo_g16_clean_s971", "MT18_edge_g16_pfdclean_s972",
        "MT19_poplight_v2_d256_3L_g6_s981", "MT20_full_g16_v2_d256_3L_g6_s982",
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984", "DCN1_full_g16_d256_tabm16_g6_s991",
        "NI1_full_g16_next", "NI2_poplight_next_fm", "NI3_full_g16_next_deep", "NI4_full_luo_g16_next2_d320",
    ]
    M = {k: load_stage1_model(k, vm, tm, prefer_qsm=True) for k in keys_old}
    def reg(k, tvp, ttp, ftd):
        M[k] = dict(tr_v=fc(np.load(tvp).astype(np.float64), vm), tr_t=fc(np.load(ttp).astype(np.float64), tm),
                    ft_v=fc(np.load(ftd / "val_ft_scores.npy").astype(np.float64), vm),
                    ft_t=fc(np.load(ftd / "test_ft_scores.npy").astype(np.float64), tm))
    reg("NI2_E60", SCRATCH / "outputs/ni2_full_g4_e60/val_scores_qsm.npy", SCRATCH / "outputs/ni2_full_g4_e60/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_gold4_ni2_e60")
    reg("SLATE", SCRATCH / "outputs/slatepair_v2_g4_e52/val_scores_qsm.npy", SCRATCH / "outputs/slatepair_v2_g4_e52/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_gold4_slate_e52")
    reg("NI2_POP", SCRATCH / "outputs/gen9_ni2_poplight/val_scores_qsm.npy", SCRATCH / "outputs/gen9_ni2_poplight/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_base_ni2_poplight")
    reg("DCN_E60", SCRATCH / "outputs/dcn_v2_g4_e60/val_scores_qsm.npy", SCRATCH / "outputs/dcn_v2_g4_e60/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_base_dcn_v2_g4_e60")
    reg("SIM_E34", SCRATCH / "outputs/sim_qsm_g4_e34/val_scores_qsm.npy", SCRATCH / "outputs/sim_qsm_g4_e34/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_base_sim_qsm_g4_e34")
    M["MT18_CLEAN"] = dict(tr_v=M["MT18_edge_g16_pfdclean_s972"]["tr_v"], tr_t=M["MT18_edge_g16_pfdclean_s972"]["tr_t"],
                           ft_v=fc(np.load(SCRATCH / "outputs/ftreg_live_mt18/val_ft_scores.npy").astype(np.float64), vm),
                           ft_t=fc(np.load(SCRATCH / "outputs/ftreg_live_mt18/test_ft_scores.npy").astype(np.float64), tm))
    for lnm, ldir in [("LUPI3_DCN", "lupi3_dcn_v2_g4_e60"), ("LUPI3_SLATE", "lupi3_slatepair_v2_g4_e52")]:
        lv = fc(np.load(SCRATCH / f"outputs/{ldir}/val_scores.npy").astype(np.float64), vm)
        lt = fc(np.load(SCRATCH / f"outputs/{ldir}/test_scores.npy").astype(np.float64), tm)
        M[lnm] = dict(tr_v=lv, tr_t=lt, ft_v=lv, ft_t=lt)

    v53_cfg = json.loads((ROOT / "configs/v053d_live_slg.json").read_text())["pipeline_config"]
    w_g10 = {
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984": 0.12, "NI2_POP": 0.09, "MT8_poplight_pseudo_g2_s958": 0.11,
        "MT6_poplight_g2_s956": 0.04, "MT20_full_g16_v2_d256_3L_g6_s982": 0.14, "NI4_full_luo_g16_next2_d320": 0.12,
        "NI2_E60": 0.12, "MT5_full_g16_knots_g2_s955": 0.08, "MT4_full_luo_knots_g2_s954": 0.03,
        "MT3_full_luo_pseudo_g2_s953": 0.02, "MT17_edge_luo_g16_clean_s971": 0.03, "MT18_CLEAN": 0.03,
        "NI1_full_g16_next": 0.02, "NI3_full_g16_next_deep": 0.02, "DCN1_full_g16_d256_tabm16_g6_s991": 0.01,
        "SLATE": 0.01, "SIM_E34": 0.01,
    }
    w_orig = {k: 0.75 * w_g10.get(k, 0.0) + 0.25 * v53_cfg["w_mt"].get(k, 0.0) for k in set(w_g10) | set(v53_cfg["w_mt"])}
    w_orig = {k: v for k, v in w_orig.items() if v > 1e-6}

    def run_s1(label, wm, mm, ref=None):
        tw = sum(wm.values())
        sv = fc(sum((w / tw) * (M[k]["tr_v"] if mm.get(k) == "tr" else (M[k].get("ftr_v", M[k]["ft_v"]) if mm.get(k) == "ftr" else (0.7 * M[k]["tr_v"] + 0.3 * M[k]["ft_v"] if mm.get(k) == "b30" else M[k]["ft_v"]))) for k, w in wm.items()), vm)
        nd = ndcg_by_group(vy, sv, vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, vy, vm, all_v)); qc = float(qsm_loss_np(sv, vy, vm, cln_f)); ql = float(qsm_loss_np(sv, vy, vm, late_v))
        h1 = hit_at_1(vy, sv, vm, all_v)
        dstr = ""
        if ref is not None:
            dc, sec = paired(nd[cln_f] - ref[cln_f], cluster=cl[cln_f])
            dl, sel = paired(nd[late_v] - ref[late_v], cluster=cl[late_v])
            dstr = f" | dCLN={dc:+.5f}±{sec:.5f} dLA={dl:+.5f}"
        print(f"  {label:36s} | ALL={nd.mean():.5f} CLN={nd[cln_f].mean():.5f} LA={nd[late_v].mean():.5f} | Q={q:.5f} Qc={qc:.5f} Ql={ql:.5f} H1={h1:.5f}{dstr}", flush=True)
        return nd

    m_orig = {"MT20_full_g16_v2_d256_3L_g6_s982": "tr", "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984": "tr",
              "DCN1_full_g16_d256_tabm16_g6_s991": "tr", "MT5_full_g16_knots_g2_s955": "b30",
              "NI1_full_g16_next": "ftr", "NI3_full_g16_next_deep": "ftr", "NI4_full_luo_g16_next2_d320": "ftr"}
    nd0 = run_s1("S1_Orig_v060", w_orig, m_orig)

    # Purge ALL luo11-tainted FT (MT2..19 + NI1/NI2/NI3/NI4 -> tr; keep ONLY clean GOLD4/zero-luo11 FT on NI2_E60/SLATE/NI2_POP/DCN_E60/SIM_E34/MT18_CLEAN!)
    clean_ft_ok = {"NI2_E60", "SLATE", "NI2_POP", "DCN_E60", "SIM_E34", "MT18_CLEAN", "LUPI3_DCN", "LUPI3_SLATE"}
    m_zero_luo11 = {k: ("ft" if k in clean_ft_ok else "tr") for k in w_orig}
    run_s1("S1_Zero_luo11 (ALL old FT->tr!)", w_orig, m_zero_luo11, nd0)

    # Upgraded clean weights (+LUPI3_DCN + LUPI3_SLATE + DCN_E60 + more NI2_E60/SLATE/MT22_pop!)
    w_up = dict(w_orig)
    w_up["DCN_E60"] = 0.04
    w_up["LUPI3_DCN"] = 0.03
    w_up["LUPI3_SLATE"] = 0.03
    w_up["SLATE"] = 0.04
    w_up["NI2_E60"] = 0.16
    w_up["NI4_full_luo_g16_next2_d320"] = 0.07
    w_up["MT5_full_g16_knots_g2_s955"] = 0.05
    m_up = {k: ("ft" if k in clean_ft_ok else "tr") for k in w_up}
    run_s1("S1_Zero_luo11 + DCN_E60 + LUPI3!", w_up, m_up, nd0)


if __name__ == "__main__":
    main()
