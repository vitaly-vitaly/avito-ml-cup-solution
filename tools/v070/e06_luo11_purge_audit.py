#!/usr/bin/env python3
"""E06: Exact Stage-1 `luo11` / `orig_FT` Purge & Cleanliness Audit (strictly <=4 threads!).

Compares on `val` (ALL, CLEAN75, thLk25, LATE, Q, Q_cln, Ql, Hit@1) AND `test` parity:
  1. Exact Stage-1 inside `v060_gen10_final_solo` (heavy `orig_FT` + `luo5` + 25% v053d mix!)
  2. `orig_FT -> clean tr` swap on MT2/3/4/5/6/8/17 (ZERO `luo11`!)
  3. 100% Zero-`luo11` & Zero-`luo5` Clean Gen-10 Stage-1 (NI2_E60_GOLD4, SLATE_GOLD4, DCN_W1_GOLD4,
     MT20_tr, MT22_pop_tr, NI2_POP, DCN_E60, SIM_E34, MT18_CLEAN, MT5_tr, MT8_tr, MT6_tr, NI1/NI3_FTreg)!
  4. Adding `v14_ens` / `v16_master` CP on top of clean Stage-1!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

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
ASSETS = ROOT / "scratch/v070_assets"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_stage1_model
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired


def main():
    t0 = time.time()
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

    # Exact CLEAN75 vs thLk25 split!
    h_te = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(h_te[h_te > 0]))
    thlk_f = np.array([(in_th[co_v[i]:co_v[i + 1]] & (vy[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])
    cln_f = ~thlk_f

    # Load all Stage-1 models cleanly
    keys_old = [
        "MT2_poplight_s952", "MT3_full_luo_pseudo_g2_s953", "MT4_full_luo_knots_g2_s954",
        "MT5_full_g16_knots_g2_s955", "MT6_poplight_g2_s956", "MT8_poplight_pseudo_g2_s958",
        "MT17_edge_luo_g16_clean_s971", "MT18_edge_g16_pfdclean_s972",
        "MT19_poplight_v2_d256_3L_g6_s981", "MT20_full_g16_v2_d256_3L_g6_s982",
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984", "DCN1_full_g16_d256_tabm16_g6_s991",
        "NI1_full_g16_next", "NI2_poplight_next_fm", "NI3_full_g16_next_deep", "NI4_full_luo_g16_next2_d320",
    ]
    M = {}
    for k in keys_old:
        d = load_stage1_model(k, vm, tm, prefer_qsm=True)
        if d is not None:
            M[k] = d

    def reg(k, tr_v_p, tr_t_p, ft_dir: Path):
        tv = fc(np.load(tr_v_p).astype(np.float64), vm)
        tt = fc(np.load(tr_t_p).astype(np.float64), tm)
        fv = fc(np.load(ft_dir / "val_ft_scores.npy").astype(np.float64), vm)
        ft = fc(np.load(ft_dir / "test_ft_scores.npy").astype(np.float64), tm)
        M[k] = dict(tr_v=tv, tr_t=tt, ft_v=fv, ft_t=ft, ftr_v=fv, ftr_t=ft)

    reg("NI2_E60", SCRATCH / "outputs/ni2_full_g4_e60/val_scores_qsm.npy", SCRATCH / "outputs/ni2_full_g4_e60/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_gold4_ni2_e60")
    reg("SLATE", SCRATCH / "outputs/slatepair_v2_g4_e52/val_scores_qsm.npy", SCRATCH / "outputs/slatepair_v2_g4_e52/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_gold4_slate_e52")
    reg("NI2_POP", SCRATCH / "outputs/gen9_ni2_poplight/val_scores_qsm.npy", SCRATCH / "outputs/gen9_ni2_poplight/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_base_ni2_poplight")
    dcn_g = SCRATCH / "outputs/ftreg_gold4_dcn_w1"
    dcn_d = dcn_g if (dcn_g / "val_ft_scores.npy").exists() else SCRATCH / "outputs/ftreg_live_dcn_v2_full_g16"
    reg("DCN_W1", SCRATCH / "outputs/dcn_v2_full_g16/val_scores_qsm.npy", SCRATCH / "outputs/dcn_v2_full_g16/test_scores_qsm.npy", dcn_d)
    reg("DCN_E60", SCRATCH / "outputs/dcn_v2_g4_e60/val_scores_qsm.npy", SCRATCH / "outputs/dcn_v2_g4_e60/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_base_dcn_v2_g4_e60")
    reg("SIM_E34", SCRATCH / "outputs/sim_qsm_g4_e34/val_scores_qsm.npy", SCRATCH / "outputs/sim_qsm_g4_e34/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_base_sim_qsm_g4_e34")
    # MT18 clean FT_reg_LIVE
    m18 = M["MT18_edge_g16_pfdclean_s972"]
    M["MT18_CLEAN"] = dict(
        tr_v=m18["tr_v"], tr_t=m18["tr_t"],
        ft_v=fc(np.load(SCRATCH / "outputs/ftreg_live_mt18/val_ft_scores.npy").astype(np.float64), vm),
        ft_t=fc(np.load(SCRATCH / "outputs/ftreg_live_mt18/test_ft_scores.npy").astype(np.float64), tm),
    )
    # Also check LUPI3 models!
    for lnm, ldir in [("LUPI3_NI2", "lupi3_ni2_full_g4_e60"), ("LUPI3_DCN", "lupi3_dcn_v2_g4_e60"), ("LUPI3_SLATE", "lupi3_slatepair_v2_g4_e52")]:
        p = SCRATCH / "outputs" / ldir
        if (p / "val_scores.npy").exists():
            lv = fc(np.load(p / "val_scores.npy").astype(np.float64), vm)
            lt = fc(np.load(p / "test_scores.npy").astype(np.float64), tm)
            M[lnm] = dict(tr_v=lv, tr_t=lt, ft_v=lv, ft_t=lt)

    def blend_s1(w_map: dict[str, float], mode_map: dict[str, str]):
        # mode in {"tr", "ft", "ftr", "blend30"}
        sv = np.zeros(len(vy), dtype=np.float64)
        st = np.zeros(int(tm.sum()), dtype=np.float64)
        tw = sum(w_map.values())
        for k, w in w_map.items():
            md = mode_map.get(k, "ft")
            d = M[k]
            if md == "tr":
                vv, tt = d["tr_v"], d["tr_t"]
            elif md == "ftr":
                vv, tt = d.get("ftr_v", d["ft_v"]), d.get("ftr_t", d["ft_t"])
            elif md == "blend30":
                vv = 0.70 * d["tr_v"] + 0.30 * d["ft_v"]
                tt = 0.70 * d["tr_t"] + 0.30 * d["ft_t"]
            else:
                vv, tt = d["ft_v"], d["ft_t"]
            sv += (w / tw) * vv
            st += (w / tw) * tt
        return fc(sv, vm), fc(st, tm)

    # Exact v060_gen10_final_solo Stage-1 weights & modes!
    v53_cfg = json.loads((ROOT / "configs/v053d_live_slg.json").read_text())["pipeline_config"]
    w_g10 = {
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984": 0.12, "NI2_POP": 0.09, "MT8_poplight_pseudo_g2_s958": 0.11,
        "MT6_poplight_g2_s956": 0.04, "MT20_full_g16_v2_d256_3L_g6_s982": 0.14, "NI4_full_luo_g16_next2_d320": 0.12,
        "NI2_E60": 0.12, "MT5_full_g16_knots_g2_s955": 0.08, "MT4_full_luo_knots_g2_s954": 0.03,
        "MT3_full_luo_pseudo_g2_s953": 0.02, "MT17_edge_luo_g16_clean_s971": 0.03, "MT18_CLEAN": 0.03,
        "NI1_full_g16_next": 0.02, "NI3_full_g16_next_deep": 0.02, "DCN1_full_g16_d256_tabm16_g6_s991": 0.01,
        "SLATE": 0.01, "SIM_E34": 0.01,
    }
    w_solo_orig = {}
    for k in set(w_g10) | set(v53_cfg["w_mt"]):
        v = 0.75 * w_g10.get(k, 0.0) + 0.25 * v53_cfg["w_mt"].get(k, 0.0)
        if v > 1e-6:
            w_solo_orig[k] = v
    modes_orig = {
        "MT20_full_g16_v2_d256_3L_g6_s982": "tr",
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984": "tr",
        "DCN1_full_g16_d256_tabm16_g6_s991": "tr",
        "MT5_full_g16_knots_g2_s955": "blend30",
        "NI1_full_g16_next": "ftr", "NI3_full_g16_next_deep": "ftr", "NI4_full_luo_g16_next2_d320": "ftr",
    }

    # Mode B: Exact same weights, but purge ALL orig_FT (`luo11`) -> `tr` on MT2/3/4/5/6/8/17/18/19/NI2!
    modes_no_origft = dict(modes_orig)
    for k in ("MT2_poplight_s952", "MT3_full_luo_pseudo_g2_s953", "MT4_full_luo_knots_g2_s954",
              "MT5_full_g16_knots_g2_s955", "MT6_poplight_g2_s956", "MT8_poplight_pseudo_g2_s958",
              "MT17_edge_luo_g16_clean_s971", "MT18_edge_g16_pfdclean_s972", "MT19_poplight_v2_d256_3L_g6_s981",
              "NI2_poplight_next_fm"):
        modes_no_origft[k] = "tr"

    # Mode C: 100% ZERO-LUO (drops luo5 models MT3/MT4/MT17/NI4 completely!) + boosted clean Gen-10 GOLD4 + 38% Poplight!
    w_pure_clean = {
        "NI2_E60": 0.22,
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.14,
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984": 0.16,
        "NI2_POP": 0.14,
        "DCN_E60": 0.08,
        "DCN_W1": 0.05,
        "SLATE": 0.06,
        "SIM_E34": 0.03,
        "MT18_CLEAN": 0.04,
        "MT5_full_g16_knots_g2_s955": 0.04,
        "MT8_poplight_pseudo_g2_s958": 0.04,
    }
    modes_pure_clean = {k: ("tr" if k.startswith("MT") and k != "MT18_CLEAN" else "ft") for k in w_pure_clean}

    # Mode D: Mode C + clean Gen-10 tr-only (ZERO val FT at all — 100% train-only zero-val-overfit baseline!)
    modes_tr_only = {k: "tr" for k in w_pure_clean}

    print("=== STAGE-1 `luo11` / `orig_FT` PURGE AUDIT (ZERO STAGE-2 / ZERO CP!) ===")
    ref_nd = ref_cln = None
    for name, wm, mm in [
        ("S1_Orig_v060 (has orig_FT + luo5)", w_solo_orig, modes_orig),
        ("S1_SameW_PurgeOrigFT (no luo11)", w_solo_orig, modes_no_origft),
        ("S1_PureClean_Gen10 (0% luo5/11!)", w_pure_clean, modes_pure_clean),
        ("S1_PureClean_TrOnly (0% val FT!)", w_pure_clean, modes_tr_only),
    ]:
        sv, st = blend_s1(wm, mm)
        nd = ndcg_by_group(vy, sv, vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, vy, vm, all_v))
        qc = float(qsm_loss_np(sv, vy, vm, cln_f))
        ql = float(qsm_loss_np(sv, vy, vm, late_v))
        h1 = hit_at_1(vy, sv, vm, all_v)
        par = 100.0 * st.std() / max(sv.std(), 1e-8)
        if ref_nd is None:
            ref_nd, ref_cln = nd, nd[cln_f]
            dstr = ""
        else:
            da, sea = paired(nd - ref_nd, cluster=cl)
            dc, sec = paired(nd[cln_f] - ref_cln, cluster=cl[cln_f])
            dstr = f" | dALL={da:+.5f} dCLN={dc:+.5f}±{sec:.5f} ({dc/max(sec,1e-9):+.1f}s)"
        print(
            f"  {name:36s} | ALL={nd.mean():.5f} CLN={nd[cln_f].mean():.5f} thLk={nd[thlk_f].mean():.5f} LA={nd[late_v].mean():.5f} "
            f"| Q={q:.5f} Qc={qc:.5f} Ql={ql:.5f} H1={h1:.5f} par={par:.1f}%{dstr}",
            flush=True,
        )

    # Also print LUPI3 individual quality!
    if "LUPI3_NI2" in M:
        print("\n=== CHECKING EXISTING UNUSED LUPI3 MODELS (tr vs LUPI3) ===")
        for base_k, lupi_k in [("NI2_E60", "LUPI3_NI2"), ("DCN_E60", "LUPI3_DCN"), ("SLATE", "LUPI3_SLATE")]:
            if lupi_k in M:
                bv, lv = M[base_k]["tr_v"], M[lupi_k]["tr_v"]
                ndb = ndcg_by_group(vy, bv, vm, (None,))["ndcg"]
                ndl = ndcg_by_group(vy, lv, vm, (None,))["ndcg"]
                print(
                    f"  {base_k:8s} tr -> {lupi_k:12s} | ALL: {ndb.mean():.5f} -> {ndl.mean():.5f} ({ndl.mean()-ndb.mean():+.5f}) "
                    f"| CLN: {ndb[cln_f].mean():.5f} -> {ndl[cln_f].mean():.5f} ({ndl[cln_f].mean()-ndb[cln_f].mean():+.5f}) "
                    f"| Q: {qsm_loss_np(bv,vy,vm,all_v):.5f} -> {qsm_loss_np(lv,vy,vm,all_v):.5f}",
                    flush=True,
                )
    print(f"\n[DONE E06 in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
