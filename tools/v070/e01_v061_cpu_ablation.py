#!/usr/bin/env python3
"""E01: Clean CPU ablation directly on top of v060_gen10_final_solo & Gen10_S2 (<=4 threads, <4GB RAM).
Tests 4 immediate zero-GPU hypotheses cleanly on val (ALL, CLEAN75, LATE, pos_has_fut, pos_warm, pos_fresh, M>80, pD3):
  H1: Replace 65% wcp0 + 35% v13 with listwise ExactQSM CP (v14_LGB_ExactQSM + v14_CB_QSM + v14_BP2)
  H2: Add non-neural rand_gbdt_s1 (xgb_full_20M + lgb_full_20M + lgb_poplight_20M, corr=0.83!)
  H3: Check purging luo11 orig_FT (replacing MT5/MT8/MT6/MT2/MT3/MT4/MT17 orig_FT with pure tr)
  H4: Check clean Stage-2 (~hit_feed, no 1e3*hits) + unified seed42 folds + exact Stage-3 blend weights!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
OUT = SCRATCH / "outputs"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, paired


def main():
    t0 = time.time()
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    viid = np.load(NN / "val/item_id.npy").astype(np.int32)
    v_stic = np.load(NN / "val/st_ic.npy").astype(np.int32)
    vuid = np.load(NN / "val/user_id.npy").astype(np.int32)
    vfid = np.load(NN / "val/feed_id.npy").astype(np.int32)
    cl = np.where(vuid > 0, vuid.astype(np.int64), -1 - vfid.astype(np.int64))
    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    _, _, late_v = val_splits(str(NN))
    all_v = vm > 0

    # Masks
    thiid = np.unique(np.load(NN / "test/history__item_id.npy").astype(np.int32))
    feed_thlk = np.add.reduceat(((vy == 1) & np.isin(viid, thiid)).astype(np.int32), voff[:-1]) > 0
    feed_clean = ~feed_thlk
    panel_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_panel.npy").astype(np.float64)
    has_v = np.abs(panel_v[:, 19]) > 1e-8
    feed_has_pos = np.add.reduceat(((vy == 1) & has_v).astype(np.int32), voff[:-1]) > 0
    feed_warm_pos = np.add.reduceat(((vy == 1) & (v_stic > 0)).astype(np.int32), voff[:-1]) > 0
    feed_m80 = vm > 80

    # Load refs
    v53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    fin_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp_s2 = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_wcp_v = plateau_ld("wcp_v").astype(np.float64)

    # Load v14 listwise CP components & rand_gbdt_s1
    wcp0 = panel_v[:, 19]
    v14_lgb_qsm = np.load(OUT / "counter_v14_gen10/val_V13_LGB_ExactQSM.npy").astype(np.float64)
    v14_cb_qsm = np.load(OUT / "counter_v14_gen10/val_V13_CB_QSM.npy").astype(np.float64)
    v14_bp2 = np.load(OUT / "counter_v14_gen10/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v14_xgb_d6 = np.load(OUT / "counter_v14_gen10/val_V13_XGB_d6.npy").astype(np.float64)
    # Match scale to wcp0 on has_v
    def match_cp(x):
        return x * (float(wcp0[has_v].std()) / max(float(x[has_v].std()), 1e-8))
    cp_listwise = 0.45 * match_cp(v14_lgb_qsm) + 0.30 * match_cp(v14_cb_qsm) + 0.25 * match_cp(v14_bp2)
    cp_hyb = 0.25 * wcp0 + 0.75 * cp_listwise

    # rand_gbdt_s1 (pure non-neural 20M GBDT!)
    g_xgb = fc(np.load(OUT / "rand_gbdt_s1/xgb_full_20M_val.npy").astype(np.float64), vm)
    g_lgb = fc(np.load(OUT / "rand_gbdt_s1/lgb_full_20M_val.npy").astype(np.float64), vm)
    g_pop = fc(np.load(OUT / "rand_gbdt_s1/lgb_poplight_20M_val.npy").astype(np.float64), vm)
    g_ens = 0.50 * g_xgb + 0.30 * g_lgb + 0.20 * g_pop
    g_ens = g_ens * (fin_v.std() / max(g_ens.std(), 1e-8))

    nd_ref = ndcg_by_group(vy, fin_v, vm, (None,))["ndcg"]
    q_ref = float(qsm_loss_np(fin_v, vy, vm, all_v))
    ql_ref = float(qsm_loss_np(fin_v, vy, vm, late_v))
    h1_ref = hit_at_1(vy, fin_v, vm, all_v)

    def show(name: str, sc: np.ndarray, cp_vec: np.ndarray | None = None):
        sc = fc(sc, vm)
        nd = ndcg_by_group(vy, sc, vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sc, vy, vm, all_v))
        ql = float(qsm_loss_np(sc, vy, vm, late_v))
        h1 = hit_at_1(vy, sc, vm, all_v)
        da, se = paired(nd - nd_ref, cluster=cl)
        dcln = float((nd[feed_clean] - nd_ref[feed_clean]).mean())
        dla = float((nd[late_v] - nd_ref[late_v]).mean())
        dfut = float((nd[feed_has_pos] - nd_ref[feed_has_pos]).mean())
        dwm = float((nd[feed_warm_pos] - nd_ref[feed_warm_pos]).mean())
        dm80 = float((nd[feed_m80] - nd_ref[feed_m80]).mean())
        cp_u = wcp_s2 if cp_vec is None else cp_vec
        p3 = eval_private_thinned_witness(vy, vm, has_v, sc - cp_u, cp_u, v53 - ref_wcp_v, ref_wcp_v)
        print(
            f"  {name:34s} | ALL={nd.mean():.5f} ({da:+.5f}±{se:.5f}) CLN={dcln:+.5f} LA={dla:+.5f} "
            f"| FUT={dfut:+.5f} WM={dwm:+.5f} M80={dm80:+.5f} | dQ={q-q_ref:+.5f} dQl={ql-ql_ref:+.5f} dH1={h1-h1_ref:+.5f} pD3={p3['priv_d3_dNDCG']:+.5f}",
            flush=True,
        )

    print("=== E01: IMMEDIATE ZERO-GPU DIAGNOSTIC ABLATIONS vs v060_FINAL (0.40857 val / 0.40357 LB) ===", flush=True)
    show("REF v060_FINAL", fin_v)
    # 1. Swap CP on top of fin_v: subtract old wcp_s2 part (~0.60*wcp_s2 + 0.05*cp_cal) -> test replacing with cp_listwise!
    # Cleaner: add delta_cp = alpha * (cp_listwise - wcp_s2) directly to fin_v!
    for a in (0.35, 0.55, 0.75, 1.00):
        show(f"H1: + {a:.2f}*(cp_listwise - wcp_s2)", fin_v + a * (cp_listwise - wcp_s2), wcp_s2 + a * (cp_listwise - wcp_s2))
    # Also test pure v14_LGB_ExactQSM swap
    cp_lgb = match_cp(v14_lgb_qsm)
    show("H1b: + 0.70*(v14_LGB_QSM - wcp_s2)", fin_v + 0.70 * (cp_lgb - wcp_s2), wcp_s2 + 0.70 * (cp_lgb - wcp_s2))
    # 2. Add non-neural rand_gbdt_s1!
    for a in (0.02, 0.035, 0.05, 0.07):
        show(f"H2: + {a:.3f}*rand_gbdt_s1 (3-ens)", (1.0 - a) * fin_v + a * g_ens)
    # 3. Combined H1 + H2!
    for acp, ag in [(0.65, 0.035), (0.75, 0.045), (0.85, 0.045)]:
        sc = (1.0 - ag) * (fin_v + acp * (cp_listwise - wcp_s2)) + ag * g_ens
        show(f"H1+H2: cp={acp:.2f} + gbdt={ag:.3f}", sc, (1.0 - ag) * (wcp_s2 + acp * (cp_listwise - wcp_s2)))

    # 4. Also check adding pure Stage-1 clean zero-luo anchor (NI2_E60_FTg4 + MT20_tr + MT22_tr + MT5_tr + MT8_tr)!
    # Load pure tr versions of MT5, MT8, MT20, MT22 + NI2_E60_FTg4
    D45 = Path("/data/avito_v045")
    ni2_g4 = fc(np.load(OUT / "ftreg_gold4_ni2_e60/val_ft_scores.npy").astype(np.float64), vm)
    mt20 = fc(np.load(D45 / "MT20_full_g16_v2_d256_3L_g6_s982/val_scores_qsm.npy").astype(np.float64), vm)
    mt22 = fc(np.load(D45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_scores_qsm.npy").astype(np.float64), vm)
    mt5 = fc(np.load(D45 / "MT5_full_g16_knots_g2_s955/val_scores.npy").astype(np.float64), vm)
    mt8 = fc(np.load(D45 / "MT8_poplight_pseudo_g2_s958/val_scores.npy").astype(np.float64), vm)
    clean_s1 = 0.30 * ni2_g4 + 0.25 * mt20 + 0.20 * mt22 + 0.15 * mt5 + 0.10 * mt8
    clean_s1 = clean_s1 * (fin_v.std() / max(clean_s1.std(), 1e-8))
    print(f"\n  [Pure 5-Model ZERO-luo Stage-1 ONLY] ALL={ndcg_by_group(vy, clean_s1, vm, (None,))['ndcg'].mean():.5f} "
          f"CLN={ndcg_by_group(vy, clean_s1, vm, (None,))['ndcg'][feed_clean].mean():.5f} "
          f"Q={qsm_loss_np(clean_s1, vy, vm, all_v):.5f}", flush=True)
    # Check adding clean_s1 + cp_listwise directly vs fin_v
    show("H3: 0.90*FIN + 0.10*clean_S1", 0.90 * fin_v + 0.10 * clean_s1)
    show("H1+H2+H3 combined", 0.88 * (fin_v + 0.75 * (cp_listwise - wcp_s2)) + 0.04 * g_ens + 0.08 * clean_s1)

    print(f"\nDone in {time.time()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
