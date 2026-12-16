#!/usr/bin/env python3
"""Build, 5-fold verify, and save the v080 pre-GPU Stage-2+Stage-3 candidate (`v080_m10_eqqsm_hgate`)
combining:
  - `v060_S2` (`w60`)
  - `v080_m10_eqqsm_solo` (`w10`: equal-feed QSM, 48 clean S1 models incl. TabM420_Hard + LGB/XGB/CB_KD420 +
    LGB_KD310_Pop + tr anchors + FreshPack v1-v7 incl. live_ctr_v7 + V13_BP2/v14/v17_al freshness-aligned CP!)
  - `v080_m08_xgb_livectr_solo` (`w08`: sum_sm diversity + live_ctr_v7)
  - Surgical `H <= 15` Stage-3 fix (`H==0 -> 0.0, 1<=H<=15 -> 0.30, H>15 -> 1.0`) applied to proven `v060` Stage-3 delta!
  - Optional tiny `+cp_cal * cp` post-Stage-3 calibration (exact v060 law: keeps `dfr` near 0% and `dcp > 0`!).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCR = ROOT / "scratch/gpu_v060"
OUT80 = ROOT / "scratch/v080"
S2D = OUT80 / "stage2_anchors"
CAND = OUT80 / "candidates"
CAND.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc
from tools.v080.build_v080_stage2_anchors import compute_unbiased_witnesses


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="v080_pregpu_eqqsm_hgate")
    ap.add_argument("--w60", type=float, default=0.35)
    ap.add_argument("--w10", type=float, default=0.45)
    ap.add_argument("--w08", type=float, default=0.20)
    ap.add_argument("--h15-w", type=float, default=0.30)
    ap.add_argument("--cp-cal", type=float, default=0.0)
    a = ap.parse_args()
    assert abs((a.w60 + a.w10 + a.w08) - 1.0) < 1e-6

    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    folds42 = np.load(S2D / "val_folds42.npy")
    _, _, late_v = val_splits(str(NN))

    v60_v = np.load(SCR / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCR / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    s2_ref_v = np.load(SCR / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    s2_ref_t = np.load(SCR / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    ref_wcp_v = np.load(SCR / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    ref_nocp_v = s2_ref_v - ref_wcp_v

    m10_v = np.load(S2D / "val_v080_m10_eqqsm_solo.npy").astype(np.float64)
    m10_f = np.load(S2D / "val_v080_m10_eqqsm_solo_fwd.npy").astype(np.float64)
    m10_t = np.load(S2D / "test_v080_m10_eqqsm_solo.npy").astype(np.float64)
    m10_nc = np.load(S2D / "val_v080_m10_eqqsm_solo_nocp.npy").astype(np.float64)
    m10_cp_v = np.load(S2D / "val_v080_m10_eqqsm_cp.npy").astype(np.float64)
    m10_cp_t = np.load(S2D / "test_v080_m10_eqqsm_cp.npy").astype(np.float64)

    m08_v = np.load(S2D / "val_v080_m08_xgb_livectr_solo.npy").astype(np.float64)
    m08_f = np.load(S2D / "val_v080_m08_xgb_livectr_solo_fwd.npy").astype(np.float64)
    m08_t = np.load(S2D / "test_v080_m08_xgb_livectr_solo.npy").astype(np.float64)
    m08_nc = np.load(S2D / "val_v080_m08_xgb_livectr_solo_nocp.npy").astype(np.float64)
    m08_cp_v = np.load(S2D / "val_v080_m08_xgb_livectr_cp.npy").astype(np.float64)
    m08_cp_t = np.load(S2D / "test_v080_m08_xgb_livectr_cp.npy").astype(np.float64)

    hg_v = np.repeat(np.where(h_v == 0, 0.0, np.where(h_v <= 15, a.h15_w, 1.0)).astype(np.float64), m_v)
    hg_t = np.repeat(np.where(h_t == 0, 0.0, np.where(h_t <= 15, a.h15_w, 1.0)).astype(np.float64), m_t)
    ds3_v = v60_v - s2_ref_v
    ds3_t = v60_t - s2_ref_t

    bv = a.w60 * s2_ref_v + a.w10 * m10_v + a.w08 * m08_v
    bf = a.w60 * s2_ref_v + a.w10 * m10_f + a.w08 * m08_f
    bt = a.w60 * s2_ref_t + a.w10 * m10_t + a.w08 * m08_t
    nc_v = a.w60 * ref_nocp_v + a.w10 * m10_nc + a.w08 * m08_nc
    cp_v = a.w60 * ref_wcp_v + a.w10 * m10_cp_v + a.w08 * m08_cp_v
    # test cp for optional tiny post-S3 calibration
    cp_t = (a.w10 * m10_cp_t + a.w08 * m08_cp_t) / max(a.w10 + a.w08, 1e-8)

    sv = fc(bv + hg_v * ds3_v + a.cp_cal * cp_v, m_v)
    sf = fc(bf + hg_v * ds3_v + a.cp_cal * cp_v, m_v)
    st = fc(bt + hg_t * ds3_t + a.cp_cal * cp_t, m_t)

    # 5-fold consistency check!
    nd_c = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
    nd_r = ndcg_by_group(y_v, v60_v, m_v, (None,))["ndcg"]
    f_nd = sum(1 for k in range(5) if float((nd_c - nd_r)[folds42 == k].mean()) > 0)
    f_q = sum(1 for k in range(5) if qsm_loss_np(sv, y_v, m_v, folds42 == k) < qsm_loss_np(v60_v, y_v, m_v, folds42 == k))
    print(f"[5-FOLD CONSISTENCY vs v060_FINAL] NDCG={f_nd}/5 folds | QSM={f_q}/5 folds")
    for k in range(5):
        mk = folds42 == k
        print(f"  fold {k}: dNDCG={(nd_c[mk]-nd_r[mk]).mean():+.5f} | dQSM={qsm_loss_np(sv,y_v,m_v,mk)-qsm_loss_np(v60_v,y_v,m_v,mk):+.5f}")

    w = compute_unbiased_witnesses(
        sv, sf, nc_v, cp_v, st, v60_v, v60_t, ref_nocp_v, ref_wcp_v,
        y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"],
    )
    print(f"[SUMMARY {a.name}] ALL={w['ALL']:.5f} ({w['dALL']:+.5f}±{w['seALL']:.5f}) PUB={w['dPUB']:+.5f} PRV={w['dPRV']:+.5f} "
          f"LA={w['dLATE']:+.5f} H15={w['dH15']:+.5f} XC={w['dXCOLD']:+.5f} | Q={w['Q']:.5f} Ql={w['Ql']:.5f} Qlf={w['Qlf']:.5f} "
          f"H1={w['H1']:.5f} | df5={w['df5']:+.4f} dcp={w['dcp']:+.4f} dfr={w['dfr']:+.2f}% par={w['par']:.1f}%", flush=True)

    np.save(CAND / f"val_{a.name}.npy", sv.astype(np.float32))
    np.save(CAND / f"val_{a.name}_fwd.npy", sf.astype(np.float32))
    np.save(CAND / f"val_{a.name}_nocp.npy", nc_v.astype(np.float32))
    np.save(CAND / f"val_{a.name}_cp.npy", cp_v.astype(np.float32))
    np.save(CAND / f"test_{a.name}.npy", st.astype(np.float32))
    print(f"[SAVED candidate arrays -> {CAND}/{{val,test}}_{a.name}.npy]")


if __name__ == "__main__":
    main()
