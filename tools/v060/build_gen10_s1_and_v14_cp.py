#!/usr/bin/env python3
"""Build Gen-10 H-Gated Stage-1 Super-Prior (using ALL landed Gen-10 archs: NI2_e60, NI2_poplight,
DCN_w1/e60, SlatePair_e52, MT20_tr, MT18_FTLIVE + MT/NI backbone) and verify >=35% lag-proof poplight,
then save val/test_gen10_s1_prior.npy for V14_GEN10 Counter-Physics Cavity BP2+BP3 rescore!"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import build_stage1, load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, paired

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
SC = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B, seg = ctx["A"], ctx["B"], ctx["seg"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy")
    h_t = np.load(NN / "test/h.npy")
    _, _, late_v = val_splits("artifacts/nn")
    pub_m = m_v > 0
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_t <= np.quantile(ts_t, 0.30), m_t)

    def reg(key, trv, trt, ftv, fwv, ftt):
        trv, trt = fc(np.load(trv).astype(np.float64), m_v), fc(np.load(trt).astype(np.float64), m_t)
        ftv, fwv, ftt = fc(np.load(ftv).astype(np.float64), m_v), fc(np.load(fwv).astype(np.float64), m_v), fc(np.load(ftt).astype(np.float64), m_t)
        ctx["M"][key] = dict(tr_v=trv, tr_t=trt, ft_v=ftv, fw_v=fwv, ft_t=ftt, ftr_v=ftv, fwr_v=fwv, ftr_t=ftt)

    reg("NI2_E60_B", SC/"outputs/ni2_full_g4_e60/val_scores_qsm.npy", SC/"outputs/ni2_full_g4_e60/test_scores_qsm.npy",
        SC/"outputs/ftreg_base_ni2_full_g4_e60/val_ft_scores.npy", SC/"outputs/ftreg_base_ni2_full_g4_e60/val_fwd_scores.npy", SC/"outputs/ftreg_base_ni2_full_g4_e60/test_ft_scores.npy")
    reg("NI2_E60_L", SC/"outputs/ni2_full_g4_e60/val_scores_qsm.npy", SC/"outputs/ni2_full_g4_e60/test_scores_qsm.npy",
        SC/"outputs/ftreg_live_ni2_full_g4_e60/val_ft_scores.npy", SC/"outputs/ftreg_live_ni2_full_g4_e60/val_fwd_scores.npy", SC/"outputs/ftreg_live_ni2_full_g4_e60/test_ft_scores.npy")
    reg("NI2_POP_B", SC/"outputs/gen9_ni2_poplight/val_scores_qsm.npy", SC/"outputs/gen9_ni2_poplight/test_scores_qsm.npy",
        SC/"outputs/ftreg_base_ni2_poplight/val_ft_scores.npy", SC/"outputs/ftreg_base_ni2_poplight/val_fwd_scores.npy", SC/"outputs/ftreg_base_ni2_poplight/test_ft_scores.npy")
    reg("NI2_POP_L", SC/"outputs/gen9_ni2_poplight/val_scores_qsm.npy", SC/"outputs/gen9_ni2_poplight/test_scores_qsm.npy",
        SC/"outputs/ftreg_live_ni2_poplight/val_ft_scores.npy", SC/"outputs/ftreg_live_ni2_poplight/val_fwd_scores.npy", SC/"outputs/ftreg_live_ni2_poplight/test_ft_scores.npy")
    reg("DCN_W1_L", SC/"outputs/dcn_v2_full_g16/val_scores_qsm.npy", SC/"outputs/dcn_v2_full_g16/test_scores_qsm.npy",
        SC/"outputs/ftreg_live_dcn_v2_full_g16/val_ft_scores.npy", SC/"outputs/ftreg_live_dcn_v2_full_g16/val_fwd_scores.npy", SC/"outputs/ftreg_live_dcn_v2_full_g16/test_ft_scores.npy")
    reg("DCN_E60_L", SC/"outputs/dcn_v2_g4_e60/val_scores_qsm.npy", SC/"outputs/dcn_v2_g4_e60/test_scores_qsm.npy",
        SC/"outputs/ftreg_live_dcn_v2_g4_e60/val_ft_scores.npy", SC/"outputs/ftreg_live_dcn_v2_g4_e60/val_fwd_scores.npy", SC/"outputs/ftreg_live_dcn_v2_g4_e60/test_ft_scores.npy")
    reg("SLATE_E52_L", SC/"outputs/slatepair_v2_g4_e52/val_scores_qsm.npy", SC/"outputs/slatepair_v2_g4_e52/test_scores_qsm.npy",
        SC/"outputs/ftreg_live_slatepair_v2_g4_e52/val_ft_scores.npy", SC/"outputs/ftreg_live_slatepair_v2_g4_e52/val_fwd_scores.npy", SC/"outputs/ftreg_live_slatepair_v2_g4_e52/test_ft_scores.npy")
    reg("MT18_FTL", SC/"outputs/lupi_mt18/val_scores.npy", SC/"outputs/lupi_mt18/test_scores.npy",
        SC/"outputs/ftreg_live_mt18/val_ft_scores.npy", SC/"outputs/ftreg_live_mt18/val_fwd_scores.npy", SC/"outputs/ftreg_live_mt18/test_ft_scores.npy")

    # Reference v049 Stage-1 & v053d Stage-1
    v053d_cfg = json.loads(Path(__file__).resolve().parents[2] / "/configs/v053d_live_slg.json"[1:].read_text())["pipeline_config"]
    s1_53_v, s1_53_f, s1_53_t, _ = build_stage1(ctx, v053d_cfg["w_mt"], a_mt=0.85, ftw=0.50)
    nd53 = ndcg_by_group(y_v, s1_53_v, m_v, (None,))["ndcg"]
    q53 = float(qsm_loss_np(s1_53_v, y_v, m_v, pub_m))
    ql53 = float(qsm_loss_np(s1_53_f, y_v, m_v, late_v))
    h53 = hit_at_1(y_v, s1_53_v, m_v, pub_m)
    print(f"[v053d_S1] ALL={nd53.mean():.5f} LATE={nd53[late_v].mean():.5f} H1={h53:.5f} | Q={q53:.5f} Ql={ql53:.5f}", flush=True)

    # Gen-10 4-Arch Balanced Stage-1 (>=36% true lag-proof poplight: MT2 3% + MT6 5% + MT8 13% + NI2_POP 15% = 36%!)
    w_g10 = {
        "MT2_poplight_s952": 0.03,
        "MT6_poplight_g2_s956": 0.05,
        "MT8_poplight_pseudo_g2_s958": 0.13,
        "NI2_POP_B": 0.15,                     # 36% lag-proof poplight!!
        "MT3_full_luo_pseudo_g2_s953": 0.04,
        "MT4_full_luo_knots_g2_s954": 0.06,
        "MT5_full_g16_knots_g2_s955": 0.09,
        "MT17_edge_luo_g16_clean_s971": 0.05,
        "MT18_FTL": 0.05,
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.08,
        "NI1_full_g16_next": 0.05,
        "NI3_full_g16_next_deep": 0.05,
        "NI2_E60_B": 0.11,
        "DCN_W1_L": 0.03,
        "SLATE_E52_L": 0.03,
    }
    ft_map = {"MT20_full_g16_v2_d256_3L_g6_s982": 0.0}
    s1_vo, s1_vf, s1_to, _ = build_stage1(ctx, w_g10, a_mt=0.88, ftw=0.50, ft_reg_keys=["NI1_full_g16_next", "NI3_full_g16_next_deep"], ft_w_map=ft_map)

    # Apply structural H-gating (H==0: SLATE_E52 + s1_44a + DCN; H1-15: MT20_tr!)
    h0_rv, h0_rt = np.repeat(h_v == 0, m_v), np.repeat(h_t == 0, m_t)
    h15_rv, h15_rt = np.repeat((h_v >= 1) & (h_v <= 15), m_v), np.repeat((h_t >= 1) & (h_t <= 15), m_t)
    sl_v, sl_f, sl_t = ctx["M"]["SLATE_E52_L"]["ft_v"], ctx["M"]["SLATE_E52_L"]["fw_v"], ctx["M"]["SLATE_E52_L"]["ft_t"]
    dc_v, dc_f, dc_t = ctx["M"]["DCN_W1_L"]["ft_v"], ctx["M"]["DCN_W1_L"]["fw_v"], ctx["M"]["DCN_W1_L"]["ft_t"]
    mt20_v, mt20_t = ctx["M"]["MT20_full_g16_v2_d256_3L_g6_s982"]["tr_v"], ctx["M"]["MT20_full_g16_v2_d256_3L_g6_s982"]["tr_t"]
    s44_v, s44_t = ctx["s1_44_v"], ctx["s1_44_t"]
    sd_v, sd_t = float(s1_vo.std()), float(s1_to.std())

    s1_vo_h = s1_vo + np.where(
        h0_rv,
        0.45 * (sl_v * (sd_v / sl_v.std()) - s1_vo) + 0.15 * (dc_v * (sd_v / dc_v.std()) - s1_vo) + 0.20 * (s44_v * (sd_v / s44_v.std()) - s1_vo),
        0.0,
    ) + np.where(h15_rv, 0.18 * (mt20_v * (sd_v / mt20_v.std()) - s1_vo), 0.0)
    s1_vf_h = s1_vf + np.where(
        h0_rv,
        0.45 * (sl_f * (sd_v / sl_f.std()) - s1_vf) + 0.15 * (dc_f * (sd_v / dc_f.std()) - s1_vf) + 0.20 * (s44_v * (sd_v / s44_v.std()) - s1_vf),
        0.0,
    ) + np.where(h15_rv, 0.18 * (mt20_v * (sd_v / mt20_v.std()) - s1_vf), 0.0)
    s1_to_h = fc(
        s1_to + np.where(
            h0_rt,
            0.45 * (sl_t * (sd_t / sl_t.std()) - s1_to) + 0.15 * (dc_t * (sd_t / dc_t.std()) - s1_to) + 0.20 * (s44_t * (sd_t / s44_t.std()) - s1_to),
            0.0,
        ) + np.where(h15_rt, 0.18 * (mt20_t * (sd_t / mt20_t.std()) - s1_to), 0.0),
        m_t,
    )

    for nm, sv, sf, st in [("Gen10_S1_raw", s1_vo, s1_vf, s1_to), ("Gen10_S1_Hgated", s1_vo_h, s1_vf_h, s1_to_h)]:
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        da, se = paired(nd - nd53, cluster=cl)
        q = float(qsm_loss_np(sv, y_v, m_v, pub_m))
        ql = float(qsm_loss_np(sf, y_v, m_v, late_v))
        h1 = hit_at_1(y_v, sv, m_v, pub_m)
        ptp = 100.0 * st[pub_r].std() / sv.std(); ppr = 100.0 * st[~pub_r].std() / sv.std()
        print(f"  [{nm:16s}] ALL={nd.mean():.5f}({da:+.5f}±{se:.5f}) H0={nd[h_v==0].mean():.5f} c40={nd[seg['cold>=40%']].mean():.5f} H1={h1:.5f}({h1-h53:+.5f}) | Q={q:.5f}({q-q53:+.5f}) Ql={ql:.5f}({ql-ql53:+.5f}) | par={ptp:.1f}/{ppr:.1f}%", flush=True)

    out_d = SC / "clean_anchors"
    out_d.mkdir(parents=True, exist_ok=True)
    np.save(out_d / "val_gen10_s1_prior.npy", s1_vo_h.astype(np.float32))
    np.save(out_d / "test_gen10_s1_prior.npy", s1_to_h.astype(np.float32))
    print(f"[Saved Gen-10 H-gated S1 prior in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
