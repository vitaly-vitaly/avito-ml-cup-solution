#!/usr/bin/env python3
"""True apples-to-apples 11-gate audit of Gen-10 NextItem-v2 6.0ep (`ni2_full_g4_e60`) + SlatePair-v2
+ MT20 + R7/R8 + BLG24_nh + LIVE4_nh + pos_coec10 directly inside evaluate_config vs exact v053d & v060m1!"""
from __future__ import annotations

import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import evaluate_config, load_all_assets
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, paired

SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
V053D_CFG = json.loads(Path(__file__).resolve().parents[2] / "/configs/v053d_live_slg.json"[1:].read_text())["pipeline_config"]


def feed_z(X: np.ndarray, m: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if X.ndim == 1:
        X = X[:, None]
    out = np.empty_like(X)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        b = X[s:e]
        out[s:e] = np.clip((b - b.mean(0, keepdims=True)) / np.maximum(b.std(0, keepdims=True), 1e-4), -5.0, 5.0)
    return out


def show(tag, vc, vf, tc, ref, m1_nd, m1_q, m1_ql, m1_h1, ctx, non_cp_v, wcp_v):
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    _, _, late_v = val_splits("artifacts/nn")
    nd = ndcg_by_group(y_v, vc, m_v, (None,))["ndcg"]
    ndf = ndcg_by_group(y_v, vf, m_v, (None,))["ndcg"]
    q = float(qsm_loss_np(vc, y_v, m_v, m_v > 0))
    ql = float(qsm_loss_np(vf, y_v, m_v, late_v))
    h1c = hit_at_1(y_v, vc, m_v, m_v > 0)
    da53, se53 = paired(nd - ref["nd"], cluster=cl)
    dam1, sem1 = paired(nd - m1_nd, cluster=cl)
    wp, wr = ctx["W"]["pub"], ctx["W"]["priv"]
    d_pub = float((wp / wp.sum() * (nd - ref["nd"])).sum())
    d_prv = float((wr / wr.sum() * (nd - ref["nd"])).sum())
    d_fwd = float((ndf[late_v] - ref["ndf"][late_v]).mean())
    fl = audit_top1_flips_pub(tc, ref["tc"], m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], non_cp_v, wcp_v, ref["vc"] - ref["wcp_v"], ref["wcp_v"])
    print(
        f"  {tag:34s} | ALL={nd.mean():.5f}(vs53:{da53:+.5f}|vsM1:{dam1:+.5f}±{sem1:.5f}) "
        f"PUB={d_pub:+.5f} PRV={d_prv:+.5f} FWD={d_fwd:+.5f} "
        f"| dQ_M1={q-m1_q:+.5f} dQl_M1={ql-m1_ql:+.5f} dH1_M1={h1c-m1_h1:+.5f} "
        f"| pD3={p3['priv_d3_dNDCG']:+.5f} | df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%",
        flush=True,
    )


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
    _, _, late_v = val_splits("artifacts/nn")
    ref = evaluate_config(ctx, "REF_v053d", copy.deepcopy(V053D_CFG), verbose=False)

    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    m1_nd = ndcg_by_group(y_v, m1_v, m_v, (None,))["ndcg"]
    m1_q = float(qsm_loss_np(m1_v, y_v, m_v, m_v > 0))
    m1_ql = float(qsm_loss_np(m1_v, y_v, m_v, late_v))
    m1_h1 = hit_at_1(y_v, m1_v, m_v, m_v > 0)
    print(f"[REF v060m1] ALL={m1_nd.mean():.5f} LATE={m1_nd[late_v].mean():.5f} Q={m1_q:.5f} Ql={m1_ql:.5f} H1={m1_h1:.5f}", flush=True)

    # Register R7 + R8
    r7d = SCRATCH / "outputs/r7_v060_orth"
    for nm in ("R7_LGB_ExactQSM", "R7_POPLIGHT_LGB_QSM", "R7_XGB_ExactQSM_d6"):
        vv = fc(np.load(r7d / f"val_{nm}.npy").astype(np.float64), m_v)
        tt = fc(np.load(r7d / f"test_{nm}.npy").astype(np.float64), m_t)
        sc = 1.0 / (float(vv.std()) + 1e-8)
        ctx["r6_parts"][nm] = (vv * sc, tt * sc)
    r8v = fc(np.load(SCRATCH / "outputs/r8_v060_ndcg/val_R8_LGB_ExtraTrees_QSM.npy").astype(np.float64), m_v)
    r8t = fc(np.load(SCRATCH / "outputs/r8_v060_ndcg/test_R8_LGB_ExtraTrees_QSM.npy").astype(np.float64), m_t)
    ctx["r6_parts"]["R8_ET_QSM"] = (r8v / (r8v.std() + 1e-8), r8t / (r8t.std() + 1e-8))

    # Register V13
    wcp0_v, _ = ctx["wcp0"]
    hv = A["has_v"]
    v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    sc2 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
    ctx["v12_bp"] = (v13_v * sc2, v13_t * sc2)

    # Register Gen-10 NextItem-v2 6.0ep + SlatePair-v2 + FT_reg_LIVE_MT18 + LUPI_MT18!
    def reg_model(key, tr_vp, tr_tp, ft_vp, fw_vp, ft_tp):
        trv, trt = fc(np.load(tr_vp).astype(np.float64), m_v), fc(np.load(tr_tp).astype(np.float64), m_t)
        ftv, fwv, ftt = fc(np.load(ft_vp).astype(np.float64), m_v), fc(np.load(fw_vp).astype(np.float64), m_v), fc(np.load(ft_tp).astype(np.float64), m_t)
        ctx["M"][key] = dict(tr_v=trv, tr_t=trt, ft_v=ftv, fw_v=fwv, ft_t=ftt, ftr_v=ftv, fwr_v=fwv, ftr_t=ftt)

    reg_model("NI2_G10_E60_B",
              SCRATCH / "outputs/ni2_full_g4_e60/val_scores_qsm.npy", SCRATCH / "outputs/ni2_full_g4_e60/test_scores_qsm.npy",
              SCRATCH / "outputs/ftreg_base_ni2_full_g4_e60/val_ft_scores.npy", SCRATCH / "outputs/ftreg_base_ni2_full_g4_e60/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_base_ni2_full_g4_e60/test_ft_scores.npy")
    reg_model("NI2_G10_E60_L",
              SCRATCH / "outputs/ni2_full_g4_e60/val_scores_qsm.npy", SCRATCH / "outputs/ni2_full_g4_e60/test_scores_qsm.npy",
              SCRATCH / "outputs/ftreg_live_ni2_full_g4_e60/val_ft_scores.npy", SCRATCH / "outputs/ftreg_live_ni2_full_g4_e60/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_live_ni2_full_g4_e60/test_ft_scores.npy")
    reg_model("SLATE_G10_E52",
              SCRATCH / "outputs/slatepair_v2_g4_e52/val_scores_qsm.npy", SCRATCH / "outputs/slatepair_v2_g4_e52/test_scores_qsm.npy",
              SCRATCH / "outputs/ftreg_live_slatepair_v2_g4_e52/val_ft_scores.npy", SCRATCH / "outputs/ftreg_live_slatepair_v2_g4_e52/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_live_slatepair_v2_g4_e52/test_ft_scores.npy")
    reg_model("MT18_FTLIVE",
              SCRATCH / "outputs/lupi_mt18/val_scores.npy", SCRATCH / "outputs/lupi_mt18/test_scores.npy",
              SCRATCH / "outputs/ftreg_live_mt18/val_ft_scores.npy", SCRATCH / "outputs/ftreg_live_mt18/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_live_mt18/test_ft_scores.npy")

    # GoldS2 + clean pos_coec8 (dropping col 8 et1_es1 low-parity!) + b2_evict + blg7_fz
    pack_specs = [
        (SCRATCH / "v060_feats_fp16/val_ind_ex10.npy", SCRATCH / "v060_feats_fp16/test_ind_ex10.npy", None),
        (SCRATCH / "v060_feats_fp16/val_behav_ind.npy", SCRATCH / "v060_feats_fp16/test_behav_ind.npy", None),
        (SCRATCH / "v060_feats_fp16/val_cat_horizon6.npy", SCRATCH / "v060_feats_fp16/test_cat_horizon6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_ui_ind6.npy", SCRATCH / "v060_feats_fp16/test_ui_ind6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_sem_markov.npy", SCRATCH / "v060_feats_fp16/test_sem_markov.npy", None),
        (SCRATCH / "v060_feats_fp16/val_fdecomp6.npy", SCRATCH / "v060_feats_fp16/test_fdecomp6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_markov4.npy", SCRATCH / "v060_feats_fp16/test_markov4.npy", None),
        (SCRATCH / "v060_feats_fp16/val_slatephys11.npy", SCRATCH / "v060_feats_fp16/test_slatephys11.npy", None),
        (SCRATCH / "outputs/foundation_rope_584m/val_found12.npy", SCRATCH / "outputs/foundation_rope_584m/test_found12.npy", [0, 1, 4, 6, 8]),
        (SCRATCH / "outputs/behav_metric/val_behav12.npy", SCRATCH / "outputs/behav_metric/test_behav12.npy", [6, 7, 8]),
        (SCRATCH / "r7_v060_feats/val_v060_40c.npy", SCRATCH / "r7_v060_feats/test_v060_40c.npy", list(range(33, 40))),
        (SCRATCH / "v060_feats_fp16/val_pos_coec10.npy", SCRATCH / "v060_feats_fp16/test_pos_coec10.npy", [0, 1, 2, 3, 4, 5, 6, 9]),
    ]
    ex_v, ex_t = [], []
    for vp, tp, cols in pack_specs:
        av, at = np.load(vp).astype(np.float32), np.load(tp).astype(np.float32)
        if cols is not None:
            av, at = av[:, cols], at[:, cols]
        ex_v.append(feed_z(av, m_v))
        ex_t.append(feed_z(at, m_t))
    A["XQv"] = np.hstack([A["XQv"]] + ex_v).astype(np.float32)
    A["XQt"] = np.hstack([A["XQt"]] + ex_t).astype(np.float32)

    # Load BLG24_QSM2 masked strictly to ~has_fut!
    md = SCRATCH / "outputs/blg_v060/models"
    blgq_v = np.where(~A["has_v"], fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blgq_t = np.where(~A["has_t"], fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)
    lv4_v = np.where(~A["has_v"], fc(np.load(md / "val_LIVE4_LGB_QSM.npy").astype(np.float64), m_v), 0.0)
    lv4_t = np.where(~A["has_t"], fc(np.load(md / "test_LIVE4_LGB_QSM.npy").astype(np.float64), m_t), 0.0)

    # Compare clean Stage-1 upgrades inside evaluate_config!
    base_cfg = copy.deepcopy(V053D_CFG)
    base_cfg["r6_weights"] = {"R7_LGB_ExactQSM": 0.35, "R7_XGB_ExactQSM_d6": 0.25, "R7_POPLIGHT_LGB_QSM": 0.20, "R8_ET_QSM": 0.20}
    base_cfg["w_r6"] = 0.22
    base_cfg["cp_weights"] = {"wcp0": 0.65, "v12_bp": 0.35}
    base_cfg["s2_regs"] = (35000.0, 50000.0)

    # Config A: M1 weights + swap MT18->MT18_FTLIVE + swap NI1/NI3 -> Gen-10 NI2_G10_E60_B (20%) + SlatePair (6%) + MT20 (8%)!
    w_a = {
        "MT2_poplight_s952": 0.05,
        "MT6_poplight_g2_s956": 0.08,
        "MT8_poplight_pseudo_g2_s958": 0.17,  # 30% poplight (until NI2_poplight arrives!)
        "MT3_full_luo_pseudo_g2_s953": 0.05,
        "MT4_full_luo_knots_g2_s954": 0.07,
        "MT5_full_g16_knots_g2_s955": 0.11,
        "MT17_edge_luo_g16_clean_s971": 0.06,
        "MT18_FTLIVE": 0.06,
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.08,
        "NI3_full_g16_next_deep": 0.07,
        "NI2_G10_E60_B": 0.15,
        "SLATE_G10_E52": 0.05,
    }
    w_b = dict(w_a)
    w_b["NI2_G10_E60_L"] = w_b.pop("NI2_G10_E60_B")

    # Also test swapping ONLY NI1(0.12)+NI3(0.10) -> NI2_G10_E60_B(0.18) + SLATE(0.04)!
    w_c = copy.deepcopy(V053D_CFG["w_mt"])
    w_c["MT18_FTLIVE"] = w_c.pop("MT18_edge_g16_pfdclean_s972")
    w_c.pop("NI1_full_g16_next")
    w_c["NI3_full_g16_next_deep"] = 0.06
    w_c["NI2_G10_E60_B"] = 0.16

    for tag, wm in [("A_Gen10_NI2B15_MT20_SL5", w_a), ("B_Gen10_NI2L15_MT20_SL5", w_b), ("C_CleanSwap_NI2B16", w_c)]:
        cfg = copy.deepcopy(base_cfg)
        cfg["w_mt"] = wm
        res = evaluate_config(ctx, tag, cfg, verbose=False)
        show(tag + " (pure)", res["vc"], res["vf"], res["tc"], ref, m1_nd, m1_q, m1_ql, m1_h1, ctx, res["vc"] - res["wcp_v"], res["wcp_v"])
        show(tag + " +0.20*BLGQ_nh", res["vc"] + 0.20 * blgq_v, res["vf"] + 0.20 * blgq_v, fc(res["tc"] + 0.20 * blgq_t, m_t),
             ref, m1_nd, m1_q, m1_ql, m1_h1, ctx, res["vc"] + 0.20 * blgq_v - res["wcp_v"], res["wcp_v"])
        show(tag + " +0.18*BLGQ_nh+0.10*LV4_nh", res["vc"] + 0.18 * blgq_v + 0.10 * lv4_v, res["vf"] + 0.18 * blgq_v + 0.10 * lv4_v,
             fc(res["tc"] + 0.18 * blgq_t + 0.10 * lv4_t, m_t),
             ref, m1_nd, m1_q, m1_ql, m1_h1, ctx, res["vc"] + 0.18 * blgq_v + 0.10 * lv4_v - res["wcp_v"], res["wcp_v"])
    print(f"[Midcheck done in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
