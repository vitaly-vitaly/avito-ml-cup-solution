#!/usr/bin/env python3
"""Immediate 11-Gate Audit of Final Gen-9 Wave 1 (NextItem-v2 + DCNTabM-v2) + MT20_ql50 + Zero-luo FT + R7/R8!"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import evaluate_config, load_all_assets
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired

SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
V053D_CFG = json.loads(Path(__file__).resolve().parents[2] / "/configs/v053d_live_slg.json"[1:].read_text())["pipeline_config"]


def show_row(tag: str, res: dict, ref: dict, ctx: dict):
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h1_r = hit_at_1(y_v, ref["vc"], m_v, m_v > 0)
    h1_c = hit_at_1(y_v, res["vc"], m_v, m_v > 0)
    da, se = paired(res["nd"] - ref["nd"], cluster=cl)
    fl = audit_top1_flips_pub(res["tc"], ref["tc"], m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], res["vc"] - res["wcp_v"], res["wcp_v"], ref["vc"] - ref["wcp_v"], ref["wcp_v"])
    print(
        f"  {tag:36s} | ALL={res['all']:.5f}({da:+.5f}±{se:.5f}) PUB={res['pub']-ref['pub']:+.5f} PRV={res['prv']-ref['prv']:+.5f} "
        f"FWD={res['fwd']-ref['fwd']:+.5f} | dQ={res['q']-ref['q']:+.5f} dQl={res['ql']-ref['ql']:+.5f} dH1={h1_c-h1_r:+.5f} "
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
    print(f"[REF v053d] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f}", flush=True)

    # 1. Load Final Gen-9 Wave 1 + MT20_ql50!
    ni2_q_v = fc(np.load(SCRATCH / "outputs/gen9_ni2_full_g16/val_scores_qsm.npy").astype(np.float64), m_v)
    ni2_q_t = fc(np.load(SCRATCH / "outputs/gen9_ni2_full_g16/test_scores_qsm.npy").astype(np.float64), m_t)
    ni2_l_v = fc(np.load(SCRATCH / "outputs/gen9_ni2_full_g16/val_scores.npy").astype(np.float64), m_v)
    ni2_l_t = fc(np.load(SCRATCH / "outputs/gen9_ni2_full_g16/test_scores.npy").astype(np.float64), m_t)
    ni2_ql_v = 0.5 * ni2_q_v + 0.5 * ni2_l_v
    ni2_ql_t = 0.5 * ni2_q_t + 0.5 * ni2_l_t

    dcn_q_v = fc(np.load(SCRATCH / "outputs/dcn_v2_full_g16/val_scores_qsm.npy").astype(np.float64), m_v)
    dcn_q_t = fc(np.load(SCRATCH / "outputs/dcn_v2_full_g16/test_scores_qsm.npy").astype(np.float64), m_t)
    dcn_b_v = fc(np.load(SCRATCH / "outputs/dcn_v2_full_g16/val_scores.npy").astype(np.float64), m_v)
    dcn_b_t = fc(np.load(SCRATCH / "outputs/dcn_v2_full_g16/test_scores.npy").astype(np.float64), m_t)
    dcn_qb_v = 0.5 * dcn_q_v + 0.5 * dcn_b_v
    dcn_qb_t = 0.5 * dcn_q_t + 0.5 * dcn_b_t

    mt20_q_v = fc(np.load("/data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/val_scores_qsm.npy").astype(np.float64), m_v)
    mt20_q_t = fc(np.load("/data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/test_scores_qsm.npy").astype(np.float64), m_t)
    mt20_l_v = fc(np.load("/data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/val_scores.npy").astype(np.float64), m_v)
    mt20_l_t = fc(np.load("/data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/test_scores.npy").astype(np.float64), m_t)
    mt20_ql_v = 0.5 * mt20_q_v + 0.5 * mt20_l_v
    mt20_ql_t = 0.5 * mt20_q_t + 0.5 * mt20_l_t

    print("\n=== [1] STANDALONE FINAL GEN-9 WAVE-1 METRICS & CORRELATIONS ===", flush=True)
    mt18_v = ctx["M"]["MT18_edge_g16_pfdclean_s972"]["tr_v"]
    for nm, vv, tt in [
        ("G9_NI2_qsm", ni2_q_v, ni2_q_t),
        ("G9_NI2_last", ni2_l_v, ni2_l_t),
        ("G9_NI2_ql50", ni2_ql_v, ni2_ql_t),
        ("G9_DCN_qsm", dcn_q_v, dcn_q_t),
        ("G9_DCN_qb50", dcn_qb_v, dcn_qb_t),
        ("0.5*NI2+0.5*DCN", 0.5 * ni2_ql_v + 0.5 * dcn_qb_v, 0.5 * ni2_ql_t + 0.5 * dcn_qb_t),
        ("MT20_ql50", mt20_ql_v, mt20_ql_t),
    ]:
        nd = ndcg_by_group(y_v, vv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(vv, y_v, m_v, m_v > 0))
        ql = float(qsm_loss_np(vv, y_v, m_v, late_v))
        h1 = hit_at_1(y_v, vv, m_v, m_v > 0)
        pub_r = A["pub_r"]
        print(
            f"  {nm:16s} | ALL={nd.mean():.5f} LATE={nd[late_v].mean():.5f} H@1={h1:.5f} Q={q:.5f} Ql={ql:.5f} "
            f"| corr(MT18)={np.corrcoef(vv, mt18_v)[0,1]:.4f} corr(MT20)={np.corrcoef(vv, mt20_ql_v)[0,1]:.4f} "
            f"| sd v/tp/pr={vv.std():.3f}/{tt[pub_r].std():.3f}/{tt[~pub_r].std():.3f}",
            flush=True,
        )
    print(f"  corr(G9_NI2_ql50, G9_DCN_qb50) = {np.corrcoef(ni2_ql_v, dcn_qb_v)[0,1]:.4f}", flush=True)

    # Register in ctx["M"]
    for nm, vv, tt in [
        ("G9_NI2_ql50", ni2_ql_v, ni2_ql_t),
        ("G9_DCN_qb50", dcn_qb_v, dcn_qb_t),
        ("MT20_ql50", mt20_ql_v, mt20_ql_t),
    ]:
        ctx["M"][nm] = dict(tr_v=vv, tr_t=tt, ft_v=vv, fw_v=vv, ft_t=tt, ftr_v=vv, fwr_v=vv, ftr_t=tt)

    # Load R7_CLEAN3 + R8_CLEAN2 + LUPI_MT18 + V13
    r7d = SCRATCH / "outputs/r7_v060_orth"
    r8d = SCRATCH / "outputs/r8_v060_ndcg"
    for nm, dd in [
        ("R7_LGB_ExactQSM", r7d), ("R7_POPLIGHT_LGB_QSM", r7d), ("R7_XGB_ExactQSM_d6", r7d),
        ("R8_LGB_ExtraTrees_QSM", r8d),
    ]:
        if not (dd / f"val_{nm}.npy").exists():
            continue
        vv = fc(np.load(dd / f"val_{nm}.npy").astype(np.float64), m_v)
        tt = fc(np.load(dd / f"test_{nm}.npy").astype(np.float64), m_t)
        sc = 1.0 / (float(vv.std()) + 1e-8)
        ctx["r6_parts"][nm] = (vv * sc, tt * sc)

    lupi_s_v = fc(np.load(SCRATCH / "outputs/lupi_mt18/val_scores.npy").astype(np.float64), m_v)
    lupi_s_t = fc(np.load(SCRATCH / "outputs/lupi_mt18/test_scores.npy").astype(np.float64), m_t)
    ctx["M"]["LUPI_MT18"] = dict(tr_v=lupi_s_v, tr_t=lupi_s_t, ft_v=lupi_s_v, fw_v=lupi_s_v, ft_t=lupi_s_t, ftr_v=lupi_s_v, fwr_v=lupi_s_v, ftr_t=lupi_s_t)

    wcp0_v, _ = ctx["wcp0"]
    hv = A["has_v"]
    v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    sc2 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
    ctx["v12_bp"] = (v13_v * sc2, v13_t * sc2)

    print("\n=== [2] 11-GATE INDIVIDUAL & COMBINED AUDIT ON EXACT v053d ===", flush=True)
    # Test A: Pure G9_NI2 + G9_DCN added to exact v053d (zero val labels!)
    def make_w(base_w, repl_dict):
        w = copy.deepcopy(base_w)
        add_s = sum(repl_dict.values())
        # Preserve poplight exact weight (MT2+MT6+MT8 = 0.30)! Trim only non-poplight!
        pop_keys = {"MT2_poplight_s952", "MT6_poplight_g2_s956", "MT8_poplight_pseudo_g2_s958"}
        nonpop_s = sum(v for k, v in w.items() if k not in pop_keys)
        scale = (nonpop_s - add_s) / nonpop_s
        for k in list(w.keys()):
            if k not in pop_keys:
                w[k] = w[k] * scale
        w.update(repl_dict)
        return w

    tests = [
        ("v053d + 12% G9_NI2_ql50", dict(w_mt=make_w(V053D_CFG["w_mt"], {"G9_NI2_ql50": 0.12}))),
        ("v053d + 12% G9_DCN_qb50", dict(w_mt=make_w(V053D_CFG["w_mt"], {"G9_DCN_qb50": 0.12}))),
        ("v053d + 10% NI2 + 10% DCN", dict(w_mt=make_w(V053D_CFG["w_mt"], {"G9_NI2_ql50": 0.10, "G9_DCN_qb50": 0.10}))),
        ("v053d + 12% NI2 + 12% DCN", dict(w_mt=make_w(V053D_CFG["w_mt"], {"G9_NI2_ql50": 0.12, "G9_DCN_qb50": 0.12}))),
        ("v053d + MT20_ql50(15%) + zero-luoFT", dict(
            w_mt=make_w(V053D_CFG["w_mt"], {"MT20_ql50": 0.15}),
            ft_w_map={"MT3_full_luo_pseudo_g2_s953": 0.0, "MT4_full_luo_knots_g2_s954": 0.0, "MT17_edge_luo_g16_clean_s971": 0.0, "MT20_ql50": 0.0},
        )),
        ("v053d + MT20(12)+NI2(10)+DCN(10)+0luo", dict(
            w_mt=make_w(V053D_CFG["w_mt"], {"MT20_ql50": 0.12, "G9_NI2_ql50": 0.10, "G9_DCN_qb50": 0.10}),
            ft_w_map={"MT3_full_luo_pseudo_g2_s953": 0.0, "MT4_full_luo_knots_g2_s954": 0.0, "MT17_edge_luo_g16_clean_s971": 0.0},
        )),
        ("v053d + R7_CLEAN3 (w_r6=0.20)", dict(
            w_r6=0.20,
            r6_w={"R7_LGB_ExactQSM": 0.45, "R7_XGB_ExactQSM_d6": 0.35, "R7_POPLIGHT_LGB_QSM": 0.20},
        )),
        ("v053d + R7_CLEAN3 + R8_ET_QSM (0.22)", dict(
            w_r6=0.22,
            r6_w={"R7_LGB_ExactQSM": 0.36, "R7_XGB_ExactQSM_d6": 0.28, "R7_POPLIGHT_LGB_QSM": 0.18,
                  "R8_LGB_ExtraTrees_QSM": 0.18},
        )),
        ("FULL WAVE1 (MT20+NI2+DCN+R78+V13)", dict(
            w_mt=make_w(V053D_CFG["w_mt"], {"MT20_ql50": 0.12, "G9_NI2_ql50": 0.11, "G9_DCN_qb50": 0.11}),
            ft_w_map={"MT3_full_luo_pseudo_g2_s953": 0.0, "MT4_full_luo_knots_g2_s954": 0.0, "MT17_edge_luo_g16_clean_s971": 0.0},
            w_r6=0.22,
            r6_w={"R7_LGB_ExactQSM": 0.36, "R7_XGB_ExactQSM_d6": 0.28, "R7_POPLIGHT_LGB_QSM": 0.18,
                  "R8_LGB_ExtraTrees_QSM": 0.18},
            cp_weights={"wcp0": 0.65, "v12_bp": 0.35},
        )),
    ]
    for tag, patch in tests:
        cfg = copy.deepcopy(V053D_CFG)
        cfg.update(patch)
        res = evaluate_config(ctx, tag, cfg, verbose=False)
        show_row(tag, res, ref, ctx)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
