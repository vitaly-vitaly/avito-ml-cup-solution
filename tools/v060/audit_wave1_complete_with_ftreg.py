#!/usr/bin/env python3
"""Complete Wave-1 + Zero-luo11 FT_reg + LUPI v3 + R7/R8 + V13 + Clean GoldS2+BLG7+B2 11-Gate Audit!

Compares directly against BOTH exact `v053d` (0.40306 LB) AND exact `v060m1` (0.40346 LB)
using strictly ZERO val-overfit Top-48 reranker first, so we see the PURE Stage-1/FT_reg/LUPI/R78/V13/GoldS2 leap!
"""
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


def show_row(tag: str, res: dict, ref: dict, ctx: dict, m1_nd: np.ndarray, m1_q: float):
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h1_r = hit_at_1(y_v, ref["vc"], m_v, m_v > 0)
    h1_c = hit_at_1(y_v, res["vc"], m_v, m_v > 0)
    da, se = paired(res["nd"] - ref["nd"], cluster=cl)
    dm1, sem1 = paired(res["nd"] - m1_nd, cluster=cl)
    fl = audit_top1_flips_pub(res["tc"], ref["tc"], m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], res["vc"] - res["wcp_v"], res["wcp_v"], ref["vc"] - ref["wcp_v"], ref["wcp_v"])
    print(
        f"  {tag:38s} | ALL={res['all']:.5f}({da:+.5f}±{se:.5f}) vsM1={dm1:+.5f} | PUB={res['pub']-ref['pub']:+.5f} PRV={res['prv']-ref['prv']:+.5f} "
        f"FWD={res['fwd']-ref['fwd']:+.5f} | dQ={res['q']-ref['q']:+.5f} dQl={res['ql']-ref['ql']:+.5f} dH1={h1_c-h1_r:+.5f} "
        f"| pD3={p3['priv_d3_dNDCG']:+.5f} | df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%",
        flush=True,
    )


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]

    ref = evaluate_config(ctx, "REF_v053d", copy.deepcopy(V053D_CFG), verbose=False)
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    m1_nd = ndcg_by_group(y_v, m1_v, m_v, (None,))["ndcg"]
    m1_q = float(qsm_loss_np(m1_v, y_v, m_v, m_v > 0))
    print(f"[REF v053d ] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f}", flush=True)
    print(f"[REF v060m1] ALL={m1_nd.mean():.5f} (+{m1_nd.mean()-ref['all']:.5f}) Q={m1_q:.5f} ({m1_q-ref['q']:+.5f}) [0.40346 Public LB!]", flush=True)

    # Register Gen-9 Wave 1 WITH their brand-new ZERO-luo11 FT_reg_BASE & FT_reg_LIVE + LUPI v3!
    def reg(name, tr_vp, tr_tp, ft_vp, fw_vp, ft_tp):
        tr_v = fc(np.load(tr_vp).astype(np.float64), m_v)
        tr_t = fc(np.load(tr_tp).astype(np.float64), m_t)
        ft_v = fc(np.load(ft_vp).astype(np.float64), m_v)
        fw_v = fc(np.load(fw_vp).astype(np.float64), m_v)
        ft_t = fc(np.load(ft_tp).astype(np.float64), m_t)
        ctx["M"][name] = dict(tr_v=tr_v, tr_t=tr_t, ft_v=ft_v, fw_v=fw_v, ft_t=ft_t, ftr_v=ft_v, fwr_v=fw_v, ftr_t=ft_t)

    # 1. Gen-9 NextItem-v2 (with FT_reg_BASE, FT_reg_LIVE, and LUPI v3!)
    reg("G9_NI2_baseFT",
        SCRATCH / "outputs/gen9_ni2_full_g16/val_scores_qsm.npy", SCRATCH / "outputs/gen9_ni2_full_g16/test_scores_qsm.npy",
        SCRATCH / "outputs/ftreg_base_ni2_full_g16/val_ft_scores.npy", SCRATCH / "outputs/ftreg_base_ni2_full_g16/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_base_ni2_full_g16/test_ft_scores.npy")
    reg("G9_NI2_liveFT",
        SCRATCH / "outputs/gen9_ni2_full_g16/val_scores_qsm.npy", SCRATCH / "outputs/gen9_ni2_full_g16/test_scores_qsm.npy",
        SCRATCH / "outputs/ftreg_live_ni2_full_g16/val_ft_scores.npy", SCRATCH / "outputs/ftreg_live_ni2_full_g16/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_live_ni2_full_g16/test_ft_scores.npy")
    reg("G9_NI2_LUPI_baseFT",
        SCRATCH / "outputs/lupi3_ni2_full_g16/val_scores.npy", SCRATCH / "outputs/lupi3_ni2_full_g16/test_scores.npy",
        SCRATCH / "outputs/ftreg_base_ni2_full_g16/val_ft_scores.npy", SCRATCH / "outputs/ftreg_base_ni2_full_g16/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_base_ni2_full_g16/test_ft_scores.npy")

    # 2. Gen-9 DCNTabM-v2 (with FT_reg_BASE and FT_reg_LIVE!)
    reg("G9_DCN_baseFT",
        SCRATCH / "outputs/dcn_v2_full_g16/val_scores_qsm.npy", SCRATCH / "outputs/dcn_v2_full_g16/test_scores_qsm.npy",
        SCRATCH / "outputs/ftreg_base_dcn_v2_full_g16/val_ft_scores.npy", SCRATCH / "outputs/ftreg_base_dcn_v2_full_g16/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_base_dcn_v2_full_g16/test_ft_scores.npy")
    reg("G9_DCN_liveFT",
        SCRATCH / "outputs/dcn_v2_full_g16/val_scores_qsm.npy", SCRATCH / "outputs/dcn_v2_full_g16/test_scores_qsm.npy",
        SCRATCH / "outputs/ftreg_live_dcn_v2_full_g16/val_ft_scores.npy", SCRATCH / "outputs/ftreg_live_dcn_v2_full_g16/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_live_dcn_v2_full_g16/test_ft_scores.npy")

    # 3. MT18 upgraded with LUPI_MT18 + ZERO-luo11 FT_reg_LIVE!
    reg("MT18_LUPI_liveFT",
        SCRATCH / "outputs/lupi_mt18/val_scores.npy", SCRATCH / "outputs/lupi_mt18/test_scores.npy",
        SCRATCH / "outputs/ftreg_live_mt18/val_ft_scores.npy", SCRATCH / "outputs/ftreg_live_mt18/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_live_mt18/test_ft_scores.npy")

    # 4. MT20_ql50 (tr-only, zero val labels, zero luo!)
    mt20_v = 0.5 * fc(np.load("/data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/val_scores_qsm.npy").astype(np.float64), m_v) + \
             0.5 * fc(np.load("/data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/val_scores.npy").astype(np.float64), m_v)
    mt20_t = 0.5 * fc(np.load("/data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/test_scores_qsm.npy").astype(np.float64), m_t) + \
             0.5 * fc(np.load("/data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/test_scores.npy").astype(np.float64), m_t)
    ctx["M"]["MT20_ql50"] = dict(tr_v=mt20_v, tr_t=mt20_t, ft_v=mt20_v, fw_v=mt20_v, ft_t=mt20_t, ftr_v=mt20_v, fwr_v=mt20_v, ftr_t=mt20_t)

    # 5. R7_CLEAN3 + R8_ET_QSM + R8_XGB_LossGuide_QSM (if finished!)
    r7d = SCRATCH / "outputs/r7_v060_orth"
    r8d = SCRATCH / "outputs/r8_v060_ndcg"
    for nm, dd in [
        ("R7_LGB_ExactQSM", r7d), ("R7_POPLIGHT_LGB_QSM", r7d), ("R7_XGB_ExactQSM_d6", r7d),
        ("R8_LGB_ExtraTrees_QSM", r8d), ("R8_XGB_LossGuide_QSM", r8d),
    ]:
        if (dd / f"val_{nm}.npy").exists():
            vv = fc(np.load(dd / f"val_{nm}.npy").astype(np.float64), m_v)
            tt = fc(np.load(dd / f"test_{nm}.npy").astype(np.float64), m_t)
            sc = 1.0 / (float(vv.std()) + 1e-8)
            ctx["r6_parts"][nm] = (vv * sc, tt * sc)
    has_r8x = "R8_XGB_LossGuide_QSM" in ctx["r6_parts"]
    print(f"Loaded R7/R8 parts: {sorted(k for k in ctx['r6_parts'] if k.startswith(('R7','R8')))} (has_r8x={has_r8x})", flush=True)

    # 6. V13 Cavity BP2
    wcp0_v, _ = ctx["wcp0"]
    hv = A["has_v"]
    v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    sc2 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
    ctx["v12_bp"] = (v13_v * sc2, v13_t * sc2)

    def make_w(repl_dict, swap_mt18=False):
        w = copy.deepcopy(V053D_CFG["w_mt"])
        if swap_mt18:
            w["MT18_LUPI_liveFT"] = w.pop("MT18_edge_g16_pfdclean_s972")
        add_s = sum(repl_dict.values())
        pop_keys = {"MT2_poplight_s952", "MT6_poplight_g2_s956", "MT8_poplight_pseudo_g2_s958"}
        nonpop_s = sum(v for k, v in w.items() if k not in pop_keys)
        scale = (nonpop_s - add_s) / nonpop_s
        for k in list(w.keys()):
            if k not in pop_keys:
                w[k] = w[k] * scale
        w.update(repl_dict)
        return w

    r_w = ({"R7_LGB_ExactQSM": 0.30, "R7_XGB_ExactQSM_d6": 0.22, "R7_POPLIGHT_LGB_QSM": 0.16,
            "R8_LGB_ExtraTrees_QSM": 0.16, "R8_XGB_LossGuide_QSM": 0.16}
           if has_r8x else
           {"R7_LGB_ExactQSM": 0.36, "R7_XGB_ExactQSM_d6": 0.28, "R7_POPLIGHT_LGB_QSM": 0.18,
            "R8_LGB_ExtraTrees_QSM": 0.18})

    print("\n=== [1] ZERO-LUO11 FT_REG + LUPI v3 + GEN-9 WAVE 1 ABLATIONS (CLASSIC S2) ===", flush=True)
    for tag, patch in [
        ("A1: MT18 -> MT18_LUPI_liveFT", dict(w_mt=make_w({}, swap_mt18=True))),
        ("A2: +10% G9_NI2_baseFT +10% G9_DCN_bFT", dict(w_mt=make_w({"G9_NI2_baseFT": 0.10, "G9_DCN_baseFT": 0.10}, swap_mt18=True))),
        ("A3: +10% G9_NI2_liveFT +10% G9_DCN_lFT", dict(w_mt=make_w({"G9_NI2_liveFT": 0.10, "G9_DCN_liveFT": 0.10}, swap_mt18=True))),
        ("A4: +10% NI2_LUPI_bFT +10% DCN_bFT", dict(w_mt=make_w({"G9_NI2_LUPI_baseFT": 0.10, "G9_DCN_baseFT": 0.10}, swap_mt18=True))),
        ("A5: MT20(12)+NI2_LUPI(9)+DCN_b(9)", dict(w_mt=make_w({"MT20_ql50": 0.12, "G9_NI2_LUPI_baseFT": 0.09, "G9_DCN_baseFT": 0.09}, swap_mt18=True))),
        ("A6: A5 + R78(0.20) + V13(65/35)", dict(
            w_mt=make_w({"MT20_ql50": 0.12, "G9_NI2_LUPI_baseFT": 0.09, "G9_DCN_baseFT": 0.09}, swap_mt18=True),
            w_r6=0.20, r6_w=r_w, cp_weights={"wcp0": 0.65, "v12_bp": 0.35},
        )),
    ]:
        cfg = copy.deepcopy(V053D_CFG); cfg.update(patch)
        res = evaluate_config(ctx, tag, cfg, verbose=False)
        show_row(tag, res, ref, ctx, m1_nd, m1_q)

    # Now add Clean GoldS2 (+67 verified zero-lag cols + b2_evict + blg7_fz!)
    print("\n=== [2] FULL WAVE-1 + CLEAN GoldS2 (+cat_horizon6 +b2_evict +blg7_fz!) ===", flush=True)
    pack_specs = [
        (SCRATCH / "v060_feats_fp16/val_ind_ex10.npy", SCRATCH / "v060_feats_fp16/test_ind_ex10.npy", None),
        (SCRATCH / "v060_feats_fp16/val_behav_ind.npy", SCRATCH / "v060_feats_fp16/test_behav_ind.npy", None),
        (SCRATCH / "v060_feats_fp16/val_cat_horizon6.npy", SCRATCH / "v060_feats_fp16/test_cat_horizon6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_b2_evict.npy", SCRATCH / "v060_feats_fp16/test_b2_evict.npy", None),
        (SCRATCH / "v060_feats_fp16/val_blg7_fz.npy", SCRATCH / "v060_feats_fp16/test_blg7_fz.npy", None),
        (SCRATCH / "v060_feats_fp16/val_ui_ind6.npy", SCRATCH / "v060_feats_fp16/test_ui_ind6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_sem_markov.npy", SCRATCH / "v060_feats_fp16/test_sem_markov.npy", None),
        (SCRATCH / "v060_feats_fp16/val_fdecomp6.npy", SCRATCH / "v060_feats_fp16/test_fdecomp6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_markov4.npy", SCRATCH / "v060_feats_fp16/test_markov4.npy", None),
        (SCRATCH / "v060_feats_fp16/val_cat_whiten8.npy", SCRATCH / "v060_feats_fp16/test_cat_whiten8.npy", None),
        (SCRATCH / "v060_feats_fp16/val_fisher8.npy", SCRATCH / "v060_feats_fp16/test_fisher8.npy", None),
        (SCRATCH / "v060_feats_fp16/val_slate_dom10.npy", SCRATCH / "v060_feats_fp16/test_slate_dom10.npy", None),
        (SCRATCH / "v060_feats_fp16/val_found12_fp16.npy", SCRATCH / "v060_feats_fp16/test_found12_fp16.npy", None),
        (SCRATCH / "v060_feats_fp16/val_behav12_fp16.npy", SCRATCH / "v060_feats_fp16/test_behav12_fp16.npy", None),
    ]
    ex_v, ex_t = [], []
    for vp, tp, cols in pack_specs:
        if vp.exists() and tp.exists():
            xv = np.load(vp).astype(np.float32); xt = np.load(tp).astype(np.float32)
            if xv.ndim == 1: xv = xv[:, None]; xt = xt[:, None]
            if cols is not None: xv = xv[:, cols]; xt = xt[:, cols]
            ex_v.append(feed_z(xv, m_v)); ex_t.append(feed_z(xt, m_t))
    A["XQv"] = np.hstack([A["XQv"]] + ex_v).astype(np.float32)
    A["XQt"] = np.hstack([A["XQt"]] + ex_t).astype(np.float32)
    print(f"  Augmented GoldS2 shape: XQv={A['XQv'].shape} XQt={A['XQt'].shape}", flush=True)

    for tag, patch in [
        ("B1: A6 + GoldS2 (reg=38k/55k)", dict(
            w_mt=make_w({"MT20_ql50": 0.12, "G9_NI2_LUPI_baseFT": 0.09, "G9_DCN_baseFT": 0.09}, swap_mt18=True),
            w_r6=0.20, r6_w=r_w, cp_weights={"wcp0": 0.65, "v12_bp": 0.35}, s2_regs=(38000.0, 55000.0),
        )),
        ("B2: B1 + liveFT on NI2 & DCN", dict(
            w_mt=make_w({"MT20_ql50": 0.12, "G9_NI2_liveFT": 0.09, "G9_DCN_liveFT": 0.09}, swap_mt18=True),
            w_r6=0.20, r6_w=r_w, cp_weights={"wcp0": 0.65, "v12_bp": 0.35}, s2_regs=(38000.0, 55000.0),
        )),
        ("B3: B1 + 0-luoFT(MT3/4/17)", dict(
            w_mt=make_w({"MT20_ql50": 0.12, "G9_NI2_LUPI_baseFT": 0.09, "G9_DCN_baseFT": 0.09}, swap_mt18=True),
            ft_w_map={"MT3_full_luo_pseudo_g2_s953": 0.0, "MT4_full_luo_knots_g2_s954": 0.0, "MT17_edge_luo_g16_clean_s971": 0.0},
            w_r6=0.20, r6_w=r_w, cp_weights={"wcp0": 0.65, "v12_bp": 0.35}, s2_regs=(38000.0, 55000.0),
        )),
    ]:
        cfg = copy.deepcopy(V053D_CFG); cfg.update(patch)
        res = evaluate_config(ctx, tag, cfg, verbose=False)
        show_row(tag, res, ref, ctx, m1_nd, m1_q)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
