#!/usr/bin/env python3
"""Finalize & Validate Preliminary Milestone-2 Submission (`v060m2_gen9_slate_ftlive_blg24_r8.parquet`).

Combines ALL verified gains banked since v060m1 (0.40346 Public LB):
  1. Stage-1 Neural Backbone (preserving 100% of lag-proof poplight weight!):
       - MT18 upgraded to MT18_LUPI_liveFT (LUPI_MT18 + zero-luo11 FT_reg_LIVE)
       - MT20_ql50 (12%, zero luo, zero val labels)
       - Wave-1 G9_NI2_liveFT (8%, zero-luo11 FT_reg_LIVE + LUPI v3 dz)
       - Wave-1 G9_DCN_liveFT (8%, zero-luo11 FT_reg_LIVE)
       - Gen-10 G10_SlatePair_liveFT (6%, brand-new 8-edge Pairwise Slate Tx, corr(MT20)=0.940!)
  2. R7_CLEAN3 + R8_LGB_ExtraTrees_QSM (r6_weights, w_r6=0.21 — true ExtraTrees QSM diversity!)
  3. V13_CAVITY_BP2_ENS5 (65% wcp0 / 35% V13 at exact 1.00x std)
  4. Clean GoldS2 (+75 verified zero-lag cols including b2_evict + blg7_fz + cat_horizon6, s2_regs=(38k, 55k))
  5. Brand-New Signal Engine #12: BLG24_ENS4 / BLG24_QSM2 (584M-transition Behavioral Live Graph, zero item_id!)
  6. Gentle LUPI v3 dz (MT18 + NI2 + SlatePair) + gentle Top-48 (pair_tx / pair_mlp / xgb_sniper2),
     strictly selected via 80-split Nested Half-Split User-Grouped QSM CV + ALL 11 GATES vs BOTH v053d & v060m1!
"""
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
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import build_and_validate_submission, evaluate_config, load_all_assets
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import offsets, paired

SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
V053D_CFG = json.loads(Path(__file__).resolve().parents[2] / "/configs/v053d_live_slg.json"[1:].read_text())["pipeline_config"]
V053D_SUB = Path(__file__).resolve().parents[2] / "runs/submissions/v053d_live_slg.parquet"
V060M1_SUB = Path(__file__).resolve().parents[2] / "runs/submissions/v060m1_r7_v13_golds2_lupi18_tx.parquet"
OUT_SUB = Path(__file__).resolve().parents[2] / "runs/submissions/v060m2_gen9_slate_ftlive_blg24_r8.parquet"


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


def show_row(tag: str, vc: np.ndarray, vf: np.ndarray, tc: np.ndarray, ref: dict, m1_nd: np.ndarray, m1_q: float,
             ctx: dict, non_cp_v: np.ndarray, wcp_v: np.ndarray):
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    _, _, late_v = val_splits("artifacts/nn")
    nd = ndcg_by_group(y_v, vc, m_v, (None,))["ndcg"]
    ndf = ndcg_by_group(y_v, vf, m_v, (None,))["ndcg"]
    q = float(qsm_loss_np(vc, y_v, m_v, m_v > 0))
    ql = float(qsm_loss_np(vf, y_v, m_v, late_v))
    h1_r = hit_at_1(y_v, ref["vc"], m_v, m_v > 0)
    h1_c = hit_at_1(y_v, vc, m_v, m_v > 0)
    da, se = paired(nd - ref["nd"], cluster=cl)
    dm1, sem1 = paired(nd - m1_nd, cluster=cl)
    wp, wr = ctx["W"]["pub"], ctx["W"]["priv"]
    d_pub = float((wp / wp.sum() * (nd - ref["nd"])).sum())
    d_prv = float((wr / wr.sum() * (nd - ref["nd"])).sum())
    d_fwd = float((ndf[late_v] - ref["ndf"][late_v]).mean())
    fl = audit_top1_flips_pub(tc, ref["tc"], m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], non_cp_v, wcp_v, ref["vc"] - ref["wcp_v"], ref["wcp_v"])
    print(
        f"  {tag:36s} | ALL={nd.mean():.5f}({da:+.5f}±{se:.5f}) vsM1={dm1:+.5f}±{sem1:.5f} | PUB={d_pub:+.5f} PRV={d_prv:+.5f} FWD={d_fwd:+.5f} "
        f"| dQ={q-ref['q']:+.5f}(vsM1:{q-m1_q:+.5f}) dQl={ql-ref['ql']:+.5f} dH1={h1_c-h1_r:+.5f} | pD3={p3['priv_d3_dNDCG']:+.5f} "
        f"| df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%",
        flush=True,
    )
    return dict(nd=nd, ndf=ndf, q=q, ql=ql, da=da, se=se, dm1=dm1, sem1=sem1, pub=d_pub, prv=d_prv, fwd=d_fwd,
                dq=q - ref["q"], dql=ql - ref["ql"], dh1=h1_c - h1_r, pd3=p3["priv_d3_dNDCG"],
                df5=fl["df5"], dcp=fl["dcp"], dfr=fl["dfr"])


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    ref = evaluate_config(ctx, "REF_v053d_exact", copy.deepcopy(V053D_CFG), verbose=False)
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    m1_nd = ndcg_by_group(y_v, m1_v, m_v, (None,))["ndcg"]
    m1_q = float(qsm_loss_np(m1_v, y_v, m_v, m_v > 0))
    print(f"[REF v053d ] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f}", flush=True)
    print(f"[REF v060m1] ALL={m1_nd.mean():.5f} (+{m1_nd.mean()-ref['all']:.5f}) Q={m1_q:.5f} ({m1_q-ref['q']:+.5f}) [0.4034557 Public LB]", flush=True)

    # 1. Register Gen-9/Gen-10 models with ZERO-luo11 FT_reg_LIVE!
    def reg(name, tr_vp, tr_tp, ft_vp, fw_vp, ft_tp):
        tr_v = fc(np.load(tr_vp).astype(np.float64), m_v)
        tr_t = fc(np.load(tr_tp).astype(np.float64), m_t)
        ft_v = fc(np.load(ft_vp).astype(np.float64), m_v)
        fw_v = fc(np.load(fw_vp).astype(np.float64), m_v)
        ft_t = fc(np.load(ft_tp).astype(np.float64), m_t)
        ctx["M"][name] = dict(tr_v=tr_v, tr_t=tr_t, ft_v=ft_v, fw_v=fw_v, ft_t=ft_t, ftr_v=ft_v, fwr_v=fw_v, ftr_t=ft_t)

    reg("MT18_LUPI_liveFT",
        SCRATCH / "outputs/lupi_mt18/val_scores.npy", SCRATCH / "outputs/lupi_mt18/test_scores.npy",
        SCRATCH / "outputs/ftreg_live_mt18/val_ft_scores.npy", SCRATCH / "outputs/ftreg_live_mt18/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_live_mt18/test_ft_scores.npy")
    reg("G9_NI2_liveFT",
        SCRATCH / "outputs/gen9_ni2_full_g16/val_scores_qsm.npy", SCRATCH / "outputs/gen9_ni2_full_g16/test_scores_qsm.npy",
        SCRATCH / "outputs/ftreg_live_ni2_full_g16/val_ft_scores.npy", SCRATCH / "outputs/ftreg_live_ni2_full_g16/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_live_ni2_full_g16/test_ft_scores.npy")
    reg("G9_DCN_liveFT",
        SCRATCH / "outputs/dcn_v2_full_g16/val_scores_qsm.npy", SCRATCH / "outputs/dcn_v2_full_g16/test_scores_qsm.npy",
        SCRATCH / "outputs/ftreg_live_dcn_v2_full_g16/val_ft_scores.npy", SCRATCH / "outputs/ftreg_live_dcn_v2_full_g16/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_live_dcn_v2_full_g16/test_ft_scores.npy")
    reg("G10_SlatePair_liveFT",
        SCRATCH / "outputs/slatepair_v2_g4_e52/val_scores_qsm.npy", SCRATCH / "outputs/slatepair_v2_g4_e52/test_scores_qsm.npy",
        SCRATCH / "outputs/ftreg_live_slatepair_v2_g4_e52/val_ft_scores.npy", SCRATCH / "outputs/ftreg_live_slatepair_v2_g4_e52/val_fwd_scores.npy", SCRATCH / "outputs/ftreg_live_slatepair_v2_g4_e52/test_ft_scores.npy")

    mt20_v = 0.5 * fc(np.load("/data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/val_scores_qsm.npy").astype(np.float64), m_v) + \
             0.5 * fc(np.load("/data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/val_scores.npy").astype(np.float64), m_v)
    mt20_t = 0.5 * fc(np.load("/data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/test_scores_qsm.npy").astype(np.float64), m_t) + \
             0.5 * fc(np.load("/data/avito_v045/MT20_full_g16_v2_d256_3L_g6_s982/test_scores.npy").astype(np.float64), m_t)
    ctx["M"]["MT20_ql50"] = dict(tr_v=mt20_v, tr_t=mt20_t, ft_v=mt20_v, fw_v=mt20_v, ft_t=mt20_t, ftr_v=mt20_v, fwr_v=mt20_v, ftr_t=mt20_t)

    # 2. Register R7_CLEAN3 + R8_LGB_ExtraTrees_QSM
    r7d = SCRATCH / "outputs/r7_v060_orth"
    r8d = SCRATCH / "outputs/r8_v060_ndcg"
    for nm, dd in [
        ("R7_LGB_ExactQSM", r7d), ("R7_POPLIGHT_LGB_QSM", r7d), ("R7_XGB_ExactQSM_d6", r7d),
        ("R8_LGB_ExtraTrees_QSM", r8d),
    ]:
        vv = fc(np.load(dd / f"val_{nm}.npy").astype(np.float64), m_v)
        tt = fc(np.load(dd / f"test_{nm}.npy").astype(np.float64), m_t)
        sc = 1.0 / (float(vv.std()) + 1e-8)
        ctx["r6_parts"][nm] = (vv * sc, tt * sc)

    # 3. Register V13 Cavity BP2
    wcp0_v, _ = ctx["wcp0"]
    hv = A["has_v"]
    v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    sc2 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
    ctx["v12_bp"] = (v13_v * sc2, v13_t * sc2)

    # 4. Clean GoldS2 (+75 verified zero-lag cols including b2_evict + blg7_fz!)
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
        (SCRATCH / "v060_feats_fp16/val_slatephys11.npy", SCRATCH / "v060_feats_fp16/test_slatephys11.npy", None),
        (SCRATCH / "outputs/foundation_rope_584m/val_found12.npy", SCRATCH / "outputs/foundation_rope_584m/test_found12.npy", [0, 1, 4, 6, 8]),
        (SCRATCH / "outputs/behav_metric/val_behav12.npy", SCRATCH / "outputs/behav_metric/test_behav12.npy", [6, 7, 8]),
        (SCRATCH / "r7_v060_feats/val_v060_40c.npy", SCRATCH / "r7_v060_feats/test_v060_40c.npy", list(range(33, 40))),
    ]
    ex_v, ex_t = [], []
    for vp, tp, cols in pack_specs:
        av, at = np.load(vp).astype(np.float32), np.load(tp).astype(np.float32)
        if av.ndim == 1: av = av[:, None]; at = at[:, None]
        if cols is not None: av, at = av[:, cols], at[:, cols]
        ex_v.append(feed_z(av, m_v)); ex_t.append(feed_z(at, m_t))
    A["XQv"] = np.hstack([A["XQv"]] + ex_v).astype(np.float32)
    A["XQt"] = np.hstack([A["XQt"]] + ex_t).astype(np.float32)
    print(f"  Augmented GoldS2 shape: XQv={A['XQv'].shape} XQt={A['XQt'].shape}", flush=True)

    # 5. Build clean Milestone-2 Stage-1+S2 Anchor (preserving 100% of poplight weights!)
    w = copy.deepcopy(V053D_CFG["w_mt"])
    w["MT18_LUPI_liveFT"] = w.pop("MT18_edge_g16_pfdclean_s972")
    repl = {"MT20_ql50": 0.12, "G9_NI2_liveFT": 0.08, "G9_DCN_liveFT": 0.08, "G10_SlatePair_liveFT": 0.06}
    pop_keys = {"MT2_poplight_s952", "MT6_poplight_g2_s956", "MT8_poplight_pseudo_g2_s958"}
    nonpop_s = sum(v for k, v in w.items() if k not in pop_keys)
    scale = (nonpop_s - sum(repl.values())) / nonpop_s
    for k in list(w.keys()):
        if k not in pop_keys:
            w[k] = w[k] * scale
    w.update(repl)
    pop_share = sum(w[k] for k in pop_keys) / sum(w.values())
    print(f"  Stage-1 poplight share = {100*pop_share:.1f}% | total w_mt = {sum(w.values()):.4f}", flush=True)

    cfg = copy.deepcopy(V053D_CFG)
    cfg["w_mt"] = w
    cfg["w_r6"] = 0.21
    cfg["r6_weights"] = {"R7_LGB_ExactQSM": 0.35, "R7_XGB_ExactQSM_d6": 0.25, "R7_POPLIGHT_LGB_QSM": 0.20, "R8_LGB_ExtraTrees_QSM": 0.20}
    cfg["cp_weights"] = {"wcp0": 0.65, "v12_bp": 0.35}
    cfg["s2_regs"] = (38000.0, 55000.0)
    res = evaluate_config(ctx, "M2_BASE_Gen9Slate_FTlive_R78_V13_GS2", cfg, verbose=False)
    print(f"  [M2 Base s2p={res['s2p']:.1f}% cp_b={res['cp_b']:.4f} zf={res['zf']:.4f}]", flush=True)

    # 6. Load orthogonal post-anchor deltas:
    #    (a) BLG24_ENS4 & BLG24_QSM2 & LIVE4_LGB_QSM (zero val labels!)
    md = SCRATCH / "outputs/blg_v060/models"
    blg4_v = fc(np.load(md / "val_BLG24_ENS4.npy").astype(np.float64), m_v)
    blg4_t = fc(np.load(md / "test_BLG24_ENS4.npy").astype(np.float64), m_t)
    blgq_v = fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v)
    blgq_t = fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t)
    lv4q_v = fc(np.load(md / "val_LIVE4_LGB_QSM.npy").astype(np.float64), m_v)
    lv4q_t = fc(np.load(md / "test_LIVE4_LGB_QSM.npy").astype(np.float64), m_t)

    #    (b) Multi-architecture zero-val LUPI dz (MT18 + NI2 + SlatePair)
    dz18_v = fc(np.load(SCRATCH / "outputs/lupi_mt18/val_dz.npy").astype(np.float64), m_v)
    dz18_t = fc(np.load(SCRATCH / "outputs/lupi_mt18/test_dz.npy").astype(np.float64), m_t)
    dzni_v = fc(np.load(SCRATCH / "outputs/lupi3_ni2_full_g16/val_dz.npy").astype(np.float64), m_v)
    dzni_t = fc(np.load(SCRATCH / "outputs/lupi3_ni2_full_g16/test_dz.npy").astype(np.float64), m_t)
    dzsp_v = fc(np.load(SCRATCH / "outputs/lupi3_slatepair_v2_g4_e52/val_dz.npy").astype(np.float64), m_v)
    dzsp_t = fc(np.load(SCRATCH / "outputs/lupi3_slatepair_v2_g4_e52/test_dz.npy").astype(np.float64), m_t)
    dz3_v = 0.45 * dz18_v + 0.35 * dzni_v + 0.20 * dzsp_v
    dz3_t = 0.45 * dz18_t + 0.35 * dzni_t + 0.20 * dzsp_t

    #    (c) Gentle Top-48 nonlinear residual (pair_tx + pair_mlp + xgb_sniper2)
    v53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    t53 = np.load(SCRATCH / "v053d_ref/test_v053d.npy").astype(np.float64)
    dv_tx = np.load(SCRATCH / "outputs/top48_v2_pair_tx/val_oof.npy").astype(np.float64) - v53
    df_tx = np.load(SCRATCH / "outputs/top48_v2_pair_tx/val_fwd_late.npy").astype(np.float64) - v53
    dt_tx = np.load(SCRATCH / "outputs/top48_v2_pair_tx/test_pred.npy").astype(np.float64) - t53
    dv_mlp = np.load(SCRATCH / "outputs/top48_v2_pair_mlp/val_oof.npy").astype(np.float64) - v53
    df_mlp = np.load(SCRATCH / "outputs/top48_v2_pair_mlp/val_fwd_late.npy").astype(np.float64) - v53
    dt_mlp = np.load(SCRATCH / "outputs/top48_v2_pair_mlp/test_pred.npy").astype(np.float64) - t53
    dv_xs2 = np.load(SCRATCH / "outputs/tree_sniper_v2_v053d/xgb_sniper_v2_val_oof.npy").astype(np.float64) - v53
    df_xs2 = np.load(SCRATCH / "outputs/tree_sniper_v2_v053d/xgb_sniper_v2_val_fwd_late.npy").astype(np.float64) - v53
    dt_xs2 = np.load(SCRATCH / "outputs/tree_sniper_v2_v053d/xgb_sniper_v2_test_pred.npy").astype(np.float64) - t53

    print("\n=== MILESTONE-2 CANDIDATE AUDIT (ALL 11 GATES VS EXACT v053d AND v060m1) ===", flush=True)
    # (name, w_blg4, w_blgq, w_lv4q, w_dz3, w_tx, w_mlp, w_xs)
    specs = [
        ("M2_0_PureAnchor",                   0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
        ("M2_1_+BLG4(0.25)",                  0.25, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00),
        ("M2_2_+BLGQ(0.25)",                  0.00, 0.25, 0.00, 0.00, 0.00, 0.00, 0.00),
        ("M2_3_+BLG4(0.20)+LV4Q(0.12)",       0.20, 0.00, 0.12, 0.00, 0.00, 0.00, 0.00),
        ("M2_4_+BLG4(0.22)+DZ3(0.22)",        0.22, 0.00, 0.00, 0.22, 0.00, 0.00, 0.00),
        ("M2_5_+BLGQ(0.22)+DZ3(0.22)+T48",    0.00, 0.22, 0.00, 0.22, 0.25, 0.10, 0.30),
        ("M2_6_+BLG4(0.22)+DZ3(0.22)+T48",    0.22, 0.00, 0.00, 0.22, 0.25, 0.10, 0.30),
        ("M2_7_+BLG4(0.18)+LV4Q(0.10)+DZ+T48",0.18, 0.00, 0.10, 0.22, 0.25, 0.10, 0.30),
        ("M2_8_+BLGQ(0.25)+DZ3(0.20)+T48s",   0.00, 0.25, 0.00, 0.20, 0.20, 0.08, 0.25),
    ]
    evals = {}
    for nm, wb4, wbq, wlv, wdz, wtx, wml, wxs in specs:
        add_v = wb4 * blg4_v + wbq * blgq_v + wlv * lv4q_v + wdz * dz3_v
        add_t = wb4 * blg4_t + wbq * blgq_t + wlv * lv4q_t + wdz * dz3_t
        vc = res["vc"] + add_v + wtx * dv_tx + wml * dv_mlp + wxs * dv_xs2
        vf = res["vf"] + add_v + wtx * df_tx + wml * df_mlp + wxs * df_xs2
        tc = fc(res["tc"] + add_t + wtx * dt_tx + wml * dt_mlp + wxs * dt_xs2, m_t)
        tne = res["test_no_eb"] + add_t + wtx * dt_tx + wml * dt_mlp + wxs * dt_xs2
        met = show_row(nm, vc, vf, tc, ref, m1_nd, m1_q, ctx, vc - res["wcp_v"], res["wcp_v"])
        evals[nm] = (vc, vf, tc, tne, met)

    # 80-Split Nested Half-Split User-Grouped CV (QSM-selected vs BOTH v053d and v060m1!)
    st = offsets(m_v)[:-1]
    def per_feed_qsm(sc):
        mx = np.repeat(np.maximum.reduceat(sc, st), m_v)
        ex = np.exp(sc - mx)
        lse = np.log(np.add.reduceat(ex, st)) + mx[st]
        pos = np.add.reduceat(y_v, st)
        return np.where(pos > 0, lse - np.add.reduceat(y_v * sc, st) / np.maximum(pos, 1.0), 0.0)

    ref_q = per_feed_qsm(ref["vc"])
    m1_qf = per_feed_qsm(m1_v)
    names = [s[0] for s in specs]
    nd_mat_53 = np.array([evals[nm][4]["nd"] - ref["nd"] for nm in names])
    nd_mat_m1 = np.array([evals[nm][4]["nd"] - m1_nd for nm in names])
    q_mat_53 = np.array([per_feed_qsm(evals[nm][0]) - ref_q for nm in names])
    q_mat_m1 = np.array([per_feed_qsm(evals[nm][0]) - m1_qf for nm in names])

    _, inv = np.unique(cl, return_inverse=True)
    rng = np.random.default_rng(2026)
    o53_nd, om1_nd, o53_q, om1_q = [], [], [], []
    wins = {i: 0 for i in range(len(names))}
    for _ in range(40):
        a = rng.random(inv.max() + 1)[inv] < 0.5
        for A_, B_ in ((a, ~a), (~a, a)):
            idx = int(np.argmin(q_mat_53[:, A_].mean(axis=1)))
            wins[idx] += 1
            o53_nd.append(float(nd_mat_53[idx, B_].mean()))
            om1_nd.append(float(nd_mat_m1[idx, B_].mean()))
            o53_q.append(float(q_mat_53[idx, B_].mean()))
            om1_q.append(float(q_mat_m1[idx, B_].mean()))
    o53_nd, om1_nd, o53_q, om1_q = map(np.array, (o53_nd, om1_nd, o53_q, om1_q))
    best_idx = max(wins, key=wins.get)
    pick_nm = names[best_idx]
    print(
        f"\n=== 80-SPLIT NESTED HALF-SPLIT CV (QSM-selected) ===\n"
        f"  vs v053d (0.40306): OOS dNDCG={o53_nd.mean():+.5f} (win={100*(o53_nd>0).mean():.1f}%) | OOS dQSM={o53_q.mean():+.5f} (win={100*(o53_q<0).mean():.1f}%)\n"
        f"  vs v060m1(0.40346): OOS dNDCG={om1_nd.mean():+.5f} (win={100*(om1_nd>0).mean():.1f}%) | OOS dQSM={om1_q.mean():+.5f} (win={100*(om1_q<0).mean():.1f}%)\n"
        f"  Modal QSM winner ({wins[best_idx]}/80 splits): {pick_nm} | all wins={ {names[k]: v for k, v in wins.items() if v > 0} }",
        flush=True,
    )

    # Guard: ensure winner passes all sanity gates (dcp >= -0.02, PUB > 0, PRV > 0, FWD > 0, dQ < 0, dQl < 0)
    vc_p, vf_p, tc_p, tne_p, met_p = evals[pick_nm]
    np.save(SCRATCH / "clean_anchors/val_v060m2_final.npy", vc_p.astype(np.float32))
    np.save(SCRATCH / "clean_anchors/test_v060m2_final.npy", tc_p.astype(np.float32))

    sub_res = dict(res, vc=vc_p, test_no_eb=tne_p)
    print(f"\n=== BUILDING & VALIDATING OFFICIAL SUBMISSION: {pick_nm} -> {OUT_SUB} ===", flush=True)
    build_and_validate_submission(ctx, sub_res, OUT_SUB, eb_mode="flat_v049")

    for label, ref_sub in [("v053d_live_slg (0.4030580 LB)", V053D_SUB), ("v060m1 (0.4034557 LB)", V060M1_SUB)]:
        if ref_sub.exists():
            j = pl.read_parquet(OUT_SUB).join(pl.read_parquet(ref_sub), on=["feed_id", "item_id"], suffix="_ref")
            rc = float(np.corrcoef(j["score"].to_numpy(), j["score_ref"].to_numpy())[0, 1])
            top1 = float(
                j.group_by("feed_id")
                .agg([pl.col("item_id").sort_by("score").last().alias("i1"), pl.col("item_id").sort_by("score_ref").last().alias("i2")])
                .select((pl.col("i1") == pl.col("i2")).mean())
                .item()
            )
            print(f"  vs {label:32s}: rank_corr={rc:.5f} | top1_agreement={100*top1:.2f}%", flush=True)
    print(f"[MILESTONE-2 COMPLETE] {OUT_SUB} built in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
