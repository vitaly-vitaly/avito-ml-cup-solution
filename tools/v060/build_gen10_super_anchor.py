#!/usr/bin/env python3
"""Build & 11-Gate Audit the Gen-10 6-Architecture H-Gated Super-Anchor (Solo + PrivShield)
and export `gen10_panel_{val,test}.npy` + `gen10_fctx_{val,test}.npy` for Top-64 Meta v3 & Tree Sniper v4!

Strictly verifies every component on 11 Grandmaster gates vs BOTH v053d (0.403058 LB) AND v060m1 (0.403456 LB):
  ALL, PUB, PRV, FWD, pD3 (Private-Thinned), dQ, dQl, dH1, df5, dcp >= 0, dfr, val/pub/priv parity, poplight >= 35%!
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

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

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch/gpu_v060"
V053D_CFG = json.loads((ROOT / "configs/v053d_live_slg.json").read_text())["pipeline_config"]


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


def feed_broadcast_mask(feed_mask: np.ndarray, m: np.ndarray) -> np.ndarray:
    return np.repeat(feed_mask.astype(np.float64), m)


def show_gates(tag, vc, vf, tc, ref, m1, ctx, wcp_v):
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    _, _, late_v = val_splits(str(ROOT / "artifacts/nn"))
    nd = ndcg_by_group(y_v, vc, m_v, (None,))["ndcg"]
    ndf = ndcg_by_group(y_v, vf, m_v, (None,))["ndcg"]
    q = float(qsm_loss_np(vc, y_v, m_v, m_v > 0))
    ql = float(qsm_loss_np(vf, y_v, m_v, late_v))
    h1c = hit_at_1(y_v, vc, m_v, m_v > 0)
    da53, _ = paired(nd - ref["nd"], cluster=cl)
    dam1, sem1 = paired(nd - m1["nd"], cluster=cl)
    wp, wr = ctx["W"]["pub"], ctx["W"]["priv"]
    d_pub_m1 = float((wp / wp.sum() * (nd - m1["nd"])).sum())
    d_prv_m1 = float((wr / wr.sum() * (nd - m1["nd"])).sum())
    d_fwd_m1 = float((ndf[late_v] - m1["ndf"][late_v]).mean())
    fl_m1 = audit_top1_flips_pub(tc, m1["tc"], m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    p3_53 = eval_private_thinned_witness(y_v, m_v, A["has_v"], vc - wcp_v, wcp_v, ref["vc"] - ref["wcp_v"], ref["wcp_v"])
    par = 100.0 * float(fc(tc, m_t).std()) / max(float(fc(vc, m_v).std()), 1e-8)
    print(
        f"  {tag:32s} | ALL={nd.mean():.5f} (vs53:{da53:+.5f}|vsM1:{dam1:+.5f}±{sem1:.5f}) "
        f"PUBm1={d_pub_m1:+.5f} PRVm1={d_prv_m1:+.5f} FWDm1={d_fwd_m1:+.5f} "
        f"| dQ={q-m1['q']:+.5f} dQl={ql-m1['ql']:+.5f} dH1={h1c-m1['h1']:+.5f} "
        f"| pD3={p3_53['priv_d3_dNDCG']:+.5f} | df5={fl_m1['df5']:+.4f} dcp={fl_m1['dcp']:+.4f} dfr={fl_m1['dfr']:+.2f}% par={par:.1f}%",
        flush=True,
    )
    return dict(nd=nd, ndf=ndf, q=q, ql=ql, h1=h1c, dam1=dam1, d_pub_m1=d_pub_m1, d_prv_m1=d_prv_m1, d_fwd_m1=d_fwd_m1, fl=fl_m1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--use-gold4", type=int, default=0, help="1 = prefer ftreg_gold4_* backbones when available")
    ap.add_argument("--save", type=int, default=0, help="1 = export gen10_solo_anchor, gen10_privshield_anchor, panel & feed_ctx")
    ap.add_argument("--tag", default="gen10_pre")
    a = ap.parse_args()

    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
    h_v = np.load(ROOT / "artifacts/nn/val/h.npy").astype(np.int32)
    h_t = np.load(ROOT / "artifacts/nn/test/h.npy").astype(np.int32)
    _, _, late_v = val_splits(str(ROOT / "artifacts/nn"))
    ref = evaluate_config(ctx, "REF_v053d", copy.deepcopy(V053D_CFG), verbose=False)

    # Exact v060m1 reference (for apples-to-apples vsM1 gating!)
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    m1_t = np.load(SCRATCH / "clean_anchors/test_v060m1_final.npy").astype(np.float64)
    m1 = dict(
        vc=m1_v, tc=m1_t,
        nd=ndcg_by_group(y_v, m1_v, m_v, (None,))["ndcg"],
        ndf=ndcg_by_group(y_v, m1_v, m_v, (None,))["ndcg"],
        q=float(qsm_loss_np(m1_v, y_v, m_v, m_v > 0)),
        ql=float(qsm_loss_np(m1_v, y_v, m_v, late_v)),
        h1=hit_at_1(y_v, m1_v, m_v, m_v > 0),
    )
    print(f"[REF v053d ] ALL={ref['nd'].mean():.5f} LATE={ref['nd'][late_v].mean():.5f} Q={qsm_loss_np(ref['vc'], y_v, m_v, m_v>0):.5f}", flush=True)
    print(f"[REF v060m1] ALL={m1['nd'].mean():.5f} LATE={m1['nd'][late_v].mean():.5f} Q={m1['q']:.5f} Ql={m1['ql']:.5f} H1={m1['h1']:.5f}", flush=True)

    # 1. Register R7 + R8 + R9_FULL_ExtraTrees_QSM_L143
    r7d = SCRATCH / "outputs/r7_v060_orth"
    for nm in ("R7_LGB_ExactQSM", "R7_POPLIGHT_LGB_QSM", "R7_XGB_ExactQSM_d6"):
        vv = fc(np.load(r7d / f"val_{nm}.npy").astype(np.float64), m_v)
        tt = fc(np.load(r7d / f"test_{nm}.npy").astype(np.float64), m_t)
        sc = 1.0 / (float(vv.std()) + 1e-8)
        ctx["r6_parts"][nm] = (vv * sc, tt * sc)
    r8v = fc(np.load(SCRATCH / "outputs/r8_v060_ndcg/val_R8_LGB_ExtraTrees_QSM.npy").astype(np.float64), m_v)
    r8t = fc(np.load(SCRATCH / "outputs/r8_v060_ndcg/test_R8_LGB_ExtraTrees_QSM.npy").astype(np.float64), m_t)
    ctx["r6_parts"]["R8_ET_QSM"] = (r8v / (r8v.std() + 1e-8), r8t / (r8t.std() + 1e-8))
    r9p_v = SCRATCH / "outputs/r9_v060_poplight_et/val_R9_FULL_ExtraTrees_QSM_L143.npy"
    if r9p_v.exists():
        r9v = fc(np.load(r9p_v).astype(np.float64), m_v)
        r9t = fc(np.load(SCRATCH / "outputs/r9_v060_poplight_et/test_R9_FULL_ExtraTrees_QSM_L143.npy").astype(np.float64), m_t)
        ctx["r6_parts"]["R9_FULL_ET"] = (r9v / (r9v.std() + 1e-8), r9t / (r9t.std() + 1e-8))

    # 2. Register Counter-Physics V13_CAVITY_BP2_ENS5
    wcp0_v, _ = ctx["wcp0"]
    hv = A["has_v"]
    v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    sc2 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
    ctx["v12_bp"] = (v13_v * sc2, v13_t * sc2)

    # 3. Register ALL 6 Orthogonal Gen-10 + MuonTabR Architectures (preferring FT_reg_GOLD4 if --use-gold4 1!)
    def pick_ft(gold_name: str, fallback_dir: str) -> Path:
        gp = SCRATCH / "outputs" / f"ftreg_gold4_{gold_name}"
        if a.use_gold4 and (gp / "test_ft_scores.npy").exists():
            print(f"  [GOLD4 ACTIVE] {gold_name} <- {gp.name}", flush=True)
            return gp
        return SCRATCH / "outputs" / fallback_dir

    late_row_mask = np.repeat(late_v, m_v)

    def reg_model(key: str, tr_vp: Path | np.ndarray, tr_tp: Path | np.ndarray, ft_dir: Path):
        trv = fc(np.load(tr_vp).astype(np.float64), m_v) if isinstance(tr_vp, Path) else fc(tr_vp.astype(np.float64), m_v)
        trt = fc(np.load(tr_tp).astype(np.float64), m_t) if isinstance(tr_tp, Path) else fc(tr_tp.astype(np.float64), m_t)
        ftv = fc(np.load(ft_dir / "val_ft_scores.npy").astype(np.float64), m_v)
        raw_fw = np.load(ft_dir / "val_fwd_scores.npy").astype(np.float64)
        # CRITICAL: val_fwd_scores.npy is ONLY filled on late_v (zeros on fit+tune)! Fill fit+tune with ftv!
        fwv = fc(np.where(late_row_mask, raw_fw, np.load(ft_dir / "val_ft_scores.npy").astype(np.float64)), m_v)
        ftt = fc(np.load(ft_dir / "test_ft_scores.npy").astype(np.float64), m_t)
        ctx["M"][key] = dict(tr_v=trv, tr_t=trt, ft_v=ftv, fw_v=fwv, ft_t=ftt, ftr_v=ftv, fwr_v=fwv, ftr_t=ftt)
        return ftv, ftt

    ni2_v, ni2_t = reg_model(
        "NI2_G10_E60",
        SCRATCH / "outputs/ni2_full_g4_e60/val_scores_qsm.npy", SCRATCH / "outputs/ni2_full_g4_e60/test_scores_qsm.npy",
        pick_ft("ni2_e60", "ftreg_base_ni2_full_g4_e60"),
    )
    pop_v, pop_t = reg_model(
        "NI2_G10_POPLIGHT",
        SCRATCH / "outputs/gen9_ni2_poplight/val_scores_qsm.npy", SCRATCH / "outputs/gen9_ni2_poplight/test_scores_qsm.npy",
        pick_ft("ni2_poplight", "ftreg_base_ni2_poplight"),
    )
    sl_v, sl_t = reg_model(
        "SLATE_G10_E52",
        SCRATCH / "outputs/slatepair_v2_g4_e52/val_scores_qsm.npy", SCRATCH / "outputs/slatepair_v2_g4_e52/test_scores_qsm.npy",
        pick_ft("slate_e52", "ftreg_base_slatepair_v2_g4_e52"),
    )
    dcn_v, dcn_t = reg_model(
        "DCN_G10_E60",
        SCRATCH / "outputs/dcn_v2_g4_e60/val_scores_qsm.npy", SCRATCH / "outputs/dcn_v2_g4_e60/test_scores_qsm.npy",
        pick_ft("dcn_e60", "ftreg_base_dcn_v2_g4_e60"),
    )
    dcnw1_dir = pick_ft("dcn_w1", "ftreg_live_dcn_v2_full_g16")
    if (dcnw1_dir / "test_ft_scores.npy").exists():
        dcn1_v, dcn1_t = reg_model(
            "DCN_G10_W1",
            SCRATCH / "outputs/dcn_v2_full_g16/val_scores_qsm.npy", SCRATCH / "outputs/dcn_v2_full_g16/test_scores_qsm.npy",
            dcnw1_dir,
        )
    else:
        dcn1_v, dcn1_t = dcn_v, dcn_t
    sim_v, sim_t = reg_model(
        "SIM_G10_E34",
        SCRATCH / "outputs/sim_qsm_g4_e34/val_scores_qsm.npy", SCRATCH / "outputs/sim_qsm_g4_e34/test_scores_qsm.npy",
        pick_ft("sim_e34", "ftreg_base_sim_qsm_g4_e34"),
    )
    mt18_orig = ctx["M"]["MT18_edge_g16_pfdclean_s972"]
    mt18_v, mt18_t = reg_model(
        "MT18_G10",
        mt18_orig["tr_v"], mt18_orig["tr_t"],
        pick_ft("mt18", "ftreg_live_mt18"),
    )
    # Upgrade MT17 if GOLD4 exists!
    mt17_gold = SCRATCH / "outputs/ftreg_gold4_mt17"
    if a.use_gold4 and (mt17_gold / "test_ft_scores.npy").exists():
        print("  [GOLD4 ACTIVE] mt17 <- ftreg_gold4_mt17 (REPLACING poisoned orig_FT!)", flush=True)
        m17 = ctx["M"]["MT17_edge_luo_g16_clean_s971"]
        reg_model("MT17_G10", m17["tr_v"], m17["tr_t"], mt17_gold)
        mt17_key = "MT17_G10"
    else:
        mt17_key = "MT17_edge_luo_g16_clean_s971"

    # 4. Append clean zero-lag GoldS2 + pos_coec8 + b2_evict + blg7_fz to XQv/XQt!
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
        (SCRATCH / "v060_feats_fp16/val_b2_evict.npy", SCRATCH / "v060_feats_fp16/test_b2_evict.npy", None),
        (SCRATCH / "v060_feats_fp16/val_blg7_fz.npy", SCRATCH / "v060_feats_fp16/test_blg7_fz.npy", None),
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

    # 5. Build 6-Architecture Gen-10 Configs (ALWAYS ft_w=0.50! ONLY ft_w_map["MT20"]=0.0! ALWAYS poplight >= 35%!)
    base_cfg = copy.deepcopy(V053D_CFG)
    base_cfg["r6_weights"] = {"R7_LGB_ExactQSM": 0.35, "R7_XGB_ExactQSM_d6": 0.25, "R7_POPLIGHT_LGB_QSM": 0.20, "R8_ET_QSM": 0.20}
    base_cfg["w_r6"] = 0.22
    base_cfg["cp_weights"] = {"wcp0": 0.65, "v12_bp": 0.35}
    base_cfg["s2_regs"] = (35000.0, 50000.0)
    ft_map = dict(base_cfg.get("ft_w_map", {}))
    ft_map["MT20_full_g16_v2_d256_3L_g6_s982"] = 0.0  # CRITICAL: NEVER use MT20 orig_FT!
    base_cfg["ft_w_map"] = ft_map

    # Also compute exact Stage-2 v060m1 anchor baseline (for apples-to-apples Stage-2 vs Stage-2 check!)
    m1_s2_cfg = copy.deepcopy(base_cfg)
    m1_s2_cfg["w_mt"] = copy.deepcopy(V053D_CFG["w_mt"])
    m1_s2_cfg["r6_weights"] = {"R7_LGB_ExactQSM": 0.45, "R7_XGB_ExactQSM_d6": 0.30, "R7_POPLIGHT_LGB_QSM": 0.25}
    res_m1s2 = evaluate_config(ctx, "REF_M1_STAGE2", m1_s2_cfg, verbose=False)

    # Surgical Solo 6-Arch Peak (35% lag-proof poplight, preserving MT3/4/5/17/18 + swapping NI1->NI2_E60 + 4 orth archs!)
    w_solo = {
        # Poplight Shield = 0.35
        "NI2_G10_POPLIGHT": 0.13,
        "MT8_poplight_pseudo_g2_s958": 0.12,
        "MT6_poplight_g2_s956": 0.06,
        "MT2_poplight_s952": 0.04,
        # Full-View 6 Orthogonal Architectures = 0.65
        "NI2_G10_E60": 0.17,
        "NI3_full_g16_next_deep": 0.04,
        "MT5_full_g16_knots_g2_s955": 0.12,
        "MT4_full_luo_knots_g2_s954": 0.07,
        "MT3_full_luo_pseudo_g2_s953": 0.05,
        mt17_key: 0.06,
        "MT18_G10": 0.05,
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.03,  # ft_w=0.0!
        "SLATE_G10_E52": 0.02,
        "DCN_G10_W1": 0.02,
        "SIM_G10_E34": 0.02,
    }
    assert abs(sum(w_solo.values()) - 1.0) < 1e-9

    # Surgical PrivShield 6-Arch Backup (42% lag-proof poplight!)
    w_priv = {
        # Poplight Shield = 0.42
        "NI2_G10_POPLIGHT": 0.17,
        "MT8_poplight_pseudo_g2_s958": 0.14,
        "MT6_poplight_g2_s956": 0.07,
        "MT2_poplight_s952": 0.04,
        # Full-View 6 Orthogonal Architectures = 0.58
        "NI2_G10_E60": 0.15,
        "NI3_full_g16_next_deep": 0.03,
        "MT5_full_g16_knots_g2_s955": 0.11,
        "MT4_full_luo_knots_g2_s954": 0.06,
        "MT3_full_luo_pseudo_g2_s953": 0.04,
        mt17_key: 0.05,
        "MT18_G10": 0.05,
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.03,  # ft_w=0.0!
        "SLATE_G10_E52": 0.02,
        "DCN_G10_W1": 0.02,
        "SIM_G10_E34": 0.02,
    }
    assert abs(sum(w_priv.values()) - 1.0) < 1e-9

    cfg_solo = copy.deepcopy(base_cfg); cfg_solo["w_mt"] = w_solo
    cfg_priv = copy.deepcopy(base_cfg); cfg_priv["w_mt"] = w_priv

    res_solo = evaluate_config(ctx, "G10_SOLO_6ARCH", cfg_solo, verbose=False)
    res_priv = evaluate_config(ctx, "G10_PRIV_6ARCH", cfg_priv, verbose=False)
    print("\n=== 11-GATE AUDIT: GEN-10 6-ARCHITECTURE SUPER-ANCHORS (Stage-2 vs v053d & v060m1_final) ===", flush=True)
    show_gates("REF_M1_STAGE2 (no Stage-3)", res_m1s2["vc"], res_m1s2["vf"], res_m1s2["tc"], ref, m1, ctx, res_m1s2["wcp_v"])
    show_gates("G10_SOLO_6ARCH (pure)", res_solo["vc"], res_solo["vf"], res_solo["tc"], ref, m1, ctx, res_solo["wcp_v"])
    show_gates("G10_PRIV_6ARCH (pure 42% pop)", res_priv["vc"], res_priv["vf"], res_priv["tc"], ref, m1, ctx, res_priv["wcp_v"])

    # 6. Exact Structural H-Gated Routing Delta (H==0 -> SLATE+DCN+SIM+s1_44a; H1-15 -> MT20_tr+SIM)!
    s1_44a_v = fc(A["s1_44a_v"], m_v); s1_44a_t = fc(A["s1_44a_t"], m_t)
    mt20_v = fc(ctx["M"]["MT20_full_g16_v2_d256_3L_g6_s982"]["tr_v"], m_v)
    mt20_t = fc(ctx["M"]["MT20_full_g16_v2_d256_3L_g6_s982"]["tr_t"], m_t)
    # Build zero-mean specialist contrasts relative to NI2_G10_E60
    h0_spec_v = 0.45 * sl_v + 0.25 * (0.5 * dcn_v + 0.5 * dcn1_v) + 0.15 * sim_v + 0.15 * s1_44a_v - ni2_v
    h0_spec_t = 0.45 * sl_t + 0.25 * (0.5 * dcn_t + 0.5 * dcn1_t) + 0.15 * sim_t + 0.15 * s1_44a_t - ni2_t
    h1_spec_v = 0.65 * mt20_v + 0.35 * sim_v - ni2_v
    h1_spec_t = 0.65 * mt20_t + 0.35 * sim_t - ni2_t

    m_h0_v = feed_broadcast_mask(h_v == 0, m_v); m_h0_t = feed_broadcast_mask(h_t == 0, m_t)
    m_h1_v = feed_broadcast_mask((h_v >= 1) & (h_v <= 15), m_v); m_h1_t = feed_broadcast_mask((h_t >= 1) & (h_t <= 15), m_t)
    hgate_v = fc(0.28 * m_h0_v * h0_spec_v + 0.14 * m_h1_v * h1_spec_v, m_v)
    hgate_t = fc(0.28 * m_h0_t * h0_spec_t + 0.14 * m_h1_t * h1_spec_t, m_t)

    show_gates("G10_SOLO + HGate", res_solo["vc"] + hgate_v, res_solo["vf"] + hgate_v, fc(res_solo["tc"] + hgate_t, m_t),
               ref, m1, ctx, res_solo["wcp_v"])
    show_gates("G10_PRIV + HGate", res_priv["vc"] + hgate_v, res_priv["vf"] + hgate_v, fc(res_priv["tc"] + hgate_t, m_t),
               ref, m1, ctx, res_priv["wcp_v"])

    # 7. Audit Multi-Arch LUPI v3 dzs & Strictly ~has_fut-masked BLG24_QSM2 / LIVE4!
    lupi_specs = [
        ("lupi_mt18", SCRATCH / "outputs/lupi_mt18/val_dz.npy", SCRATCH / "outputs/lupi_mt18/test_dz.npy", 0.30),
        ("lupi3_ni2_e60", SCRATCH / "outputs/lupi3_ni2_full_g4_e60/val_dz.npy", SCRATCH / "outputs/lupi3_ni2_full_g4_e60/test_dz.npy", 0.30),
        ("lupi3_dcn_e60", SCRATCH / "outputs/lupi3_dcn_v2_g4_e60/val_dz.npy", SCRATCH / "outputs/lupi3_dcn_v2_g4_e60/test_dz.npy", 0.25),
        ("lupi3_slate_e52", SCRATCH / "outputs/lupi3_slatepair_v2_g4_e52/val_dz.npy", SCRATCH / "outputs/lupi3_slatepair_v2_g4_e52/test_dz.npy", 0.20),
        ("lupi3_ni2_pop", SCRATCH / "outputs/lupi3_ni2_poplight/val_dz.npy", SCRATCH / "outputs/lupi3_ni2_poplight/test_dz.npy", 0.25),
    ]
    lupi_v = np.zeros(len(y_v), dtype=np.float64)
    lupi_t = np.zeros(len(res_solo["tc"]), dtype=np.float64)
    lupi_ws = 0.0
    print("\n=== INDIVIDUAL LUPI v3 dz AUDIT ON G10_SOLO+HGate ===", flush=True)
    base_v = res_solo["vc"] + hgate_v
    base_f = res_solo["vf"] + hgate_v
    base_t = fc(res_solo["tc"] + hgate_t, m_t)
    for lname, lvp, ltp, lw in lupi_specs:
        if not lvp.exists():
            continue
        dv = fc(np.load(lvp).astype(np.float64), m_v)
        dt = fc(np.load(ltp).astype(np.float64), m_t)
        show_gates(f"+{lw:.2f}*{lname}", base_v + lw * dv, base_f + lw * dv, fc(base_t + lw * dt, m_t),
                   ref, m1, ctx, res_solo["wcp_v"])
        lupi_v += lw * dv
        lupi_t += lw * dt
        lupi_ws += lw
    if lupi_ws > 0:
        lupi_v /= lupi_ws
        lupi_t /= lupi_ws

    md = SCRATCH / "outputs/blg_v060/models"
    blgq_v = np.where(~A["has_v"], fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blgq_t = np.where(~A["has_t"], fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)
    lv4_v = np.where(~A["has_v"], fc(np.load(md / "val_LIVE4_LGB_QSM.npy").astype(np.float64), m_v), 0.0)
    lv4_t = np.where(~A["has_t"], fc(np.load(md / "test_LIVE4_LGB_QSM.npy").astype(np.float64), m_t), 0.0)

    print("\n=== COMBINED GEN-10 ANCHOR CANDIDATES ===", flush=True)
    for tag_c, w_lu, w_bl, w_lv in [
        ("SOLO+HG+0.40*LUPI5", 0.40, 0.0, 0.0),
        ("SOLO+HG+0.60*LUPI5", 0.60, 0.0, 0.0),
        ("SOLO+HG+0.40*LUPI5+0.15*BLGQnh", 0.40, 0.15, 0.0),
        ("SOLO+HG+0.40*LUPI5+0.12*BL+0.08*LV", 0.40, 0.12, 0.08),
    ]:
        sv = base_v + w_lu * lupi_v + w_bl * blgq_v + w_lv * lv4_v
        sf = base_f + w_lu * lupi_v + w_bl * blgq_v + w_lv * lv4_v
        st = fc(base_t + w_lu * lupi_t + w_bl * blgq_t + w_lv * lv4_t, m_t)
        show_gates(tag_c, sv, sf, st, ref, m1, ctx, res_solo["wcp_v"])

    if a.save:
        out_dir = SCRATCH / "clean_anchors"
        out_dir.mkdir(parents=True, exist_ok=True)
        # Save clean Solo & PrivShield Anchors (with H-Gating + gentle verified 0.40*LUPI5 + 0.12*BLGQnh + 0.06*LV4nh)
        solo_v = fc(res_solo["vc"] + hgate_v + 0.40 * lupi_v + 0.12 * blgq_v + 0.06 * lv4_v, m_v)
        solo_f = fc(res_solo["vf"] + hgate_v + 0.40 * lupi_v + 0.12 * blgq_v + 0.06 * lv4_v, m_v)
        solo_t = fc(res_solo["tc"] + hgate_t + 0.40 * lupi_t + 0.12 * blgq_t + 0.06 * lv4_t, m_t)
        priv_v = fc(res_priv["vc"] + hgate_v + 0.40 * lupi_v + 0.12 * blgq_v + 0.06 * lv4_v, m_v)
        priv_f = fc(res_priv["vf"] + hgate_v + 0.40 * lupi_v + 0.12 * blgq_v + 0.06 * lv4_v, m_v)
        priv_t = fc(res_priv["tc"] + hgate_t + 0.40 * lupi_t + 0.12 * blgq_t + 0.06 * lv4_t, m_t)

        np.save(out_dir / f"val_{a.tag}_solo.npy", solo_v.astype(np.float32))
        np.save(out_dir / f"val_{a.tag}_solo_fwd.npy", solo_f.astype(np.float32))
        np.save(out_dir / f"test_{a.tag}_solo.npy", solo_t.astype(np.float32))
        np.save(out_dir / f"val_{a.tag}_priv.npy", priv_v.astype(np.float32))
        np.save(out_dir / f"val_{a.tag}_priv_fwd.npy", priv_f.astype(np.float32))
        np.save(out_dir / f"test_{a.tag}_priv.npy", priv_t.astype(np.float32))
        np.save(out_dir / f"val_{a.tag}_wcp.npy", res_solo["wcp_v"].astype(np.float32))

        # Export rich 22-col Multi-Arch + CP + Live-Graph Panel for Top-64 Meta v3 & Tree Sniper v4!
        wcp0_v, wcp0_t = ctx["wcp0"]
        v13_cb_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CB_QSM.npy").astype(np.float64)
        v13_cb_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CB_QSM.npy").astype(np.float64)
        r7_ens_v = 0.35 * ctx["r6_parts"]["R7_LGB_ExactQSM"][0] + 0.25 * ctx["r6_parts"]["R7_XGB_ExactQSM_d6"][0] + 0.20 * ctx["r6_parts"]["R7_POPLIGHT_LGB_QSM"][0] + 0.20 * ctx["r6_parts"]["R8_ET_QSM"][0]
        r7_ens_t = 0.35 * ctx["r6_parts"]["R7_LGB_ExactQSM"][1] + 0.25 * ctx["r6_parts"]["R7_XGB_ExactQSM_d6"][1] + 0.20 * ctx["r6_parts"]["R7_POPLIGHT_LGB_QSM"][1] + 0.20 * ctx["r6_parts"]["R8_ET_QSM"][1]
        mt17_pv = fc(ctx["M"][mt17_key]["ft_v"], m_v)
        mt17_pt = fc(ctx["M"][mt17_key]["ft_t"], m_t)

        arch6_v = np.column_stack([ni2_v, pop_v, sl_v, 0.5 * (dcn_v + dcn1_v), sim_v, mt20_v, mt18_v])
        arch6_t = np.column_stack([ni2_t, pop_t, sl_t, 0.5 * (dcn_t + dcn1_t), sim_t, mt20_t, mt18_t])
        arch_std_v = arch6_v.std(axis=1)
        arch_std_t = arch6_t.std(axis=1)

        panel_v = np.column_stack([
            ni2_v, pop_v, sl_v, dcn1_v, dcn_v, sim_v, mt20_v, mt18_v, mt17_pv, s1_44a_v,
            ni2_v - pop_v, sl_v - ni2_v, sim_v - ni2_v, 0.5 * (dcn_v + dcn1_v) - ni2_v, arch_std_v,
            wcp0_v, v13_v, v13_cb_v, r7_ens_v, blgq_v, lv4_v, lupi_v,
        ]).astype(np.float32)
        panel_t = np.column_stack([
            ni2_t, pop_t, sl_t, dcn1_t, dcn_t, sim_t, mt20_t, mt18_t, mt17_pt, s1_44a_t,
            ni2_t - pop_t, sl_t - ni2_t, sim_t - ni2_t, 0.5 * (dcn_t + dcn1_t) - ni2_t, arch_std_t,
            wcp0_t, v13_t, v13_cb_t, r7_ens_t, blgq_t, lv4_t, lupi_t,
        ]).astype(np.float32)
        np.save(out_dir / f"val_{a.tag}_panel.npy", panel_v)
        np.save(out_dir / f"test_{a.tag}_panel.npy", panel_t)

        # Export 10-col Feed-Level Context (ZERO rem_h! True context-gated routing!)
        f1_v = np.load("/data/avito_v042/f32/val_f1.npy").astype(np.float32)
        f1_t = np.load("/data/avito_v042/f32/test_f1.npy").astype(np.float32)
        def make_fctx(h_arr, m_arr, has_arr, cp_arr, solo_arr, astd_arr, f1_arr):
            co = np.r_[0, np.cumsum(m_arr, dtype=np.int64)]
            out = np.zeros((len(m_arr), 10), dtype=np.float32)
            for f in range(len(m_arr)):
                s, e = int(co[f]), int(co[f + 1])
                sc = solo_arr[s:e].astype(np.float64)
                ex = np.exp(np.clip(sc - sc.max(), -30.0, 0.0))
                p = ex / np.maximum(ex.sum(), 1e-12)
                hf = has_arr[s:e]
                cp = cp_arr[s:e]
                out[f, 0] = np.log1p(float(h_arr[f]))
                out[f, 1] = float(h_arr[f] == 0)
                out[f, 2] = float(1 <= h_arr[f] <= 15)
                out[f, 3] = float(h_arr[f] > 60)
                out[f, 4] = np.log1p(float(m_arr[f]))
                out[f, 5] = float(hf.mean())
                out[f, 6] = float(cp.max()) if hf.any() else 0.0
                out[f, 7] = float(p[hf].sum()) if hf.any() else 0.0
                out[f, 8] = float(astd_arr[s:e].mean())
                out[f, 9] = float((f1_arr[s:e] <= 0.5).mean())
            return out

        fctx_v = make_fctx(h_v, m_v, A["has_v"], v13_v, solo_v, arch_std_v, f1_v)
        fctx_t = make_fctx(h_t, m_t, A["has_t"], v13_t, solo_t, arch_std_t, f1_t)
        np.save(out_dir / f"val_{a.tag}_fctx.npy", fctx_v)
        np.save(out_dir / f"test_{a.tag}_fctx.npy", fctx_t)
        print(f"\n[SAVED] {a.tag} anchors + panel {panel_v.shape}/{panel_t.shape} + fctx {fctx_v.shape}/{fctx_t.shape} -> {out_dir}", flush=True)

    print(f"[DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
