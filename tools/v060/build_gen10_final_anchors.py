#!/usr/bin/env python3
"""Build & 11-Gate Audit the FINAL Gen-10 7-Architecture H-Gated Super-Anchors (Solo 35% pop + PrivShield 43% pop)
incorporating our brand-new FT_reg_GOLD4 (ni2_e60: 0.40267/Q=3.69916/Ql=3.69505, slate_e52: 0.39723)
+ MT20_tr + MT22_poplight_tabm8_tr + NI4_FTreg + NI1/3_FTreg + NI2_POP + DCN1_tr + SIM_E34 + R7_CLEAN3 + V13_BP2 + GoldS2+pos_coec8!

Exports:
  clean_anchors/{val,test}_gen10_final_solo.npy      (Stage-2 Super-Anchor, ~35% poplight)
  clean_anchors/val_gen10_final_solo_fwd.npy
  clean_anchors/{val,test}_gen10_final_priv.npy      (Private-Shield Super-Anchor, ~43% poplight)
  clean_anchors/val_gen10_final_priv_fwd.npy
  clean_anchors/val_gen10_final_wcp.npy
  clean_anchors/{val,test}_gen10_final_panel.npy     (26-col Multi-Arch + CP + Live-Graph + LUPI Panel)
  clean_anchors/{val,test}_gen10_final_fctx.npy      (10-col Feed-Level Context, ZERO rem_h!)
"""
from __future__ import annotations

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


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(ROOT / "artifacts/nn/val/h.npy").astype(np.int32)
    h_t = np.load(ROOT / "artifacts/nn/test/h.npy").astype(np.int32)
    _, _, late_v = val_splits(str(ROOT / "artifacts/nn"))
    late_row_mask = np.repeat(late_v, m_v)

    # 1. Evaluate TRUE REF_v053d BEFORE mutating A["XQv"]!
    ref = evaluate_config(ctx, "TRUE_REF_v053d", copy.deepcopy(V053D_CFG), verbose=False)
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    m1_t = np.load(SCRATCH / "clean_anchors/test_v060m1_final.npy").astype(np.float64)
    m1_nd = ndcg_by_group(y_v, m1_v, m_v, (None,))["ndcg"]
    m1_q = float(qsm_loss_np(m1_v, y_v, m_v, m_v > 0))
    m1_ql = float(qsm_loss_np(m1_v, y_v, m_v, late_v))
    m1_h1 = hit_at_1(y_v, m1_v, m_v, m_v > 0)
    print(f"[TRUE REF v053d ] ALL={ref['nd'].mean():.5f} FWD={ref['ndf'][late_v].mean():.5f} Q={qsm_loss_np(ref['vc'], y_v, m_v, m_v>0):.5f} Ql={qsm_loss_np(ref['vf'], y_v, m_v, late_v):.5f}", flush=True)
    print(f"[REF v060m1_fin ] ALL={m1_nd.mean():.5f} LA={m1_nd[late_v].mean():.5f} Q={m1_q:.5f} Ql={m1_ql:.5f} H1={m1_h1:.5f}", flush=True)

    # 2. Register ALL Gen-10 Models (using brand-new FT_reg_GOLD4 where completed!)
    def reg(k, tr_v, tr_t, ft_dir: Path):
        tv = fc(np.load(tr_v).astype(np.float64), m_v) if isinstance(tr_v, Path) else fc(tr_v.astype(np.float64), m_v)
        tt = fc(np.load(tr_t).astype(np.float64), m_t) if isinstance(tr_t, Path) else fc(tr_t.astype(np.float64), m_t)
        fv_raw = np.load(ft_dir / "val_ft_scores.npy").astype(np.float64)
        fw_raw = np.load(ft_dir / "val_fwd_scores.npy").astype(np.float64)
        fv = fc(fv_raw, m_v)
        fw = fc(np.where(late_row_mask, fw_raw, fv_raw), m_v)
        ft = fc(np.load(ft_dir / "test_ft_scores.npy").astype(np.float64), m_t)
        ctx["M"][k] = dict(tr_v=tv, tr_t=tt, ft_v=fv, fw_v=fw, ft_t=ft, ftr_v=fv, fwr_v=fw, ftr_t=ft)
        print(f"  [REG] {k:14s} <- {ft_dir.name}", flush=True)
        return fv, ft

    ni2_dir = SCRATCH / "outputs/ftreg_gold4_ni2_e60"
    assert (ni2_dir / "test_ft_scores.npy").exists(), "Missing ftreg_gold4_ni2_e60!"
    ni2_v, ni2_t = reg("NI2_E60", SCRATCH / "outputs/ni2_full_g4_e60/val_scores_qsm.npy", SCRATCH / "outputs/ni2_full_g4_e60/test_scores_qsm.npy", ni2_dir)

    sl_dir = SCRATCH / "outputs/ftreg_gold4_slate_e52"
    assert (sl_dir / "test_ft_scores.npy").exists(), "Missing ftreg_gold4_slate_e52!"
    sl_v, sl_t = reg("SLATE", SCRATCH / "outputs/slatepair_v2_g4_e52/val_scores_qsm.npy", SCRATCH / "outputs/slatepair_v2_g4_e52/test_scores_qsm.npy", sl_dir)

    pop_v, pop_t = reg("NI2_POP", SCRATCH / "outputs/gen9_ni2_poplight/val_scores_qsm.npy", SCRATCH / "outputs/gen9_ni2_poplight/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_base_ni2_poplight")

    dcn_gold = SCRATCH / "outputs/ftreg_gold4_dcn_w1"
    dcn_dir = dcn_gold if (dcn_gold / "test_ft_scores.npy").exists() else SCRATCH / "outputs/ftreg_live_dcn_v2_full_g16"
    dc_v, dc_t = reg("DCN_W1", SCRATCH / "outputs/dcn_v2_full_g16/val_scores_qsm.npy", SCRATCH / "outputs/dcn_v2_full_g16/test_scores_qsm.npy", dcn_dir)
    dc60_v, dc60_t = reg("DCN_E60", SCRATCH / "outputs/dcn_v2_g4_e60/val_scores_qsm.npy", SCRATCH / "outputs/dcn_v2_g4_e60/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_base_dcn_v2_g4_e60")
    si_v, si_t = reg("SIM_E34", SCRATCH / "outputs/sim_qsm_g4_e34/val_scores_qsm.npy", SCRATCH / "outputs/sim_qsm_g4_e34/test_scores_qsm.npy", SCRATCH / "outputs/ftreg_base_sim_qsm_g4_e34")
    m18 = ctx["M"]["MT18_edge_g16_pfdclean_s972"]
    mt18_v, mt18_t = reg("MT18_CLEAN", m18["tr_v"], m18["tr_t"], SCRATCH / "outputs/ftreg_live_mt18")

    # 3. Register R7_CLEAN3 + V13_CAVITY_BP2_ENS5
    r7d = SCRATCH / "outputs/r7_v060_orth"
    for nm in ("R7_LGB_ExactQSM", "R7_POPLIGHT_LGB_QSM", "R7_XGB_ExactQSM_d6"):
        vv = fc(np.load(r7d / f"val_{nm}.npy").astype(np.float64), m_v)
        tt = fc(np.load(r7d / f"test_{nm}.npy").astype(np.float64), m_t)
        sc = 1.0 / (vv.std() + 1e-8)
        ctx["r6_parts"][nm] = (vv * sc, tt * sc)
    wcp0_v, wcp0_t = ctx["wcp0"]
    hv = A["has_v"]
    v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    sc2 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
    ctx["v12_bp"] = (v13_v * sc2, v13_t * sc2)

    # 4. Append clean zero-lag GoldS2 + pos_coec8 to XQv/XQt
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

    # 5. Proven a=0.75 ALLGREEN 7-Arch Gen-10 weights (Solo ~35.2% poplight + PrivShield ~42.5% poplight!)
    w_allgreen_solo = {
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984": 0.12,
        "NI2_POP": 0.09,
        "MT8_poplight_pseudo_g2_s958": 0.11,
        "MT6_poplight_g2_s956": 0.04,
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.14,
        "NI4_full_luo_g16_next2_d320": 0.12,
        "NI2_E60": 0.12,
        "MT5_full_g16_knots_g2_s955": 0.08,
        "MT4_full_luo_knots_g2_s954": 0.03,
        "MT3_full_luo_pseudo_g2_s953": 0.02,
        "MT17_edge_luo_g16_clean_s971": 0.03,
        "MT18_CLEAN": 0.03,
        "NI1_full_g16_next": 0.02,
        "NI3_full_g16_next_deep": 0.02,
        "DCN1_full_g16_d256_tabm16_g6_s991": 0.01,
        "SLATE": 0.01,
        "SIM_E34": 0.01,
    }
    w_v53 = copy.deepcopy(V053D_CFG["w_mt"])
    alpha = 0.75
    w_solo = {}
    for k in set(w_allgreen_solo) | set(w_v53):
        v = alpha * w_allgreen_solo.get(k, 0.0) + (1.0 - alpha) * w_v53.get(k, 0.0)
        if v > 1e-6:
            w_solo[k] = v

    # PrivShield (42.5% true lag-proof poplight!)
    w_priv = copy.deepcopy(w_solo)
    # Shift +0.08 from full-view (NI4, NI2_E60, MT20, MT5) -> poplight (MT22 +0.035, NI2_POP +0.025, MT8 +0.020)
    w_priv["MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984"] = w_priv.get("MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984", 0.0) + 0.035
    w_priv["NI2_POP"] = w_priv.get("NI2_POP", 0.0) + 0.025
    w_priv["MT8_poplight_pseudo_g2_s958"] = w_priv.get("MT8_poplight_pseudo_g2_s958", 0.0) + 0.020
    w_priv["NI4_full_luo_g16_next2_d320"] -= 0.025
    w_priv["MT20_full_g16_v2_d256_3L_g6_s982"] -= 0.020
    w_priv["NI2_E60"] -= 0.015
    w_priv["MT5_full_g16_knots_g2_s955"] -= 0.020
    assert abs(sum(w_solo.values()) - 1.0) < 1e-9
    assert abs(sum(w_priv.values()) - 1.0) < 1e-9

    pop_keys = {"MT2_poplight_s952", "MT6_poplight_g2_s956", "MT8_poplight_pseudo_g2_s958", "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984", "NI2_POP"}
    print(f"[POPLIGHT SHARE] SOLO={100*sum(w_solo.get(k,0) for k in pop_keys):.2f}% | PRIV={100*sum(w_priv.get(k,0) for k in pop_keys):.2f}%", flush=True)

    ft_w_map = {
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.0,
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984": 0.0,
        "DCN1_full_g16_d256_tabm16_g6_s991": 0.0,
        "MT5_full_g16_knots_g2_s955": 0.30,
    }
    ft_reg_keys = ["NI1_full_g16_next", "NI3_full_g16_next_deep", "NI4_full_luo_g16_next2_d320"]

    def make_cfg(wm):
        c = copy.deepcopy(V053D_CFG)
        c["w_mt"] = wm
        c["ft_w_map"] = ft_w_map
        c["ft_reg_keys"] = ft_reg_keys
        c["r6_weights"] = {"R7_LGB_ExactQSM": 0.45, "R7_XGB_ExactQSM_d6": 0.30, "R7_POPLIGHT_LGB_QSM": 0.25}
        c["w_r6"] = 0.22
        c["cp_weights"] = {"wcp0": 0.65, "v12_bp": 0.35}
        c["s2_regs"] = (35000.0, 50000.0)
        c["s2_seeds"] = (42, 77, 137)  # 3-seed bagged Stage-2 QSM ridge!
        return c

    res_solo = evaluate_config(ctx, "GEN10_FINAL_SOLO", make_cfg(w_solo), verbose=False)
    res_priv = evaluate_config(ctx, "GEN10_FINAL_PRIV", make_cfg(w_priv), verbose=False)

    # 6. Structural H-Gating (H==0 -> SLATE_GOLD4 + DCN + SIM + s1_44a; H1-15 -> MT20_tr + SIM)!
    s1_44a_v = fc(A["s1_44a_v"], m_v); s1_44a_t = fc(A["s1_44a_t"], m_t)
    m20_v, m20_t = fc(ctx["M"]["MT20_full_g16_v2_d256_3L_g6_s982"]["tr_v"], m_v), fc(ctx["M"]["MT20_full_g16_v2_d256_3L_g6_s982"]["tr_t"], m_t)
    mh0_v = np.repeat((h_v == 0).astype(np.float64), m_v); mh0_t = np.repeat((h_t == 0).astype(np.float64), m_t)
    mh1_v = np.repeat(((h_v >= 1) & (h_v <= 15)).astype(np.float64), m_v); mh1_t = np.repeat(((h_t >= 1) & (h_t <= 15)).astype(np.float64), m_t)
    hg_v = fc(0.32 * mh0_v * (0.50 * sl_v + 0.25 * dc_v + 0.15 * si_v + 0.10 * s1_44a_v - ni2_v) + 0.10 * mh1_v * (0.65 * m20_v + 0.35 * si_v - ni2_v), m_v)
    hg_t = fc(0.32 * mh0_t * (0.50 * sl_t + 0.25 * dc_t + 0.15 * si_t + 0.10 * s1_44a_t - ni2_t) + 0.10 * mh1_t * (0.65 * m20_t + 0.35 * si_t - ni2_t), m_t)

    solo_v = fc(res_solo["vc"] + hg_v, m_v)
    solo_f = fc(res_solo["vf"] + hg_v, m_v)
    solo_t = fc(res_solo["tc"] + hg_t, m_t)
    priv_v = fc(res_priv["vc"] + hg_v, m_v)
    priv_f = fc(res_priv["vf"] + hg_v, m_v)
    priv_t = fc(res_priv["tc"] + hg_t, m_t)

    wp, wr = ctx["W"]["pub"], ctx["W"]["priv"]
    for tag, vc, vf, tc, wcp_v in [
        ("GEN10_FINAL_SOLO (35% pop)", solo_v, solo_f, solo_t, res_solo["wcp_v"]),
        ("GEN10_FINAL_PRIV (43% pop)", priv_v, priv_f, priv_t, res_priv["wcp_v"]),
    ]:
        nd = ndcg_by_group(y_v, vc, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, vf, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(vc, y_v, m_v, m_v > 0))
        ql = float(qsm_loss_np(vf, y_v, m_v, late_v))
        h1c = hit_at_1(y_v, vc, m_v, m_v > 0)
        da53, _ = paired(nd - ref["nd"], cluster=cl)
        dam1, sem1 = paired(nd - m1_nd, cluster=cl)
        dpub = float((wp / wp.sum() * (nd - m1_nd)).sum())
        dprv = float((wr / wr.sum() * (nd - m1_nd)).sum())
        dfwd53 = float((ndf[late_v] - ref["ndf"][late_v]).mean())
        fl = audit_top1_flips_pub(tc, m1_t, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], vc - wcp_v, wcp_v, ref["vc"] - ref["wcp_v"], ref["wcp_v"])
        par = 100.0 * float(tc.std()) / max(float(vc.std()), 1e-8)
        print(
            f"  {tag:28s} | ALL={nd.mean():.5f} (vs53:{da53:+.5f}|vsM1:{dam1:+.5f}±{sem1:.5f}) "
            f"PUBm1={dpub:+.5f} PRVm1={dprv:+.5f} FWD53={dfwd53:+.5f} "
            f"| dQm1={q-m1_q:+.5f} dQlm1={ql-m1_ql:+.5f} dH1m1={h1c-m1_h1:+.5f} "
            f"| pD3={p3['priv_d3_dNDCG']:+.5f} | df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}% par={par:.1f}%",
            flush=True,
        )

    # 7. Save Anchors + 26-col Multi-Arch Panel + 10-col Feed Context!
    out_dir = SCRATCH / "clean_anchors"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "val_gen10_final_solo.npy", solo_v.astype(np.float32))
    np.save(out_dir / "val_gen10_final_solo_fwd.npy", solo_f.astype(np.float32))
    np.save(out_dir / "test_gen10_final_solo.npy", solo_t.astype(np.float32))
    np.save(out_dir / "val_gen10_final_priv.npy", priv_v.astype(np.float32))
    np.save(out_dir / "val_gen10_final_priv_fwd.npy", priv_f.astype(np.float32))
    np.save(out_dir / "test_gen10_final_priv.npy", priv_t.astype(np.float32))
    np.save(out_dir / "val_gen10_final_wcp.npy", res_solo["wcp_v"].astype(np.float32))

    # Rich 26-col Multi-Arch + CP + Live-Graph + LUPI Panel
    mt22_v = fc(ctx["M"]["MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984"]["tr_v"], m_v)
    mt22_t = fc(ctx["M"]["MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984"]["tr_t"], m_t)
    ni4_v = fc(ctx["M"]["NI4_full_luo_g16_next2_d320"]["ftr_v"], m_v)
    ni4_t = fc(ctx["M"]["NI4_full_luo_g16_next2_d320"]["ftr_t"], m_t)
    ni1_v = fc(ctx["M"]["NI1_full_g16_next"]["ftr_v"], m_v)
    ni1_t = fc(ctx["M"]["NI1_full_g16_next"]["ftr_t"], m_t)
    dcn1_v = fc(ctx["M"]["DCN1_full_g16_d256_tabm16_g6_s991"]["tr_v"], m_v)
    dcn1_t = fc(ctx["M"]["DCN1_full_g16_d256_tabm16_g6_s991"]["tr_t"], m_t)
    mt5_v = fc(ctx["M"]["MT5_full_g16_knots_g2_s955"]["tr_v"], m_v)
    mt5_t = fc(ctx["M"]["MT5_full_g16_knots_g2_s955"]["tr_t"], m_t)
    v13_cb_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CB_QSM.npy").astype(np.float64)
    v13_cb_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CB_QSM.npy").astype(np.float64)
    r7_ens_v = 0.45 * ctx["r6_parts"]["R7_LGB_ExactQSM"][0] + 0.30 * ctx["r6_parts"]["R7_XGB_ExactQSM_d6"][0] + 0.25 * ctx["r6_parts"]["R7_POPLIGHT_LGB_QSM"][0]
    r7_ens_t = 0.45 * ctx["r6_parts"]["R7_LGB_ExactQSM"][1] + 0.30 * ctx["r6_parts"]["R7_XGB_ExactQSM_d6"][1] + 0.25 * ctx["r6_parts"]["R7_POPLIGHT_LGB_QSM"][1]
    md = SCRATCH / "outputs/blg_v060/models"
    blgq_v = np.where(~A["has_v"], fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blgq_t = np.where(~A["has_t"], fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)
    lv4_v = np.where(~A["has_v"], fc(np.load(md / "val_LIVE4_LGB_QSM.npy").astype(np.float64), m_v), 0.0)
    lv4_t = np.where(~A["has_t"], fc(np.load(md / "test_LIVE4_LGB_QSM.npy").astype(np.float64), m_t), 0.0)
    lupi_v = fc(0.35 * fc(np.load(SCRATCH / "outputs/lupi3_ni2_full_g4_e60/val_dz.npy").astype(np.float64), m_v)
                + 0.30 * fc(np.load(SCRATCH / "outputs/lupi_mt18/val_dz.npy").astype(np.float64), m_v)
                + 0.20 * fc(np.load(SCRATCH / "outputs/lupi3_slatepair_v2_g4_e52/val_dz.npy").astype(np.float64), m_v)
                + 0.15 * fc(np.load(SCRATCH / "outputs/lupi3_ni2_poplight/val_dz.npy").astype(np.float64), m_v), m_v)
    lupi_t = fc(0.35 * fc(np.load(SCRATCH / "outputs/lupi3_ni2_full_g4_e60/test_dz.npy").astype(np.float64), m_t)
                + 0.30 * fc(np.load(SCRATCH / "outputs/lupi_mt18/test_dz.npy").astype(np.float64), m_t)
                + 0.20 * fc(np.load(SCRATCH / "outputs/lupi3_slatepair_v2_g4_e52/test_dz.npy").astype(np.float64), m_t)
                + 0.15 * fc(np.load(SCRATCH / "outputs/lupi3_ni2_poplight/test_dz.npy").astype(np.float64), m_t), m_t)

    arch7_v = np.column_stack([ni2_v, ni4_v, m20_v, mt22_v, pop_v, sl_v, dcn1_v, si_v, mt5_v])
    arch7_t = np.column_stack([ni2_t, ni4_t, m20_t, mt22_t, pop_t, sl_t, dcn1_t, si_t, mt5_t])
    astd_v, astd_t = arch7_v.std(axis=1), arch7_t.std(axis=1)

    panel_v = np.column_stack([
        ni2_v, ni4_v, ni1_v, m20_v, mt22_v, pop_v, sl_v, dcn1_v, dc_v, dc60_v, si_v, mt5_v, mt18_v, s1_44a_v,
        ni2_v - pop_v, m20_v - mt22_v, sl_v - ni2_v, si_v - ni2_v, astd_v,
        wcp0_v, v13_v, v13_cb_v, r7_ens_v, blgq_v, lv4_v, lupi_v,
    ]).astype(np.float32)
    panel_t = np.column_stack([
        ni2_t, ni4_t, ni1_t, m20_t, mt22_t, pop_t, sl_t, dcn1_t, dc_t, dc60_t, si_t, mt5_t, mt18_t, s1_44a_t,
        ni2_t - pop_t, m20_t - mt22_t, sl_t - ni2_t, si_t - ni2_t, astd_t,
        wcp0_t, v13_t, v13_cb_t, r7_ens_t, blgq_t, lv4_t, lupi_t,
    ]).astype(np.float32)
    np.save(out_dir / "val_gen10_final_panel.npy", panel_v)
    np.save(out_dir / "test_gen10_final_panel.npy", panel_t)

    # 10-col Feed-Level Context (ZERO rem_h!)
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
            hf = has_arr[s:e]; cp = cp_arr[s:e]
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

    fctx_v = make_fctx(h_v, m_v, A["has_v"], v13_v, solo_v, astd_v, f1_v)
    fctx_t = make_fctx(h_t, m_t, A["has_t"], v13_t, solo_t, astd_t, f1_t)
    np.save(out_dir / "val_gen10_final_fctx.npy", fctx_v)
    np.save(out_dir / "test_gen10_final_fctx.npy", fctx_t)
    print(f"\n[SAVED ALL GEN-10 FINAL ASSETS] solo+priv anchors, panel={panel_v.shape}/{panel_t.shape}, fctx={fctx_v.shape}/{fctx_t.shape} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
