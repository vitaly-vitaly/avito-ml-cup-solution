#!/usr/bin/env python3
"""Quick 11-gate audit of:
  1. Existing LG2_ENS4 & SLG_v5 (never tested in v060m1!)
  2. Mid-run pre-cooldown Gen-9 NextItem-v2 (step 12k) & Gen-9 DCNTabM-v2 (step 16k)!
Against both exact v053d AND exact v060m1 (0.40346 Public LB).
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


def show_row(tag: str, vc: np.ndarray, vf: np.ndarray, tc: np.ndarray, ref: dict, ctx: dict, non_cp_v: np.ndarray, wcp_v: np.ndarray):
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
    wp, wr = ctx["W"]["pub"], ctx["W"]["priv"]
    d_pub = float((wp / wp.sum() * (nd - ref["nd"])).sum())
    d_prv = float((wr / wr.sum() * (nd - ref["nd"])).sum())
    d_fwd = float((ndf[late_v] - ref["ndf"][late_v]).mean())
    fl = audit_top1_flips_pub(tc, ref["tc"], m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], non_cp_v, wcp_v, ref["vc"] - ref["wcp_v"], ref["wcp_v"])
    print(
        f"  {tag:36s} | ALL={nd.mean():.5f}({da:+.5f}±{se:.5f}) PUB={d_pub:+.5f} PRV={d_prv:+.5f} FWD={d_fwd:+.5f} "
        f"| dQ={q-ref['q']:+.5f} dQl={ql-ref['ql']:+.5f} dH1={h1_c-h1_r:+.5f} | pD3={p3['priv_d3_dNDCG']:+.5f} "
        f"| df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%",
        flush=True,
    )


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
    ref = evaluate_config(ctx, "REF_v053d", copy.deepcopy(V053D_CFG), verbose=False)
    print(f"[REF v053d] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f}", flush=True)

    # 1. Load LG2_ENS4 and SLG_v5 into ctx["live"]
    print("\n=== [1] LG2_ENS4 & SLG_v5 AUDIT ON EXACT v053d ===", flush=True)
    for k, vp, tp in [
        ("LG2_ENS4", "/data/avito_v049_cpu/live_graph_v2/models/val_LG2_ENS4.npy", "/data/avito_v049_cpu/live_graph_v2/models/test_LG2_ENS4.npy"),
        ("LG2_XGB_d6", "/data/avito_v049_cpu/live_graph_v2/models/val_LG2_XGB_d6.npy", "/data/avito_v049_cpu/live_graph_v2/models/test_LG2_XGB_d6.npy"),
        ("LG2_CB_QSM", "/data/avito_v049_cpu/live_graph_v2/models/val_LG2_CB_QSM_d6.npy", "/data/avito_v049_cpu/live_graph_v2/models/test_LG2_CB_QSM_d6.npy"),
        ("SLG_v5", "/data/avito_v049_cpu/semantic_live/models_v5_all3/val_SLG_ENS.npy", "/data/avito_v049_cpu/semantic_live/models_v5_all3/test_SLG_ENS.npy"),
        ("SLG_v5_CB", "/data/avito_v049_cpu/semantic_live/models_v5_all3/val_SLG_CB_QSM_d6.npy", "/data/avito_v049_cpu/semantic_live/models_v5_all3/test_SLG_CB_QSM_d6.npy"),
    ]:
        vv = fc(np.load(vp).astype(np.float64), m_v)
        tt = fc(np.load(tp).astype(np.float64), m_t)
        ctx["live"][k] = (vv, tt)
        # Check correlation with LG_ENS3 and SLG_all
        lg_v, _ = ctx["live"]["LG_ENS3"]
        slg_v, _ = ctx["live"]["SLG_all"]
        print(f"  [{k:12s}] std v/t={vv.std():.4f}/{tt.std():.4f} | corr(LG_ENS3)={np.corrcoef(vv, lg_v)[0,1]:.4f} corr(SLG_all)={np.corrcoef(vv, slg_v)[0,1]:.4f}", flush=True)

    for tag, lw in [
        ("v053d: LG2_ENS4(0.45)+SLG_all(0.35)", {"LG2_ENS4": 0.45, "SLG_all": 0.35}),
        ("v053d: LG1(0.25)+LG2(0.25)+SLG(0.35)", {"LG_ENS3": 0.25, "LG2_ENS4": 0.25, "SLG_all": 0.35}),
        ("v053d: LG1(0.45)+SLG_v5(0.35)", {"LG_ENS3": 0.45, "SLG_v5": 0.35}),
        ("v053d: LG1(0.45)+SLG(0.20)+SLGv5(0.20)", {"LG_ENS3": 0.45, "SLG_all": 0.20, "SLG_v5": 0.20}),
        ("v053d: LG1(0.25)+LG2(0.25)+SLG(0.20)+v5(0.20)", {"LG_ENS3": 0.25, "LG2_ENS4": 0.25, "SLG_all": 0.20, "SLG_v5": 0.20}),
        ("v053d: LG2(0.45)+SLG_v5(0.35)", {"LG2_ENS4": 0.45, "SLG_v5": 0.35}),
    ]:
        cfg = copy.deepcopy(V053D_CFG)
        cfg["live_weights"] = lw
        r = evaluate_config(ctx, tag, cfg, verbose=False)
        show_row(tag, r["vc"], r["vf"], r["tc"], ref, ctx, r["vc"] - r["wcp_v"], r["wcp_v"])

    # 2. Preview Mid-Run Gen-9 NextItem-v2 (step 12k) & Gen-9 DCNTabM-v2 (step 16k)
    print("\n=== [2] PRE-COOLDOWN MID-RUN GEN-9 STAGE-1 PREVIEW ===", flush=True)
    _, _, late_v = val_splits("artifacts/nn")
    cands = [
        ("Gen9_NI2_mid_qsm", SCRATCH / "outputs/gen9_ni2_full_g16_mid/val_scores_qsm.npy", SCRATCH / "outputs/gen9_ni2_full_g16_mid/test_scores_qsm.npy"),
        ("Gen9_NI2_mid_best", SCRATCH / "outputs/gen9_ni2_full_g16_mid/val_scores_best.npy", SCRATCH / "outputs/gen9_ni2_full_g16_mid/test_scores_best.npy"),
        ("Gen9_DCN_mid_qsm", SCRATCH / "outputs/dcn_v2_full_g16_mid/val_scores_qsm.npy", SCRATCH / "outputs/dcn_v2_full_g16_mid/test_scores_qsm.npy"),
        ("Gen9_DCN_mid_best", SCRATCH / "outputs/dcn_v2_full_g16_mid/val_scores.npy", SCRATCH / "outputs/dcn_v2_full_g16_mid/test_scores.npy"),
    ]
    # Check standalone NDCG, QSM, LATE, and corr with existing Stage-1 anchors
    mt18_v = ctx["M"]["MT18"]["tr_v"]
    ni4_v = ctx["M"]["NI4"]["tr_v"]
    dcn_old_v = ctx["M"]["DCN2"]["tr_v"] if "DCN2" in ctx["M"] else mt18_v
    print(f"  Existing Stage-1 anchors: keys={sorted(ctx['M'].keys())}", flush=True)
    for k_old in ("MT18", "NI4", "NI3", "MT15", "MT16"):
        if k_old in ctx["M"]:
            ov = ctx["M"][k_old]["tr_v"]
            nd_o = ndcg_by_group(y_v, ov, m_v, (None,))["ndcg"]
            qo = float(qsm_loss_np(ov, y_v, m_v, m_v > 0))
            print(f"  [OLD {k_old:8s}] standalone ALL={nd_o.mean():.5f} LATE={nd_o[late_v].mean():.5f} QSM={qo:.5f}", flush=True)

    for nm, vp, tp in cands:
        vv = fc(np.load(vp).astype(np.float64), m_v)
        tt = fc(np.load(tp).astype(np.float64), m_t)
        nd = ndcg_by_group(y_v, vv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(vv, y_v, m_v, m_v > 0))
        ql = float(qsm_loss_np(vv, y_v, m_v, late_v))
        c_mt18 = np.corrcoef(vv, mt18_v)[0, 1]
        c_ni4 = np.corrcoef(vv, ni4_v)[0, 1]
        print(f"  [{nm:18s}] ALL={nd.mean():.5f} LATE={nd[late_v].mean():.5f} Q={q:.5f} Ql={ql:.5f} | corr(MT18)={c_mt18:.4f} corr(NI4)={c_ni4:.4f} | sd v/t={vv.std():.3f}/{tt.std():.3f}", flush=True)
        ctx["M"][nm] = dict(tr_v=vv, tr_t=tt, ft_v=vv, fw_v=vv, ft_t=tt, ftr_v=vv, fwr_v=vv, ftr_t=tt)

    # Check Stage-1 blend gain BEFORE even finishing WSD cooldown!
    # Add Gen9_NI2_mid_qsm and Gen9_DCN_mid_qsm into v053d Stage-1 blend!
    print("\n=== [3] ADDING PRE-COOLDOWN GEN-9 INTO EXACT v053d STAGE-1 ===", flush=True)
    orig_tr = copy.deepcopy(V053D_CFG["tr_w"])
    print(f"  v053d tr_w={orig_tr}", flush=True)
    for tag, extra in [
        ("+0.12 Gen9_NI2_mid_qsm", {"Gen9_NI2_mid_qsm": 0.12}),
        ("+0.12 Gen9_DCN_mid_qsm", {"Gen9_DCN_mid_qsm": 0.12}),
        ("+0.10 NI2_mid +0.10 DCN_mid", {"Gen9_NI2_mid_qsm": 0.10, "Gen9_DCN_mid_qsm": 0.10}),
        ("+0.15 NI2_mid +0.15 DCN_mid", {"Gen9_NI2_mid_qsm": 0.15, "Gen9_DCN_mid_qsm": 0.15}),
    ]:
        cfg = copy.deepcopy(V053D_CFG)
        add_sum = sum(extra.values())
        scale = 1.0 - add_sum
        cfg["tr_w"] = {k: v * scale for k, v in orig_tr.items()}
        cfg["tr_w"].update(extra)
        r = evaluate_config(ctx, tag, cfg, verbose=False)
        show_row(tag, r["vc"], r["vf"], r["tc"], ref, ctx, r["vc"] - r["wcp_v"], r["wcp_v"])

    # Also test LG2_ENS4 & SLG_v5 directly on top of v060m1!
    print("\n=== [4] LG2_ENS4 & SLG_v5 + PRE-COOLDOWN GEN-9 ON TOP OF v060m1 (0.40346 LB) ===", flush=True)
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    m1_t = np.load(SCRATCH / "clean_anchors/test_v060m1_final.npy").astype(np.float64)
    nd_m1 = ndcg_by_group(y_v, m1_v, m_v, (None,))["ndcg"]
    q_m1 = float(qsm_loss_np(m1_v, y_v, m_v, m_v > 0))
    ql_m1 = float(qsm_loss_np(m1_v, y_v, m_v, late_v))
    print(f"  [v060m1 anchor] ALL={nd_m1.mean():.5f} (+{nd_m1.mean()-ref['all']:.5f}) Q={q_m1:.5f} Ql={ql_m1:.5f}", flush=True)
    # Test pure additive residual check of LG2 - LG_ENS3, SLG_v5 - SLG_all, and Gen9_NI2/DCN on v060m1!
    lg1_v, lg1_t = ctx["live"]["LG_ENS3"]
    lg2_v, lg2_t = ctx["live"]["LG2_ENS4"]
    slg1_v, slg1_t = ctx["live"]["SLG_all"]
    slg5_v, slg5_t = ctx["live"]["SLG_v5"]
    ni2_v, ni2_t = ctx["M"]["Gen9_NI2_mid_qsm"]["tr_v"], ctx["M"]["Gen9_NI2_mid_qsm"]["tr_t"]
    dcn_v, dcn_t = ctx["M"]["Gen9_DCN_mid_qsm"]["tr_v"], ctx["M"]["Gen9_DCN_mid_qsm"]["tr_t"]
    for nm, dv, dt in [
        ("v060m1 + 0.25*(LG2-LG1)", 0.25 * (lg2_v - lg1_v), 0.25 * (lg2_t - lg1_t)),
        ("v060m1 + 0.45*(LG2-LG1)", 0.45 * (lg2_v - lg1_v), 0.45 * (lg2_t - lg1_t)),
        ("v060m1 + 0.20*(SLGv5-SLG)", 0.20 * (slg5_v - slg1_v), 0.20 * (slg5_t - slg1_t)),
        ("v060m1 + 0.35*(SLGv5-SLG)", 0.35 * (slg5_v - slg1_v), 0.35 * (slg5_t - slg1_t)),
        ("v060m1 + 0.15*Gen9_NI2_mid", 0.15 * (ni2_v - mt18_v), 0.15 * (ni2_t - ctx["M"]["MT18"]["tr_t"])),
        ("v060m1 + 0.15*Gen9_DCN_mid", 0.15 * (dcn_v - mt18_v), 0.15 * (dcn_t - ctx["M"]["MT18"]["tr_t"])),
        ("v060m1 + 0.15*(NI2+DCN)_mid", 0.15 * (0.5 * ni2_v + 0.5 * dcn_v - mt18_v), 0.15 * (0.5 * ni2_t + 0.5 * dcn_t - ctx["M"]["MT18"]["tr_t"])),
    ]:
        cv = m1_v + dv
        ct = m1_t + dt
        nd = ndcg_by_group(y_v, cv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(cv, y_v, m_v, m_v > 0))
        ql = float(qsm_loss_np(cv, y_v, m_v, late_v))
        da, se = paired(nd - nd_m1, cluster=B["cl"])
        wp, wr = ctx["W"]["pub"], ctx["W"]["priv"]
        dp = float((wp / wp.sum() * (nd - nd_m1)).sum())
        dr = float((wr / wr.sum() * (nd - nd_m1)).sum())
        fl = audit_top1_flips_pub(ct, m1_t, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        print(f"  {nm:30s} | vs m1: dALL={da:+.5f}±{se:.5f} PUB={dp:+.5f} PRV={dr:+.5f} | dQ={q-q_m1:+.5f} dQl={ql-ql_m1:+.5f} | df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f}", flush=True)

    print(f"\nDone in {time.time()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
