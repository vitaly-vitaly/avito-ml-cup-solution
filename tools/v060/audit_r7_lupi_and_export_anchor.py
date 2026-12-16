#!/usr/bin/env python3
"""6-Gate Milestone-1 Audit of R7_v060_ORTH + LUPI v2 (MT18) + Gold68 Stage-2 + top32_pretrain_533k!

Runs strict 6-gate audit against bit-exact v053d:
  - R7 individual models (LGB_ExactQSM, POPLIGHT_LGB_QSM, XGB_ExactQSM_d6, CB_QSM_d7) & R7_v060_ENS
  - Swapping/blending R6_ORTH -> R7_v060_ENS inside exact v053d
  - Adding LUPI v2 (MT18) dz + Clean Stage-2 Gold68 QSM (adds behav_ind6, cat_horizon6, new7 f4/f5/fatigue, ind_ex10, found5, sem_markov, ui_ind6, fdecomp6, markov4)
  - Adding 533k-pretrained top32_pretrain_533k
  - Exports clean zero-val-reranker-overfit Milestone-1 Anchor `clean_anchors/{val,test}_A_v060_r7_lupi18.npy`!
"""
from __future__ import annotations

import argparse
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


def show_score(tag: str, vc: np.ndarray, tc: np.ndarray, ref: dict, ctx: dict, non_cp_v=None, wcp_v=None):
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    _, _, late_v = val_splits("artifacts/nn")
    nd = ndcg_by_group(y_v, vc, m_v, (None,))["ndcg"]
    q = float(qsm_loss_np(vc, y_v, m_v, m_v > 0))
    ql = float(qsm_loss_np(vc, y_v, m_v, late_v))
    h1_r = hit_at_1(y_v, ref["vc"], m_v, m_v > 0)
    h1_c = hit_at_1(y_v, vc, m_v, m_v > 0)
    da, se = paired(nd - ref["nd"], cluster=cl)
    wp, wr = ctx["W"]["pub"], ctx["W"]["priv"]
    d_pub = float((wp / wp.sum() * (nd - ref["nd"])).sum())
    d_prv = float((wr / wr.sum() * (nd - ref["nd"])).sum())
    d_late = float((nd[late_v] - ref["nd"][late_v]).mean())
    fl = audit_top1_flips_pub(tc, ref["tc"], m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    p3_s = ""
    if non_cp_v is not None and wcp_v is not None:
        p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], non_cp_v, wcp_v, ref["vc"] - ref["wcp_v"], ref["wcp_v"])
        p3_s = f" | pD3={p3['priv_d3_dNDCG']:+.5f}"
    print(
        f"  {tag:36s} | ALL={nd.mean():.5f}({da:+.5f}±{se:.5f}) PUB={d_pub:+.5f} PRV={d_prv:+.5f} LATE={d_late:+.5f} "
        f"| dQ={q-ref['q']:+.5f} dQl={ql-ref['ql']:+.5f} dH1={h1_c-h1_r:+.5f}{p3_s} "
        f"| df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    ctx = load_all_assets()
    A = ctx["A"]
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]

    ref = evaluate_config(ctx, "REF_v053d_exact", copy.deepcopy(V053D_CFG), verbose=False)
    print(f"[REF v053d] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f}", flush=True)

    # 1. Load R7_v060_ORTH models directly into ctx["r6_parts"]!
    r7d = SCRATCH / "outputs/r7_v060_orth"
    orig_r6_keys = list(ctx["r6_parts"].keys())
    r6_v_orig = np.mean([v for v, _ in ctx["r6_parts"].values()], axis=0)
    r6_sd = float(r6_v_orig.std())
    print(f"  [orig R6 keys] {orig_r6_keys} (mean std={r6_sd:.4f})", flush=True)

    r7_keys = []
    for nm in ("R7_LGB_ExactQSM", "R7_POPLIGHT_LGB_QSM", "R7_XGB_ExactQSM_d6", "R7_CB_QSM_d7"):
        vp, tp = r7d / f"val_{nm}.npy", r7d / f"test_{nm}.npy"
        if vp.exists() and tp.exists():
            vv = fc(np.load(vp).astype(np.float64), m_v)
            tt = fc(np.load(tp).astype(np.float64), m_t)
            sc = 1.0 / (float(vv.std()) + 1e-8)
            ctx["r6_parts"][nm] = (vv * sc, tt * sc)
            corr6 = float(np.corrcoef(vv, r6_v_orig)[0, 1])
            print(f"  [loaded {nm:20s}] raw_sd={vv.std():.4f} corr(R6)={corr6:.4f} par_t={tt.std()/vv.std()*100:.1f}%", flush=True)
            r7_keys.append(nm)

    w_r6_orig = {k: 1.0 / len(orig_r6_keys) for k in orig_r6_keys}
    w_r7_bal = {"R7_LGB_ExactQSM": 0.28, "R7_POPLIGHT_LGB_QSM": 0.24, "R7_XGB_ExactQSM_d6": 0.22, "R7_CB_QSM_d7": 0.26}
    w_mix_50 = {**{k: 0.50 * v for k, v in w_r6_orig.items()}, **{k: 0.50 * v for k, v in w_r7_bal.items()}}
    w_mix_70 = {**{k: 0.30 * v for k, v in w_r6_orig.items()}, **{k: 0.70 * v for k, v in w_r7_bal.items()}}

    print("\n=== [1] ADD R6_ORTH / R7_v060 TO EXACT v053d (v053d has w_r6=0.0! Full Stage-2 Refit!) ===", flush=True)
    for tag, rw, wr6 in [
        ("add_R6_orig_w0.18", w_r6_orig, 0.18),
        ("add_R7_LGB_w0.18", {"R7_LGB_ExactQSM": 1.0}, 0.18),
        ("add_R7_POPLIGHT_w0.18", {"R7_POPLIGHT_LGB_QSM": 1.0}, 0.18),
        ("add_R7_XGB_w0.18", {"R7_XGB_ExactQSM_d6": 1.0}, 0.18),
        ("add_R7_CB_d7_w0.18", {"R7_CB_QSM_d7": 1.0}, 0.18),
        ("add_R7_BAL4_w0.18", w_r7_bal, 0.18),
        ("add_R7_BAL4_w0.26", w_r7_bal, 0.26),
        ("add_R7_LGB+POP_w0.22", {"R7_LGB_ExactQSM": 0.55, "R7_POPLIGHT_LGB_QSM": 0.45}, 0.22),
        ("add_50R6_50R7_w0.22", w_mix_50, 0.22),
        ("add_30R6_70R7_w0.22", w_mix_70, 0.22),
    ]:
        cfg = copy.deepcopy(V053D_CFG)
        cfg["r6_weights"] = rw
        cfg["w_r6"] = wr6
        cfg["s2_seeds"] = (42,)
        res = evaluate_config(ctx, tag, cfg, verbose=False)
        show_score(tag, res["vc"], res["tc"], ref, ctx, res["vc"] - res["wcp_v"], res["wcp_v"])

    # 2. Compounding: Exact 5-seed Stage-2 with R7_v060 + Clean GoldS2 + LUPI v2 (MT18) + top32_pretrain_533k!
    print("\n=== [2] COMPOUNDING (5-SEED BAGGED STAGE-2): R7_v060 + CLEAN GOLD74 S2 + LUPI v2 (MT18) + p533k ===", flush=True)
    cfg_r7 = copy.deepcopy(V053D_CFG)
    cfg_r7["r6_weights"] = {"R7_LGB_ExactQSM": 0.40, "R7_POPLIGHT_LGB_QSM": 0.30, "R7_XGB_ExactQSM_d6": 0.15, "R7_CB_QSM_d7": 0.15}
    cfg_r7["w_r6"] = 0.20
    res_r7 = evaluate_config(ctx, "M1_R7", cfg_r7, verbose=False)
    show_score("Step1: v053d + R7_v060 (w=0.20)", res_r7["vc"], res_r7["tc"], ref, ctx, res_r7["vc"] - res_r7["wcp_v"], res_r7["wcp_v"])

    # Add clean Stage-2 Gold74 packs to A["XQv"], A["XQt"]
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
    ]
    ex_v, ex_t = [], []
    for vp, tp, cols in pack_specs:
        if vp.exists() and tp.exists():
            av, at = np.load(vp).astype(np.float32), np.load(tp).astype(np.float32)
            if cols is not None:
                av, at = av[:, cols], at[:, cols]
            ex_v.append(feed_z(av, m_v)); ex_t.append(feed_z(at, m_t))
    Xv_orig, Xt_orig = A["XQv"], A["XQt"]
    A["XQv"] = np.hstack([Xv_orig] + ex_v).astype(np.float32)
    A["XQt"] = np.hstack([Xt_orig] + ex_t).astype(np.float32)
    print(f"  [GoldStage2] XQv={A['XQv'].shape} (added {A['XQv'].shape[1]-Xv_orig.shape[1]} clean v060 cols!)", flush=True)
    cfg_g2 = copy.deepcopy(cfg_r7)
    cfg_g2["s2_regs"] = (35000.0, 50000.0)
    res_g2 = evaluate_config(ctx, "M1_R6R7_GoldS2", cfg_g2, verbose=False)
    show_score("Step2: + Clean GoldS2 (35k/50k)", res_g2["vc"], res_g2["tc"], ref, ctx, res_g2["vc"] - res_g2["wcp_v"], res_g2["wcp_v"])
    print(f"    [FWD check] Step2 FWD={res_g2['fwd']:.5f} (dFWD={res_g2['fwd']-ref['fwd']:+.5f}) s2p={res_g2['s2p']:.1f}%", flush=True)

    # Add LUPI v2 (MT18) dz
    lupi_dz_v = fc(np.load(SCRATCH / "outputs/lupi_mt18/val_dz.npy").astype(np.float64), m_v)
    lupi_dz_t = fc(np.load(SCRATCH / "outputs/lupi_mt18/test_dz.npy").astype(np.float64), m_t)
    for wl in (0.30, 0.40):
        vc_l = res_g2["vc"] + wl * lupi_dz_v
        tc_l = res_g2["tc"] + wl * lupi_dz_t
        show_score(f"Step3: + {wl:.2f}*LUPI_MT18_dz", vc_l, tc_l, ref, ctx, vc_l - res_g2["wcp_v"], res_g2["wcp_v"])

    # Add top32_pretrain_533k residual
    p533_v = np.load(SCRATCH / "outputs/top32_pretrain_533k/val_oof.npy").astype(np.float64)
    p533_t = np.load(SCRATCH / "outputs/top32_pretrain_533k/test_pred.npy").astype(np.float64)
    wl_use = 0.35
    for wp in (0.30, 0.45):
        vc_all = res_g2["vc"] + wl_use * lupi_dz_v + wp * p533_v
        tc_all = res_g2["tc"] + wl_use * lupi_dz_t + wp * p533_t
        show_score(f"Step4: +0.35*LUPI18 +{wp:.2f}*p533k", vc_all, tc_all, ref, ctx, vc_all - res_g2["wcp_v"], res_g2["wcp_v"])

    if a.export:
        out_dir = SCRATCH / "clean_anchors"
        out_dir.mkdir(parents=True, exist_ok=True)
        anc_v = (res_g2["vc"] + wl_use * lupi_dz_v).astype(np.float32)
        anc_t = (res_g2["tc"] + wl_use * lupi_dz_t).astype(np.float32)
        np.save(out_dir / "val_A_v060_r7_lupi18.npy", anc_v)
        np.save(out_dir / "test_A_v060_r7_lupi18.npy", anc_t)
        # Pure non-counter sharp prior (Stage-1 + R6/R7 + live + GoldS2 + LUPI18, WITHOUT V12 counter!)
        prior_v = fc(anc_v.astype(np.float64) - res_g2["wcp_v"], m_v).astype(np.float32)
        prior_t = fc(anc_t.astype(np.float64) - res_g2["wcp_t"], m_t).astype(np.float32)
        np.save(out_dir / "val_prior_no_cp_r7_lupi18.npy", prior_v)
        np.save(out_dir / "test_prior_no_cp_r7_lupi18.npy", prior_t)
        print(f"[EXPORTED] A_v060_r7_lupi18 & prior_no_cp_r7_lupi18 -> {out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
