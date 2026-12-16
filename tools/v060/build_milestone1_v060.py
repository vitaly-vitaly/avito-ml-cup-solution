#!/usr/bin/env python3
"""Milestone-1 Calibration Probe Auditor & Official Submission Builder (`v060m1`).

Strictly audits V13 Counter-Physics + R7_CLEAN3 + GoldS2 + LUPI_MT18 (+ optional fold42-aligned
Tree Sniper v3 & t48_pair_tx / p533k) on ALL 10 gates vs bit-exact v053d_live_slg:
  1. Individual V13 vs wcp0 & blend audit (checking dQ, dQl, OBS_ll, ALL, PUB, PRV, FWD, pD3, dcp!)
  2. Clean cp-balance & R7_CLEAN3 (LGB+XGB+POPLIGHT) + GoldS2 (67 cols) + LUPI_MT18 audit
  3. Fold42-aligned smooth-QSM nonlinear Top-48 check (strictly gated on FWD, dQ, dQl, dcp, 80-split Nested CV!)
  4. Optional `--build-sub <name>` using exact `build_and_validate_submission` (`flat_v049` ItemEB,
     `hits_t`, `neg_t+neg_anon_t`, `w_b3_cha=0.75`, `validate_submission` vs sample_submission.parquet)
     + rank_corr & top1_agreement against BOTH `v049` AND `v053d_live_slg.parquet`!
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import (
    build_and_validate_submission,
    evaluate_config,
    load_all_assets,
)
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired

SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
V053D_CFG = json.loads(Path(__file__).resolve().parents[2] / "/configs/v053d_live_slg.json"[1:].read_text())["pipeline_config"]
V053D_SUB = Path(__file__).resolve().parents[2] / "runs/submissions/v053d_live_slg.parquet"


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
    return dict(all=float(nd.mean()), da=da, pub=d_pub, prv=d_prv, fwd=d_fwd, dq=q - ref["q"], dql=ql - ref["ql"],
                dh1=h1_c - h1_r, pd3=p3["priv_d3_dNDCG"], df5=fl["df5"], dcp=fl["dcp"], dfr=fl["dfr"])


def load_golds2_packs(ctx: dict):
    A = ctx["A"]
    m_v, m_t = A["m_v"], A["m_t"]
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
            ex_v.append(feed_z(av, m_v))
            ex_t.append(feed_z(at, m_t))
    A["XQv"] = np.hstack([A["XQv"]] + ex_v).astype(np.float32)
    A["XQt"] = np.hstack([A["XQt"]] + ex_t).astype(np.float32)
    print(f"[GoldS2] XQv={A['XQv'].shape}, XQt={A['XQt'].shape}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-sub", type=str, default="", help="If set, build & validate official submission parquet under runs/submissions/<name>.parquet")
    ap.add_argument("--choice", type=str, default="auto", choices=("auto", "pure_wcp0", "pure_v13", "plus_pairtx"))
    a = ap.parse_args()

    t0 = time.time()
    ctx = load_all_assets()
    A = ctx["A"]
    m_v, m_t = A["m_v"], A["m_t"]

    ref = evaluate_config(ctx, "REF_v053d_exact", copy.deepcopy(V053D_CFG), verbose=False)
    print(f"[REF v053d] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f}", flush=True)

    # Load R7_v060_ORTH into ctx["r6_parts"]
    r7d = SCRATCH / "outputs/r7_v060_orth"
    for nm in ("R7_LGB_ExactQSM", "R7_POPLIGHT_LGB_QSM", "R7_XGB_ExactQSM_d6", "R7_CB_QSM_d7"):
        vv = fc(np.load(r7d / f"val_{nm}.npy").astype(np.float64), m_v)
        tt = fc(np.load(r7d / f"test_{nm}.npy").astype(np.float64), m_t)
        sc = 1.0 / (float(vv.std()) + 1e-8)
        ctx["r6_parts"][nm] = (vv * sc, tt * sc)

    # Load LUPI v2 (MT18) into ctx["M"] (and also dz)
    lupi_s_v = fc(np.load(SCRATCH / "outputs/lupi_mt18/val_scores.npy").astype(np.float64), m_v)
    lupi_s_t = fc(np.load(SCRATCH / "outputs/lupi_mt18/test_scores.npy").astype(np.float64), m_t)
    ctx["M"]["LUPI_MT18"] = dict(tr_v=lupi_s_v, tr_t=lupi_s_t, ft_v=lupi_s_v, fw_v=lupi_s_v, ft_t=lupi_s_t, ftr_v=lupi_s_v, fwr_v=lupi_s_v, ftr_t=lupi_s_t)
    lupi_dz_v = fc(np.load(SCRATCH / "outputs/lupi_mt18/val_dz.npy").astype(np.float64), m_v)
    lupi_dz_t = fc(np.load(SCRATCH / "outputs/lupi_mt18/test_dz.npy").astype(np.float64), m_t)

    # Load V13 Cavity BP Counter-Physics if completed!
    v13d = SCRATCH / "outputs/counter_v13_v060"
    has_v13 = (v13d / "val_V13_CAVITY_BP2_ENS5.npy").exists()
    wcp0_v, wcp0_t = ctx["wcp0"]
    wcp0_sd_orig = float(ctx["wcp0_sd"])
    if has_v13:
        v13_bp2_v = np.load(v13d / "val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
        v13_bp2_t = np.load(v13d / "test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
        hv = A["has_v"]
        sc2 = float(wcp0_v[hv].std()) / max(float(v13_bp2_v[hv].std()), 1e-8)
        v12_orig = ctx["v12_bp"]
        ctx["v12_bp"] = (v13_bp2_v * sc2, v13_bp2_t * sc2)
        c_v12 = float(np.corrcoef(v12_orig[0][hv], v13_bp2_v[hv])[0, 1]) if v12_orig is not None else 0.0
        print(f"[V13 loaded] corr(wcp0, V13)={np.corrcoef(wcp0_v[hv], v13_bp2_v[hv])[0,1]:.4f} corr(V12, V13)={c_v12:.4f} sc2={sc2:.3f}", flush=True)

    # 1. Audit V13 Counter-Physics cleanly on v053d BEFORE GoldS2!
    if has_v13:
        print("\n=== [1] V13 CAVITY BP AUDIT ON EXACT v053d (1-seed fast scan) ===", flush=True)
        for tag, cpw, sd_mult in [
            ("v053d + 100% V13_BP2", {"wcp0": 0.0, "v12_bp": 1.0}, 1.00),
            ("v053d + 50wcp0 / 50V13_BP2", {"wcp0": 0.50, "v12_bp": 0.50}, 1.00),
            ("v053d + 65wcp0 / 35V13_BP2", {"wcp0": 0.65, "v12_bp": 0.35}, 1.00),
            ("v053d + 50wcp0 / 50V13 (1.08x)", {"wcp0": 0.50, "v12_bp": 0.50}, 1.08),
        ]:
            ctx["wcp0_sd"] = wcp0_sd_orig * sd_mult
            cfg = copy.deepcopy(V053D_CFG)
            cfg["cp_weights"] = cpw
            cfg["s2_seeds"] = (42,)
            res = evaluate_config(ctx, tag, cfg, verbose=False)
            show_row(tag, res["vc"], res["vf"], res["tc"], ref, ctx, res["vc"] - res["wcp_v"], res["wcp_v"])
        ctx["wcp0_sd"] = wcp0_sd_orig

    # 2. Load GoldS2 (67 clean cols) & audit full Milestone-1 candidates with 5-seed bagged Stage-2!
    print("\n=== [2] MILESTONE-1 CANDIDATES (5-SEED BAGGED STAGE-2, ALL 10 GATES!) ===", flush=True)
    load_golds2_packs(ctx)

    r7_clean3 = {"R7_LGB_ExactQSM": 0.45, "R7_XGB_ExactQSM_d6": 0.35, "R7_POPLIGHT_LGB_QSM": 0.20}
    cands = {}

    def run_cand(key, cp_w, sd_mult, w_r6, use_lupi_swap, lupi_dz_w, s2_regs=(35000.0, 50000.0)):
        ctx["wcp0_sd"] = wcp0_sd_orig * sd_mult
        cfg = copy.deepcopy(V053D_CFG)
        cfg["r6_weights"] = r7_clean3
        cfg["w_r6"] = w_r6
        cfg["cp_weights"] = cp_w
        cfg["s2_regs"] = s2_regs
        if use_lupi_swap:
            cfg["w_mt"]["LUPI_MT18"] = cfg["w_mt"].pop("MT18_edge_g16_pfdclean_s972")
            cfg.setdefault("ft_w_map", {})["LUPI_MT18"] = 0.0
        res = evaluate_config(ctx, key, cfg, verbose=False)
        vc = res["vc"] + lupi_dz_w * lupi_dz_v
        vf = res["vf"] + lupi_dz_w * lupi_dz_v
        tc = fc(res["tc"] + lupi_dz_w * lupi_dz_t, m_t)
        res["vc_final"] = vc
        res["vf_final"] = vf
        res["tc_final"] = tc
        res["test_no_eb_final"] = res["test_no_eb"] + lupi_dz_w * lupi_dz_t
        m = show_row(key, vc, vf, tc, ref, ctx, vc - res["wcp_v"], res["wcp_v"])
        cands[key] = (res, m)
        ctx["wcp0_sd"] = wcp0_sd_orig
        return res, m

    run_cand("M1a_wcp0_R7c3_GS2_swapL18_dz20", {"wcp0": 1.0}, 1.00, 0.20, True, 0.20)
    run_cand("M1b_wcp0_R7c3_GS2_swapL18_dz25", {"wcp0": 1.0}, 1.00, 0.20, True, 0.25)
    if has_v13:
        run_cand("M1c_55wcp0_45V13_1.00x_GS2_dz20", {"wcp0": 0.55, "v12_bp": 0.45}, 1.00, 0.20, True, 0.20)
        run_cand("M1d_55wcp0_45V13_1.10x_GS2_dz20", {"wcp0": 0.55, "v12_bp": 0.45}, 1.10, 0.20, True, 0.20)
        run_cand("M1e_65wcp0_35V13_1.10x_GS2_dz25", {"wcp0": 0.65, "v12_bp": 0.35}, 1.10, 0.20, True, 0.25)

    # 3. Check adding gentle Top-48 Pairwise Transformer (t48_pair_tx: dQ_opt=-0.00033, FWD_LATE=+0.00203!)
    ptx_v_p = SCRATCH / "outputs/top48_v2_pair_tx/val_oof.npy"
    ptx_f_p = SCRATCH / "outputs/top48_v2_pair_tx/val_fwd_late.npy"
    ptx_t_p = SCRATCH / "outputs/top48_v2_pair_tx/test_pred.npy"
    best_pure_key = max(cands.keys(), key=lambda k: cands[k][1]["pub"] + cands[k][1]["prv"] + cands[k][1]["fwd"] - 1.5 * cands[k][1]["dq"])
    print(f"\n[BEST PURE M1 CANDIDATE]: {best_pure_key}", flush=True)
    bp_res, _ = cands[best_pure_key]

    if ptx_v_p.exists() and ptx_t_p.exists():
        print("\n=== [3] GENTLE NONLINEAR TOP-48 PAIRWISE CHECK ON TOP OF BEST PURE M1 ===", flush=True)
        # Delta of t48_pair_tx relative to its own base (val_v053d / test_v053d)
        v53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
        t53 = np.load(SCRATCH / "v053d_ref/test_v053d.npy").astype(np.float64)
        dv_tx = np.load(ptx_v_p).astype(np.float64) - v53
        df_tx = (np.load(ptx_f_p).astype(np.float64) - v53) if ptx_f_p.exists() else dv_tx
        dt_tx = np.load(ptx_t_p).astype(np.float64) - t53
        for w_tx in (0.20, 0.30, 0.40):
            vc = bp_res["vc_final"] + w_tx * dv_tx
            vf = bp_res["vf_final"] + w_tx * df_tx
            tc = fc(bp_res["tc_final"] + w_tx * dt_tx, m_t)
            show_row(f"{best_pure_key[:18]}+tx{w_tx:.2f}", vc, vf, tc, ref, ctx, vc - bp_res["wcp_v"], bp_res["wcp_v"])

    if a.build_sub:
        if a.choice == "pure_wcp0":
            pick_key = "M1b_wcp0_R7c3_GS2_swapL18_dz25"
            pick_res = cands[pick_key][0]
            sub_res = dict(pick_res, vc=pick_res["vc_final"], test_no_eb=pick_res["test_no_eb_final"])
        elif a.choice == "pure_v13" and has_v13:
            v13_keys = [k for k in cands if "V13" in k]
            pick_key = max(v13_keys, key=lambda k: cands[k][1]["pub"] + cands[k][1]["prv"] + cands[k][1]["fwd"] - 1.5 * cands[k][1]["dq"])
            pick_res = cands[pick_key][0]
            sub_res = dict(pick_res, vc=pick_res["vc_final"], test_no_eb=pick_res["test_no_eb_final"])
        elif a.choice == "plus_pairtx" and ptx_v_p.exists():
            pick_key = f"{best_pure_key}+0.30*t48_pair_tx"
            v53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
            t53 = np.load(SCRATCH / "v053d_ref/test_v053d.npy").astype(np.float64)
            dv_tx = np.load(ptx_v_p).astype(np.float64) - v53
            dt_tx = np.load(ptx_t_p).astype(np.float64) - t53
            sub_res = dict(bp_res, vc=bp_res["vc_final"] + 0.30 * dv_tx, test_no_eb=bp_res["test_no_eb_final"] + 0.30 * dt_tx)
        else:
            pick_key = best_pure_key
            pick_res = cands[pick_key][0]
            sub_res = dict(pick_res, vc=pick_res["vc_final"], test_no_eb=pick_res["test_no_eb_final"])

        out_path = Path(__file__).resolve().parents[2] / f"runs/submissions/{a.build_sub}.parquet"
        print(f"\n=== [4] BUILDING VALIDATED MILESTONE-1 SUBMISSION: {pick_key} -> {out_path} ===", flush=True)
        info = build_and_validate_submission(ctx, sub_res, out_path, eb_mode="flat_v049")
        if V053D_SUB.exists():
            j = pl.read_parquet(out_path).join(pl.read_parquet(V053D_SUB), on=["feed_id", "item_id"], suffix="_53d")
            rc = float(np.corrcoef(j["score"].to_numpy(), j["score_53d"].to_numpy())[0, 1])
            top1 = float(
                j.group_by("feed_id")
                .agg([pl.col("item_id").sort_by("score").last().alias("i1"), pl.col("item_id").sort_by("score_53d").last().alias("i2")])
                .select((pl.col("i1") == pl.col("i2")).mean())
                .item()
            )
            print(f"  vs v053d_live_slg (0.4030580 LB): rank_corr={rc:.5f} | top1_agreement={100*top1:.2f}%", flush=True)
        print(f"[DONE] Total elapsed {(time.time()-t0)/60:.1f}m | info={json.dumps(info)}", flush=True)


if __name__ == "__main__":
    main()
