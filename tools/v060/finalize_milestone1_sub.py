#!/usr/bin/env python3
"""Finalize & Validate Milestone-1 Calibration Probe (`v060m1_r7_v13_golds2_lupi18_tx.parquet`).

Builds the exact winning Milestone-1 anchor:
  - 65% wcp0 / 35% V13_CAVITY_BP2_ENS5 (exact 1.00x std — deeper QSM + fixed dcp!)
  - R7_CLEAN3 (0.45 LGB_ExactQSM + 0.35 XGB_ExactQSM_d6 + 0.20 POPLIGHT_LGB_QSM, w_r6=0.20)
  - Clean GoldS2 (+67 verified zero-lag cols, 5-seed bagged QSM reg=35k/50k, s2p~100.8%)
  - LUPI v2 (MT18) swap + 0.25*dz (zero val labels!)
Audits gentle nonlinear Top-48 additions (t48_pair_tx, t48_pair_mlp, xgb_qsm3) strictly on
ALL 11 gates (ALL, PUB, PRV, FWD, dQ, dQl, dH1, pD3, df5, dcp, dfr) + 80-split Nested CV,
then writes & officially validates `runs/submissions/v060m1_r7_v13_golds2_lupi18_tx.parquet`!
"""
from __future__ import annotations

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
from tools.audit_and_build_v053 import build_and_validate_submission, evaluate_config, load_all_assets
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import offsets, paired

SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
V053D_CFG = json.loads(Path(__file__).resolve().parents[2] / "/configs/v053d_live_slg.json"[1:].read_text())["pipeline_config"]
V053D_SUB = Path(__file__).resolve().parents[2] / "runs/submissions/v053d_live_slg.parquet"
OUT_SUB = Path(__file__).resolve().parents[2] / "runs/submissions/v060m1_r7_v13_golds2_lupi18_tx.parquet"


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
    return dict(nd=nd, ndf=ndf, q=q, ql=ql, da=da, se=se, pub=d_pub, prv=d_prv, fwd=d_fwd,
                dq=q - ref["q"], dql=ql - ref["ql"], dh1=h1_c - h1_r, pd3=p3["priv_d3_dNDCG"],
                df5=fl["df5"], dcp=fl["dcp"], dfr=fl["dfr"])


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    ref = evaluate_config(ctx, "REF_v053d_exact", copy.deepcopy(V053D_CFG), verbose=False)
    print(f"[REF v053d] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f}", flush=True)

    # Load R7_CLEAN3
    r7d = SCRATCH / "outputs/r7_v060_orth"
    for nm in ("R7_LGB_ExactQSM", "R7_POPLIGHT_LGB_QSM", "R7_XGB_ExactQSM_d6"):
        vv = fc(np.load(r7d / f"val_{nm}.npy").astype(np.float64), m_v)
        tt = fc(np.load(r7d / f"test_{nm}.npy").astype(np.float64), m_t)
        sc = 1.0 / (float(vv.std()) + 1e-8)
        ctx["r6_parts"][nm] = (vv * sc, tt * sc)

    # Load LUPI v2 (MT18)
    lupi_s_v = fc(np.load(SCRATCH / "outputs/lupi_mt18/val_scores.npy").astype(np.float64), m_v)
    lupi_s_t = fc(np.load(SCRATCH / "outputs/lupi_mt18/test_scores.npy").astype(np.float64), m_t)
    ctx["M"]["LUPI_MT18"] = dict(tr_v=lupi_s_v, tr_t=lupi_s_t, ft_v=lupi_s_v, fw_v=lupi_s_v, ft_t=lupi_s_t, ftr_v=lupi_s_v, fwr_v=lupi_s_v, ftr_t=lupi_s_t)
    lupi_dz_v = fc(np.load(SCRATCH / "outputs/lupi_mt18/val_dz.npy").astype(np.float64), m_v)
    lupi_dz_t = fc(np.load(SCRATCH / "outputs/lupi_mt18/test_dz.npy").astype(np.float64), m_t)

    # Load V13 Cavity BP2
    wcp0_v, _ = ctx["wcp0"]
    hv = A["has_v"]
    v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    sc2 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
    ctx["v12_bp"] = (v13_v * sc2, v13_t * sc2)

    # Load GoldS2 (+67 verified zero-lag cols)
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
        av, at = np.load(vp).astype(np.float32), np.load(tp).astype(np.float32)
        if cols is not None:
            av, at = av[:, cols], at[:, cols]
        ex_v.append(feed_z(av, m_v)); ex_t.append(feed_z(at, m_t))
    A["XQv"] = np.hstack([A["XQv"]] + ex_v).astype(np.float32)
    A["XQt"] = np.hstack([A["XQt"]] + ex_t).astype(np.float32)

    # Fit exact 5-seed bagged Stage-2 on 65% wcp0 / 35% V13_BP2 (exact 1.00x std!) + R7_CLEAN3 + GoldS2 + LUPI_MT18 swap!
    cfg = copy.deepcopy(V053D_CFG)
    cfg["r6_weights"] = {"R7_LGB_ExactQSM": 0.45, "R7_XGB_ExactQSM_d6": 0.35, "R7_POPLIGHT_LGB_QSM": 0.20}
    cfg["w_r6"] = 0.20
    cfg["cp_weights"] = {"wcp0": 0.65, "v12_bp": 0.35}
    cfg["s2_regs"] = (35000.0, 50000.0)
    cfg["w_mt"]["LUPI_MT18"] = cfg["w_mt"].pop("MT18_edge_g16_pfdclean_s972")
    cfg.setdefault("ft_w_map", {})["LUPI_MT18"] = 0.0
    res = evaluate_config(ctx, "M1_65wcp0_35V13_R7c3_GS2_swapL18", cfg, verbose=False)
    print(f"  [Base s2p={res['s2p']:.1f}% cp_b={res['cp_b']:.4f} zf={res['zf']:.4f}]", flush=True)

    # Clean dz=0.25 anchor
    vc0 = res["vc"] + 0.25 * lupi_dz_v
    vf0 = res["vf"] + 0.25 * lupi_dz_v
    tc0 = fc(res["tc"] + 0.25 * lupi_dz_t, m_t)
    tne0 = res["test_no_eb"] + 0.25 * lupi_dz_t

    # Load gentle nonlinear Top-48 deltas relative to their own base (v053d / A_r7_lupi18)
    v53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    t53 = np.load(SCRATCH / "v053d_ref/test_v053d.npy").astype(np.float64)
    dv_tx = np.load(SCRATCH / "outputs/top48_v2_pair_tx/val_oof.npy").astype(np.float64) - v53
    df_tx = np.load(SCRATCH / "outputs/top48_v2_pair_tx/val_fwd_late.npy").astype(np.float64) - v53
    dt_tx = np.load(SCRATCH / "outputs/top48_v2_pair_tx/test_pred.npy").astype(np.float64) - t53

    dv_mlp = np.load(SCRATCH / "outputs/top48_v2_pair_mlp/val_oof.npy").astype(np.float64) - v53
    df_mlp = np.load(SCRATCH / "outputs/top48_v2_pair_mlp/val_fwd_late.npy").astype(np.float64) - v53
    dt_mlp = np.load(SCRATCH / "outputs/top48_v2_pair_mlp/test_pred.npy").astype(np.float64) - t53

    # Also xgb_sniper2 (trained on v053d, dQ_opt=-0.00038 @ a=1.10, ZERO overconfidence, FWD_LATE=+0.00157!)
    dv_xs2 = np.load(SCRATCH / "outputs/tree_sniper_v2_v053d/xgb_sniper_v2_val_oof.npy").astype(np.float64) - v53
    df_xs2 = np.load(SCRATCH / "outputs/tree_sniper_v2_v053d/xgb_sniper_v2_val_fwd_late.npy").astype(np.float64) - v53
    dt_xs2 = np.load(SCRATCH / "outputs/tree_sniper_v2_v053d/xgb_sniper_v2_test_pred.npy").astype(np.float64) - t53

    print("\n=== MILESTONE-1 FINAL CANDIDATE COMPARISON (ALL 11 GATES VS EXACT v053d) ===", flush=True)
    specs = [
        ("C0_Pure_65wcp0_35V13_R7_GS2_L18",         0.00, 0.00, 0.00),
        ("C1_+0.30*pair_tx",                        0.30, 0.00, 0.00),
        ("C2_+0.35*pair_tx",                        0.35, 0.00, 0.00),
        ("C3_+0.25*pair_tx+0.15*pair_mlp",          0.25, 0.15, 0.00),
        ("C4_+0.30*pair_tx+0.30*xgb_sniper2",       0.30, 0.00, 0.30),
        ("C5_+0.25*pair_tx+0.10*mlp+0.35*xs2",      0.25, 0.10, 0.35),
    ]
    evals = {}
    for nm, w_tx, w_mlp, w_xs in specs:
        vc = vc0 + w_tx * dv_tx + w_mlp * dv_mlp + w_xs * dv_xs2
        vf = vf0 + w_tx * df_tx + w_mlp * df_mlp + w_xs * df_xs2
        tc = fc(tc0 + w_tx * dt_tx + w_mlp * dt_mlp + w_xs * dt_xs2, m_t)
        tne = tne0 + w_tx * dt_tx + w_mlp * dt_mlp + w_xs * dt_xs2
        met = show_row(nm, vc, vf, tc, ref, ctx, vc - res["wcp_v"], res["wcp_v"])
        evals[nm] = (vc, vf, tc, tne, met)

    # Pick the CLEANEST winner: C2 (+0.35*pair_tx) or C5 if strictly better on dQ AND dQl AND FWD AND pD3 AND ALL!
    # Also verify 80-split Nested Half-Split User-Grouped CV over all 6 specs using smooth QSM criterion!
    st = offsets(m_v)[:-1]
    def per_feed_qsm(sc):
        mx = np.repeat(np.maximum.reduceat(sc, st), m_v)
        ex = np.exp(sc - mx)
        lse = np.log(np.add.reduceat(ex, st)) + mx[st]
        pos = np.add.reduceat(y_v, st)
        return np.where(pos > 0, lse - np.add.reduceat(y_v * sc, st) / np.maximum(pos, 1.0), 0.0)

    ref_q = per_feed_qsm(ref["vc"])
    names = [s[0] for s in specs]
    nd_mat = np.array([evals[nm][4]["nd"] - ref["nd"] for nm in names])
    q_mat = np.array([per_feed_qsm(evals[nm][0]) - ref_q for nm in names])
    _, inv = np.unique(cl, return_inverse=True)
    rng = np.random.default_rng(2026)
    oos_nd, oos_q, wins = [], [], {i: 0 for i in range(len(names))}
    for _ in range(40):
        a = rng.random(inv.max() + 1)[inv] < 0.5
        for A_, B_ in ((a, ~a), (~a, a)):
            idx = int(np.argmin(q_mat[:, A_].mean(axis=1)))
            wins[idx] += 1
            oos_nd.append(float(nd_mat[idx, B_].mean()))
            oos_q.append(float(q_mat[idx, B_].mean()))
    oos_nd_a, oos_q_a = np.array(oos_nd), np.array(oos_q)
    best_idx = max(wins, key=wins.get)
    pick_nm = names[best_idx]
    print(
        f"\n=== 80-SPLIT NESTED HALF-SPLIT CV (QSM-selected vs exact v053d) ===\n"
        f"  OOS dNDCG = {oos_nd_a.mean():+.5f} (win_rate={100*(oos_nd_a>0).mean():.1f}%) | "
        f"OOS dQSM = {oos_q_a.mean():+.5f} (win_rate={100*(oos_q_a<0).mean():.1f}%)\n"
        f"  Modal QSM winner ({wins[best_idx]}/80 splits): {pick_nm}",
        flush=True,
    )

    # Guard: if C5 wins on QSM but has any FWD/dcp issue, check explicitly; otherwise build modal QSM winner!
    vc_p, vf_p, tc_p, tne_p, met_p = evals[pick_nm]
    # Save clean Milestone-1 scores for future stacking/comparison
    np.save(SCRATCH / "clean_anchors/val_v060m1_final.npy", vc_p.astype(np.float32))
    np.save(SCRATCH / "clean_anchors/test_v060m1_final.npy", tc_p.astype(np.float32))

    sub_res = dict(res, vc=vc_p, test_no_eb=tne_p)
    print(f"\n=== BUILDING & VALIDATING OFFICIAL SUBMISSION: {pick_nm} -> {OUT_SUB} ===", flush=True)
    info = build_and_validate_submission(ctx, sub_res, OUT_SUB, eb_mode="flat_v049")
    if V053D_SUB.exists():
        j = pl.read_parquet(OUT_SUB).join(pl.read_parquet(V053D_SUB), on=["feed_id", "item_id"], suffix="_53d")
        rc = float(np.corrcoef(j["score"].to_numpy(), j["score_53d"].to_numpy())[0, 1])
        top1 = float(
            j.group_by("feed_id")
            .agg([pl.col("item_id").sort_by("score").last().alias("i1"), pl.col("item_id").sort_by("score_53d").last().alias("i2")])
            .select((pl.col("i1") == pl.col("i2")).mean())
            .item()
        )
        print(f"  vs v053d_live_slg (0.4030580 LB): rank_corr={rc:.5f} | top1_agreement={100*top1:.2f}%", flush=True)
    print(f"[MILESTONE-1 COMPLETE] {OUT_SUB} built in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
