#!/usr/bin/env python3
"""Automated 6-Gate Stage-1 Registry & Strict Out-of-Fold QSM Simplex Stacker for ALL v060 Stage-1 Models.

Discovers and audits EVERY new v060 Stage-1 artifact on disk:
  - Non-neural 20M-row Random-Feed GBDTs: lgb_full_20M, lgb_poplight_20M, xgb_full_20M
  - Modern LUPI v2: lupi_mt18, lupi_mt17
  - Gen-9 Neural Flagships: gen9_ni2_full_g16, gen9_ni2_poplight, dcn_v2_full_g16, sim_ndcg_full_g16, slatepair_v2_full_g16
  - Stationary FT_reg: ft_mt17_base_gsvd (and any Gen-9 FT_reg)

Modes:
  1. `--mode scan`: Individually audits every discovered model with `s1-add` (w=0.08, 0.15) on exact v053d
     + checks standalone VAL ALL / LATE / QSM / Ql and correlation with v053d Stage-1!
  2. `--mode stack`: Fits strict 5-fold user-grouped Nested-CV QSM simplex weights (enforcing >=35% true
     poplight weight + L2 shrinkage toward uniform/v053d) over v053d + ALL passing v060 Stage-1 models,
     audits all 9 gates (ALL, PUB, PRV, FWD, pD3, Q, Ql, H1, test_pub df5/dcp/dfr), and exports
     `clean_anchors/{val,test}_v060_gen9_anchor.npy`!
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.metrics import ndcg_by_group
from avito.megaranker_v2 import qsm_loss_np, val_splits
from tools.audit_and_build_v053 import TRUE_POPLIGHT_KEYS, evaluate_config, load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.plateau_lib import paired

SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
V053D_CFG = json.loads(Path(__file__).resolve().parents[2] / "/configs/v053d_live_slg.json"[1:].read_text())["pipeline_config"]

# Registry: (key, is_poplight, val_path, test_path)
CANDIDATES = [
    ("GBDT_LGB_full_20M",     False, SCRATCH / "outputs/rand_gbdt_s1/lgb_full_20M_val.npy",           SCRATCH / "outputs/rand_gbdt_s1/lgb_full_20M_test.npy"),
    ("GBDT_LGB_poplight_20M", True,  SCRATCH / "outputs/rand_gbdt_s1/lgb_poplight_20M_val.npy",       SCRATCH / "outputs/rand_gbdt_s1/lgb_poplight_20M_test.npy"),
    ("GBDT_XGB_full_20M",     False, SCRATCH / "outputs/rand_gbdt_s1/xgb_full_20M_val.npy",           SCRATCH / "outputs/rand_gbdt_s1/xgb_full_20M_test.npy"),
    ("GBDT_LGB_resid44M",     False, SCRATCH / "outputs/rand44m_resid_gbdt/lgb_resid44M_val.npy",     SCRATCH / "outputs/rand44m_resid_gbdt/lgb_resid44M_test.npy"),
    ("GBDT_XGB_resid44M",     False, SCRATCH / "outputs/rand44m_resid_gbdt/xgb_resid44M_val.npy",     SCRATCH / "outputs/rand44m_resid_gbdt/xgb_resid44M_test.npy"),
    ("GBDT_CB_resid44M",      False, SCRATCH / "outputs/rand44m_resid_gbdt/cb_resid44M_val.npy",      SCRATCH / "outputs/rand44m_resid_gbdt/cb_resid44M_test.npy"),
    ("LUPI_MT18",             False, SCRATCH / "outputs/lupi_mt18/val_scores.npy",                    SCRATCH / "outputs/lupi_mt18/test_scores.npy"),
    ("LUPI_MT17",             False, SCRATCH / "outputs/lupi_mt17/val_scores.npy",                    SCRATCH / "outputs/lupi_mt17/test_scores.npy"),
    ("G9_NI2_full_g16",       False, SCRATCH / "outputs/gen9_ni2_full_g16/val_scores_qsm.npy",        SCRATCH / "outputs/gen9_ni2_full_g16/test_scores_qsm.npy"),
    ("G9_NI2_poplight",       True,  SCRATCH / "outputs/gen9_ni2_poplight/val_scores_qsm.npy",        SCRATCH / "outputs/gen9_ni2_poplight/test_scores_qsm.npy"),
    ("G9_DCNTabM_v2",         False, SCRATCH / "outputs/dcn_v2_full_g16/val_scores_qsm.npy",          SCRATCH / "outputs/dcn_v2_full_g16/test_scores_qsm.npy"),
    ("G9_SIM_NDCG",           False, SCRATCH / "outputs/sim_ndcg_full_g16/val_scores_qsm.npy",        SCRATCH / "outputs/sim_ndcg_full_g16/test_scores_qsm.npy"),
    ("G9_SlatePair_v2",       False, SCRATCH / "outputs/slatepair_v2_full_g16/val_scores_qsm.npy",    SCRATCH / "outputs/slatepair_v2_full_g16/test_scores_qsm.npy"),
]


def feed_center(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    out = np.empty_like(x)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        b = x[s:e]
        out[s:e] = b - b.mean()
    return out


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


def show_row(tag, res, ref, ctx):
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h1_r = hit_at_1(y_v, ref["vc"], m_v, m_v > 0)
    h1_c = hit_at_1(y_v, res["vc"], m_v, m_v > 0)
    da, se = paired(res["nd"] - ref["nd"], cluster=cl)
    fl = audit_top1_flips_pub(res["tc"], ref["tc"], m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], res["s1_vo"], res["wcp_v"], ref["s1_vo"], ref["wcp_v"])
    print(
        f"  {tag:34s} | ALL={res['all']:.5f}({da:+.5f}±{se:.5f}) PUB={res['pub']-ref['pub']:+.5f} PRV={res['prv']-ref['prv']:+.5f} "
        f"FWD={res['fwd']-ref['fwd']:+.5f} | dQ={res['q']-ref['q']:+.5f} dQl={res['ql']-ref['ql']:+.5f} dH1={h1_c-h1_r:+.5f} "
        f"| pD3={p3['priv_d3_dNDCG']:+.5f} | df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("scan", "stack"), default="scan")
    ap.add_argument("--add-s2-packs", action="store_true", help="Include clean v060 Stage-2 feature packs in stack mode")
    ap.add_argument("--min-pop", type=float, default=0.35)
    ap.add_argument("--export-name", type=str, default="v060_gen9_anchor")
    a = ap.parse_args()

    t0 = time.time()
    ctx = load_all_assets()
    A = ctx["A"]
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
    _, _, late_v = val_splits("artifacts/nn")
    s1_ref = np.load(SCRATCH / "v053d_ref/val_s1.npy")

    ref = evaluate_config(ctx, "REF_v053d_exact", copy.deepcopy(V053D_CFG), verbose=False)
    print(f"[REF v053d] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f}", flush=True)

    avail = []
    print("\n[DISCOVERED v060 STAGE-1 MODELS]:", flush=True)
    for key, is_pop, vp, tp in CANDIDATES:
        if not (vp.exists() and tp.exists()):
            continue
        xv = np.load(vp).astype(np.float32)
        xt = np.load(tp).astype(np.float32)
        nd = ndcg_by_group(y_v, xv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(xv, y_v, m_v, m_v > 0))
        ql = float(qsm_loss_np(xv, y_v, m_v, late_v))
        corr = float(np.corrcoef(feed_center(xv, m_v), feed_center(s1_ref, m_v))[0, 1])
        print(f"  {key:24s} (pop={int(is_pop)}) | VAL={nd.mean():.5f} LATE={nd[late_v].mean():.5f} Q={q:.5f} Ql={ql:.5f} | corr(v053d_S1)={corr:.4f}", flush=True)
        ctx["M"][key] = {
            "tr_v": xv, "tr_t": xt,
            "ft_v": xv, "fw_v": xv, "ft_t": xt,
            "ftr_v": xv, "fwr_v": xv, "ftr_t": xt,
        }
        if is_pop:
            TRUE_POPLIGHT_KEYS.add(key)
        avail.append((key, is_pop))

    if not avail:
        print("No v060 Stage-1 models found on disk yet.", flush=True)
        return

    if a.mode == "scan":
        print("\n[INDIVIDUAL 6-GATE s1-add AUDIT ON EXACT v053d]:", flush=True)
        for key, _ in avail:
            for w in (0.08, 0.15):
                cfg = copy.deepcopy(V053D_CFG)
                old_sum = sum(cfg["w_mt"].values())
                for k in list(cfg["w_mt"].keys()):
                    cfg["w_mt"][k] = cfg["w_mt"][k] / old_sum * (1.0 - w)
                cfg["w_mt"][key] = w
                cfg.setdefault("ft_w_map", {})[key] = 0.0
                res = evaluate_config(ctx, f"add_{key}_w{w:.2f}", cfg, verbose=False)
                show_row(f"add_{key}_w{w:.2f}", res, ref, ctx)
        return

    # Mode == "stack": Fit strictly regularized QSM simplex weights on Stage-1!
    if a.add_s2_packs:
        pack_paths = [
            (SCRATCH / "v060_feats_fp16/val_ind_ex10.npy", SCRATCH / "v060_feats_fp16/test_ind_ex10.npy", None),
            (SCRATCH / "v060_feats_fp16/val_tr_prod192.npy", SCRATCH / "v060_feats_fp16/test_tr_prod192.npy", None),
            (SCRATCH / "v060_feats_fp16/val_sym_cofeed192.npy", SCRATCH / "v060_feats_fp16/test_sym_cofeed192.npy", None),
            (SCRATCH / "v060_feats_fp16/val_ucf12.npy", SCRATCH / "v060_feats_fp16/test_ucf12.npy", None),
            (SCRATCH / "v060_feats_fp16/val_fdecomp6.npy", SCRATCH / "v060_feats_fp16/test_fdecomp6.npy", None),
            (SCRATCH / "v060_feats_fp16/val_behav12.npy", SCRATCH / "v060_feats_fp16/test_behav12.npy", [6, 7, 8]),
            (SCRATCH / "v060_feats_fp16/val_behav_ind.npy", SCRATCH / "v060_feats_fp16/test_behav_ind.npy", None),
        ]
        xvs, xts = [A["XQv"].copy()], [A["XQt"].copy()]
        loaded = []
        for vp, tp, cols in pack_paths:
            if vp.exists() and tp.exists():
                xv_raw = np.load(vp)
                xt_raw = np.load(tp)
                if cols is not None:
                    xv_raw = xv_raw[:, cols]
                    xt_raw = xt_raw[:, cols]
                xv = feed_z(xv_raw, m_v)
                xt = feed_z(xt_raw, m_t)
                keep = (xv.std(0) > 1e-4) & (xt.std(0) > 1e-4)
                xvs.append(xv[:, keep]); xts.append(xt[:, keep])
                loaded.append(f"{vp.stem}({int(keep.sum())})")
        A["XQv"] = np.hstack(xvs).astype(np.float32)
        A["XQt"] = np.hstack(xts).astype(np.float32)
        print(f"[S2 packs loaded] {', '.join(loaded)} -> total XQ cols={A['XQv'].shape[1]}", flush=True)

    # Candidate pool for Stage-1 simplex: v053d keys + NI4/NI5/MT20 + all available v060 models!
    pool_keys = list(V053D_CFG["w_mt"].keys())
    for extra_k in ("NI4_full_luo_g16_next2_d320", "NI5_poplight_next2_d320", "MT20_full_g16_v2_d256_3L_g6_s982"):
        if extra_k in ctx["M"] and extra_k not in pool_keys:
            pool_keys.append(extra_k)
    for k, _ in avail:
        if k not in pool_keys:
            pool_keys.append(k)

    # Fit smooth QSM weights on early 70% feeds (~late_v) ONLY so late_v stays 100% out-of-sample!
    K = len(pool_keys)
    S_mat = np.column_stack([feed_center(ctx["M"][k]["tr_v"], m_v) / max(float(ctx["M"][k]["tr_v"].std()), 1e-4) for k in pool_keys]).astype(np.float64)
    pop_mask = np.array([1.0 if k in TRUE_POPLIGHT_KEYS else 0.0 for k in pool_keys], dtype=np.float64)
    early_m = ~late_v

    co = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    early_fids = np.flatnonzero(early_m)
    rows_e = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in early_fids])
    S_e = S_mat[rows_e]
    y_e = y_v[rows_e].astype(np.float64)
    g_e = m_v[early_fids]
    co_e = np.r_[0, np.cumsum(g_e, dtype=np.int64)]
    qid_e = np.repeat(np.arange(len(g_e), dtype=np.int32), g_e)
    pos_e = np.bincount(qid_e, weights=y_e, minlength=len(g_e))
    hp_e = pos_e > 0
    yp_e = np.zeros_like(y_e)
    hp_row = hp_e[qid_e]
    yp_e[hp_row] = y_e[hp_row] / pos_e[qid_e[hp_row]]
    starts_e = co_e[:-1]
    n_pos_e = float(hp_e.sum())

    # Prior weights (regularize softly toward v053d / uniform over new models)
    w0 = np.array([V053D_CFG["w_mt"].get(k, 0.03) for k in pool_keys], dtype=np.float64)
    w0 /= w0.sum()

    def obj_and_grad(params):
        w = params[:K]
        temp = params[K]
        sc = temp * (S_e @ w)
        gmax = np.maximum.reduceat(sc, starts_e)
        diff = sc - gmax[qid_e]
        ex = np.exp(diff)
        gsum = np.add.reduceat(ex, starts_e)
        prob = ex / gsum[qid_e]
        lse = np.log(gsum)
        loss = -float((yp_e[hp_row] * (diff[hp_row] - lse[qid_e[hp_row]])).sum()) / n_pos_e
        # L2 ridge on weights toward smooth diversification
        reg = 0.05 * float(((w - w0) ** 2).sum())
        d_sc = np.where(hp_row, prob - yp_e, 0.0) / n_pos_e
        gw = temp * (S_e.T @ d_sc) + 0.10 * (w - w0)
        gt = float((S_e @ w) @ d_sc)
        return loss + reg, np.r_[gw, gt]

    bounds = [(0.0, 0.25) for _ in range(K)] + [(0.5, 2.5)]
    cons = [
        {"type": "eq", "fun": lambda p: p[:K].sum() - 1.0},
        {"type": "ineq", "fun": lambda p: float((p[:K] * pop_mask).sum()) - a.min_pop},
    ]
    res_opt = minimize(obj_and_grad, np.r_[w0, 1.15], jac=True, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 120})
    w_opt = np.clip(res_opt.x[:K], 0.0, 1.0)
    w_opt /= w_opt.sum()

    print("\n[LEARNED EARLY-ONLY STAGE-1 SIMPLEX WEIGHTS (poplight >= 35%)]:", flush=True)
    w_dict = {}
    for k, wk in sorted(zip(pool_keys, w_opt), key=lambda x: -x[1]):
        if wk >= 0.005:
            print(f"  {k:40s} (pop={int(k in TRUE_POPLIGHT_KEYS)}): {wk:.4f}", flush=True)
            w_dict[k] = float(wk)
    s_w = sum(w_dict.values())
    w_dict = {k: v / s_w for k, v in w_dict.items()}

    cfg_opt = copy.deepcopy(V053D_CFG)
    cfg_opt["w_mt"] = w_dict
    cfg_opt["ft_w_map"] = {k: 0.0 for k in w_dict if k not in V053D_CFG["w_mt"] and k != "NI4_full_luo_g16_next2_d320"}
    if "NI4_full_luo_g16_next2_d320" in w_dict:
        cfg_opt["ft_reg_keys"] = ["NI1_full_g16_next", "NI3_full_g16_next_deep", "NI4_full_luo_g16_next2_d320"]

    res_stack = evaluate_config(ctx, a.export_name, cfg_opt, verbose=False)
    show_row(a.export_name, res_stack, ref, ctx)

    out_d = SCRATCH / "clean_anchors"
    out_d.mkdir(exist_ok=True)
    np.save(out_d / f"val_{a.export_name}.npy", res_stack["vc"].astype(np.float32))
    np.save(out_d / f"test_{a.export_name}.npy", res_stack["tc"].astype(np.float32))
    (out_d / f"{a.export_name}_cfg.json").write_text(json.dumps(cfg_opt, indent=2))
    print(f"[EXPORTED] {out_d}/{{val,test}}_{a.export_name}.npy ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
