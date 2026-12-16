#!/usr/bin/env python3
"""Bit-Exact 6-Gate Verifier for any v060 GPU artifact against exact v053d (0.4030580 LB).

Supports two modes:
  1. --mode s1-replace KEY VAL_NPY TEST_NPY [WEIGHT_REPLACE]:
       Replaces/blends an existing Stage-1 model (e.g. MT18 or MT17 FT) inside v053d's
       exact S1 + 5-seed S2 pipeline, or adds a brand-new Stage-1 model with --add-weight!
  2. --mode direct-blend VAL_NPY TEST_NPY:
       Evaluates direct logit blends of a full-pipeline candidate (e.g. Top-32 reranker)
       against exact v053d across ALL, PUB, PRV, FWD-LATE, Hit@1, QSM, test_pub df5/dcp!
  3. --mode feat-rao VAL_FEAT_NPY:
       Runs exact QSM-normalized yp-Rao score test on every column of a new feature matrix
       (e.g. val_found12.npy, val_behav12.npy) ON TOP of exact v053d (zero overfit!).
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
from tools.audit_and_build_v053 import evaluate_config, load_all_assets
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.plateau_lib import paired
from avito.metrics import ndcg_by_group
from avito.megaranker_v2 import qsm_loss_np, val_splits

V053D_CFG = json.loads(Path(__file__).resolve().parents[2] / "/configs/v053d_live_slg.json"[1:].read_text())["pipeline_config"]
V053D_REF = Path(__file__).resolve().parents[2] / "scratch/gpu_v060/v053d_ref"


def exact_rao_z(x: np.ndarray, base: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray | None = None) -> tuple[float, float]:
    """Unbiased QSM-normalized yp-Rao z-score of feature x on top of base logits."""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    g_f = np.zeros(len(m), dtype=np.float64)
    v_f = np.zeros(len(m), dtype=np.float64)
    for f in range(len(m)):
        if mask_f is not None and not mask_f[f]:
            continue
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        pf = yf.sum()
        if pf <= 0:
            continue
        bf = base[s:e].astype(np.float64)
        bf -= bf.max()
        p = np.exp(bf); p /= p.sum()
        xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        xf -= (p * xf).sum()
        yp = yf / pf
        g_f[f] = float(((yp - p) * xf).sum())
        v_f[f] = float((p * xf * xf).sum())
    act = (v_f > 1e-12)
    if mask_f is not None:
        act &= mask_f
    num = g_f[act].sum()
    se = np.sqrt((g_f[act] ** 2).sum())
    z = num / max(se, 1e-12)
    est_dq = -0.5 * (num ** 2) / max(v_f[act].sum(), 1e-12) / max(1, int(act.sum()))
    return float(z), float(est_dq)


def show_row(tag, res, ref, ctx):
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
    cl = B["cl"]
    h1_r = hit_at_1(y_v, ref["vc"], m_v, m_v > 0)
    h1_c = hit_at_1(y_v, res["vc"], m_v, m_v > 0)
    da, se = paired(res["nd"] - ref["nd"], cluster=cl)
    dfwd = res["fwd"] - ref["fwd"]
    fl = audit_top1_flips_pub(res["tc"], ref["tc"], m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], res["s1_vo"], res["wcp_v"], ref["s1_vo"], ref["wcp_v"])
    print(
        f"  {tag:30s} | dALL={da:+.5f}±{se:.5f} dPUB={res['pub']-ref['pub']:+.5f} dPRV={res['prv']-ref['prv']:+.5f} "
        f"dFWD={dfwd:+.5f} dNF={res['nf']-ref['nf']:+.5f} | dQ={res['q']-ref['q']:+.5f} dQl={res['ql']-ref['ql']:+.5f} "
        f"dH1={h1_c-h1_r:+.5f} | pD3={p3['priv_d3_dNDCG']:+.5f} | fl={fl['flips']:4d}({fl['pct']:4.1f}%) "
        f"df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("feat-rao", "direct-blend", "s1-ft-swap", "s1-add"))
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--test", type=Path, default=None)
    ap.add_argument("--key", type=str, default=None, help="Existing MT/NI key to swap FT for s1-ft-swap")
    ap.add_argument("--weights", type=float, nargs="+", default=[0.05, 0.10, 0.20, 0.35, 0.50, 1.0])
    a = ap.parse_args()

    if a.mode == "feat-rao":
        base = np.load(V053D_REF / "val_v053d.npy")
        s1 = np.load(V053D_REF / "val_s1.npy")
        y = np.load("artifacts/nn/val/target.npy")
        m = np.load("artifacts/nn/val/m.npy").astype(np.int64)
        _, _, late_v = val_splits("artifacts/nn")
        X = np.load(a.val).astype(np.float32)
        if X.ndim == 1:
            X = X[:, None]
        print(f"[RAO AUDIT] {a.val.name} shape={X.shape} on exact v053d (and Stage-1):", flush=True)
        for j in range(X.shape[1]):
            z_all, dq_all = exact_rao_z(X[:, j], base, y, m)
            z_lat, dq_lat = exact_rao_z(X[:, j], base, y, m, late_v)
            z_s1, dq_s1 = exact_rao_z(X[:, j], s1, y, m)
            print(f"  col {j:2d}: vs_v053d z={z_all:+7.2f}σ (dQ≈{dq_all:+.5f}) | late z={z_lat:+6.2f}σ | vs_S1 z={z_s1:+7.2f}σ (dQ≈{dq_s1:+.5f})", flush=True)
        return

    if a.mode == "direct-blend":
        ctx = load_all_assets()
        A, B = ctx["A"], ctx["B"]
        y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
        cl = B["cl"]
        _, _, late_v = val_splits("artifacts/nn")
        rv = np.load(V053D_REF / "val_v053d.npy")
        rt = np.load(V053D_REF / "test_v053d.npy")
        cv = np.load(a.val).astype(np.float32)
        ct = np.load(a.test).astype(np.float32) if a.test else rt
        nd_r = ndcg_by_group(y_v, rv, m_v, (None,))["ndcg"]
        q_r = float(qsm_loss_np(rv, y_v, m_v, m_v > 0))
        ql_r = float(qsm_loss_np(rv, y_v, m_v, late_v))
        h1_r = hit_at_1(y_v, rv, m_v, m_v > 0)
        print(f"[REF v053d] ALL={nd_r.mean():.5f} LATE={nd_r[late_v].mean():.5f} Q={q_r:.5f} Ql={ql_r:.5f} H1={h1_r:.5f}", flush=True)
        for w in a.weights:
            bv = (1.0 - w) * rv + w * cv
            bt = (1.0 - w) * rt + w * ct
            nd_b = ndcg_by_group(y_v, bv, m_v, (None,))["ndcg"]
            da, se = paired(nd_b - nd_r, cluster=cl)
            dl, sel = paired(nd_b[late_v] - nd_r[late_v], cluster=cl[late_v])
            qb = float(qsm_loss_np(bv, y_v, m_v, m_v > 0))
            qlb = float(qsm_loss_np(bv, y_v, m_v, late_v))
            h1b = hit_at_1(y_v, bv, m_v, m_v > 0)
            fl = audit_top1_flips_pub(bt, rt, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
            print(
                f"  w={w:4.2f} | dALL={da:+.5f}±{se:.5f} dLATE={dl:+.5f}±{sel:.5f} "
                f"dQ={qb-q_r:+.5f} dQl={qlb-ql_r:+.5f} dH1={h1b-h1_r:+.5f} | "
                f"fl={fl['flips']:4d}({fl['pct']:4.1f}%) df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%",
                flush=True,
            )
        return

    # Full 5-seed S2 pipeline evaluation!
    ctx = load_all_assets()
    ref = evaluate_config(ctx, "REF_v053d_exact", copy.deepcopy(V053D_CFG))
    print(f"[REF v053d] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f}", flush=True)
    new_v = np.load(a.val).astype(np.float32)
    new_t = np.load(a.test).astype(np.float32)

    if a.mode == "s1-ft-swap":
        assert a.key in ctx["M"], f"Key {a.key} not in ctx['M'] ({list(ctx['M'].keys())})"
        orig_ft_v, orig_ft_t = ctx["M"][a.key]["ft_v"].copy(), ctx["M"][a.key]["ft_t"].copy()
        for w in a.weights:
            ctx["M"][a.key]["ft_v"] = (1.0 - w) * orig_ft_v + w * new_v
            ctx["M"][a.key]["ft_t"] = (1.0 - w) * orig_ft_t + w * new_t
            cfg = copy.deepcopy(V053D_CFG)
            res = evaluate_config(ctx, f"swap_{a.key}_w{w:.2f}", cfg)
            show_row(f"swap_{a.key}_w{w:.2f}", res, ref, ctx)
            # Also try raising weight of this key to 0.15 if w==1.0
            if w == 1.0:
                cfg2 = copy.deepcopy(V053D_CFG)
                cfg2["w_mt"][a.key] = max(cfg2["w_mt"].get(a.key, 0.05), 0.15)
                tot = sum(cfg2["w_mt"].values())
                cfg2["w_mt"] = {k: v / tot for k, v in cfg2["w_mt"].items()}
                res2 = evaluate_config(ctx, f"swap_{a.key}_boost15", cfg2)
                show_row(f"swap_{a.key}_boost15", res2, ref, ctx)
        ctx["M"][a.key]["ft_v"], ctx["M"][a.key]["ft_t"] = orig_ft_v, orig_ft_t

    elif a.mode == "s1-add":
        key = a.key or a.val.parent.name
        ctx["M"][key] = {"tr_v": new_v, "tr_t": new_t, "ft_v": new_v, "ft_t": new_t, "ft_reg_v": new_v, "ft_reg_t": new_t}
        for w in a.weights:
            if w >= 1.0:
                continue
            cfg = copy.deepcopy(V053D_CFG)
            old_sum = sum(cfg["w_mt"].values())
            for k in list(cfg["w_mt"].keys()):
                cfg["w_mt"][k] = cfg["w_mt"][k] / old_sum * (1.0 - w)
            cfg["w_mt"][key] = w
            res = evaluate_config(ctx, f"add_{key}_w{w:.2f}", cfg)
            show_row(f"add_{key}_w{w:.2f}", res, ref, ctx)


if __name__ == "__main__":
    main()
