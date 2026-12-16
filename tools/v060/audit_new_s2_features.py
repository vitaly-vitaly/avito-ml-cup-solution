#!/usr/bin/env python3
"""Bit-Exact 6-Gate Audit of Brand-New Feature Packs inside v053d's Stage-2 (Linear QSM + LightGBM)!

Injects arbitrary new feature matrices (e.g. ProdCoFeedSVD-128, UnifiedSuperSVD-192,
Twin-User CF-12, Found12, Behav12) with within-feed z-scoring into exact v053d's Stage-2
(A['XQv'], A['XQt']) and measures exact 5-seed OOF + Forward Chronological + pD3 + test_pub df5/dcp!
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

V053D_CFG = json.loads(Path(__file__).resolve().parents[2] / "/configs/v053d_live_slg.json"[1:].read_text())["pipeline_config"]


def feed_zscore_matrix(X: np.ndarray, m: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if X.ndim == 1:
        X = X[:, None]
    out = np.empty_like(X, dtype=np.float32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        blk = X[s:e]
        mu = blk.mean(axis=0, keepdims=True)
        sd = np.maximum(blk.std(axis=0, keepdims=True), 1e-4)
        out[s:e] = np.clip((blk - mu) / sd, -5.0, 5.0)
    return out


def show(tag, res, ref, ctx):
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
        f"  {tag:34s} | dALL={da:+.5f}±{se:.5f} dPUB={res['pub']-ref['pub']:+.5f} dPRV={res['prv']-ref['prv']:+.5f} "
        f"dFWD={dfwd:+.5f} dNF={res['nf']-ref['nf']:+.5f} | dQ={res['q']-ref['q']:+.5f} dQl={res['ql']-ref['ql']:+.5f} "
        f"dH1={h1_c-h1_r:+.5f} | fl={fl['flips']:4d}({fl['pct']:4.1f}%) df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", action="append", required=True, help="TAG:VAL_NPY:TEST_NPY")
    a = ap.parse_args()

    t0 = time.time()
    ctx = load_all_assets()
    A = ctx["A"]
    m_v, m_t = A["m_v"], A["m_t"]
    base_xv = A["XQv"].copy()
    base_xt = A["XQt"].copy()

    ref = evaluate_config(ctx, "REF_v053d_exact", copy.deepcopy(V053D_CFG))
    print(f"[REF v053d] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f} n_XQv={base_xv.shape[1]}", flush=True)

    packs = []
    for spec in a.pack:
        tag, vp, tp = spec.split(":")
        xv = feed_zscore_matrix(np.load(vp), m_v)
        xt = feed_zscore_matrix(np.load(tp), m_t)
        # Drop constant-zero columns
        keep = (xv.std(axis=0) > 1e-4) & (xt.std(axis=0) > 1e-4)
        xv, xt = xv[:, keep], xt[:, keep]
        packs.append((tag, xv, xt))
        # Individual pack audit
        A["XQv"] = np.hstack([base_xv, xv]).astype(np.float32)
        A["XQt"] = np.hstack([base_xt, xt]).astype(np.float32)
        res = evaluate_config(ctx, f"+{tag}({xv.shape[1]}c)", copy.deepcopy(V053D_CFG), verbose=False)
        show(f"+{tag}({xv.shape[1]}c)", res, ref, ctx)

    if len(packs) > 1:
        A["XQv"] = np.hstack([base_xv] + [p[1] for p in packs]).astype(np.float32)
        A["XQt"] = np.hstack([base_xt] + [p[2] for p in packs]).astype(np.float32)
        tot_c = sum(p[1].shape[1] for p in packs)
        res = evaluate_config(ctx, f"+ALL_PACKS({tot_c}c)", copy.deepcopy(V053D_CFG), verbose=False)
        show(f"+ALL_PACKS({tot_c}c)", res, ref, ctx)

    print(f"\n[DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
