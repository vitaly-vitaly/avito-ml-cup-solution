#!/usr/bin/env python3
"""6-Gate Audit of Clean v060 Pre-Gen9 Anchor:
  - Uses FT_reg_NI1, FT_reg_NI3, FT_reg_NI4 (clean regularized FT!) + >=35% poplight fortress
  - Keeps v053d's verified cp_weights (wcp0=1.0), w_r6=0.0, live_weights (LG_ENS3=0.45, SLG_all=0.35)
  - Adds ONLY individually ALL+FWD+Q-positive zero-leak packs to Stage-2 linear QSM:
      ind_ex10 (+0.00054 FWD) + tr_prod192 (+0.00035 PRV) + sym_cofeed192 (+0.00024 FWD)
      + twin_ucf12 (+0.00039 FWD) + fdecomp6 (+2.06σ polar_std_f1)
"""
from __future__ import annotations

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

BASE = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
V053D_CFG = json.loads(Path(__file__).resolve().parents[2] / "/configs/v053d_live_slg.json"[1:].read_text())["pipeline_config"]


def feed_z(X: np.ndarray, m: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if X.ndim == 1:
        X = X[:, None]
    out = np.empty_like(X, dtype=np.float32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        blk = X[s:e]
        out[s:e] = np.clip((blk - blk.mean(0, keepdims=True)) / np.maximum(blk.std(0, keepdims=True), 1e-4), -5.0, 5.0)
    return out


def show(tag, res, ref, ctx):
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t = A["y_v"], A["m_v"], A["m_t"]
    cl = B["cl"]
    h1_r = hit_at_1(y_v, ref["vc"], m_v, m_v > 0)
    h1_c = hit_at_1(y_v, res["vc"], m_v, m_v > 0)
    da, se = paired(res["nd"] - ref["nd"], cluster=cl)
    fl = audit_top1_flips_pub(res["tc"], ref["tc"], m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
    p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], res["s1_vo"], res["wcp_v"], ref["s1_vo"], ref["wcp_v"])
    print(
        f"  {tag:34s} | ALL={res['all']:.5f}({da:+.5f}±{se:.5f}) PUB={res['pub']-ref['pub']:+.5f} PRV={res['prv']-ref['prv']:+.5f} "
        f"FWD={res['fwd']-ref['fwd']:+.5f} | Q={res['q']-ref['q']:+.5f} Ql={res['ql']-ref['ql']:+.5f} H1={h1_c-h1_r:+.5f} "
        f"| pD3={p3['priv_d3_dNDCG']:+.5f} | fl={fl['flips']:4d}({fl['pct']:4.1f}%) df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} zF={res['zf']:+.4f}",
        flush=True,
    )


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A = ctx["A"]
    m_v, m_t = A["m_v"], A["m_t"]
    base_xv, base_xt = A["XQv"].copy(), A["XQt"].copy()

    ref = evaluate_config(ctx, "REF_v053d_exact", copy.deepcopy(V053D_CFG))
    print(f"[REF v053d] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f}", flush=True)

    # 1. Exact v053d + ONLY clean 47-col positive zero-leak Stage-2 packs (ind_ex10 + tr_prod192 + sym_cofeed192 + ucf12 + fdecomp6)
    pack_specs = [
        (BASE / "inductive_ex10/val_ind_ex10.npy", BASE / "inductive_ex10/test_ind_ex10.npy"),
        (BASE / "strict_svd192/val_tr_hist_prod_svd192.npy", BASE / "strict_svd192/test_tr_hist_prod_svd192.npy"),
        (BASE / "strict_svd192/val_sym_cofeed_svd192.npy", BASE / "strict_svd192/test_sym_cofeed_svd192.npy"),
        (BASE / "twin_ucf/val_ucf12.npy", BASE / "twin_ucf/test_ucf12.npy"),
        (BASE / "f_decomp/val_fdecomp6.npy", BASE / "f_decomp/test_fdecomp6.npy"),
    ]
    xvs, xts = [base_xv], [base_xt]
    for vp, tp in pack_specs:
        xv = feed_z(np.load(vp), m_v)
        xt = feed_z(np.load(tp), m_t)
        keep = (xv.std(0) > 1e-4) & (xt.std(0) > 1e-4)
        xvs.append(xv[:, keep]); xts.append(xt[:, keep])
    A["XQv"] = np.hstack(xvs).astype(np.float32)
    A["XQt"] = np.hstack(xts).astype(np.float32)

    res_s2 = evaluate_config(ctx, "A_v053d+Clean47c", copy.deepcopy(V053D_CFG), verbose=False)
    show("A_v053d+Clean47c", res_s2, ref, ctx)

    # 2. Add NI4 (with FT_reg_NI4!) + NI5 (tr_only) + MT20 (tr_only) keeping 35% poplight & FT_reg on NI1/NI3/NI4!
    cfg_b = copy.deepcopy(V053D_CFG)
    cfg_b["w_mt"] = {
        # Poplight fortress (35%):
        "MT2_poplight_s952": 0.04,
        "MT6_poplight_g2_s956": 0.06,
        "MT8_poplight_pseudo_g2_s958": 0.13,
        "NI2_poplight_next_fm": 0.05,
        "NI5_poplight_next2_d320": 0.07,
        # Full-view flagships (65%):
        "MT4_full_luo_knots_g2_s954": 0.06,
        "MT5_full_g16_knots_g2_s955": 0.11,
        "MT17_edge_luo_g16_clean_s971": 0.05,
        "MT18_edge_g16_pfdclean_s972": 0.05,
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.07,
        "NI1_full_g16_next": 0.10,
        "NI3_full_g16_next_deep": 0.09,
        "NI4_full_luo_g16_next2_d320": 0.12,
    }
    cfg_b["ft_reg_keys"] = ["NI1_full_g16_next", "NI3_full_g16_next_deep", "NI4_full_luo_g16_next2_d320"]
    cfg_b["ft_w_map"] = {
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.0,
        "NI2_poplight_next_fm": 0.0,
        "NI5_poplight_next2_d320": 0.0,
    }
    res_b = evaluate_config(ctx, "B_v053d+NI4FTreg+Clean47c", cfg_b, verbose=False)
    show("B_v053d+NI4FTreg+Clean47c", res_b, ref, ctx)

    # Save BOTH anchors so we can run Top-32 Pairwise LambdaNDCG directly on top of them!
    out_d = BASE / "clean_anchors"
    out_d.mkdir(exist_ok=True)
    np.save(out_d / "val_A_v053d_clean47.npy", res_s2["vc"].astype(np.float32))
    np.save(out_d / "test_A_v053d_clean47.npy", res_s2["tc"].astype(np.float32))
    np.save(out_d / "val_B_ni4ftreg_clean47.npy", res_b["vc"].astype(np.float32))
    np.save(out_d / "test_B_ni4ftreg_clean47.npy", res_b["tc"].astype(np.float32))
    print(f"[DONE in {time.time()-t0:.1f}s -> {out_d}]", flush=True)


if __name__ == "__main__":
    main()
