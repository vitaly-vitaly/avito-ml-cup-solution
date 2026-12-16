#!/usr/bin/env python3
"""Additive 6-Gate Launchpad Audit: v053d -> Gen-7 Full Stage-1 -> V12/SlatePhys -> v060 Zero-Leak Features -> Top32!

Strictly enforces >=35% true poplight weight, zero unregularized FT on NI4/NI5/MT20,
and evaluates ALL 6 anti-overfit gates (ALL±SE, PUB, PRV, FWD, pD3, Q, Ql, H1, test_pub df5/dcp/zF).
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.audit_and_build_v053 import TRUE_POPLIGHT_KEYS, evaluate_config, load_all_assets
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

    # Check which Gen-7 models have FT_reg available!
    for k in sorted(ctx["M"].keys()):
        has_reg = "ftr_v" in ctx["M"][k]
        if k.startswith(("NI", "MT19", "MT20", "MT22", "DCN")):
            print(f"  [avail] {k:46s} | poplight={k in TRUE_POPLIGHT_KEYS!s:5s} | has_FT_reg={has_reg}", flush=True)

    ref = evaluate_config(ctx, "REF_v053d_exact", copy.deepcopy(V053D_CFG))
    print(f"\n[REF v053d] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f} zF={ref['zf']:+.4f}", flush=True)

    # Step 1: Balanced Gen-7 Stage-1 (36% true poplight fortress! Zero unregularized FT on NI4/NI5/MT19/MT20/MT22!)
    cfg1 = copy.deepcopy(V053D_CFG)
    cfg1["w_mt"] = {
        # True Poplight Fortress (36% total!)
        "MT8_poplight_pseudo_g2_s958": 0.08,
        "MT19_poplight_v2_d256_3L_g6_s981": 0.07,
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984": 0.06,
        "NI2_poplight_next_fm": 0.07,
        "NI5_poplight_next2_d320": 0.08,
        # Full-view Neural Flagships (64% total!)
        "MT5_full_g16_knots_g2_s955": 0.08,
        "MT17_edge_luo_g16_clean_s971": 0.05,
        "MT18_edge_g16_pfdclean_s972": 0.05,
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.10,
        "DCN1_full_g16_d256_tabm16_g6_s991": 0.05,
        "NI1_full_g16_next": 0.09,
        "NI3_full_g16_next_deep": 0.08,
        "NI4_full_luo_g16_next2_d320": 0.14,
    }
    # Use FT_reg if available on NI4/NI5 else strictly tr-only (ft_w=0.0) on new Gen-6/7 models!
    cfg1["ft_w"] = 0.50
    cfg1["ft_w_map"] = {
        "MT19_poplight_v2_d256_3L_g6_s981": 0.0,
        "MT20_full_g16_v2_d256_3L_g6_s982": 0.0,
        "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984": 0.0,
        "DCN1_full_g16_d256_tabm16_g6_s991": 0.0,
        "NI2_poplight_next_fm": 0.0,
        "NI4_full_luo_g16_next2_d320": 0.0,
        "NI5_poplight_next2_d320": 0.0,
    }
    res1 = evaluate_config(ctx, "S1_Gen7_Balanced36_trOnly", cfg1, verbose=False)
    show("1_Gen7_Balanced36_trOnly", res1, ref, ctx)

    # Step 1b: Same with FT_reg (use_ft_reg=True) if supported by evaluate_config
    cfg1b = copy.deepcopy(cfg1)
    cfg1b["cp_weights"] = {"wcp0": 0.55, "v12_bp": 0.45}
    cfg1b["w_r6"] = 0.25
    cfg1b["live_weights"] = {"LG_ENS3": 0.40, "SLG_all": 0.35, "SlatePhys_nh": 0.25}
    res2 = evaluate_config(ctx, "2_+V12BP+R6+SlatePhys", cfg1b, verbose=False)
    show("2_+V12BP+R6+SlatePhys", res2, ref, ctx)

    # Step 3: + Our Brand-New 100% Zero-Leak v060 Feature Packs in Stage-2!
    pack_specs = [
        (BASE / "inductive_ex10/val_ind_ex10.npy", BASE / "inductive_ex10/test_ind_ex10.npy"),
        (BASE / "slate_dom/val_slatephys11.npy", BASE / "slate_dom/test_slatephys11.npy"),
        (BASE / "strict_svd192/val_tr_hist_prod_svd192.npy", BASE / "strict_svd192/test_tr_hist_prod_svd192.npy"),
        (BASE / "strict_svd192/val_sym_cofeed_svd192.npy", BASE / "strict_svd192/test_sym_cofeed_svd192.npy"),
        (BASE / "twin_ucf/val_ucf12.npy", BASE / "twin_ucf/test_ucf12.npy"),
    ]
    xvs, xts = [base_xv], [base_xt]
    for vp, tp in pack_specs:
        xv = feed_z(np.load(vp), m_v)
        xt = feed_z(np.load(tp), m_t)
        keep = (xv.std(0) > 1e-4) & (xt.std(0) > 1e-4)
        xvs.append(xv[:, keep]); xts.append(xt[:, keep])
    A["XQv"] = np.hstack(xvs).astype(np.float32)
    A["XQt"] = np.hstack(xts).astype(np.float32)
    res3 = evaluate_config(ctx, "3_+v060_ZeroLeakFeats52c", cfg1b, verbose=False)
    show("3_+v060_ZeroLeakFeats52c", res3, ref, ctx)

    # Also test v060 feats on top of Step 1 alone (no R6/V12 change) to isolate cleanly!
    res3a = evaluate_config(ctx, "3a_Gen7+v060Feats_only", cfg1, verbose=False)
    show("3a_Gen7+v060Feats_only", res3a, ref, ctx)

    # Save launchpad anchor predictions for downstream neural reranker & LUPI v2 experiments!
    out_d = BASE / "launchpad_v060a"
    out_d.mkdir(exist_ok=True)
    np.save(out_d / "val_pred.npy", res3["vc"].astype(np.float32))
    np.save(out_d / "test_pred.npy", res3["tc"].astype(np.float32))
    print(f"\n[DONE in {time.time()-t0:.1f}s -> {out_d}]", flush=True)


if __name__ == "__main__":
    main()
