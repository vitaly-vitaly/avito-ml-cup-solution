#!/usr/bin/env python3
"""6-Gate Audit of Upgraded v060 Clean Anchor with ALL Individually Verified Zero-Leak Feature Packs:
  Base Clean47c: ind_ex10 + tr_prod192 + sym_cofeed192 + ucf12 + fdecomp6
  New Verified Inductive/Behavioral Packs:
    + ui_ind6       (user_embedding -> category + bilinear, +2.15σ)
    + sem_markov    (8192-codebook c2_exact_et2p +2.63σ, c2_exact_rec +2.18σ, c1_clift_max +2.08σ)
    + behav3_ex     (BehavMetric-128 max/top3/samecat: +2.70σ ALL / +2.38σ LATE, +0.00017 FWD, dcp=+0.027!)
    + behav_ind     (100% inductive pure behavioral exemplars & slate: +2.31σ LATE!)
    + found_top4    (584M RoPE Foundation top zero-shot cols: f_z_s1 +2.11σ, f_sfar +1.96σ, f_mi0 +2.00σ, f_sraw +1.99σ)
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
        b = X[s:e]
        out[s:e] = np.clip((b - b.mean(0, keepdims=True)) / np.maximum(b.std(0, keepdims=True), 1e-4), -5.0, 5.0)
    return out


def show(tag, res, ref, ctx):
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
    t0 = time.time()
    ctx = load_all_assets()
    A = ctx["A"]
    m_v, m_t = A["m_v"], A["m_t"]
    base_xv, base_xt = A["XQv"].copy(), A["XQt"].copy()
    ref = evaluate_config(ctx, "REF_v053d", copy.deepcopy(V053D_CFG), verbose=False)
    print(f"[REF v053d] ALL={ref['all']:.5f} PUB={ref['pub']:.5f} PRV={ref['prv']:.5f} FWD={ref['fwd']:.5f} Q={ref['q']:.5f} Ql={ref['ql']:.5f}", flush=True)

    def load_pack(vp, tp, cols=None):
        xv = np.load(vp).astype(np.float32)
        xt = np.load(tp).astype(np.float32)
        if cols is not None:
            xv = xv[:, cols]; xt = xt[:, cols]
        xv = feed_z(xv, m_v); xt = feed_z(xt, m_t)
        keep = (xv.std(0) > 1e-4) & (xt.std(0) > 1e-4)
        return xv[:, keep], xt[:, keep]

    p_clean47 = [
        load_pack(BASE / "inductive_ex10/val_ind_ex10.npy", BASE / "inductive_ex10/test_ind_ex10.npy"),
        load_pack(BASE / "strict_svd192/val_tr_hist_prod_svd192.npy", BASE / "strict_svd192/test_tr_hist_prod_svd192.npy"),
        load_pack(BASE / "strict_svd192/val_sym_cofeed_svd192.npy", BASE / "strict_svd192/test_sym_cofeed_svd192.npy"),
        load_pack(BASE / "twin_ucf/val_ucf12.npy", BASE / "twin_ucf/test_ucf12.npy"),
        load_pack(BASE / "f_decomp/val_fdecomp6.npy", BASE / "f_decomp/test_fdecomp6.npy"),
    ]
    p_ui = load_pack(BASE / "v060_feats_fp16/val_ui_ind6.npy", BASE / "v060_feats_fp16/test_ui_ind6.npy", cols=[0, 2, 4])
    p_sm = load_pack(BASE / "v060_feats_fp16/val_sem_markov.npy", BASE / "v060_feats_fp16/test_sem_markov.npy")
    p_b3 = load_pack(BASE / "outputs/behav_metric/val_behav12.npy", BASE / "outputs/behav_metric/test_behav12.npy", cols=[6, 7, 8])
    p_bi = load_pack(BASE / "v060_feats_fp16/val_behav_ind.npy", BASE / "v060_feats_fp16/test_behav_ind.npy")
    p_f4 = load_pack(BASE / "outputs/foundation_rope_584m/val_found12.npy", BASE / "outputs/foundation_rope_584m/test_found12.npy", cols=[1, 4, 6, 8])

    # Individual new pack checks first
    for nm, pk in [("v053d+ui_ind3", [p_ui]), ("v053d+sem_markov3", [p_sm]), ("v053d+behav_ind6", [p_bi]), ("v053d+found4", [p_f4])]:
        A["XQv"] = np.hstack([base_xv] + [x[0] for x in pk]).astype(np.float32)
        A["XQt"] = np.hstack([base_xt] + [x[1] for x in pk]).astype(np.float32)
        r = evaluate_config(ctx, nm, copy.deepcopy(V053D_CFG), verbose=False)
        show(nm, r, ref, ctx)

    # Combined Clean47 + New Packs!
    comb_packs = p_clean47 + [p_ui, p_sm, p_b3, p_bi]
    A["XQv"] = np.hstack([base_xv] + [x[0] for x in comb_packs]).astype(np.float32)
    A["XQt"] = np.hstack([base_xt] + [x[1] for x in comb_packs]).astype(np.float32)
    r_all = evaluate_config(ctx, "A_v060_Gold62c", copy.deepcopy(V053D_CFG), verbose=False)
    show("A_v060_Gold62c", r_all, ref, ctx)

    # Export upgraded clean anchor A_v060_Gold62c!
    out_d = BASE / "clean_anchors"
    out_d.mkdir(exist_ok=True)
    np.save(out_d / "val_A_v060_gold62.npy", r_all["vc"].astype(np.float32))
    np.save(out_d / "test_A_v060_gold62.npy", r_all["tc"].astype(np.float32))
    print(f"[DONE] Saved clean_anchors/{{val,test}}_A_v060_gold62.npy ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
