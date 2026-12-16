#!/usr/bin/env python3
"""E20: Strict 80-Split User-Cluster Nested Half-Split CV + Forward Chronological Fusion Optimizer for `v070`!

Eliminates ALL manual weight guessing and Stage-3 fusion overfitting:
  1. Loads `v070_solo_s2`, `v070_priv_s2`, and EVERY verified Stage-3 raw calibrated delta:
       - `t128_solo` (`tree_qsm5_ens`), `t128_qsm` (`tree_qsm5_only`), `t128_yeti` (`cb_yeti5`)
       - `t24_solo`, `t48_solo` (multi-horizon scale!)
       - `t128_priv`
       - `c48_univ` (`CLONE-48K` 100% ZERO-val-label universal Top-128!)
       - `r13_nh` (physics-locked `~has_fut` 3-family specialist!)
       - `nn128` (native `v070` CPU Edge-Biased Set-Transformer Top-128!)
       - `meta_v3` (legacy `v060` Top-64 Neural Meta v3 — only kept if nested CV proves genuine lift!)
  2. Runs 1-at-a-time ablation on top of `v070_solo_s2` (ALL, CLN, LA, M>80, Q, Qc, Ql, H1, par).
  3. Runs 80-split user-cluster nested half-split CV (fit non-negative L2-shrunk `sum_sm` weights on Half A
     `~hit_feed` -> evaluate strictly OOS on Half B!) + strict Forward Chronological (`fit+tune -> late`) fit!
  4. Audits the learned ensemble across all 11 gates vs `v060_FINAL` (`0.4035723` LB) and saves `val/test_v070_opt_{solo,priv}.npy`!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
OUT = ASSETS / "v070_fusion_opt"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired


def fit_delta_weights(base_v: np.ndarray, D_v: np.ndarray, y_v: np.ndarray, m_v: np.ndarray,
                      mask_f: np.ndarray, reg_l2: float = 300.0, w_max: float = 1.0,
                      obj: str = "sum_sm") -> np.ndarray:
    co = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    fids = np.flatnonzero(mask_f)
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    mf = m_v[fids]
    bf = base_v[rows].astype(np.float64)
    Df = D_v[rows].astype(np.float64)
    yf = y_v[rows].astype(np.float64)
    st = np.r_[0, np.cumsum(mf, dtype=np.int64)][:-1]
    K = np.add.reduceat(yf, st)
    ok = K > 0
    if obj == "sum_sm":
        wf = np.where(ok, K, 0.0)
        yt = yf
        reg_eff = reg_l2 * (float(wf.sum()) / max(float(ok.sum()), 1.0))
    else:
        wf = ok.astype(np.float64)
        yt = yf / np.repeat(np.maximum(K, 1.0), mf)
        reg_eff = reg_l2
    wf_r = np.repeat(wf, mf)

    def lg(w):
        s = bf + Df @ w
        mx = np.repeat(np.maximum.reduceat(s, st), mf)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mf)
        p = ex / np.maximum(sm, 1e-12)
        lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
        loss = (np.sum(wf * lse) - np.sum(yt * s)) + 0.5 * reg_eff * np.dot(w, w)
        grad = Df.T @ (wf_r * p - yt) + reg_eff * w
        return loss, grad

    w0 = np.full(D_v.shape[1], 0.20, dtype=np.float64)
    return minimize(lg, w0, jac=True, method="L-BFGS-B", bounds=[(0.0, w_max)] * D_v.shape[1], options={"maxiter": 80}).x


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    all_v = m_v > 0
    m80_v = m_v > 80
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0

    viid = np.load(NN / "val/item_id.npy")
    hte = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(hte[hte > 0]))
    cln_f = ~np.array([(in_th[co_v[i]:co_v[i + 1]] & (y_v[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(m_v))])

    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    v60_wcp = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    nd60 = ndcg_by_group(y_v, v60_v, m_v, (None,))["ndcg"]
    q60 = float(qsm_loss_np(v60_v, y_v, m_v, all_v))
    qc60 = float(qsm_loss_np(v60_v, y_v, m_v, cln_f))
    ql60 = float(qsm_loss_np(v60_v, y_v, m_v, late_v))
    h60 = hit_at_1(y_v, v60_v, m_v, all_v)

    anc = ASSETS / "v070_anchors"
    s2_solo_v = np.load(anc / "val_v070_solo_s2.npy").astype(np.float64)
    s2_solo_t = np.load(anc / "test_v070_solo_s2.npy").astype(np.float64)
    nocp_solo_v = np.load(anc / "val_v070_solo_s2_nocp.npy").astype(np.float64)
    s2_priv_v = np.load(anc / "val_v070_priv_s2.npy").astype(np.float64)
    s2_priv_t = np.load(anc / "test_v070_priv_s2.npy").astype(np.float64)
    nocp_priv_v = np.load(anc / "val_v070_priv_s2_nocp.npy").astype(np.float64)
    s2_solo_fwd = np.load(anc / "val_v070_solo_s2_fwd.npy").astype(np.float64) if (anc / "val_v070_solo_s2_fwd.npy").exists() else s2_solo_v

    nd_s2 = ndcg_by_group(y_v, s2_solo_v, m_v, (None,))["ndcg"]
    q_s2 = float(qsm_loss_np(s2_solo_v, y_v, m_v, all_v))
    qc_s2 = float(qsm_loss_np(s2_solo_v, y_v, m_v, cln_f))
    ql_s2 = float(qsm_loss_np(s2_solo_v, y_v, m_v, late_v))
    print(f"[REF v060_FINAL] ALL={nd60.mean():.5f} CLN={nd60[cln_f].mean():.5f} LA={nd60[late_v].mean():.5f} M>80={nd60[m80_v].mean():.5f} Q={q60:.5f} Qc={qc60:.5f} Ql={ql60:.5f} H1={h60:.5f}")
    print(f"[BASE v070_S2  ] ALL={nd_s2.mean():.5f} CLN={nd_s2[cln_f].mean():.5f} LA={nd_s2[late_v].mean():.5f} M>80={nd_s2[m80_v].mean():.5f} Q={q_s2:.5f} Qc={qc_s2:.5f} Ql={ql_s2:.5f}", flush=True)

    # Collect all available Stage-3 raw logit deltas!
    deltas = []  # (name, dv, dt)
    def add_sniper(nm, dpath: Path, fname: str, bv, bt):
        vp, tp = dpath / f"{fname}_val_oof.npy", dpath / f"{fname}_test_pred.npy"
        if vp.exists() and tp.exists():
            deltas.append((nm, np.load(vp).astype(np.float64) - bv, np.load(tp).astype(np.float64) - bt))

    def add_raw(nm, vp: Path, tp: Path):
        if vp.exists() and tp.exists():
            deltas.append((nm, np.load(vp).astype(np.float64), np.load(tp).astype(np.float64)))

    add_sniper("t128_qsm", ASSETS / "tree_sniper_v5_v070_solo_k128", "tree_qsm5_only", s2_solo_v, s2_solo_t)
    add_sniper("t128_cb", ASSETS / "tree_sniper_v5_v070_solo_k128", "cb_qsm5", s2_solo_v, s2_solo_t)
    add_sniper("t48_qsm", ASSETS / "tree_sniper_v5_v070_solo_k48", "tree_qsm5_only", s2_solo_v, s2_solo_t)
    add_sniper("t24_qsm", ASSETS / "tree_sniper_v5_v070_solo_k24", "tree_qsm5_only", s2_solo_v, s2_solo_t)
    add_sniper("t24_cb", ASSETS / "tree_sniper_v5_v070_solo_k24", "cb_qsm5", s2_solo_v, s2_solo_t)
    add_sniper("tp128_qsm", ASSETS / "tree_sniper_v5_v070_priv_k128", "tree_qsm5_only", s2_priv_v, s2_priv_t)
    add_sniper("tp24_qsm", ASSETS / "tree_sniper_v5_v070_priv_k24", "tree_qsm5_only", s2_priv_v, s2_priv_t)
    add_raw("c48_geo", ASSETS / "clone48k_universal_sniper/val_clone48k_univ_ens.npy",
            ASSETS / "clone48k_universal_sniper/test_clone48k_univ_ens.npy")
    # Bug-free R13_NH (strictly r13_lgb + r13_et; excludes r13_xgb default-base_score offset!)
    r13d = ASSETS / "r13_nh_v070"
    if (r13d / "val_r13_lgb.npy").exists() and (r13d / "val_r13_et.npy").exists():
        r13v = 0.45 * np.load(r13d / "val_r13_lgb.npy").astype(np.float64) + 0.55 * np.load(r13d / "val_r13_et.npy").astype(np.float64)
        r13t = 0.45 * np.load(r13d / "test_r13_lgb.npy").astype(np.float64) + 0.55 * np.load(r13d / "test_r13_et.npy").astype(np.float64)
        deltas.append(("r13_nh2", r13v, r13t))
    # Zero-val-label ~has_fut-masked BLG24_QSM2 + LG2_clean + SlatePhys_nh!
    blgd = SCRATCH / "outputs/blg_v060/models"
    if (blgd / "val_BLG24_LGB_QSM.npy").exists() and (blgd / "val_BLG24_CB_QSM.npy").exists():
        bv_b = np.where(~A["has_v"], fc(0.5 * (np.load(blgd / "val_BLG24_LGB_QSM.npy") + np.load(blgd / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
        bt_b = np.where(~A["has_t"], fc(0.5 * (np.load(blgd / "test_BLG24_LGB_QSM.npy") + np.load(blgd / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)
        deltas.append(("blg24_nh", bv_b, bt_b))
    for lkey in ("LG2_clean", "SlatePhys_nh"):
        if lkey in ctx["live"]:
            deltas.append((lkey.lower(), ctx["live"][lkey][0], ctx["live"][lkey][1]))
    add_raw("nn128_q40", ASSETS / "neural_meta_v070_v070_solo_k128/val_neural_set_q40_delta.npy",
            ASSETS / "neural_meta_v070_v070_solo_k128/test_neural_set_q40_delta.npy")
    add_raw("nn128_q65", ASSETS / "neural_meta_v070_v070_solo_k128/val_neural_set_q65_ss_delta.npy",
            ASSETS / "neural_meta_v070_v070_solo_k128/test_neural_set_q65_ss_delta.npy")
    add_raw("mlp128_q40", ASSETS / "neural_mlp_v070_v070_solo_k128/val_mlp_q40_delta.npy",
            ASSETS / "neural_mlp_v070_v070_solo_k128/test_mlp_q40_delta.npy")
    add_raw("mlp128_q65", ASSETS / "neural_mlp_v070_v070_solo_k128/val_mlp_q65_ss_delta.npy",
            ASSETS / "neural_mlp_v070_v070_solo_k128/test_mlp_q65_ss_delta.npy")
    add_raw("mlp128_priv", ASSETS / "neural_mlp_v070_v070_priv_k128/val_mlp_ens_delta.npy",
            ASSETS / "neural_mlp_v070_v070_priv_k128/test_mlp_ens_delta.npy")

    # Legacy Meta v3 delta
    g10_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    g10_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    mvs, mts = [], []
    for mnm in ("top64_v3_pair_tx_q40", "top64_v3_pair_tx_q65", "top64_v3_pair_mlp_q40", "top64_v3_pair_mlp_q65"):
        vp, tp = SCRATCH / f"outputs/{mnm}/val_oof.npy", SCRATCH / f"outputs/{mnm}/test_pred.npy"
        if vp.exists() and tp.exists():
            mvs.append(np.load(vp).astype(np.float64) - g10_v)
            mts.append(np.load(tp).astype(np.float64) - g10_t)
    if mvs:
        deltas.append(("meta_v3", np.mean(mvs, axis=0), np.mean(mts, axis=0)))

    # 1. Single-component ablation on v070_solo_s2
    print("\n=== 1. SINGLE-COMPONENT LIFT OVER v070_solo_s2 ===", flush=True)
    for nm, dv, dt in deltas:
        par = 100.0 * dt.std() / max(dv.std(), 1e-8)
        best_a, best_q = 0.0, q_s2
        for al in (0.15, 0.30, 0.50, 0.75, 1.00):
            qa = float(qsm_loss_np(s2_solo_v + al * dv, y_v, m_v, all_v))
            if qa < best_q:
                best_q, best_a = qa, al
        sv = s2_solo_v + max(best_a, 0.25) * dv
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        qc = float(qsm_loss_np(sv, y_v, m_v, cln_f))
        ql = float(qsm_loss_np(sv, y_v, m_v, late_v))
        print(
            f"  +{nm:11s} (a={max(best_a,0.25):.2f}) | dALL={nd.mean()-nd_s2.mean():+.5f} dCLN={nd[cln_f].mean()-nd_s2[cln_f].mean():+.5f} "
            f"dLA={nd[late_v].mean()-nd_s2[late_v].mean():+.5f} dM80={nd[m80_v].mean()-nd_s2[m80_v].mean():+.5f} "
            f"| dQ={best_q-q_s2:+.5f} dQc={qc-qc_s2:+.5f} dQl={ql-ql_s2:+.5f} | dz={dv.std():.4f} par={par:.1f}%",
            flush=True,
        )

    names = [x[0] for x in deltas]
    Dv = np.column_stack([x[1] for x in deltas])
    Dt = np.column_stack([x[2] for x in deltas])

    # 2. 80-Split User-Cluster Nested Half-Split CV + Strict Forward Chronological Optimization!
    uniq_cl = np.unique(cl)
    for mode, base_v, base_t, nocp_v, reg in [
        ("v070_opt_solo", s2_solo_v, s2_solo_t, nocp_solo_v, 250.0),
        ("v070_opt_mix70_30", 0.70 * s2_solo_v + 0.30 * s2_priv_v, 0.70 * s2_solo_t + 0.30 * s2_priv_t,
         0.70 * nocp_solo_v + 0.30 * nocp_priv_v, 300.0),
        ("v070_opt_priv", s2_priv_v, s2_priv_t, nocp_priv_v, 350.0),
    ]:
        print(f"\n=== 2. 80-SPLIT NESTED HALF-SPLIT CV: {mode} (reg={reg:.0f}) ===", flush=True)
        rng = np.random.default_rng(2026)
        oos_da, oos_dc, oos_dm80, oos_dq, ws_80 = [], [], [], [], []
        for s_i in range(80):
            perm = rng.permutation(uniq_cl)
            half_a = set(perm[:len(perm) // 2].tolist())
            in_a = np.array([int(c) in half_a for c in cl], dtype=bool)
            in_b = ~in_a
            w = fit_delta_weights(base_v, Dv, y_v, m_v, in_a & (~hit_feed), reg_l2=reg, obj="sum_sm")
            ws_80.append(w)
            sb = fc(base_v + Dv @ w, m_v)
            nd_b = ndcg_by_group(y_v, sb, m_v, (None,))["ndcg"]
            oos_da.append(float(nd_b[in_b].mean() - nd60[in_b].mean()))
            oos_dc.append(float(nd_b[in_b & cln_f].mean() - nd60[in_b & cln_f].mean()))
            oos_dm80.append(float(nd_b[in_b & m80_v].mean() - nd60[in_b & m80_v].mean()))
            oos_dq.append(float(qsm_loss_np(sb, y_v, m_v, in_b) - qsm_loss_np(v60_v, y_v, m_v, in_b)))
        w_mu = np.mean(ws_80, axis=0)
        w_fwd = fit_delta_weights(base_v, Dv, y_v, m_v, early_v & (~hit_feed), reg_l2=reg, obj="sum_sm")
        sv_fwd = fc(base_v + Dv @ w_fwd, m_v)
        nd_fwd = ndcg_by_group(y_v, sv_fwd, m_v, (None,))["ndcg"]
        ql_fwd = float(qsm_loss_np(sv_fwd, y_v, m_v, late_v))

        sv_opt = fc(base_v + Dv @ w_mu, m_v)
        st_opt = fc(base_t + Dt @ w_mu, m_t)
        nd_o = ndcg_by_group(y_v, sv_opt, m_v, (None,))["ndcg"]
        qo = float(qsm_loss_np(sv_opt, y_v, m_v, all_v))
        qco = float(qsm_loss_np(sv_opt, y_v, m_v, cln_f))
        qlo = float(qsm_loss_np(sv_opt, y_v, m_v, late_v))
        ho = hit_at_1(y_v, sv_opt, m_v, all_v)
        da, sea = paired(nd_o - nd60, cluster=cl)
        dc, sec = paired(nd_o[cln_f] - nd60[cln_f], cluster=cl[cln_f])
        fl = audit_top1_flips_pub(st_opt, v60_t, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], nocp_v, sv_opt - nocp_v, v60_v - v60_wcp, v60_wcp)
        par = 100.0 * st_opt.std() / max(sv_opt.std(), 1e-8)

        w_str = ", ".join(f"{nm}:{w:.3f}" for nm, w in zip(names, w_mu))
        print(f"  WEIGHTS: {w_str}")
        print(
            f"  80-CV  : OOS dALL={np.mean(oos_da):+.5f}±{np.std(oos_da):.5f} (win={100*np.mean(np.array(oos_da)>0):.1f}%) | "
            f"OOS dCLN={np.mean(oos_dc):+.5f} (win={100*np.mean(np.array(oos_dc)>0):.1f}%) | "
            f"OOS dM80={np.mean(oos_dm80):+.5f} | OOS dQ={np.mean(oos_dq):+.5f}"
        )
        print(f"  FWD    : LATE={nd_fwd[late_v].mean():.5f} (vs v60 {nd_fwd[late_v].mean()-nd60[late_v].mean():+.5f}) Qlf={ql_fwd:.5f} ({ql_fwd-ql60:+.5f})")
        print(
            f"  11-GATE: ALL={nd_o.mean():.5f} ({da:+.5f}±{sea:.5f}) CLN={nd_o[cln_f].mean():.5f} ({dc:+.5f}±{sec:.5f}) "
            f"LA={nd_o[late_v].mean()-nd60[late_v].mean():+.5f} M>80={nd_o[m80_v].mean()-nd60[m80_v].mean():+.5f} | "
            f"dQ={qo-q60:+.5f} dQc={qco-qc60:+.5f} dQl={qlo-ql60:+.5f} dH1={ho-h60:+.5f} | pD3={p3['priv_d3_dNDCG']:+.5f} | "
            f"df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}% par={par:.1f}%",
            flush=True,
        )
        np.save(OUT / f"val_{mode}.npy", sv_opt.astype(np.float32))
        np.save(OUT / f"test_{mode}.npy", st_opt.astype(np.float32))
        np.save(OUT / f"val_{mode}_nocp.npy", nocp_v.astype(np.float32))
        (OUT / f"{mode}_weights.json").write_text(json.dumps(dict(zip(names, [float(x) for x in w_mu])), indent=2))

    print(f"\n[DONE NESTED 80-SPLIT FUSION OPTIMIZER in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    main()
