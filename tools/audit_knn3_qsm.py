"""Audit Graph KNN v3 + Curated Graph KNN v2 + ev10 + Feature Interactions on top of v042a base!
Strict 5-fold user-grouped CV (CI95, pub_w), ALL 4 splits (fit/tune/late/llong), strict forward fit+tune->late, and val/test parity!
"""

import json
from pathlib import Path
import numpy as np
from avito.metrics import ndcg_by_group
from tools.global_qsm_v2 import build_all_global_features, fit_predict_qsm, fit_qsm_weights
from tools.make_sub3 import zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.f5_future import fit_init
from tools.make_sub3 import blend as ms_blend
from tools.score_global_choices import paired, splits
from scipy.optimize import minimize

NN = Path("artifacts/nn")
CACHE = Path("artifacts/future_counter/v1")


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)

    # Exact v042a base (before QSM)
    v023_zv, v023_zt = np.load(CACHE / "val_z.npy"), np.load(CACHE / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    base_zv = v023_zv + 0.075 * (M_zv - L_zv)
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv_cal = np.column_stack([base_zv * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    tau_g, _ = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rv)

    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    b1_v = np.load("runs/mega-counter-v2/val_b1.npy")
    b1_vc = np.where(has_v, b1_v - b1_v[~has_v].mean(), 0.0)
    v6_v = np.load("runs/v042/counter_v6/val_V6_LGB31_3s.npy")
    v6_vc = np.where(has_v, v6_v - v6_v[~has_v].mean(), 0.0)
    v7_vc = np.load("runs/v042/pod_pull/counter_v7/val_V7_XGB_d6_pure.npy").astype(np.float64)
    cp_v = 0.40 * b1_vc + 0.25 * v6_vc + 0.35 * v7_vc

    hits_v, _, _ = fixed_hits("val")
    neg_v = same_user_repeat_neg_mask("val")
    s37_v = tau_fv * base_zv + 0.95 * b1_vc + 1e3 * hits_v - 3.0 * neg_v
    base_v = tau_fv * base_zv + 0.95 * cp_v + 1e3 * hits_v - 3.0 * neg_v
    nd37 = ndcg_by_group(y_v, s37_v, m_v, (None,))["ndcg"]

    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64)
    Et = np.load("runs/v042/item_evtype_584m/test_evtype.npy").astype(np.float64)
    keep_ev = ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], m_v), -4.0, 4.0) for k in keep_ev]).astype(np.float32)
    ev_t = np.column_stack([np.clip(zscore(Et[:, evn.index(k)], m_t), -4.0, 4.0) for k in keep_ev]).astype(np.float32)

    # Curate knn2 (drop weak slate_coh)
    nk2 = blocks["knn2"][2]
    k2_keep = [i for i, n in enumerate(nk2) if "slate_coh" not in n]
    K2c_v = blocks["knn2"][0][:, k2_keep]
    K2c_t = blocks["knn2"][1][:, k2_keep]

    # Load Graph KNN v3!
    nk3 = json.loads(Path("runs/v042/graph_knn_v3/feature_names.json").read_text())
    K3r_v = np.load("runs/v042/graph_knn_v3/val_graph_knn_v3.npy").astype(np.float64)
    K3r_t = np.load("runs/v042/graph_knn_v3/test_graph_knn_v3.npy").astype(np.float64)
    k3_keep_names = ["g3_oldh_lin", "g3_oldh_logcos", "g3_oldh_maxsim", "g3_hop2_lin", "g3_hop2_logcos", "g3_hop2_maxsim", "g3_hop2_contrast"]
    k3_v_l, k3_t_l = [], []
    for nm in k3_keep_names:
        j = nk3.index(nm)
        fv, ft = np.nan_to_num(K3r_v[:, j], nan=0.0), np.nan_to_num(K3r_t[:, j], nan=0.0)
        sd = float(np.std(fv)) + 1e-6
        k3_v_l.append(np.clip(fv / sd, -6.0, 6.0).astype(np.float32))
        k3_t_l.append(np.clip(ft / sd, -6.0, 6.0).astype(np.float32))
    K3_v = np.column_stack(k3_v_l)
    K3_t = np.column_stack(k3_t_l)

    # Interaction features: fresh_flag (st_ic==0) x strongest Graph KNN & Global signals + base_z x Graph KNN!
    fresh_v = (np.load(NN / "val/st_ic.npy") == 0).astype(np.float32)
    fresh_t = (np.load(NN / "test/st_ic.npy") == 0).astype(np.float32)
    k1_lcos_v = blocks["knn1"][0][:, blocks["knn1"][2].index("k1_cohist_logcos")]
    k1_lcos_t = blocks["knn1"][1][:, blocks["knn1"][2].index("k1_cohist_logcos")]
    k2_sc_v = blocks["knn2"][0][:, nk2.index("g2_samecat_logcos")]
    k2_sc_t = blocks["knn2"][1][:, nk2.index("g2_samecat_logcos")]
    k2_tx_v = blocks["knn2"][0][:, nk2.index("g2_txq_logcos")]
    k2_tx_t = blocks["knn2"][1][:, nk2.index("g2_txq_logcos")]
    int_v = np.column_stack([
        fresh_v * k1_lcos_v, fresh_v * k2_sc_v, fresh_v * k2_tx_v,
        (1.0 - fresh_v) * k1_lcos_v,
        np.clip(k1_lcos_v * k2_sc_v, 0, 10) / 3.0,
    ]).astype(np.float32)
    int_t = np.column_stack([
        fresh_t * k1_lcos_t, fresh_t * k2_sc_t, fresh_t * k2_tx_t,
        (1.0 - fresh_t) * k1_lcos_t,
        np.clip(k1_lcos_t * k2_sc_t, 0, 10) / 3.0,
    ]).astype(np.float32)

    def eval_cfg(name, Xv, Xt, reg=1000.0):
        oof, tst, _ = fit_predict_qsm(base_v, np.zeros(len(Xt)), Xv, Xt, y_v, m_v, reg=reg)
        wf = fit_qsm_weights(base_v, Xv, y_v, m_v, fit_v | tune_v, reg=reg)
        fwd = Xv @ wf
        nd = ndcg_by_group(y_v, base_v + oof, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, base_v + fwd, m_v, (None,))["ndcg"]
        p = paired(nd, nd37, m_v > 0)
        print(
            f"  {name:36s} (d={Xv.shape[1]:2d}, r={int(reg):4d}) | val={nd.mean():.6f} ({p['delta']:+.6f}) | "
            f"fit={nd[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd37[tune_v].mean():+.5f} "
            f"late={nd[late_v].mean()-nd37[late_v].mean():+.5f} ll={nd[llong_v].mean()-nd37[llong_v].mean():+.5f} | "
            f"FWD->late={ndf[late_v].mean()-nd37[late_v].mean():+.5f} (ll={ndf[llong_v].mean()-nd37[llong_v].mean():+.5f}) | "
            f"par={100*tst.std()/oof.std():.1f}%"
        )
        return oof, tst, fwd

    print("=== GRAPH KNN v3 + CURATED KNN2 + EV10 + INTERACTIONS QSM AUDIT ===")
    o1, t1, f1 = eval_cfg("H1: v123+knn1+ev10 (v042a H1)", np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v]), np.hstack([blocks["v123"][1], blocks["knn1"][1], ev_t]), reg=800.0)
    o2, t2, f2 = eval_cfg("H2: v123+v4+knn1+knn2 (v042a H2)", np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0]]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], blocks["knn2"][1]]), reg=1000.0)
    o3, t3, f3 = eval_cfg("ALL: v123+v4+knn1+knn2c+ev10", np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], K2c_v, ev_v]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], K2c_t, ev_t]), reg=1200.0)
    o4, t4, f4 = eval_cfg("ALL+KNN3: +g3_oldh+hop2", np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], K2c_v, K3_v, ev_v]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], K2c_t, K3_t, ev_t]), reg=1400.0)
    o5, t5, f5 = eval_cfg("ALL+KNN3_oldh_only (no hop2)", np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], K2c_v, K3_v[:, :3], ev_v]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], K2c_t, K3_t[:, :3], ev_t]), reg=1300.0)
    o6, t6, f6 = eval_cfg("ALL+KNN3+INT (fresh x knn)", np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], K2c_v, K3_v, ev_v, int_v]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], K2c_t, K3_t, ev_t, int_t]), reg=1600.0)
    o7, t7, f7 = eval_cfg("COMPACT: v123+knn1+knn2c+knn3+ev10", np.hstack([blocks["v123"][0], blocks["knn1"][0], K2c_v, K3_v, ev_v]), np.hstack([blocks["v123"][1], blocks["knn1"][1], K2c_t, K3_t, ev_t]), reg=1200.0)


if __name__ == "__main__":
    main()
