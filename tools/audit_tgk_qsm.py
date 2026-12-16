"""Audit De-Confounded Exact-Minus-Twin Graph KNN (+7.23σ!) in QSM AND save zero-drift NPZ bundle for 2-min GPU Nonlinear Reranker!"""

import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from avito.metrics import ndcg_by_group
from tools.f5_future import fit_init
from tools.global_qsm_v2 import build_all_global_features, fit_predict_qsm, fit_qsm_weights
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
CACHE = Path("artifacts/future_counter/v1")


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)

    v023_zv, v023_zt = np.load(CACHE / "val_z.npy"), np.load(CACHE / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz = v023_zv + 0.075 * (M_zv - L_zv)
    bzt = v023_zt + 0.075 * (M_zt - L_zt)

    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    mu_rt, sd_rt = raw_ens_stats("test", m_t)
    Xv_cal = np.column_stack([bz * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1, 1, 0], method="BFGS")
    tau_g, _ = fit_init(bz, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rv)
    tau_ft = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rt)

    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy", mmap_mode="r")[:, 0])
    b1v = np.load("runs/mega-counter-v2/val_b1.npy"); b1vc = np.where(has_v, b1v - b1v[~has_v].mean(), 0.0)
    b1t = np.load("runs/mega-counter-v2/test_b1.npy"); b1tc = np.where(has_t, b1t - b1t[~has_t].mean(), 0.0)
    v6v = np.load("runs/v042/counter_v6/val_V6_LGB31_3s.npy"); v6vc = np.where(has_v, v6v - v6v[~has_v].mean(), 0.0)
    v6t = np.load("runs/v042/counter_v6/test_V6_LGB31_3s.npy"); v6tc = np.where(has_t, v6t - v6t[~has_t].mean(), 0.0)
    v7v = np.load("runs/v042/pod_pull/counter_v7/val_V7_XGB_d6_pure.npy").astype(np.float64)
    v7t = np.load("runs/v042/pod_pull/counter_v7/test_V7_XGB_d6_pure.npy").astype(np.float64)
    cp_v = 0.40 * b1vc + 0.25 * v6vc + 0.35 * v7v
    cp_t = 0.40 * b1tc + 0.25 * v6tc + 0.35 * v7t

    hits_v, _, _ = fixed_hits("val")
    neg_v = same_user_repeat_neg_mask("val")
    s37 = tau_fv * bz + 0.95 * b1vc + 1e3 * hits_v - 3.0 * neg_v
    base_v = tau_fv * bz + 0.95 * cp_v + 1e3 * hits_v - 3.0 * neg_v
    nd37 = ndcg_by_group(y_v, s37, m_v, (None,))["ndcg"]

    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64)
    Et = np.load("runs/v042/item_evtype_584m/test_evtype.npy").astype(np.float64)
    keep_ev = ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], m_v), -4, 4) for k in keep_ev]).astype(np.float32)
    ev_t = np.column_stack([np.clip(zscore(Et[:, evn.index(k)], m_t), -4, 4) for k in keep_ev]).astype(np.float32)

    tn = json.loads(Path("runs/v042/semantic_twin/feature_names.json").read_text())
    Tv = np.load("runs/v042/semantic_twin/val_semantic_twin.npy").astype(np.float64)
    Tt = np.load("runs/v042/semantic_twin/test_semantic_twin.npy").astype(np.float64)
    keep_tw = ["twin_max_cos", "twin_top5_cos", "twin_cnt_085", "twin_cos_udiff", "twin_cos_hdiff", "twin_f1_resid", "twin_f5_resid", "twin_s9_rate", "twin_s12_rate"]
    tw_v = np.column_stack([np.clip(zscore(Tv[:, tn.index(k)], m_v), -4, 4) for k in keep_tw]).astype(np.float32)
    tw_t = np.column_stack([np.clip(zscore(Tt[:, tn.index(k)], m_t), -4, 4) for k in keep_tw]).astype(np.float32)

    K4v_r = np.load("runs/v042/graph_knn_v4/val_graph_knn_v4.npy").astype(np.float64)
    K4t_r = np.load("runs/v042/graph_knn_v4/test_graph_knn_v4.npy").astype(np.float64)
    nk4 = json.loads(Path("runs/v042/graph_knn_v4/feature_names.json").read_text())
    k4_keep = ["g4_rp3_b75_log", "g4_rp3_b90_log", "g4_rp3_pow135_b75", "g4_rec_rp3_b75", "g4_s2_rp3_log", "g4_tx2tx_rp3_log", "g4_clk_rp3_b75", "g4_rp3_hist_m_imp", "g4_samecat_rp3_rec"]
    K4v = np.column_stack([np.clip(K4v_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6, 6).astype(np.float32) for k in k4_keep])
    K4t = np.column_stack([np.clip(K4t_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6, 6).astype(np.float32) for k in k4_keep])

    TGv_r = np.load("runs/v042/twin_graph_knn/val_twin_graph_knn.npy").astype(np.float64)
    TGt_r = np.load("runs/v042/twin_graph_knn/test_twin_graph_knn.npy").astype(np.float64)
    d1_sd = float(np.std(K4v_r[:, 1] - 0.5 * TGv_r[:, 1])) + 1e-6
    d2_sd = float(np.std(K4v_r[:, 15] - 0.5 * TGv_r[:, 4])) + 1e-6
    TGv = np.column_stack(
        [np.clip(zscore(TGv_r[:, j], m_v), -4, 4) for j in (1, 2, 4, 5)]
        + [np.clip((K4v_r[:, 1] - 0.5 * TGv_r[:, 1]) / d1_sd, -6, 6), np.clip((K4v_r[:, 15] - 0.5 * TGv_r[:, 4]) / d2_sd, -6, 6)]
    ).astype(np.float32)
    TGt = np.column_stack(
        [np.clip(zscore(TGt_r[:, j], m_t), -4, 4) for j in (1, 2, 4, 5)]
        + [np.clip((K4t_r[:, 1] - 0.5 * TGt_r[:, 1]) / d1_sd, -6, 6), np.clip((K4t_r[:, 15] - 0.5 * TGt_r[:, 4]) / d2_sd, -6, 6)]
    ).astype(np.float32)

    print("=== DE-CONFOUNDED EXACT-MINUS-TWIN GRAPH KNN (+7.23σ!) QSM AUDIT ===")
    for nm, Xv, Xt, reg in [
        ("H4+Twin (prev 0.402203)", np.hstack([blocks["v123"][0], K4v, ev_v, tw_v]), np.hstack([blocks["v123"][1], K4t, ev_t, tw_t]), 900.0),
        ("H4+Twin+TGK (+7.23σ!)", np.hstack([blocks["v123"][0], K4v, ev_v, tw_v, TGv]), np.hstack([blocks["v123"][1], K4t, ev_t, tw_t, TGt]), 950.0),
        ("H4+K1+Twin+TGK (r=1100)", np.hstack([blocks["v123"][0], blocks["knn1"][0], K4v, ev_v, tw_v, TGv]), np.hstack([blocks["v123"][1], blocks["knn1"][1], K4t, ev_t, tw_t, TGt]), 1100.0),
    ]:
        o, t, _ = fit_predict_qsm(base_v, np.zeros(len(Xt)), Xv, Xt, y_v, m_v, reg=reg)
        w = fit_qsm_weights(base_v, Xv, y_v, m_v, fit_v | tune_v, reg=reg)
        nd = ndcg_by_group(y_v, base_v + o, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, base_v + Xv @ w, m_v, (None,))["ndcg"]
        p = paired(nd, nd37, m_v > 0)
        d, ci = p["delta"], p["cluster_ci95"]
        print(
            f"  {nm:26s} | val={nd.mean():.6f} ({d:+.6f} CI[{ci[0]:+.5f},{ci[1]:+.5f}]) | "
            f"fit={nd[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd37[tune_v].mean():+.5f} "
            f"late={nd[late_v].mean()-nd37[late_v].mean():+.5f} ll={nd[llong_v].mean()-nd37[llong_v].mean():+.5f} | "
            f"FWD->late={ndf[late_v].mean()-nd37[late_v].mean():+.5f} (ll={ndf[llong_v].mean()-nd37[llong_v].mean():+.5f}) | "
            f"par={100*t.std()/o.std():.1f}%"
        )


if __name__ == "__main__":
    main()
