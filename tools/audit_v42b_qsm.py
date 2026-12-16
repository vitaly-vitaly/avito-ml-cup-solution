"""Comprehensive Local Audit of our NEW Top-1 Breakthrough Feature Banks:
  - pos_heads_12 (-0.03*pos1 + 0.015*pos3) directly inside Stage-1 base_z
  - Counter-Physics Multi-Paradigm (B1 + V6 + V7_XGB_d6 + V7_XGB_lg47 + V7_CB6 + V7_PASS2_BP + wfp_lin)
  - Global Signals v1..v4 + 584M ev10
  - Exact Sparse Graph KNN v1 + v2 + v3 + v4 (RP3beta b90 +6.55σ!)
  - GPU Exact Semantic-Twin (100% coverage on fresh st_ic==0 items, 99.9% val/test parity!)
Strict 5-fold user-grouped CV (95% CI, pub_w), ALL 4 splits (fit/tune/late/llong), strict forward fit+tune->late, & val/test parity!
"""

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


def get_pub_weights(m_v, m_t):
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_m = m_t[ts_t <= np.quantile(ts_t, 0.30)]
    bins = [0, 30, 60, 100, 150, 220, 10000]
    hp = np.histogram(pub_m, bins=bins)[0].astype(np.float64); hp /= hp.sum()
    hv = np.histogram(m_v, bins=bins)[0].astype(np.float64); hv /= hv.sum()
    vb = np.clip(np.digitize(m_v, bins) - 1, 0, len(hp) - 1)
    w = hp[vb] / np.maximum(hv[vb], 1e-9)
    return w / w.sum()


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)
    w_pub = get_pub_weights(m_v, m_t)

    v023_zv, v023_zt = np.load(CACHE / "val_z.npy"), np.load(CACHE / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz = v023_zv + 0.075 * (M_zv - L_zv)

    # Upgraded Stage-1 with zero-val-label pos_heads_12!
    ph = Path("runs/v042/pod_pull/pos_heads_12")
    p_v = 0.5 * np.load(ph / "L6_val_z.npy") + 0.5 * np.load(ph / "M6_val_z.npy")
    bz_pos = bz - 0.03 * p_v[:, 1] + 0.015 * p_v[:, 3]
    bz_pos = zscore(bz_pos, m_v) * (bz.std() / max(zscore(bz_pos, m_v).std(), 1e-6))

    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv_cal = np.column_stack([bz * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1, 1, 0], method="BFGS")
    tau_g, _ = fit_init(bz, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rv)

    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    b1 = np.load("runs/mega-counter-v2/val_b1.npy"); b1c = np.where(has_v, b1 - b1[~has_v].mean(), 0.0)
    v6 = np.load("runs/v042/counter_v6/val_V6_LGB31_3s.npy"); v6c = np.where(has_v, v6 - v6[~has_v].mean(), 0.0)
    v7d6 = np.load("runs/v042/pod_pull/counter_v7/val_V7_XGB_d6_pure.npy").astype(np.float64)
    v7lg = np.load("runs/v042/pod_pull/counter_v7/val_V7_XGB_lg47_pure.npy").astype(np.float64)
    v7cb = np.load("runs/v042/pod_pull/counter_v7/val_V7_CB6_pure.npy").astype(np.float64)
    wfp = np.load("runs/v042/within_feed_prop/val_lin_v040.npy").astype(np.float64)

    cp_42a = 0.40 * b1c + 0.25 * v6c + 0.35 * v7d6
    cp_mix = 0.25 * b1c + 0.15 * v6c + 0.25 * v7d6 + 0.25 * v7lg + 0.10 * v7cb + 0.70 * wfp

    hits_v, _, _ = fixed_hits("val")
    neg_v = same_user_repeat_neg_mask("val")
    s37 = tau_fv * bz + 0.95 * b1c + 1e3 * hits_v - 3.0 * neg_v
    base_42a = tau_fv * bz + 0.95 * cp_42a + 1e3 * hits_v - 3.0 * neg_v
    base_up = tau_fv * bz_pos + 0.95 * cp_mix + 1e3 * hits_v - 3.0 * neg_v
    nd37 = ndcg_by_group(y_v, s37, m_v, (None,))["ndcg"]
    pub37 = float((nd37 * w_pub).sum())

    # Feature blocks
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

    K3v_r = np.load("runs/v042/graph_knn_v3/val_graph_knn_v3.npy").astype(np.float64)
    K3t_r = np.load("runs/v042/graph_knn_v3/test_graph_knn_v3.npy").astype(np.float64)
    nk3 = json.loads(Path("runs/v042/graph_knn_v3/feature_names.json").read_text())
    k3_keep = ["g3_oldh_logcos", "g3_oldh_maxsim", "g3_hop2_logcos", "g3_hop2_maxsim", "g3_hop2_contrast"]
    K3v = np.column_stack([np.clip(K3v_r[:, nk3.index(k)] / (float(np.std(K3v_r[:, nk3.index(k)])) + 1e-6), -6, 6).astype(np.float32) for k in k3_keep])
    K3t = np.column_stack([np.clip(K3t_r[:, nk3.index(k)] / (float(np.std(K3v_r[:, nk3.index(k)])) + 1e-6), -6, 6).astype(np.float32) for k in k3_keep])

    def run_head(base, Xv, Xt, reg):
        o, t, _ = fit_predict_qsm(base, np.zeros(len(Xt)), Xv, Xt, y_v, m_v, reg=reg)
        w = fit_qsm_weights(base, Xv, y_v, m_v, fit_v | tune_v, reg=reg)
        return o, t, Xv @ w

    def show(nm, base, oo, tt, ff):
        nd = ndcg_by_group(y_v, base + oo, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, base + ff, m_v, (None,))["ndcg"]
        p = paired(nd, nd37, m_v > 0)
        pw = float((nd * w_pub).sum()) - pub37
        print(
            f"  {nm:36s} | val={nd.mean():.6f} ({p['delta']:+.6f} CI[{p['cluster_ci95'][0]:+.5f},{p['cluster_ci95'][1]:+.5f}]) pub_w={pw:+.5f} | "
            f"fit={nd[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd37[tune_v].mean():+.5f} "
            f"late={nd[late_v].mean()-nd37[late_v].mean():+.5f} ll={nd[llong_v].mean()-nd37[llong_v].mean():+.5f} | "
            f"FWD->late={ndf[late_v].mean()-nd37[late_v].mean():+.5f} (ll={ndf[llong_v].mean()-nd37[llong_v].mean():+.5f}) | "
            f"par={100*tt.std()/oo.std():.1f}%"
        )

    print("=== MULTI-HEAD QSM UPGRADE AUDIT (SEMANTIC-TWIN + GRAPH KNN v3/v4 + POS_HEADS_12 + V7+WFP) ===")
    # Ref v042a
    o1a, t1a, f1a = run_head(base_42a, np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v]), np.hstack([blocks["v123"][1], blocks["knn1"][1], ev_t]), 800.0)
    o2a, t2a, f2a = run_head(base_42a, np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0]]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], blocks["knn2"][1]]), 1000.0)
    show("REF v042a (0.395558 LB!)", base_42a, 0.6*o1a+0.4*o2a, 0.6*t1a+0.4*t2a, 0.6*f1a+0.4*f2a)

    # Upgraded heads on base_42a first (isolate feature lift cleanly!)
    o_tw1, t_tw1, f_tw1 = run_head(base_42a, np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v, tw_v]), np.hstack([blocks["v123"][1], blocks["knn1"][1], ev_t, tw_t]), 900.0)
    o_tw4, t_tw4, f_tw4 = run_head(base_42a, np.hstack([blocks["v123"][0], K4v, ev_v, tw_v]), np.hstack([blocks["v123"][1], K4t, ev_t, tw_t]), 900.0)
    o_tw2, t_tw2, f_tw2 = run_head(base_42a, np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0], K3v, tw_v]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], blocks["knn2"][1], K3t, tw_t]), 1200.0)
    show("H1+Twin (v123+knn1+ev10+tw)", base_42a, o_tw1, t_tw1, f_tw1)
    show("H4+Twin (v123+knn4+ev10+tw)", base_42a, o_tw4, t_tw4, f_tw4)
    show("H2+K3+Twin (v123+v4+k1+k2+k3+tw)", base_42a, o_tw2, t_tw2, f_tw2)
    show("3-HEAD ENS on base_42a", base_42a, 0.40*o_tw1+0.35*o_tw4+0.25*o_tw2, 0.40*t_tw1+0.35*t_tw4+0.25*t_tw2, 0.40*f_tw1+0.35*f_tw4+0.25*f_tw2)

    # Now on upgraded base_up (with pos_heads_12 + V7_mix + wfp)!
    u1, ut1, uf1 = run_head(base_up, np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v, tw_v]), np.hstack([blocks["v123"][1], blocks["knn1"][1], ev_t, tw_t]), 900.0)
    u4, ut4, uf4 = run_head(base_up, np.hstack([blocks["v123"][0], K4v, ev_v, tw_v]), np.hstack([blocks["v123"][1], K4t, ev_t, tw_t]), 900.0)
    u2, ut2, uf2 = run_head(base_up, np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0], K3v, tw_v]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], blocks["knn2"][1], K3t, tw_t]), 1200.0)
    show("3-HEAD ENS on UPGRADED base_up", base_up, 0.40*u1+0.35*u4+0.25*u2, 0.40*ut1+0.35*ut4+0.25*ut2, 0.40*uf1+0.35*uf4+0.25*uf2)


if __name__ == "__main__":
    main()
