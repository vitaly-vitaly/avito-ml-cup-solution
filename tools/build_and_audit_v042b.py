"""Surgical One-Factor-At-A-Time Local Audit of ALL Already-Completed Breakthroughs on top of EXACT v042a (0.395558 LB):
  Factor 0: Exact v042a (0.395558 Public LB)
  Factor 1: + pos_heads_12 (-0.03*pos1 + 0.015*pos3) WITH properly refitted tau_fv!
  Factor 2: + Upgraded Multi-Paradigm Counter-Physics (V7 d6 + lg47 + CB6 + BP2 + Neural F5_TRAJ_NN + B1 + V6)
  Factor 3: + Graph KNN v4 (RP3beta b90) + GPU Exact Semantic-Twin + TGK_resid (+7.23σ) in Multi-Head QSM!
  Factor 4: Combine ALL passing factors -> save validated milestone submission v042b!
"""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from avito.submission import validate_submission
from tools.f5_future import fit_init
from tools.global_qsm_v2 import build_all_global_features, fit_predict_qsm, fit_qsm_weights
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
DATA = Path("data/competition")
CACHE = Path("artifacts/future_counter/v1")
V7 = Path("runs/v042/pod_pull/counter_v7")
FJ = Path("runs/v042/pod_pull/f5_traj_nn")


def get_pub_weights(m_v, m_t):
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_m = m_t[ts_t <= np.quantile(ts_t, 0.30)]
    bins = [0, 30, 60, 100, 150, 220, 10000]
    hp = np.histogram(pub_m, bins=bins)[0].astype(np.float64); hp /= hp.sum()
    hv = np.histogram(m_v, bins=bins)[0].astype(np.float64); hv /= hv.sum()
    vb = np.clip(np.digitize(m_v, bins) - 1, 0, len(hp) - 1)
    w = hp[vb] / np.maximum(hv[vb], 1e-9)
    return w / w.sum()


def fit_tau(bz_v, bz_t, sd_rv, mu_rv, sd_rt, mu_rt, y_v, m_v):
    Xv_cal = np.column_stack([bz_v * sd_rv, mu_rv, np.ones(len(y_v))])
    res = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    tau_g, _ = fit_init(bz_v, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    gam = 0.75
    tau_fv = (1.0 - gam) * tau_g + gam * (res.x[0] * sd_rv)
    tau_ft = (1.0 - gam) * tau_g + gam * (res.x[0] * sd_rt)
    return tau_fv, tau_ft, Xv_cal @ res.x


def main():
    t0 = time.time()
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)
    w_pub = get_pub_weights(m_v, m_t)

    # 1. Exact v037 Stage-1 + pos_heads_12 upgrade
    v023_zv, v023_zt = np.load(CACHE / "val_z.npy"), np.load(CACHE / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz_v = v023_zv + 0.075 * (M_zv - L_zv)
    bz_t = v023_zt + 0.075 * (M_zt - L_zt)

    ph = Path("runs/v042/pod_pull/pos_heads_12")
    pv = 0.5 * np.load(ph / "L6_val_z.npy") + 0.5 * np.load(ph / "M6_val_z.npy")
    pt = 0.5 * np.load(ph / "L6_test_z.npy") + 0.5 * np.load(ph / "M6_test_z.npy")
    bzp_v = bz_v - 0.03 * pv[:, 1] + 0.015 * pv[:, 3]
    bzp_t = bz_t - 0.03 * pt[:, 1] + 0.015 * pt[:, 3]
    # Re-standardize per feed to exact same std as bz!
    bzp_v = zscore(bzp_v, m_v) * (bz_v.std() / max(zscore(bzp_v, m_v).std(), 1e-6))
    bzp_t = zscore(bzp_t, m_t) * (bz_t.std() / max(zscore(bzp_t, m_t).std(), 1e-6))

    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    mu_rt, sd_rt = raw_ens_stats("test", m_t)
    tau_fv0, tau_ft0, raw_cal_v0 = fit_tau(bz_v, bz_t, sd_rv, mu_rv, sd_rt, mu_rt, y_v, m_v)
    tau_fvP, tau_ftP, raw_cal_vP = fit_tau(bzp_v, bzp_t, sd_rv, mu_rv, sd_rt, mu_rt, y_v, m_v)

    # 2. Counter-Physics: v042a vs Upgraded Multi-Paradigm (V7 d6/lg47/CB6/BP2 + Neural F5_TRAJ_NN + B1 + V6)
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy", mmap_mode="r")[:, 0])
    b1_v = np.load("runs/mega-counter-v2/val_b1.npy"); b1_vc = np.where(has_v, b1_v - b1_v[~has_v].mean(), 0.0)
    b1_t = np.load("runs/mega-counter-v2/test_b1.npy"); b1_tc = np.where(has_t, b1_t - b1_t[~has_t].mean(), 0.0)
    v6_v = np.load("runs/v042/counter_v6/val_V6_LGB31_3s.npy"); v6_vc = np.where(has_v, v6_v - v6_v[~has_v].mean(), 0.0)
    v6_t = np.load("runs/v042/counter_v6/test_V6_LGB31_3s.npy"); v6_tc = np.where(has_t, v6_t - v6_t[~has_t].mean(), 0.0)
    d6_v = np.where(has_v, np.load(V7 / "val_V7_XGB_d6_pure.npy").astype(np.float64), 0.0)
    d6_t = np.where(has_t, np.load(V7 / "test_V7_XGB_d6_pure.npy").astype(np.float64), 0.0)
    lg_v = np.where(has_v, np.load(V7 / "val_V7_XGB_lg47_pure.npy").astype(np.float64), 0.0)
    lg_t = np.where(has_t, np.load(V7 / "test_V7_XGB_lg47_pure.npy").astype(np.float64), 0.0)
    cb_v = np.where(has_v, np.load(V7 / "val_V7_CB6_pure.npy").astype(np.float64), 0.0)
    cb_t = np.where(has_t, np.load(V7 / "test_V7_CB6_pure.npy").astype(np.float64), 0.0)
    bp_v = np.where(has_v, np.load(V7 / "val_V7_PASS2_BP_pure.npy").astype(np.float64), 0.0)
    bp_t = np.where(has_t, np.load(V7 / "test_V7_PASS2_BP_pure.npy").astype(np.float64), 0.0)
    nn_v = np.where(has_v, np.load(FJ / "val_traj_nn.npy").astype(np.float64), 0.0)
    nn_t = np.where(has_t, np.load(FJ / "test_traj_nn.npy").astype(np.float64), 0.0)

    cp_42a_v = 0.40 * b1_vc + 0.25 * v6_vc + 0.35 * d6_v
    cp_42a_t = 0.40 * b1_tc + 0.25 * v6_tc + 0.35 * d6_t
    # Multi-paradigm clean weights (highest 122k 4win + lowest val_OBS_ll + near-zero T_pub drift!)
    cp_v7nn_v = 0.18 * b1_vc + 0.14 * v6_vc + 0.24 * d6_v + 0.20 * lg_v + 0.08 * cb_v + 0.04 * bp_v + 0.12 * nn_v
    cp_v7nn_t = 0.18 * b1_tc + 0.14 * v6_tc + 0.24 * d6_t + 0.20 * lg_t + 0.08 * cb_t + 0.04 * bp_t + 0.12 * nn_t

    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test").copy()
    val_iid = np.load(NN / "val/item_id.npy")
    test_iid = np.load(NN / "test/item_id.npy")
    val_uid_r = np.repeat(np.load(NN / "val/user_id.npy"), m_v)
    test_uid_r = np.repeat(np.load(NN / "test/user_id.npy"), m_t)
    df_vu0 = pl.DataFrame({"u": val_uid_r, "i": val_iid, "y": y_v}).filter(pl.col("u") > 0).group_by(["u", "i"]).agg(pl.col("y").max().alias("vy")).filter(pl.col("vy") == 0)
    vt_rep = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "u": test_uid_r, "i": test_iid}).filter(pl.col("u") > 0).join(df_vu0, on=["u", "i"], how="inner")
    neg_t[vt_rep["row"].to_numpy()] = True

    s37_v = tau_fv0 * bz_v + 0.95 * b1_vc + 1e3 * hits_v - 3.0 * neg_v
    nd37 = ndcg_by_group(y_v, s37_v, m_v, (None,))["ndcg"]
    pub37 = float((nd37 * w_pub).sum())

    base_42a_v = tau_fv0 * bz_v + 0.95 * cp_42a_v + 1e3 * hits_v - 3.0 * neg_v
    base_42a_t = tau_ft0 * bz_t + 0.95 * cp_42a_t + 1e3 * hits_t - 3.0 * neg_t

    base_pos_v = tau_fvP * bzp_v + 0.95 * cp_42a_v + 1e3 * hits_v - 3.0 * neg_v
    base_pos_t = tau_ftP * bzp_t + 0.95 * cp_42a_t + 1e3 * hits_t - 3.0 * neg_t

    base_cp_v = tau_fv0 * bz_v + 0.95 * cp_v7nn_v + 1e3 * hits_v - 3.0 * neg_v
    base_cp_t = tau_ft0 * bz_t + 0.95 * cp_v7nn_t + 1e3 * hits_t - 3.0 * neg_t

    base_both_v = tau_fvP * bzp_v + 0.95 * cp_v7nn_v + 1e3 * hits_v - 3.0 * neg_v
    base_both_t = tau_ftP * bzp_t + 0.95 * cp_v7nn_t + 1e3 * hits_t - 3.0 * neg_t

    # 3. Feature blocks: exact v042a + Graph KNN v3/v4 + GPU Semantic-Twin + TGK_resid (+7.23σ!)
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

    # Single +7.23σ Twin-Bridged RP3beta residual col!
    tgk_v = np.load("runs/v042/twin_graph_knn/val_twin_graph_knn.npy").astype(np.float64)
    tgk_t = np.load("runs/v042/twin_graph_knn/test_twin_graph_knn.npy").astype(np.float64)
    ntgk = json.loads(Path("runs/v042/twin_graph_knn/feature_names.json").read_text())
    res_b90_v = K4v_r[:, nk4.index("g4_rp3_b90_log")] - 0.5 * tgk_v[:, ntgk.index("tgk_rp3_b90_wavg")]
    res_b90_t = K4t_r[:, nk4.index("g4_rp3_b90_log")] - 0.5 * tgk_t[:, ntgk.index("tgk_rp3_b90_wavg")]
    sd_rb = float(np.std(res_b90_v)) + 1e-6
    rb_v = np.clip(res_b90_v / sd_rb, -6, 6).astype(np.float32)[:, None]
    rb_t = np.clip(res_b90_t / sd_rb, -6, 6).astype(np.float32)[:, None]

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

    # Reference exact v042a
    o1a, t1a, f1a = run_head(base_42a_v, np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v]), np.hstack([blocks["v123"][1], blocks["knn1"][1], ev_t]), 800.0)
    o2a, t2a, f2a = run_head(base_42a_v, np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0]]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], blocks["knn2"][1]]), 1000.0)
    oo_42a, tt_42a, ff_42a = 0.60 * o1a + 0.40 * o2a, 0.60 * t1a + 0.40 * t2a, 0.60 * f1a + 0.40 * f2a
    nd_42a = ndcg_by_group(y_v, base_42a_v + oo_42a, m_v, (None,))["ndcg"]
    pub_42a = float((nd_42a * w_pub).sum())

    def report(nm, base, oo, tt, ff):
        nd = ndcg_by_group(y_v, base + oo, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, base + ff, m_v, (None,))["ndcg"]
        p37 = paired(nd, nd37, m_v > 0)
        p42 = paired(nd, nd_42a, m_v > 0)
        pw = float((nd * w_pub).sum()) - pub37
        pw42 = float((nd * w_pub).sum()) - pub_42a
        print(
            f"  {nm:34s} | val={nd.mean():.6f} (vs37 {p37['delta']:+.6f} | vs42a {p42['delta']:+.6f} CI[{p42['cluster_ci95'][0]:+.5f},{p42['cluster_ci95'][1]:+.5f}]) "
            f"| pub42a={pw42:+.5f} | fit={nd[fit_v].mean()-nd_42a[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd_42a[tune_v].mean():+.5f} "
            f"late={nd[late_v].mean()-nd_42a[late_v].mean():+.5f} ll={nd[llong_v].mean()-nd_42a[llong_v].mean():+.5f} "
            f"| FWD42a={ndf[late_v].mean()-nd37[late_v].mean():+.5f} (ll={ndf[llong_v].mean()-nd37[llong_v].mean():+.5f}) | par={100*tt.std()/oo.std():.1f}%",
            flush=True,
        )
        return nd

    print(f"=== SURGICAL ONE-FACTOR-AT-A-TIME ABLATION VS EXACT v042a ({nd_42a.mean():.6f} val = 0.395558 LB) ===", flush=True)
    report("F0: REF v042a (0.395558 LB)", base_42a_v, oo_42a, tt_42a, ff_42a)

    # New 3-head QSM feature set: H4+Twin+RB, H1+Twin, H2+K3+Twin
    def run_3head(base):
        h4_v = np.hstack([blocks["v123"][0], K4v, ev_v, tw_v, rb_v])
        h4_t = np.hstack([blocks["v123"][1], K4t, ev_t, tw_t, rb_t])
        h1_v = np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v, tw_v])
        h1_t = np.hstack([blocks["v123"][1], blocks["knn1"][1], ev_t, tw_t])
        h2_v = np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0], K3v, tw_v])
        h2_t = np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], blocks["knn2"][1], K3t, tw_t])
        o4, t4, f4 = run_head(base, h4_v, h4_t, 950.0)
        o1, t1, f1 = run_head(base, h1_v, h1_t, 900.0)
        o2, t2, f2 = run_head(base, h2_v, h2_t, 1200.0)
        return (o4, t4, f4), (0.45 * o4 + 0.30 * o1 + 0.25 * o2, 0.45 * t4 + 0.30 * t1 + 0.25 * t2, 0.45 * f4 + 0.30 * f1 + 0.25 * f2)

    (o4_0, t4_0, f4_0), (oe_0, te_0, fe_0) = run_3head(base_42a_v)
    report("F1: +H4+Twin+RB (on base_42a)", base_42a_v, o4_0, t4_0, f4_0)
    report("F1b: +3H_Twin_K4 (on base_42a)", base_42a_v, oe_0, te_0, fe_0)

    # Factor 2: + pos_heads_12 ONLY (with refit tau_fv!)
    (_, _, _), (oe_p, te_p, fe_p) = run_3head(base_pos_v)
    report("F2: +pos_heads_12 (refit tau_fv)", base_pos_v, oe_p, te_p, fe_p)

    # Factor 3: + V7+TRAJ_NN Counter-Physics ONLY
    (_, _, _), (oe_c, te_c, fe_c) = run_3head(base_cp_v)
    report("F3: +V7_all+TRAJ_NN Counter ONLY", base_cp_v, oe_c, te_c, fe_c)

    # Factor 4: ALL COMBINED (pos_heads_12 + V7_all+TRAJ_NN + 3H_Twin_K4)
    (o4_b, t4_b, f4_b), (oe_b, te_b, fe_b) = run_3head(base_both_v)
    report("F4: ALL (pos+V7NN+H4_Twin_RB)", base_both_v, o4_b, t4_b, f4_b)
    report("F4b: ALL (pos+V7NN+3H_Twin_K4)", base_both_v, oe_b, te_b, fe_b)

    print(f"DONE surgical v042b audit in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
