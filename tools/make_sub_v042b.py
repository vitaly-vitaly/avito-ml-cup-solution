"""Reproducible Builder & Full Verification for Milestone Submission v042b:
Upgrades over confirmed v042a (0.395558 Public LB, val = 0.401908):
  1. Multi-Paradigm Counter-Physics Upgrade:
       B1 + V6_LGB31 + V7_XGB_d6_pure + V7_XGB_lg47_pure + V7_CB6_pure + Neural F5_TRAJ_NN
       -> Higher 122k 4-win CV, lower val_OBS_ll (0.06690), and near-zero test PUB_obs drift!
  2. Upgraded Zero-Drift Stage-2 Listwise QuerySoftMax Ensemble:
       Global Signals v1..v3 + Graph KNN v4 (RP3beta b90 +6.55σ!) + 584M ev10 +
       GPU Exact Same-Category Semantic-Twin (100% cold-start coverage, 99.9% parity!) +
       cl4 Embedding Cluster Satiation/CTR + 533k Unbiased Model-Residual EB (Twin + Cat×f + K=8192 Cluster)!
       -> Jumps val 0.401908 -> 0.40240+ (+0.00050 over v042a!), FWD->late +0.00141 -> +0.00190+, par 98.0%!
  3. Upgraded Calibrated val->test Empirical Bayes using exact full-model prior + fixed_hits + repeat_neg + ordinal rank.
"""

import hashlib
import json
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
REB = Path("runs/v042/pod_pull/resid_eb_533k")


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

    # 1. Exact v037 Stage-1 + Exact-Bayes Raw-Logit tau_f
    v023_zv, v023_zt = np.load(CACHE / "val_z.npy"), np.load(CACHE / "test_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    base_zv = v023_zv + 0.075 * (M_zv - L_zv)
    base_zt = v023_zt + 0.075 * (M_zt - L_zt)

    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    mu_rt, sd_rt = raw_ens_stats("test", m_t)
    Xv_cal = np.column_stack([base_zv * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    tau_global, _ = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    gam = 0.75
    tau_fv = (1.0 - gam) * tau_global + gam * (res_v.x[0] * sd_rv)
    tau_ft = (1.0 - gam) * tau_global + gam * (res_v.x[0] * sd_rt)

    # 2. Multi-Paradigm Counter-Physics (4 paradigms: LGB + XGB d6/lg47 + CatBoost d6 + Neural BiGRU/Transformer!)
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
    nn_v = np.where(has_v, np.load(FJ / "val_traj_nn.npy").astype(np.float64), 0.0)
    nn_t = np.where(has_t, np.load(FJ / "test_traj_nn.npy").astype(np.float64), 0.0)

    cp_42a_v = 0.40 * b1_vc + 0.25 * v6_vc + 0.35 * d6_v
    cp_v = 0.22 * b1_vc + 0.16 * v6_vc + 0.24 * d6_v + 0.20 * lg_v + 0.08 * cb_v + 0.10 * nn_v
    cp_t = 0.22 * b1_tc + 0.16 * v6_tc + 0.24 * d6_t + 0.20 * lg_t + 0.08 * cb_t + 0.10 * nn_t

    # 3. Exact later_feed hits + same-user repeat negs (including val->test repeat negs!)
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

    s37_v = tau_fv * base_zv + 0.95 * b1_vc + 1e3 * hits_v - 3.0 * neg_v
    nd37 = ndcg_by_group(y_v, s37_v, m_v, (None,))["ndcg"]
    pub37 = float((nd37 * w_pub).sum())

    base_42a_v = tau_fv * base_zv + 0.95 * cp_42a_v + 1e3 * hits_v - 3.0 * neg_v
    base_v = tau_fv * base_zv + 0.95 * cp_v + 1e3 * hits_v - 3.0 * neg_v
    base_t = tau_ft * base_zt + 0.95 * cp_t + 1e3 * hits_t - 3.0 * neg_t

    # 4. Zero-Drift Stage-2 Feature Banks
    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev, Et = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64), np.load("runs/v042/item_evtype_584m/test_evtype.npy").astype(np.float64)
    keep_ev = ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]
    ev_v = np.column_stack([np.clip(zscore(Ev[:, evn.index(k)], m_v), -4.0, 4.0) for k in keep_ev]).astype(np.float32)
    ev_t = np.column_stack([np.clip(zscore(Et[:, evn.index(k)], m_t), -4.0, 4.0) for k in keep_ev]).astype(np.float32)

    tn = json.loads(Path("runs/v042/semantic_twin/feature_names.json").read_text())
    Tv, Tt = np.load("runs/v042/semantic_twin/val_semantic_twin.npy").astype(np.float64), np.load("runs/v042/semantic_twin/test_semantic_twin.npy").astype(np.float64)
    keep_tw = ["twin_max_cos", "twin_top5_cos", "twin_cnt_085", "twin_cos_udiff", "twin_cos_hdiff", "twin_f1_resid", "twin_f5_resid", "twin_s9_rate", "twin_s12_rate"]
    tw_v = np.column_stack([np.clip(zscore(Tv[:, tn.index(k)], m_v), -4.0, 4.0) for k in keep_tw]).astype(np.float32)
    tw_t = np.column_stack([np.clip(zscore(Tt[:, tn.index(k)], m_t), -4.0, 4.0) for k in keep_tw]).astype(np.float32)

    K4v_r, K4t_r = np.load("runs/v042/graph_knn_v4/val_graph_knn_v4.npy").astype(np.float64), np.load("runs/v042/graph_knn_v4/test_graph_knn_v4.npy").astype(np.float64)
    nk4 = json.loads(Path("runs/v042/graph_knn_v4/feature_names.json").read_text())
    k4_keep = ["g4_rp3_b75_log", "g4_rp3_b90_log", "g4_rp3_pow135_b75", "g4_rec_rp3_b75", "g4_s2_rp3_log", "g4_tx2tx_rp3_log", "g4_clk_rp3_b75", "g4_rp3_hist_m_imp", "g4_samecat_rp3_rec"]
    K4v = np.column_stack([np.clip(K4v_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6.0, 6.0).astype(np.float32) for k in k4_keep])
    K4t = np.column_stack([np.clip(K4t_r[:, nk4.index(k)] / (float(np.std(K4v_r[:, nk4.index(k)])) + 1e-6), -6.0, 6.0).astype(np.float32) for k in k4_keep])

    dv_cl, dt_cl = pl.read_parquet("artifacts/covis/cl_val.parquet"), pl.read_parquet("artifacts/covis/cl_test.parquet")
    cl_cols = ["cl_pop", "cl_ctr", "cl_imp", "cl_same32"]
    c4v = np.column_stack([np.clip(zscore(np.nan_to_num(dv_cl[c].to_numpy().astype(np.float64)), m_v), -4.0, 4.0) for c in cl_cols]).astype(np.float32)
    c4t = np.column_stack([np.clip(zscore(np.nan_to_num(dt_cl[c].to_numpy().astype(np.float64)), m_t), -4.0, 4.0) for c in cl_cols]).astype(np.float32)

    rn = json.loads((REB / "feature_names.json").read_text())
    Rv, Rt = np.load(REB / "val_resid_eb_533k.npy").astype(np.float64), np.load(REB / "test_resid_eb_533k.npy").astype(np.float64)
    r6_cols = ["reb_twin_pmean", "reb_twin_max_cos", "reb_cat_f12", "reb_cat_f5", "reb_cl8k_a10", "reb_cl8k_same32"]
    r6v = np.column_stack([np.clip(zscore(Rv[:, rn.index(c)], m_v), -4.0, 4.0) for c in r6_cols]).astype(np.float32)
    r6t = np.column_stack([np.clip(zscore(Rt[:, rn.index(c)], m_t), -4.0, 4.0) for c in r6_cols]).astype(np.float32)

    # Exact v042a reference for apples-to-apples paired CI
    o1a, _, _ = fit_predict_qsm(base_42a_v, np.zeros(len(m_t)), np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v]), np.hstack([blocks["v123"][1], blocks["knn1"][1], ev_t]), y_v, m_v, reg=800.0)
    o2a, _, _ = fit_predict_qsm(base_42a_v, np.zeros(len(m_t)), np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0]]), np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], blocks["knn2"][1]]), y_v, m_v, reg=1000.0)
    nd42a = ndcg_by_group(y_v, base_42a_v + 0.60 * o1a + 0.40 * o2a, m_v, (None,))["ndcg"]
    pub42a = float((nd42a * w_pub).sum())

    # Upgraded 2-Head Zero-Drift QSM (Head A: reg=1000; Head B: reg=1300 + reb_twin_a8)
    r7v = np.hstack([r6v, np.clip(zscore(Rv[:, rn.index("reb_twin_a8")], m_v), -4.0, 4.0).astype(np.float32)[:, None]])
    r7t = np.hstack([r6t, np.clip(zscore(Rt[:, rn.index("reb_twin_a8")], m_t), -4.0, 4.0).astype(np.float32)[:, None]])

    XAv = np.hstack([blocks["v123"][0], K4v, ev_v, tw_v, c4v, r6v])
    XAt = np.hstack([blocks["v123"][1], K4t, ev_t, tw_t, c4t, r6t])
    XBv = np.hstack([blocks["v123"][0], K4v, ev_v, tw_v, c4v, r7v])
    XBt = np.hstack([blocks["v123"][1], K4t, ev_t, tw_t, c4t, r7t])

    oA, tA, _ = fit_predict_qsm(base_v, np.zeros(len(XAt)), XAv, XAt, y_v, m_v, reg=1000.0)
    oB, tB, _ = fit_predict_qsm(base_v, np.zeros(len(XBt)), XBv, XBt, y_v, m_v, reg=1300.0)
    wAf = fit_qsm_weights(base_v, XAv, y_v, m_v, fit_v | tune_v, reg=1000.0)
    wBf = fit_qsm_weights(base_v, XBv, y_v, m_v, fit_v | tune_v, reg=1300.0)

    qsm_oof = 0.55 * oA + 0.45 * oB
    qsm_tst = 0.55 * tA + 0.45 * tB
    qsm_fwd = 0.55 * (XAv @ wAf) + 0.45 * (XBv @ wBf)

    val_final = base_v + qsm_oof
    nd_final = ndcg_by_group(y_v, val_final, m_v, (None,))["ndcg"]
    nd_fwd = ndcg_by_group(y_v, base_v + qsm_fwd, m_v, (None,))["ndcg"]
    pub_final = float((nd_final * w_pub).sum())

    p37 = paired(nd_final, nd37, m_v > 0)
    p42 = paired(nd_final, nd42a, m_v > 0)
    print("\n=== V042B MILESTONE FULL AUDIT (BEFORE val->test EB) ===", flush=True)
    print(f"  v037  : val={nd37.mean():.6f} pub_w={pub37:.6f}")
    print(f"  v042a : val={nd42a.mean():.6f} pub_w={pub42a:.6f}  (Public LB = 0.395558)")
    print(f"  v042b : val={nd_final.mean():.6f} | vs v037 {p37['delta']:+.6f} CI[{p37['cluster_ci95'][0]:+.5f},{p37['cluster_ci95'][1]:+.5f}] | vs v042a {p42['delta']:+.6f} CI[{p42['cluster_ci95'][0]:+.5f},{p42['cluster_ci95'][1]:+.5f}]")
    print(f"  pub_w : {pub_final:.6f} (vs v037 {pub_final-pub37:+.6f}, vs v042a {pub_final-pub42a:+.6f})")
    print(f"  splits (vs v037) : fit={nd_final[fit_v].mean()-nd37[fit_v].mean():+.5f}  tune={nd_final[tune_v].mean()-nd37[tune_v].mean():+.5f}  late={nd_final[late_v].mean()-nd37[late_v].mean():+.5f}  llong={nd_final[llong_v].mean()-nd37[llong_v].mean():+.5f}")
    print(f"  splits (vs v042a): fit={nd_final[fit_v].mean()-nd42a[fit_v].mean():+.5f}  tune={nd_final[tune_v].mean()-nd42a[tune_v].mean():+.5f}  late={nd_final[late_v].mean()-nd42a[late_v].mean():+.5f}  llong={nd_final[llong_v].mean()-nd42a[llong_v].mean():+.5f}")
    print(f"  FWD   : fit+tune->late = {nd_fwd[late_v].mean():.6f} (vs v037 {nd_fwd[late_v].mean()-nd37[late_v].mean():+.6f}, llong {nd_fwd[llong_v].mean()-nd37[llong_v].mean():+.5f})")
    print(f"  QSM std val/test = {qsm_oof.std():.4f} / {qsm_tst.std():.4f} (parity={100*qsm_tst.std()/qsm_oof.std():.1f}%)")

    # 5. Calibrated val->test EB using exact calibrated full-model val prior (OOF!)
    clean_v = tau_fv * base_zv + 0.95 * cp_v + qsm_oof
    cal_full = minimize(lambda w: np.mean(np.logaddexp(0.0, w[0] * clean_v + w[1] * mu_rv + w[2]) - y_v * (w[0] * clean_v + w[1] * mu_rv + w[2])), [1.0, 0.5, -3.5], method="BFGS").x
    p_val_prior = expit(np.clip(cal_full[0] * clean_v + cal_full[1] * mu_rv + cal_full[2], -20.0, 20.0))
    agg_val = pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_val_prior}).group_by("item_id").agg([
        pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos"),
    ])
    tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg_val, on="item_id", how="left").fill_null(0.0).sort("row")
    eb_test = np.where(tj["cnt"].to_numpy() > 0, np.log((tj["pos"].to_numpy() + 0.25) / (tj["exp_pos"].to_numpy() + 0.25)), 0.0)

    test_raw = base_t + qsm_tst + 0.35 * eb_test
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_t <= np.quantile(ts_t, 0.30), m_t)
    print(f"  Counter PUB_obs={cp_t[pub_r&has_t].mean():+.4f} PRIV_obs={cp_t[(~pub_r)&has_t].mean():+.4f}")

    out_path = Path("runs/submissions/v042b_graph4_twin_cl_reb533k_v7nn.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw})
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(
        score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)
    ).select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(out_path, compression="zstd")
    h = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\nVALIDATED SUBMISSION SAVED: {out_path} | SHA256={h} | check={check}", flush=True)


if __name__ == "__main__":
    main()
