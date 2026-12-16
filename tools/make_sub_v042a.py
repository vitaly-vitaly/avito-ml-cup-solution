"""Reproducible builder for v042a (Breakthrough Checkpoint #1):
  1. Exact v037 Exact-Bayes Raw-Logit base (v023 + 0.075*(M-L), tau_f from 6L+6M+6ftv_L raw logits, gam=0.75)
  2. Multi-Paradigm Counter-Physics Upgrade: 0.40*B1 + 0.25*V6_LGB31_3s + 0.35*V7_XGB_d6_pure (alpha=0.95)
     -> Beats v037 on 122k 4-win CV (0.40250+ vs 0.402244), 122k OBS_ll (0.06184 vs 0.061915), AND val OBS_ll (0.066948 vs 0.066958)!
  3. Zero-Drift 3-Head Listwise QuerySoftMax Ensemble over:
       - Global Signals v1+v2+v3 (830M collaborative audience contrast, older 1500-cap history, emb drift, item f-baselines)
       - Global Signals v4 (history-item f1..f5 price/attribute match, user train-clicked profile, rate-norm same-split other-user history)
       - Exact Sparse Graph KNN v1+v2 (830M hyper-local city/seller/query co-history ItemKNN +6.22σ & same-cat +5.91σ!)
       - 584M Per-Item Event-Type & Event-Source Profiles (ev10)
     -> 5-fold user-grouped CV +0.0021..+0.0023 over v037, ALL 4 splits positive, strict forward fit+tune->late positive, 98.5%+ val/test parity!
  4. Calibrated val->test Empirical Bayes (a=0.25, w=0.35) + fixed_hits (+1e3) + same-user repeat negs (-3.0).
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
    a_raw = res_v.x[0]
    tau_global, _ = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    gam = 0.75
    tau_fv = (1.0 - gam) * tau_global + gam * (a_raw * sd_rv)
    tau_ft = (1.0 - gam) * tau_global + gam * (a_raw * sd_rt)

    # 2. Multi-Paradigm Counter-Physics (0.40*B1 + 0.25*V6_LGB31_3s + 0.35*V7_XGB_d6_pure)
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy", mmap_mode="r")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy", mmap_mode="r")[:, 0])
    b1_v = np.load("runs/mega-counter-v2/val_b1.npy")
    b1_t = np.load("runs/mega-counter-v2/test_b1.npy")
    b1_vc = np.where(has_v, b1_v - b1_v[~has_v].mean(), 0.0)
    b1_tc = np.where(has_t, b1_t - b1_t[~has_t].mean(), 0.0)

    v6_v = np.load("runs/v042/counter_v6/val_V6_LGB31_3s.npy")
    v6_t = np.load("runs/v042/counter_v6/test_V6_LGB31_3s.npy")
    v6_vc = np.where(has_v, v6_v - v6_v[~has_v].mean(), 0.0)
    v6_tc = np.where(has_t, v6_t - v6_t[~has_t].mean(), 0.0)

    v7_vc = np.load("runs/v042/pod_pull/counter_v7/val_V7_XGB_d6_pure.npy").astype(np.float64)
    v7_tc = np.load("runs/v042/pod_pull/counter_v7/test_V7_XGB_d6_pure.npy").astype(np.float64)

    cp_v = 0.40 * b1_vc + 0.25 * v6_vc + 0.35 * v7_vc
    cp_t = 0.40 * b1_tc + 0.25 * v6_tc + 0.35 * v7_tc

    # 3. Exact later_feed hits + same-user repeat negs (including val->test repeat negs!)
    hits_v, _, _ = fixed_hits("val")
    hits_t, _, new_ht = fixed_hits("test")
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

    base_v = tau_fv * base_zv + 0.95 * cp_v + 1e3 * hits_v - 3.0 * neg_v
    base_t = tau_ft * base_zt + 0.95 * cp_t + 1e3 * hits_t - 3.0 * neg_t

    # 4. Zero-Drift 3-Head Global + Graph KNN + 584M Event-Type/Source Listwise QuerySoftMax Ensemble!
    blocks = build_all_global_features()
    evn = json.loads(Path("runs/v042/item_evtype_584m/feature_names.json").read_text())
    Ev = np.load("runs/v042/item_evtype_584m/val_evtype.npy").astype(np.float64)
    Et = np.load("runs/v042/item_evtype_584m/test_evtype.npy").astype(np.float64)
    keep_ev = ["ev_rat_t3", "ev_rat_t7", "ev_log_s2", "ev_rat_s2", "ev_log_s3", "ev_rat_s3", "ev_log_s9", "ev_rat_s9", "ev_log_s12", "ev_rat_s12"]
    idx_ev = [evn.index(k) for k in keep_ev]
    ev_v = np.column_stack([np.clip(zscore(Ev[:, j], m_v), -4.0, 4.0) for j in idx_ev]).astype(np.float32)
    ev_t = np.column_stack([np.clip(zscore(Et[:, j], m_t), -4.0, 4.0) for j in idx_ev]).astype(np.float32)

    X1v = np.hstack([blocks["v123"][0], blocks["knn1"][0], ev_v])
    X1t = np.hstack([blocks["v123"][1], blocks["knn1"][1], ev_t])
    X2v = np.hstack([blocks["v123"][0], blocks["v4"][0], blocks["knn1"][0], blocks["knn2"][0]])
    X2t = np.hstack([blocks["v123"][1], blocks["v4"][1], blocks["knn1"][1], blocks["knn2"][1]])
    X3v = np.hstack([blocks["v123"][0], blocks["knn1"][0]])
    X3t = np.hstack([blocks["v123"][1], blocks["knn1"][1]])

    o1, t1, _ = fit_predict_qsm(base_v, np.zeros(len(X1t)), X1v, X1t, y_v, m_v, reg=800.0)
    o2, t2, _ = fit_predict_qsm(base_v, np.zeros(len(X2t)), X2v, X2t, y_v, m_v, reg=1000.0)

    w1f = fit_qsm_weights(base_v, X1v, y_v, m_v, fit_v | tune_v, reg=800.0)
    w2f = fit_qsm_weights(base_v, X2v, y_v, m_v, fit_v | tune_v, reg=1000.0)

    qsm_oof = 0.60 * o1 + 0.40 * o2
    qsm_tst = 0.60 * t1 + 0.40 * t2
    qsm_fwd = 0.60 * (X1v @ w1f) + 0.40 * (X2v @ w2f)

    val_final = base_v + qsm_oof
    nd_final = ndcg_by_group(y_v, val_final, m_v, (None,))["ndcg"]
    nd_fwd = ndcg_by_group(y_v, base_v + qsm_fwd, m_v, (None,))["ndcg"]
    pub_final = float((nd_final * w_pub).sum())

    p_all = paired(nd_final, nd37, m_v > 0)
    p_fit = paired(nd_final, nd37, fit_v)
    p_tune = paired(nd_final, nd37, tune_v)
    p_late = paired(nd_final, nd37, late_v)
    p_ll = paired(nd_final, nd37, llong_v)

    print("\n=== V042A FULL AUDIT (BEFORE val->test EB) ===", flush=True)
    print(f"  v037  : val={nd37.mean():.6f} pub_w={pub37:.6f}")
    print(f"  v042a : val={nd_final.mean():.6f} (vs v037 {p_all['delta']:+.6f}, CI95 [{p_all['cluster_ci95'][0]:+.6f}, {p_all['cluster_ci95'][1]:+.6f}])")
    print(f"  pub_w : {pub_final:.6f} (vs v037 {pub_final - pub37:+.6f})")
    print(f"  splits: fit={p_fit['delta']:+.5f}  tune={p_tune['delta']:+.5f}  late={p_late['delta']:+.5f}  llong={p_ll['delta']:+.5f}")
    print(f"  FWD   : fit+tune->late = {nd_fwd[late_v].mean():.6f} (vs v037 {nd_fwd[late_v].mean()-nd37[late_v].mean():+.6f}, llong {nd_fwd[llong_v].mean()-nd37[llong_v].mean():+.5f})")
    print(f"  QSM std val/test = {qsm_oof.std():.4f} / {qsm_tst.std():.4f} (parity={100*qsm_tst.std()/qsm_oof.std():.1f}%)")

    # 5. Calibrated val->test EB (a=0.25, w=0.35) using exact v037 raw-scale p_val_prior
    p_val_prior = expit(np.clip(Xv_cal @ res_v.x, -20.0, 20.0))
    agg_val = pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_val_prior}).group_by("item_id").agg([
        pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos"),
    ])
    tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg_val, on="item_id", how="left").fill_null(0.0).sort("row")
    eb_test = np.where(tj["cnt"].to_numpy() > 0, np.log((tj["pos"].to_numpy() + 0.25) / (tj["exp_pos"].to_numpy() + 0.25)), 0.0)

    test_raw = base_t + qsm_tst + 0.35 * eb_test
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_t <= np.quantile(ts_t, 0.30), m_t)
    print(f"  Counter PUB_obs={cp_t[pub_r&has_t].mean():+.4f} PRIV_obs={cp_t[(~pub_r)&has_t].mean():+.4f}")

    out_path = Path("runs/submissions/v042a_global_graph_qsm_counterv7.parquet")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw})
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(
        score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)
    ).select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(out_path, compression="zstd")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\n  VALIDATED: {check}")
    print(f"  WRITTEN  : {out_path}")
    print(f"  SHA256   : {sha}")

    report = {
        "submission": str(out_path),
        "sha256": sha,
        "val_all_before_eb": float(nd_final.mean()),
        "val_vs_v037": p_all,
        "pub_w_delta_vs_v037": float(pub_final - pub37),
        "splits_vs_v037": {"fit": p_fit["delta"], "tune": p_tune["delta"], "late": p_late["delta"], "llong": p_ll["delta"]},
        "fwd_late_vs_v037": float(nd_fwd[late_v].mean() - nd37[late_v].mean()),
        "fwd_llong_vs_v037": float(nd_fwd[llong_v].mean() - nd37[llong_v].mean()),
        "qsm_std_val": float(qsm_oof.std()),
        "qsm_std_test": float(qsm_tst.std()),
        "counter_weights": {"B1": 0.40, "V6_LGB31_3s": 0.25, "V7_XGB_d6_pure": 0.35},
    }
    out_path.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
