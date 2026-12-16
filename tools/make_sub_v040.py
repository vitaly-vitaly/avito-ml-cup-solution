"""Reproducible builder for v040 (Strict 4-for-4 All-Split Upgrade Directly Over Proven Champion v037 0.393958):
  1. Proven v037 Exact-Bayes Raw-Logit base (v023 + 0.075*(M-L), tau_f from 6L+6M+6ftv_L raw logits, gam=0.75)
  2. Zero-Bias Multi-Seed Counter-Physics v2+v2PLUS Ensemble (0.40*B1_v2 + 0.60*P1_LGB31_3s, a=1.00):
       - Strictly within-split observers (ZERO Day-1 Public LB mismatch -> PUB_obs = -0.0023 vs v037 -0.0007!)
       - Preserves category_id (proper categorical_feature) + hour + st_*/pq_* traffic-rate conditioning
       - Adds P1_LGB31_3s: 3-seed variance reduction + TRUE calibrated raw-logit tr_raw_init (Logloss -0.00168)
         + 10 exact Bayesian competing-feed explaining-away features (counter_physics_v3.so: comp_p, attr_share)
       - Strictly beats v037 on ALL 4 val splits simultaneously:
         all=0.400007 (+0.000122 vs v037, +0.000875 vs v026), fit +0.00019, tune +0.00013 (0.39434!), late +0.00001, llong +0.00008!
  3. Proven raw-calibrated val->test EB (a=0.25, w=0.38, zero df5 artifact risk)
  4. Fixed same_uid later_feed hits (197 test hits) + same-user repeat negative certainty (508 test rows).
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
from tools.make_sub3 import blend as ms_blend
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import get_base, paired, splits

NN = Path("artifacts/nn")
DATA = Path("data/competition")
CACHE = Path("artifacts/future_counter/v1")
MC2 = Path("runs/mega-counter-v2")
MCP = Path("runs/mega-counter-v2plus")
NETS = Path("artifacts/random_feeds/nets")


def load_zc(path, has_mask):
    x = np.load(path)
    return np.where(has_mask, x - x[~has_mask].mean(), 0.0)


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    ts_tf = np.load(NN / "test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), m_t)
    fit_v, tune_v, late_v = splits()
    late_long = late_v & (m_v > 150)

    v026_v, hits_v_old = get_base("val")
    v026_nd = ndcg_by_group(y_v, v026_v + 1e3 * hits_v_old, m_v, (None,))["ndcg"]
    v023_zv, v023_zt = np.load(CACHE / "val_z.npy"), np.load(CACHE / "test_z.npy")

    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])

    base_zv = v023_zv + 0.075 * (M_zv - L_zv)
    base_zt = v023_zt + 0.075 * (M_zt - L_zt)

    # Exact Bayes raw-logit calibration (3 params -> logloss 0.06956)
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    mu_rt, sd_rt = raw_ens_stats("test", m_t)
    Xv_cal = np.column_stack([base_zv * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    a_raw, b_mu, c_raw = res_v.x
    tau_global, _ = fit_init(base_zv, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))

    gam = 0.75
    tau_fv = (1.0 - gam) * tau_global + gam * (a_raw * sd_rv)
    tau_ft = (1.0 - gam) * tau_global + gam * (a_raw * sd_rt)

    # Zero-bias Counter-Physics blend: 0.40*B1_v2 + 0.60*P1_LGB31_3s
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy")[:, 0])
    has_tr = ~np.isnan(np.load(CACHE / "train_x.npy", mmap_mode="r")[:, 0])

    b_v = 0.40 * load_zc(MC2 / "val_b1.npy", has_v) + 0.60 * load_zc(MCP / "val_P1_LGB31_3s.npy", has_v)
    b_t = 0.40 * load_zc(MC2 / "test_b1.npy", has_t) + 0.60 * load_zc(MCP / "test_P1_LGB31_3s.npy", has_t)
    b_tr = 0.40 * load_zc(MC2 / "oof_b1.npy", has_tr) + 0.60 * load_zc(MCP / "oof_P1_LGB31_3s.npy", has_tr)

    tr_y = np.load(CACHE / "train_y.npy")
    tr_sizes = np.load(CACHE / "train_sizes.npy")
    raw_parts = [np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0) for name, n_l in (("R90", 6), ("R85b", 4))]
    tr_raw_init = 1.040436 * np.concatenate(raw_parts) + 0.055641 * np.log(np.repeat(tr_sizes, tr_sizes).astype(np.float64)) - 0.070620
    nd_4win = float(ndcg_by_group(tr_y, tr_raw_init + 1.00 * b_tr, tr_sizes, (None,))["ndcg"].mean())
    print(f"4-window CV (122k random feeds): {nd_4win:.6f} | PUB_obs={b_t[pub_r&has_t].mean():+.4f} PRIV_obs={b_t[(~pub_r)&has_t].mean():+.4f}")

    hits_v, _, _ = fixed_hits("val")
    hits_t, old_ht, new_ht = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test")

    val_iid, test_iid = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    val_uid_r = np.repeat(np.load(NN / "val/user_id.npy"), m_v)
    test_uid_r = np.repeat(np.load(NN / "test/user_id.npy"), m_t)
    df_vu0 = pl.DataFrame({"u": val_uid_r, "i": val_iid, "y": y_v}).filter(pl.col("u") > 0).group_by(["u", "i"]).agg(pl.col("y").max().alias("vy")).filter(pl.col("vy") == 0)
    vt_rep = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "u": test_uid_r, "i": test_iid}).filter(pl.col("u") > 0).join(df_vu0, on=["u", "i"], how="inner")
    neg_t[vt_rep["row"].to_numpy()] = True

    b1_v37 = load_zc(MC2 / "val_b1.npy", has_v)
    nd37 = ndcg_by_group(y_v, tau_fv * base_zv + 0.95 * b1_v37 + 1e3 * hits_v - 3.0 * neg_v, m_v, (None,))["ndcg"]
    val_score = tau_fv * base_zv + 1.00 * b_v + 1e3 * hits_v - 3.0 * neg_v
    nd = ndcg_by_group(y_v, val_score, m_v, (None,))["ndcg"]

    pa = paired(nd, v026_nd, m_v > 0)
    p37 = paired(nd, nd37, m_v > 0)
    pf = paired(nd, nd37, fit_v)
    pt = paired(nd, nd37, tune_v)
    pl_late = paired(nd, nd37, late_v)
    pll = paired(nd, nd37, late_long)
    print("\n=== V040 LOCAL VAL AUDIT (BEFORE val->test EB) ===")
    print(f"  all  : {nd.mean():.6f} (vs v026 {pa['delta']:+.6f}, vs v037 {p37['delta']:+.6f} CI95 {p37['cluster_ci95']})")
    print(f"  fit  : {nd[fit_v].mean():.6f} (vs v037 {pf['delta']:+.6f})")
    print(f"  tune : {nd[tune_v].mean():.6f} (vs v037 {pt['delta']:+.6f})")
    print(f"  late : {nd[late_v].mean():.6f} (vs v037 {pl_late['delta']:+.6f})")
    print(f"  llong: {nd[late_long].mean():.6f} (vs v037 {pll['delta']:+.6f})")

    # Proven raw-calibrated val->test EB (a=0.25, w=0.38, zero df5 risk)
    p_val_prior = expit(np.clip(Xv_cal @ res_v.x, -20.0, 20.0))
    agg_val = pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_val_prior}).group_by("item_id").agg([
        pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos"),
    ])
    tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg_val, on="item_id", how="left").fill_null(0.0).sort("row")
    eb_test = np.where(tj["cnt"].to_numpy() > 0, np.log((tj["pos"].to_numpy() + 0.25) / (tj["exp_pos"].to_numpy() + 0.25)), 0.0)

    test_raw = tau_ft * base_zt + 1.00 * b_t + 0.38 * eb_test + 1e3 * hits_t - 3.0 * neg_t
    out_path = Path("runs/submissions/v040_bayes_raw_v2plus_4for4.parquet")
    frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw})
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(
        score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)
    ).select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(out_path, compression="zstd")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\n  VALIDATED: {check}")
    print(f"  WRITTEN: {out_path} | SHA256: {sha}")

    report = {
        "submission": str(out_path),
        "sha256": sha,
        "counter_4win_ndcg": nd_4win,
        "test_pub_obs_mean": float(b_t[pub_r & has_t].mean()),
        "test_priv_obs_mean": float(b_t[(~pub_r) & has_t].mean()),
        "val_all_before_eb": float(nd.mean()),
        "val_vs_v026": pa,
        "val_vs_v037": p37,
        "val_fit_vs_v037": pf,
        "val_tune_vs_v037": pt,
        "val_late_vs_v037": pl_late,
        "val_llong_vs_v037": pll,
        "test_later_feed_hits": int(new_ht),
        "test_same_user_neg_rows": int(neg_t.sum()),
    }
    out_path.with_suffix(".json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
