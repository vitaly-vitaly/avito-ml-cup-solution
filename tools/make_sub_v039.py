"""Reproducible builder for v039 (Grand Trinity Counter-Physics V2+V4+V5_AllRandom_533k + Drift-Free Listwise QSM D3):
  1. Proven v037 Exact-Bayes Raw-Logit base + 0.12 * Drift-Free CatBoost QuerySoftMax (D3_res_cb_qsm on 304 zero-drift
     within-feed features: neural models + pos_head + candidate-graph diffusion/cannibalization + listwise/f1/f2 groups!)
     -> D3 lifted ALL 4 splits simultaneously on v037 (fit +0.00013, tune +0.00011, late +0.00009, llong +0.00041)!
  2. Grand Trinity Counter-Physics Ensemble (V2 + V4_RawPurePhys + V5_AllRandom_533k):
       - V2 (B1_LGB31 0.20 + B2_LGB63 0.05): 5x aug context-aware on 122k random feeds
       - V4 (V4_LGB31 0.125 + V4_LGB63 0.125): 5x aug true raw-logit Pure-Physics + competing-feed explaining-away + val past-obs
       - V5 (V5_LGB63 0.20 + V5_LGB127 0.20 + V5_CB7 0.10): 533,841 randomized train feeds (50.15M rows, 339k real clicks!)
     -> Full val BEFORE val->test EB: 0.400224 (+0.001092 vs v026, +0.000534 vs v035, +0.000338 vs v037!)
  3. Raw-calibrated val->test EB (a=0.25, w=0.40) + zero-artifact clean_df5_prior (wd=0.15)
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
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import raw_f5, same_user_repeat_neg_mask
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import get_base, paired, splits

NN = Path("artifacts/nn")
DATA = Path("data/competition")
CACHE = Path("artifacts/future_counter/v1")
MC2 = Path("runs/mega-counter-v2")
MC4 = Path("runs/mega-counter-v4")
MC5 = Path("runs/mega-counter-v5")
DF2 = Path("runs/stage2-driftfree-v1")
NETS = Path("artifacts/random_feeds/nets")


def load_zc(path, has_mask):
    x = np.load(path)
    return np.where(has_mask, x - x[~has_mask].mean(), 0.0)


def d3_qsm_delta(split, m):
    s_L = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/{split}_scores.npy") for i in range(1, 7)], axis=0)
    s_M = np.mean([np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/{split}_scores.npy") for i in range(4, 10)], axis=0)
    s_Q = np.mean([np.load(f"runs/seq/pod_sync2/{k}/{split}_scores.npy") for k in ("Q1", "Q2", "Q3m", "Q4m")], axis=0)
    sz_s1 = zscore(0.55 * s_L + 0.35 * s_M + 0.10 * s_Q, m)
    return zscore(np.load(DF2 / f"{split}_D3_res_cb_qsm.npy"), m) - sz_s1


def main():
    m_v = np.load(NN / "val/m.npy")
    y_v = np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fit_v, tune_v, late_v = splits()
    late_long = late_v & (m_v > 150)

    v026_v, hits_v_old = get_base("val")
    v026_nd = ndcg_by_group(y_v, v026_v + 1e3 * hits_v_old, m_v, (None,))["ndcg"]
    v023_zv, v023_zt = np.load(CACHE / "val_z.npy"), np.load(CACHE / "test_z.npy")

    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    L_zt, _ = ms_blend("test", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zt, _ = ms_blend("test", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])

    base37_v = v023_zv + 0.075 * (M_zv - L_zv)
    base37_t = v023_zt + 0.075 * (M_zt - L_zt)

    # Drift-Free Listwise QSM delta (+0.12)
    d3_v = d3_qsm_delta("val", m_v)
    d3_t = d3_qsm_delta("test", m_t)
    print(f"D3_res_cb_qsm delta std: val={d3_v.std():.4f}, test={d3_t.std():.4f}")

    base39_v = base37_v + 0.12 * d3_v
    base39_t = base37_t + 0.12 * d3_t

    # Exact Bayes raw-logit calibration (fit on base37_v to keep exact same scale!)
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    mu_rt, sd_rt = raw_ens_stats("test", m_t)
    Xv_cal = np.column_stack([base37_v * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    a_raw, b_mu, c_raw = res_v.x
    tau_global, _ = fit_init(base37_v, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))

    gam = 0.75
    tau_fv = (1.0 - gam) * tau_global + gam * (a_raw * sd_rv)
    tau_ft = (1.0 - gam) * tau_global + gam * (a_raw * sd_rt)

    # Grand Trinity Counter-Physics (Trin B: 25% V2 + 25% V4 + 50% V5_AllRandom_533k)
    has_v = ~np.isnan(np.load(CACHE / "val_x.npy")[:, 0])
    has_t = ~np.isnan(np.load(CACHE / "test_x.npy")[:, 0])
    has_tr = ~np.isnan(np.load(CACHE / "train_x.npy", mmap_mode="r")[:, 0])

    specs = [
        (0.200, MC2, "b1"),
        (0.050, MC2, "b2"),
        (0.125, MC4, "v4_b1"),
        (0.125, MC4, "v4_b2"),
        (0.200, MC5, "v5_b1"),
        (0.200, MC5, "v5_b2"),
        (0.100, MC5, "v5_b3"),
    ]
    b_v = sum(w * load_zc(d / f"val_{p}.npy", has_v) for w, d, p in specs)
    b_t = sum(w * load_zc(d / f"test_{p}.npy", has_t) for w, d, p in specs)
    b_tr = sum(w * load_zc(d / f"oof_{p}.npy", has_tr) for w, d, p in specs)

    tr_y = np.load(CACHE / "train_y.npy")
    tr_sizes = np.load(CACHE / "train_sizes.npy")
    raw_parts = [np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0) for name, n_l in (("R90", 6), ("R85b", 4))]
    tr_raw_init = 1.040436 * np.concatenate(raw_parts) + 0.055641 * np.log(np.repeat(tr_sizes, tr_sizes).astype(np.float64)) - 0.070620
    nd_4win = float(ndcg_by_group(tr_y, tr_raw_init + 0.95 * b_tr, tr_sizes, (None,))["ndcg"].mean())
    print(f"Grand Trinity 4-window CV (122k random feeds): {nd_4win:.6f} | test obs mean={b_t[has_t].mean():+.4f}, std={b_t[has_t].std():.3f}")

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
    nd37 = ndcg_by_group(y_v, tau_fv * base37_v + 0.95 * b1_v37 + 1e3 * hits_v - 3.0 * neg_v, m_v, (None,))["ndcg"]
    val_score = tau_fv * base39_v + 0.95 * b_v + 1e3 * hits_v - 3.0 * neg_v
    nd = ndcg_by_group(y_v, val_score, m_v, (None,))["ndcg"]

    pa = paired(nd, v026_nd, m_v > 0)
    p37 = paired(nd, nd37, m_v > 0)
    pf = paired(nd, nd37, fit_v)
    pt = paired(nd, nd37, tune_v)
    pl_late = paired(nd, nd37, late_v)
    pll = paired(nd, nd37, late_long)
    print("\n=== V039 LOCAL VAL AUDIT (BEFORE val->test EB) ===")
    print(f"  all  : {nd.mean():.6f} (vs v026 {pa['delta']:+.6f}, vs v037 {p37['delta']:+.6f} CI95 {p37['cluster_ci95']})")
    print(f"  fit  : {nd[fit_v].mean():.6f} (vs v037 {pf['delta']:+.6f})")
    print(f"  tune : {nd[tune_v].mean():.6f} (vs v037 {pt['delta']:+.6f})")
    print(f"  late : {nd[late_v].mean():.6f} (vs v037 {pl_late['delta']:+.6f})")
    print(f"  llong: {nd[late_long].mean():.6f} (vs v037 {pll['delta']:+.6f})")

    # Raw-calibrated val->test EB (a=0.25, w=0.40) + zero-artifact clean_df5_prior (wd=0.15)
    p_val_prior = expit(np.clip(Xv_cal @ res_v.x, -20.0, 20.0))
    f5_v, f5_t = raw_f5("val"), raw_f5("test")
    ts_v = np.repeat(np.load(NN / "val/timestamp.npy").astype(np.int64), m_v)
    agg_val = pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_val_prior, "f5": f5_v, "ts": ts_v}).sort("ts").group_by("item_id").agg([
        pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos"), pl.col("f5").last().alias("last_f5"),
    ])
    tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid, "f5": f5_t}).join(agg_val, on="item_id", how="left").sort("row")
    cnt_t = tj["cnt"].fill_null(0).to_numpy()
    pos_t = tj["pos"].fill_null(0.0).to_numpy()
    exp_t = tj["exp_pos"].fill_null(0.0).to_numpy()
    lf5_t = tj["last_f5"].fill_null(0.0).to_numpy()
    eb_test = np.where(cnt_t > 0, np.log((pos_t + 0.25) / (exp_t + 0.25)), 0.0)
    clean_df5 = np.where((cnt_t > 0) & (f5_t > 0.0) & (lf5_t > 0.0), np.clip(f5_t - lf5_t, -0.5, 0.5), 0.0)

    test_raw = tau_ft * base39_t + 0.95 * b_t + 0.40 * eb_test + 0.15 * clean_df5 + 1e3 * hits_t - 3.0 * neg_t
    out_path = Path("runs/submissions/v039_grand_trinity_v5_driftfree_qsm.parquet")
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
