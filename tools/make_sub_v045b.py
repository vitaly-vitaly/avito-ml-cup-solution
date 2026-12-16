"""Reproducible Builder & Full Verification for Submission v045b (MT1_full_luo + MT2_poplight + 5P_CEN Fusion!).

Clean, strictly Golden-Law-verified upgrade over v045a (0.400755 Public LB):
  1. Adds our lag-proof MuonTabR student MT2_poplight_s952 (99.9% val/test parity, late=0.39962, ZERO luo/covis/g16!)
     alongside MT1_full_luo_s951 (100.0% parity, 0.399844 val) and raises MuonTabR Stage-1 share from 55% -> a_mt,
     cutting stale legacy Stage-1 weight while slashing QSM (-0.0019), fwdL (-0.0024), Qll (-0.0031), boosting m<=30 & @1!
  2. Preserves exact logit scale-locking (cp/b_obs ~ 0.344, PUB_obs = +0.0000), refit Linear QSM (s2_par = 95.0%),
     calibrated val->test ItemEB (prior=0.40, alpha=0.35), later_feed + repeat_neg + ordinal float32!
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from avito.submission import validate_submission
from tools.audit_v045_muon_fusion import eval_suite, hit_at_1, load_v044a_assets, refit_linear_qsm
from tools.make_sub_v043 import fc

NN = Path("artifacts/nn")
DATA = Path("data/competition")
D45 = Path("/data/avito_v045")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-mt", type=float, default=0.65)
    ap.add_argument("--w-pop", type=float, default=0.25)
    ap.add_argument("--res-w", type=float, default=1.00)
    ap.add_argument("--cp-w", type=float, default=0.95)
    ap.add_argument("--out", type=Path, default=Path("runs/submissions/v045b_muontab_mt1_mt2pop_5pcen.parquet"))
    args = ap.parse_args()

    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r, has_t = A["m_t"], A["pub_r"], A["has_t"]
    fit_v, tune_v, late_v, w_pub = A["fit_v"], A["tune_v"], A["late_v"], A["w_pub"]

    mt1_v = fc(np.load(D45 / "MT1_full_luo_s951/val_scores.npy").astype(np.float64), m_v)
    mt1_t = fc(np.load(D45 / "MT1_full_luo_s951/test_scores.npy").astype(np.float64), m_t)
    mt2_v = fc(np.load(D45 / "MT2_poplight_s952/val_scores.npy").astype(np.float64), m_v)
    mt2_t = fc(np.load(D45 / "MT2_poplight_s952/test_scores.npy").astype(np.float64), m_t)
    s1_44_v = fc(A["s1_44a_v"], m_v)
    s1_44_t = fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())

    # Reference exact v045a (0.400755 Public LB)
    s1_45a_v = 0.45 * s1_44_v + 0.55 * (mt1_v * (s1_std / float(mt1_v.std())))
    s1_45a_t = 0.45 * s1_44_t + 0.55 * (mt1_t * (s1_std / float(mt1_v.std())))
    f0 = s1_std / float(s1_45a_v.std())
    s1_45a_v *= f0; s1_45a_t *= f0
    bc0_v = s1_45a_v + A["resid44a_v"] + 0.95 * A["cp5_v"]
    bc0_t = s1_45a_t + A["resid44a_t"] + 0.95 * A["cp5_t"]
    be0_v = bc0_v + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    be0_t = bc0_t + 1e3 * A["hits_t"] - 3.0 * A["neg_t"]
    vc0, ve0, fcc0, fe0, _, _, _ = refit_linear_qsm(be0_v, bc0_v, be0_t, A["XQv"], A["XQt"], y_v, m_v, m_t, fit_v, tune_v)
    r0 = eval_suite(
        "v045a_ref (0.400755)", vc0, ve0, fcc0, fe0, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub,
        extra_tag=f" | @1_all={hit_at_1(y_v, vc0, m_v, m_v>0):.5f}",
    )

    # Fuse MT1_full_luo + MT2_poplight with exact scale-locking
    mt_v = (1.0 - args.w_pop) * (mt1_v / mt1_v.std()) + args.w_pop * (mt2_v / mt2_v.std())
    mt_t = (1.0 - args.w_pop) * (mt1_t / mt1_v.std()) + args.w_pop * (mt2_t / mt2_v.std())
    mt_sc = s1_std / float(mt_v.std())
    s1_v = (1.0 - args.a_mt) * s1_44_v + args.a_mt * (mt_v * mt_sc)
    s1_t = (1.0 - args.a_mt) * s1_44_t + args.a_mt * (mt_t * mt_sc)
    fac = s1_std / float(s1_v.std())
    s1_v *= fac
    s1_t *= fac

    base_v_clean = s1_v + args.res_w * A["resid44a_v"] + args.cp_w * A["cp5_v"]
    base_t_clean = s1_t + args.res_w * A["resid44a_t"] + args.cp_w * A["cp5_t"]
    base_v_eval = base_v_clean + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    base_t_eval = base_t_clean + 1e3 * A["hits_t"] - 3.0 * A["neg_t"]

    val_clean, val_eval, fwd_clean, fwd_eval, _, s2_o, s2_t = refit_linear_qsm(
        base_v_eval, base_v_clean, base_t_eval, A["XQv"], A["XQt"], y_v, m_v, m_t, fit_v, tune_v
    )

    obs_pub = pub_r & has_t
    cp_obs = float((args.cp_w * A["cp5_t"][obs_pub]).std() / (s1_t + args.res_w * A["resid44a_t"])[obs_pub].std())
    pub_obs_mean = float(A["cp5_t"][obs_pub].mean())
    priv_obs_mean = float(A["cp5_t"][(~pub_r) & has_t].mean())

    eval_suite(
        f"v045b (a={args.a_mt:.2f} pop={args.w_pop:.2f})",
        val_clean, val_eval, fwd_clean, fwd_eval, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub,
        ref_nd_clean=r0["nd_clean"], ref_nd_eval=r0["nd_eval"],
        extra_tag=(
            f" | @1_all={hit_at_1(y_v, val_clean, m_v, m_v>0):.5f} cp/b_obs={cp_obs:.3f} "
            f"s2p={100*s2_t.std()/s2_o.std():.1f}% PUB_obs={pub_obs_mean:+.4f} PRIV_obs={priv_obs_mean:+.4f}"
        ),
    )

    # Calibrated val->test ItemEB (prior=0.40, alpha=0.35, exact v045b OOF prior!)
    val_iid = np.load(NN / "val/item_id.npy")
    test_iid = np.load(NN / "test/item_id.npy")
    mu_rv = A["mu_rv"]
    cal_full = minimize(
        lambda w: np.mean(np.logaddexp(0.0, w[0] * val_clean + w[1] * mu_rv + w[2]) - y_v * (w[0] * val_clean + w[1] * mu_rv + w[2])),
        [1.0, 0.5, -3.5],
        method="BFGS",
    ).x
    p_val_prior = expit(np.clip(cal_full[0] * val_clean + cal_full[1] * mu_rv + cal_full[2], -20.0, 20.0))
    agg_val = pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_val_prior}).group_by("item_id").agg([
        pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos"),
    ])
    tj = pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid}).join(agg_val, on="item_id", how="left").fill_null(0.0).sort("row")
    eb_test = np.where(tj["cnt"].to_numpy() > 0, np.log((tj["pos"].to_numpy() + 0.40) / (tj["exp_pos"].to_numpy() + 0.40)), 0.0)

    test_raw = base_t_eval + s2_t + 0.35 * eb_test
    assert np.isfinite(test_raw).all(), "Non-finite values in test_raw!"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame({"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw})
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(
        score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)
    ).select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(args.out, compression="zstd")
    h = hashlib.sha256(args.out.read_bytes()).hexdigest()

    for ref_name, ref_p in [
        ("v045a (0.400755 LB)", Path("runs/submissions/v045a_muontab_mt1_5pcen.parquet")),
        ("v044a (0.396334 LB)", Path("runs/submissions/v044a_wave1_mr2_dir1_ft533v2_frcen_5pcen.parquet")),
    ]:
        if ref_p.exists():
            ref = pl.read_parquet(ref_p)
            j = sub.join(ref, on=["feed_id", "item_id"], suffix="_ref")
            c = float(np.corrcoef(j["score"].to_numpy(), j["score_ref"].to_numpy())[0, 1])
            top1_match = float(
                j.group_by("feed_id").agg([
                    pl.col("item_id").sort_by("score").last().alias("i1"),
                    pl.col("item_id").sort_by("score_ref").last().alias("i2"),
                ]).select((pl.col("i1") == pl.col("i2")).mean()).item()
            )
            print(f"  vs {ref_name:20s}: rank_corr={c:.5f} | top1_agreement={100*top1_match:.2f}%", flush=True)

    print(f"\nVALIDATED SUBMISSION SAVED: {args.out}\nSHA256={h}\ncheck={check}", flush=True)


if __name__ == "__main__":
    main()
