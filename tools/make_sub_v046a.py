"""Reproducible Builder & Full Verification for Submission v046a (Gen-2 MuonTabR MT1..MT4 + 5-Fold FT w/ TrajEnc + F5Traj NN v9 + Clean reg=25k QSM!).

Strict Golden-Law upgrade over v045b (0.401181 Public LB):
  1. 4-Model Diverse MuonTabR Ensemble (MT1_full_luo + MT2_poplight + Gen-2 MT3_pseudo + Gen-2 MT4_knots),
     each blended 50/50 with its 5-fold user-grouped (user_id==0 ungrouped) Val Fine-Tune powered by
     Zero-Leak TrajectoryEncoder (val_pre/test_pre, 0.3585 zero-shot) + hivaze 31 + causal gk26 extras!
     (Pure 4-model MuonTabR+FT alone hits 0.402224 val / 0.40240 FWD->L / 3.70248 QSM at 99.7% val/test parity!)
  2. Raises MuonTabR Stage-1 share 65% -> 78% (cutting legacy S1 35% -> 22%) with exact logit scale-locking.
  3. Upgrades 5P_CEN Counter-Physics with our new 533k-feed 3-seed F5Traj NN v9 (powered by 0.40137 MuonTabR prior,
     strictly centered to PUB_obs=+0.0000, corr(5P_CEN)=0.895).
  4. Tightens Refit Linear QSM Stage-2 regularization (reg=20000/30000, s2std=0.037, s2_par=95.5%) to eliminate
     the -0.0011 Q4/FWD->L overfit from legacy reg=4500/6000 now that FT_MT1..4 absorb those features non-linearly!
  5. Calibrated val->test ItemEB (prior=0.40, alpha=0.35, exact OOF val_clean prior) + later_feed + repeat_neg + ordinal float32.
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
from tools.audit_v045_muon_fusion import eval_suite, hit_at_1, load_v044a_assets
from tools.audit_v046_overnight import load_mt
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w

NN = Path("artifacts/nn")
DATA = Path("data/competition")
D45 = Path("/data/avito_v045")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-mt", type=float, default=0.78)
    ap.add_argument("--ft-w", type=float, default=0.50)
    ap.add_argument("--cp-w", type=float, default=0.95)
    ap.add_argument("--fj9-w", type=float, default=0.14)
    ap.add_argument("--out", type=Path, default=Path("runs/submissions/v046a_gen2_mt4_ft50_trajenc_fj9_5pcen.parquet"))
    args = ap.parse_args()

    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r, has_v, has_t = A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    fit_v, tune_v, late_v, w_pub = A["fit_v"], A["tune_v"], A["late_v"], A["w_pub"]

    names = [
        "MT1_full_luo_s951",
        "MT2_poplight_s952",
        "MT3_full_luo_pseudo_g2_s953",
        "MT4_full_luo_knots_g2_s954",
    ]
    M = {k: load_mt(k, m_v, m_t) for k in names}
    s1_44_v = fc(A["s1_44a_v"], m_v)
    s1_44_t = fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())

    def combine_mt(wts: dict[str, float], ftw: float):
        vo = sum(w * ((1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_v"] / M[k]["ft_v"].std())) for k, w in wts.items())
        vf = sum(w * ((1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["fw_v"] / M[k]["ft_v"].std())) for k, w in wts.items())
        to = sum(w * ((1.0 - ftw) * (M[k]["tr_t"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_t"] / M[k]["ft_v"].std())) for k, w in wts.items())
        return fc(vo, m_v), fc(vf, m_v), fc(to, m_t)

    # Exact v045b reference (0.401181 Public LB)
    vo0, vf0, to0 = combine_mt({"MT1_full_luo_s951": 0.75, "MT2_poplight_s952": 0.25}, 0.0)
    sc0 = s1_std / float(vo0.std())
    s10_v = 0.35 * s1_44_v + 0.65 * (vo0 * sc0)
    s10_t = 0.35 * s1_44_t + 0.65 * (to0 * sc0)
    f0 = s1_std / float(s10_v.std())
    s10_v *= f0; s10_t *= f0
    bc0_v = s10_v + A["resid44a_v"] + 0.95 * A["cp5_v"]
    be0_v = bc0_v + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    be0_t = s10_t + A["resid44a_t"] + 0.95 * A["cp5_t"] + 1e3 * A["hits_t"] - 3.0 * A["neg_t"]
    o10, _ = cv_user_qsm(be0_v, A["XQv"], A["XQt"], y_v, m_v, reg=4500.0)
    o20, _ = cv_user_qsm(be0_v, A["XQv"], A["XQt"], y_v, m_v, reg=6000.0)
    w10 = fit_qsm_w(be0_v, A["XQv"], y_v, m_v, fit_v | tune_v, reg=4500.0)
    w20 = fit_qsm_w(be0_v, A["XQv"], y_v, m_v, fit_v | tune_v, reg=6000.0)
    s2o0 = fc(0.55 * o10 + 0.45 * o20, m_v)
    s2f0 = fc(0.55 * (A["XQv"] @ w10) + 0.45 * (A["XQv"] @ w20), m_v)
    r0 = eval_suite(
        "v045b_ref (0.401181 LB)", bc0_v + s2o0, be0_v + s2o0, bc0_v + s2f0, be0_v + s2f0,
        y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub,
        extra_tag=f" | @1={hit_at_1(y_v, bc0_v + s2o0, m_v, m_v > 0):.5f}",
    )

    # New v046a Stage-1 (MT1..MT4 + 50/50 5-fold FT!)
    w4 = {
        "MT1_full_luo_s951": 0.24,
        "MT2_poplight_s952": 0.24,
        "MT3_full_luo_pseudo_g2_s953": 0.25,
        "MT4_full_luo_knots_g2_s954": 0.27,
    }
    mt_vo, mt_vf, mt_to = combine_mt(w4, args.ft_w)
    print(
        f"MT4+FT50 Stage-1 parity: all={100*mt_to.std()/mt_vo.std():.1f}% "
        f"pub={100*mt_to[pub_r].std()/mt_vo.std():.1f}% priv={100*mt_to[~pub_r].std()/mt_vo.std():.1f}%",
        flush=True,
    )
    mt_sc = s1_std / float(mt_vo.std())
    s1_vo = (1.0 - args.a_mt) * s1_44_v + args.a_mt * (mt_vo * mt_sc)
    s1_vf = (1.0 - args.a_mt) * s1_44_v + args.a_mt * (mt_vf * mt_sc)
    s1_to = (1.0 - args.a_mt) * s1_44_t + args.a_mt * (mt_to * mt_sc)
    fac = s1_std / float(s1_vo.std())
    s1_vo *= fac; s1_vf *= fac; s1_to *= fac

    # Upgraded 5P_CEN + centered F5Traj NN v9 (strict PUB_obs = +0.0000!)
    fj9_v_raw = np.load(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy").astype(np.float64)
    fj9_t_raw = np.load(D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy").astype(np.float64)
    fj9_v = np.where(has_v, fj9_v_raw - fj9_v_raw[has_v].mean(), 0.0)
    fj9_t = np.where(has_t, fj9_t_raw - fj9_t_raw[pub_r & has_t].mean(), 0.0)
    cp_v = (1.02 - args.fj9_w) * A["cp5_v"] + args.fj9_w * fj9_v
    cp_t = (1.02 - args.fj9_w) * A["cp5_t"] + args.fj9_w * fj9_t

    base_vo_clean = s1_vo + A["resid44a_v"] + args.cp_w * cp_v
    base_vf_clean = s1_vf + A["resid44a_v"] + args.cp_w * cp_v
    base_t_clean = s1_to + A["resid44a_t"] + args.cp_w * cp_t
    base_vo_eval = base_vo_clean + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    base_vf_eval = base_vf_clean + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
    base_t_eval = base_t_clean + 1e3 * A["hits_t"] - 3.0 * A["neg_t"]

    # Clean high-reg Linear QSM Stage-2 (reg=20000/30000 -> zero Q4/FWD overfit!)
    o1, t1 = cv_user_qsm(base_vo_eval, A["XQv"], A["XQt"], y_v, m_v, reg=20000.0)
    o2, t2 = cv_user_qsm(base_vo_eval, A["XQv"], A["XQt"], y_v, m_v, reg=30000.0)
    wf1 = fit_qsm_w(base_vf_eval, A["XQv"], y_v, m_v, fit_v | tune_v, reg=20000.0)
    wf2 = fit_qsm_w(base_vf_eval, A["XQv"], y_v, m_v, fit_v | tune_v, reg=30000.0)
    s2_o = fc(0.55 * o1 + 0.45 * o2, m_v)
    s2_t = fc(0.55 * t1 + 0.45 * t2, m_t)
    s2_f = fc(0.55 * (A["XQv"] @ wf1) + 0.45 * (A["XQv"] @ wf2), m_v)

    val_clean = base_vo_clean + s2_o
    val_eval = base_vo_eval + s2_o
    fwd_clean = base_vf_clean + s2_f
    fwd_eval = base_vf_eval + s2_f

    obs_pub = pub_r & has_t
    cp_obs = float((args.cp_w * cp_t[obs_pub]).std() / (s1_to + A["resid44a_t"])[obs_pub].std())
    pub_obs_mean = float(cp_t[obs_pub].mean())
    priv_obs_mean = float(cp_t[(~pub_r) & has_t].mean())

    eval_suite(
        f"v046a (MT4+FT50+FJ9)",
        val_clean, val_eval, fwd_clean, fwd_eval, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub,
        ref_nd_clean=r0["nd_clean"], ref_nd_eval=r0["nd_eval"],
        extra_tag=(
            f" | @1={hit_at_1(y_v, val_clean, m_v, m_v > 0):.5f} cp/b={cp_obs:.3f} "
            f"s2std={s2_o.std():.4f} s2p={100*s2_t.std()/s2_o.std():.1f}% "
            f"PUB_obs={pub_obs_mean:+.4f} PRIV_obs={priv_obs_mean:+.4f}"
        ),
    )

    # Calibrated val->test ItemEB (prior=0.40, alpha=0.35, exact OOF val_clean prior!)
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
        ("v045b (0.401181 LB)", Path("runs/submissions/v045b_muontab_mt1_mt2pop_5pcen.parquet")),
        ("v045a (0.400755 LB)", Path("runs/submissions/v045a_muontab_mt1_5pcen.parquet")),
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
