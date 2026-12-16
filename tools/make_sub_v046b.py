"""Reproducible Builder & Full Verification for Submission v046b (5-Model MuonTabR MT1..MT5 w/ Causal g16+st_drop=0.25 + 5-Fold FT + TrajEnc + F5Traj NN v9 + Clean QSM!).

Strict Golden-Law upgrade over v046a (0.401854 Public LB):
  1. Adds historic single-model breakthrough MT5_full_g16_knots_g2_s955 (tr=0.402072 / late=0.40365 / 50/50 FT=0.402842 /
     strict FWD->L=0.40442 / QSM=3.70264 / QSM_late=3.69529 / 99.2% pub & 100.1% priv parity, 95.8% FRESH parity!).
     Pure 5-Model MuonTabR+FT50 alone reaches 0.403294 val / 0.40425 late / 3.69940 QSM / 99.7% parity!
  2. Raises MuonTabR Stage-1 share 78% -> a_mt (0.85 default) with exact logit scale-locking.
  3. Retains exact Pure Future Isolation (PUB_obs=+0.0000, cp/b_obs>=0.340), F5Traj NN v9, high-reg Linear QSM (20k/30k),
     and calibrated val->test ItemEB (prior=0.40, alpha=0.35, exact OOF val_clean prior).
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


def make_w5(w5: float) -> dict[str, float]:
    rem = 1.0 - w5
    # Preserve proven v046a diversity ratios across MT1..MT4 (with strong poplight weight!)
    return {
        "MT1_full_luo_s951": rem * 0.215,
        "MT2_poplight_s952": rem * 0.280,
        "MT3_full_luo_pseudo_g2_s953": rem * 0.245,
        "MT4_full_luo_knots_g2_s954": rem * 0.260,
        "MT5_full_g16_knots_g2_s955": w5,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--mt5-w", type=float, default=0.35)
    ap.add_argument("--a-mt", type=float, default=0.85)
    ap.add_argument("--ft-w", type=float, default=0.50)
    ap.add_argument("--cp-w", type=float, default=0.95)
    ap.add_argument("--fj9-w", type=float, default=0.14)
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("runs/submissions/v046b_gen2_mt5_g16_ft50_trajenc_fj9_5pcen.parquet"),
    )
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
        "MT5_full_g16_knots_g2_s955",
    ]
    M = {k: load_mt(k, m_v, m_t) for k in names}
    s1_44_v = fc(A["s1_44a_v"], m_v)
    s1_44_t = fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())

    fj9_v_raw = np.load(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy").astype(np.float64)
    fj9_t_raw = np.load(D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy").astype(np.float64)
    fj9_v = np.where(has_v, fj9_v_raw - fj9_v_raw[has_v].mean(), 0.0)
    fj9_t = np.where(has_t, fj9_t_raw - fj9_t_raw[pub_r & has_t].mean(), 0.0)
    cp_v = (1.02 - args.fj9_w) * A["cp5_v"] + args.fj9_w * fj9_v
    cp_t = (1.02 - args.fj9_w) * A["cp5_t"] + args.fj9_w * fj9_t

    def combine_mt(wts: dict[str, float], ftw: float):
        vo = sum(
            w * ((1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_v"] / M[k]["ft_v"].std()))
            for k, w in wts.items()
        )
        vf = sum(
            w * ((1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["fw_v"] / M[k]["ft_v"].std()))
            for k, w in wts.items()
        )
        to = sum(
            w * ((1.0 - ftw) * (M[k]["tr_t"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_t"] / M[k]["ft_v"].std()))
            for k, w in wts.items()
        )
        return fc(vo, m_v), fc(vf, m_v), fc(to, m_t)

    def eval_cfg(tag, wts, ftw, a_mt, cp_w, ref_c=None, ref_e=None):
        mt_vo, mt_vf, mt_to = combine_mt(wts, ftw)
        mt_sc = s1_std / float(mt_vo.std())
        s1_vo = (1.0 - a_mt) * s1_44_v + a_mt * (mt_vo * mt_sc)
        s1_vf = (1.0 - a_mt) * s1_44_v + a_mt * (mt_vf * mt_sc)
        s1_to = (1.0 - a_mt) * s1_44_t + a_mt * (mt_to * mt_sc)
        fac = s1_std / float(s1_vo.std())
        s1_vo *= fac
        s1_vf *= fac
        s1_to *= fac

        base_vo_clean = s1_vo + A["resid44a_v"] + cp_w * cp_v
        base_vf_clean = s1_vf + A["resid44a_v"] + cp_w * cp_v
        base_t_clean = s1_to + A["resid44a_t"] + cp_w * cp_t
        base_vo_eval = base_vo_clean + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        base_vf_eval = base_vf_clean + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        base_t_eval = base_t_clean + 1e3 * A["hits_t"] - 3.0 * A["neg_t"]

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
        cp_obs = float((cp_w * cp_t[obs_pub]).std() / (s1_to + A["resid44a_t"])[obs_pub].std())
        pub_obs_mean = float(cp_t[obs_pub].mean())
        priv_obs_mean = float(cp_t[(~pub_r) & has_t].mean())

        res = eval_suite(
            tag,
            val_clean,
            val_eval,
            fwd_clean,
            fwd_eval,
            y_v,
            m_v,
            ts_v,
            fit_v,
            tune_v,
            late_v,
            w_pub,
            ref_nd_clean=ref_c,
            ref_nd_eval=ref_e,
            extra_tag=(
                f" | @1={hit_at_1(y_v, val_clean, m_v, m_v > 0):.5f} cp/b={cp_obs:.3f} "
                f"s2std={s2_o.std():.4f} s2p={100*s2_t.std()/s2_o.std():.1f}% "
                f"PUB_obs={pub_obs_mean:+.4f} PRIV_obs={priv_obs_mean:+.4f}"
            ),
        )
        return res, val_clean, base_t_eval + s2_t, mt_vo, mt_to

    # Exact v046a reference (0.401854 Public LB!)
    w4 = {
        "MT1_full_luo_s951": 0.24,
        "MT2_poplight_s952": 0.24,
        "MT3_full_luo_pseudo_g2_s953": 0.25,
        "MT4_full_luo_knots_g2_s954": 0.27,
    }
    r46a, _, _, _, _ = eval_cfg("v046a_ref (0.401854 LB)", w4, 0.50, 0.78, 0.95)
    rc, re = r46a["nd_clean"], r46a["nd_eval"]

    if args.sweep:
        print("\n=== Fine Calibration Sweep (MT5_w x a_mt x ft_w x cp_w) ===", flush=True)
        for tag, mw, am, fw, cw in [
            ("mw=0.35 a=0.85 ft=0.50 cp=0.95", 0.35, 0.85, 0.50, 0.95),
            ("mw=0.38 a=0.85 ft=0.50 cp=0.95", 0.38, 0.85, 0.50, 0.95),
            ("mw=0.38 a=0.88 ft=0.50 cp=0.95", 0.38, 0.88, 0.50, 0.95),
            ("mw=0.38 a=0.90 ft=0.50 cp=0.95", 0.38, 0.90, 0.50, 0.95),
            ("mw=0.38 a=0.88 ft=0.50 cp=0.98", 0.38, 0.88, 0.50, 0.98),
            ("mw=0.38 a=0.88 ft=0.45 cp=0.95", 0.38, 0.88, 0.45, 0.95),
            ("mw=0.40 a=0.88 ft=0.50 cp=0.95", 0.40, 0.88, 0.50, 0.95),
            ("mw=0.35 a=0.88 ft=0.50 cp=0.95", 0.35, 0.88, 0.50, 0.95),
        ]:
            eval_cfg(tag, make_w5(mw), fw, am, cw, rc, re)
        return

    w5 = make_w5(args.mt5_w)
    _, val_clean, test_no_eb, mt_vo, mt_to = eval_cfg(
        f"v046b (MT5={args.mt5_w:.2f} a={args.a_mt:.2f} ft={args.ft_w:.2f} cp={args.cp_w:.2f})",
        w5,
        args.ft_w,
        args.a_mt,
        args.cp_w,
        rc,
        re,
    )
    print(
        f"MT5+FT Stage-1 parity: all={100*mt_to.std()/mt_vo.std():.1f}% "
        f"pub={100*mt_to[pub_r].std()/mt_vo.std():.1f}% priv={100*mt_to[~pub_r].std()/mt_vo.std():.1f}%",
        flush=True,
    )

    # Calibrated val->test ItemEB (prior=0.40, alpha=0.35, exact OOF val_clean prior!)
    val_iid = np.load(NN / "val/item_id.npy")
    test_iid = np.load(NN / "test/item_id.npy")
    mu_rv = A["mu_rv"]
    cal_full = minimize(
        lambda w: np.mean(
            np.logaddexp(0.0, w[0] * val_clean + w[1] * mu_rv + w[2])
            - y_v * (w[0] * val_clean + w[1] * mu_rv + w[2])
        ),
        [1.0, 0.5, -3.5],
        method="BFGS",
    ).x
    p_val_prior = expit(np.clip(cal_full[0] * val_clean + cal_full[1] * mu_rv + cal_full[2], -20.0, 20.0))
    agg_val = (
        pl.DataFrame({"item_id": val_iid, "y": y_v.astype(np.float64), "p": p_val_prior})
        .group_by("item_id")
        .agg([pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp_pos")])
    )
    tj = (
        pl.DataFrame({"row": np.arange(len(test_iid), dtype=np.int32), "item_id": test_iid})
        .join(agg_val, on="item_id", how="left")
        .fill_null(0.0)
        .sort("row")
    )
    eb_test = np.where(
        tj["cnt"].to_numpy() > 0,
        np.log((tj["pos"].to_numpy() + 0.40) / (tj["exp_pos"].to_numpy() + 0.40)),
        0.0,
    )

    test_raw = test_no_eb + 0.35 * eb_test
    assert np.isfinite(test_raw).all(), "Non-finite values in test_raw!"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(
        {"feed_id": np.repeat(np.load(NN / "test/feed_id.npy"), m_t), "item_id": test_iid, "raw": test_raw}
    )
    frame = frame.group_by(["feed_id", "item_id"], maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(
        score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)
    ).select(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
    check = validate_submission(sub, DATA / "sample_submission.parquet")
    sub.write_parquet(args.out, compression="zstd")
    h = hashlib.sha256(args.out.read_bytes()).hexdigest()

    for ref_name, ref_p in [
        ("v046a (0.401854 LB)", Path("runs/submissions/v046a_gen2_mt4_ft50_trajenc_fj9_5pcen.parquet")),
        ("v045b (0.401181 LB)", Path("runs/submissions/v045b_muontab_mt1_mt2pop_5pcen.parquet")),
    ]:
        if ref_p.exists():
            ref = pl.read_parquet(ref_p)
            j = sub.join(ref, on=["feed_id", "item_id"], suffix="_ref")
            c = float(np.corrcoef(j["score"].to_numpy(), j["score_ref"].to_numpy())[0, 1])
            top1_match = float(
                j.group_by("feed_id")
                .agg(
                    [
                        pl.col("item_id").sort_by("score").last().alias("i1"),
                        pl.col("item_id").sort_by("score_ref").last().alias("i2"),
                    ]
                )
                .select((pl.col("i1") == pl.col("i2")).mean())
                .item()
            )
            print(f"  vs {ref_name:20s}: rank_corr={c:.5f} | top1_agreement={100*top1_match:.2f}%", flush=True)

    print(f"\nVALIDATED SUBMISSION SAVED: {args.out}\nSHA256={h}\ncheck={check}", flush=True)


if __name__ == "__main__":
    main()
