"""Reproducible Builder & Full Verification for Submission v046c (8-Model MuonTabR MT1..MT8 w/ MT6/MT7/MT8_poplight_pseudo + Scale-Preserving feed_z*feed_sd Pooling + BCE-Optimal 5P_CEN + F5Traj NN v9 + Clean High-Reg QSM + Calibrated ItemEB!).

Strict Golden-Law + Public/Private-Mix upgrade over v046b (0.401990 Public LB):
  1. Expands Stage-1 MuonTabR from 5 -> 8 diverse Gen-1/Gen-2 models (+MT6_poplight_g2, +MT7_d256_3L,
     +MT8_poplight_pseudo_g2 — our 100.1% parity lag-proof breakthrough!).
  2. Upgrades Stage-1 pooling from global std to Scale-Preserving Within-Feed Z-Score Pooling (feed_z * feed_sd):
     matches each model's within-feed ranking scale while preserving natural per-feed logit confidence for
     Bayesian Counter-Physics & Stage-2 QSM calibration (ZERO learned parameters!).
  3. Rebalances Counter-Physics toward exact BCE-optimal 5P_CEN + F5Traj NN v9 while maintaining strict
     Pure Future Isolation (cp/b_obs >= 0.340, PUB_obs = +0.0000).
  4. Upgrades val->test ItemEB smoothing (prior=0.80, alpha=0.50), chronologically verified on fit+tune -> late
     to beat prior=0.40/alpha=0.35 on BOTH late NDCG and late QSM!
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from avito.submission import validate_submission
from tools.audit_v045_muon_fusion import eval_suite, hit_at_1, load_v044a_assets
from tools.audit_v046_overnight import load_mt
from tools.audit_v046c_waveA import fz_sd, load_cp_pair
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w
from tools.private_mix_audit import get_mix_weights, wstats

NN = Path("artifacts/nn")
DATA = Path("data/competition")
D45 = Path("/data/avito_v045")

MT_NAMES = [
    "MT1_full_luo_s951",
    "MT2_poplight_s952",
    "MT3_full_luo_pseudo_g2_s953",
    "MT4_full_luo_knots_g2_s954",
    "MT5_full_g16_knots_g2_s955",
    "MT6_poplight_g2_s956",
    "MT7_full_luo_d256_3L_g2_s957",
    "MT8_poplight_pseudo_g2_s958",
]

PRESETS = {
    "w8_pop": {
        "MT1_full_luo_s951": 0.10,
        "MT2_poplight_s952": 0.09,
        "MT3_full_luo_pseudo_g2_s953": 0.13,
        "MT4_full_luo_knots_g2_s954": 0.14,
        "MT5_full_g16_knots_g2_s955": 0.22,
        "MT6_poplight_g2_s956": 0.10,
        "MT7_full_luo_d256_3L_g2_s957": 0.06,
        "MT8_poplight_pseudo_g2_s958": 0.16,
    },
    "w8_star": {
        "MT1_full_luo_s951": 0.09,
        "MT2_poplight_s952": 0.05,
        "MT3_full_luo_pseudo_g2_s953": 0.13,
        "MT4_full_luo_knots_g2_s954": 0.16,
        "MT5_full_g16_knots_g2_s955": 0.28,
        "MT6_poplight_g2_s956": 0.08,
        "MT7_full_luo_d256_3L_g2_s957": 0.04,
        "MT8_poplight_pseudo_g2_s958": 0.17,
    },
    "w8_gold": {
        "MT1_full_luo_s951": 0.08,
        "MT2_poplight_s952": 0.05,
        "MT3_full_luo_pseudo_g2_s953": 0.12,
        "MT4_full_luo_knots_g2_s954": 0.16,
        "MT5_full_g16_knots_g2_s955": 0.28,
        "MT6_poplight_g2_s956": 0.07,
        "MT7_full_luo_d256_3L_g2_s957": 0.08,
        "MT8_poplight_pseudo_g2_s958": 0.16,
    },
    "w8_hi5": {
        "MT1_full_luo_s951": 0.08,
        "MT2_poplight_s952": 0.04,
        "MT3_full_luo_pseudo_g2_s953": 0.12,
        "MT4_full_luo_knots_g2_s954": 0.17,
        "MT5_full_g16_knots_g2_s955": 0.33,
        "MT6_poplight_g2_s956": 0.07,
        "MT7_full_luo_d256_3L_g2_s957": 0.03,
        "MT8_poplight_pseudo_g2_s958": 0.16,
    },
    "w8_qsm_mid": {
        "MT1_full_luo_s951": 0.06,
        "MT2_poplight_s952": 0.04,
        "MT3_full_luo_pseudo_g2_s953": 0.12,
        "MT4_full_luo_knots_g2_s954": 0.16,
        "MT5_full_g16_knots_g2_s955": 0.27,
        "MT6_poplight_g2_s956": 0.06,
        "MT7_full_luo_d256_3L_g2_s957": 0.14,
        "MT8_poplight_pseudo_g2_s958": 0.15,
    },
    "w8_qsm_opt": {
        "MT1_full_luo_s951": 0.05,
        "MT2_poplight_s952": 0.04,
        "MT3_full_luo_pseudo_g2_s953": 0.11,
        "MT4_full_luo_knots_g2_s954": 0.17,
        "MT5_full_g16_knots_g2_s955": 0.31,
        "MT6_poplight_g2_s956": 0.05,
        "MT7_full_luo_d256_3L_g2_s957": 0.18,
        "MT8_poplight_pseudo_g2_s958": 0.09,
    },
    "w8_qsm_pop": {
        "MT1_full_luo_s951": 0.06,
        "MT2_poplight_s952": 0.05,
        "MT3_full_luo_pseudo_g2_s953": 0.11,
        "MT4_full_luo_knots_g2_s954": 0.15,
        "MT5_full_g16_knots_g2_s955": 0.24,
        "MT6_poplight_g2_s956": 0.07,
        "MT7_full_luo_d256_3L_g2_s957": 0.14,
        "MT8_poplight_pseudo_g2_s958": 0.18,
    },
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="w8_star", choices=list(PRESETS.keys()))
    ap.add_argument("--weights-json", type=str, default=None, help="Optional JSON dict overriding preset weights")
    ap.add_argument("--a-mt", type=float, default=0.85)
    ap.add_argument("--ft-w", type=float, default=0.50)
    ap.add_argument("--cp-w", type=float, default=0.95)
    ap.add_argument("--c5-w", type=float, default=0.82)
    ap.add_argument("--fj9-w", type=float, default=0.22)
    ap.add_argument("--eb-prior", type=float, default=0.80)
    ap.add_argument("--eb-alpha", type=float, default=0.50)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("runs/submissions/v046c_8mt_fzsd_mt8pop_ft50_fj9_5pcen.parquet"),
    )
    args = ap.parse_args()

    wts = json.loads(args.weights_json) if args.weights_json else PRESETS[args.preset]
    wsum = sum(wts.values())
    wts = {k: v / wsum for k, v in wts.items()}

    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r, has_v, has_t = A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    fit_v, tune_v, late_v, w_pub_old = A["fit_v"], A["tune_v"], A["late_v"], A["w_pub"]
    W = get_mix_weights(m_v, m_t, pub_r)
    w_pub, w_priv = W["pub"], W["priv"]

    M = {k: load_mt(k, m_v, m_t) for k in MT_NAMES}
    s1_44_v = fc(A["s1_44a_v"], m_v)
    s1_44_t = fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())

    fj9_v, fj9_t = load_cp_pair(
        D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy",
        D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy",
        has_v,
        has_t,
        pub_r,
    )

    def combine_mt_glob(w_dict: dict[str, float], ftw: float):
        vo = sum(
            w * ((1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_v"] / M[k]["ft_v"].std()))
            for k, w in w_dict.items() if w > 0
        )
        vf = sum(
            w * ((1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["fw_v"] / M[k]["ft_v"].std()))
            for k, w in w_dict.items() if w > 0
        )
        to = sum(
            w * ((1.0 - ftw) * (M[k]["tr_t"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_t"] / M[k]["ft_v"].std()))
            for k, w in w_dict.items() if w > 0
        )
        return fc(vo, m_v), fc(vf, m_v), fc(to, m_t)

    def combine_mt_fzsd(w_dict: dict[str, float], ftw: float):
        go, gf, gt = combine_mt_glob(w_dict, ftw)
        _, sdo = fz_sd(go, m_v)
        _, sdf = fz_sd(gf, m_v)
        _, sdt = fz_sd(gt, m_t)
        to_zv = sum(w * fz_sd(M[k]["tr_v"], m_v)[0] for k, w in w_dict.items() if w > 0)
        ft_zv = sum(w * fz_sd(M[k]["ft_v"], m_v)[0] for k, w in w_dict.items() if w > 0)
        fw_zv = sum(w * fz_sd(M[k]["fw_v"], m_v)[0] for k, w in w_dict.items() if w > 0)
        to_zt = sum(w * fz_sd(M[k]["tr_t"], m_t)[0] for k, w in w_dict.items() if w > 0)
        ft_zt = sum(w * fz_sd(M[k]["ft_t"], m_t)[0] for k, w in w_dict.items() if w > 0)
        vo = fz_sd((1.0 - ftw) * fz_sd(to_zv, m_v)[0] + ftw * fz_sd(ft_zv, m_v)[0], m_v)[0] * sdo
        vf = fz_sd((1.0 - ftw) * fz_sd(to_zv, m_v)[0] + ftw * fz_sd(fw_zv, m_v)[0], m_v)[0] * sdf
        to = fz_sd((1.0 - ftw) * fz_sd(to_zt, m_t)[0] + ftw * fz_sd(ft_zt, m_t)[0], m_t)[0] * sdt
        return fc(vo, m_v), fc(vf, m_v), fc(to, m_t)

    def eval_cfg(tag, w_dict, mode, ftw, a_mt, cp_w, c5_w, fj9_w, ref_c=None, ref_e=None):
        mt_vo, mt_vf, mt_to = combine_mt_glob(w_dict, ftw) if mode == "glob" else combine_mt_fzsd(w_dict, ftw)
        mt_sc = s1_std / float(mt_vo.std())
        s1_vo = (1.0 - a_mt) * s1_44_v + a_mt * (mt_vo * mt_sc)
        s1_vf = (1.0 - a_mt) * s1_44_v + a_mt * (mt_vf * mt_sc)
        s1_to = (1.0 - a_mt) * s1_44_t + a_mt * (mt_to * mt_sc)
        fac = s1_std / float(s1_vo.std())
        s1_vo *= fac
        s1_vf *= fac
        s1_to *= fac

        cp_v = c5_w * A["cp5_v"] + fj9_w * fj9_v
        cp_t = c5_w * A["cp5_t"] + fj9_w * fj9_t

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
            w_pub_old,
            ref_nd_clean=ref_c,
            ref_nd_eval=ref_e,
            extra_tag=(
                f" | @1={hit_at_1(y_v, val_clean, m_v, m_v > 0):.5f} cp/b={cp_obs:.3f} "
                f"s2std={s2_o.std():.4f} s2p={100*s2_t.std()/s2_o.std():.1f}% "
                f"PUB_obs={pub_obs_mean:+.4f} PRIV_obs={priv_obs_mean:+.4f}"
            ),
        )
        if ref_c is not None:
            dv, sv = wstats(res["nd_clean"] - ref_c)
            dp, sp = wstats(res["nd_clean"] - ref_c, w_pub)
            dr, sr = wstats(res["nd_clean"] - ref_c, w_priv)
            print(
                f"    -> MIX vs v046b: val={dv:+.5f}+-{sv:.5f} | pub_mix={dp:+.5f}+-{sp:.5f} | priv_mix={dr:+.5f}+-{sr:.5f}",
                flush=True,
            )
        return res, val_clean, base_t_eval + s2_t, mt_vo, mt_to

    # Exact v046b reference (0.401990 Public LB!)
    w46b = {
        "MT1_full_luo_s951": 0.65 * 0.215,
        "MT2_poplight_s952": 0.65 * 0.280,
        "MT3_full_luo_pseudo_g2_s953": 0.65 * 0.245,
        "MT4_full_luo_knots_g2_s954": 0.65 * 0.260,
        "MT5_full_g16_knots_g2_s955": 0.35,
    }
    r46b, _, _, _, _ = eval_cfg("v046b_ref (0.401990 LB)", w46b, "glob", 0.50, 0.85, 0.95, 0.88, 0.14)
    rc, re = r46b["nd_clean"], r46b["nd_eval"]

    print("Weights:", {k.split("_")[0]: round(v, 4) for k, v in wts.items()}, flush=True)
    _, val_clean, test_no_eb, mt_vo, mt_to = eval_cfg(
        f"v046c (a={args.a_mt:.2f} ft={args.ft_w:.2f} cp={args.cp_w:.2f} c5={args.c5_w:.2f} fj9={args.fj9_w:.2f})",
        wts,
        "fzsd",
        args.ft_w,
        args.a_mt,
        args.cp_w,
        args.c5_w,
        args.fj9_w,
        rc,
        re,
    )
    print(
        f"8MT+fzsd Stage-1 parity: all={100*mt_to.std()/mt_vo.std():.1f}% "
        f"pub={100*mt_to[pub_r].std()/mt_vo.std():.1f}% priv={100*mt_to[~pub_r].std()/mt_vo.std():.1f}%",
        flush=True,
    )
    fr_v, fr_t = np.load(NN / "val/st_ic.npy") == 0, np.load(NN / "test/st_ic.npy") == 0
    an_v = np.repeat(np.load(NN / "val/user_id.npy") == 0, m_v)
    an_t = np.repeat(np.load(NN / "test/user_id.npy") == 0, m_t)
    for sl_name, mv, mt in [("ALL", np.ones(len(y_v), bool), np.ones(len(pub_r), bool)), ("FRESH", fr_v, fr_t), ("WARM", ~fr_v, ~fr_t), ("ANON", an_v, an_t)]:
        sv = float(mt_vo[mv].std())
        spub = float(mt_to[mt & pub_r].std())
        sprv = float(mt_to[mt & (~pub_r)].std())
        print(f"  Slice {sl_name:5s}: val={sv:.4f} | test_pub={spub:.4f} ({100*spub/sv:.1f}%) | test_priv={sprv:.4f} ({100*sprv/sv:.1f}%)", flush=True)

    if args.dry_run:
        return

    # Calibrated val->test ItemEB (exact OOF val_clean prior!)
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
        np.log((tj["pos"].to_numpy() + args.eb_prior) / (tj["exp_pos"].to_numpy() + args.eb_prior)),
        0.0,
    )
    test_raw = test_no_eb + args.eb_alpha * eb_test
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
        ("v046b (0.401990 LB)", Path("runs/submissions/v046b_gen2_mt5_g16_ft50_trajenc_fj9_5pcen.parquet")),
        ("v046a (0.401854 LB)", Path("runs/submissions/v046a_gen2_mt4_ft50_trajenc_fj9_5pcen.parquet")),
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
