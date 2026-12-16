"""Grand Golden-Law + Public/Private-Mix Audit of Gen-3 pre2-Native MuonTabR (MT9..MT12 + SWA) vs Exact v046c (0.402133 LB)!

Automatically includes whichever Gen-3 models (MT9, MT10, MT11, MT12) have been pulled to /data/avito_v045/,
audits single-model metrics, last vs SWA, ALL/FRESH/WARM/ANON parity, correlations, pub/priv QSM-optimal weights,
and full end-to-end Stage-2 + Counter-Physics (incl. F5Traj v10 BP + Physics m-dep CP) vs exact v046c!
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import eval_suite, hit_at_1, load_v044a_assets
from tools.audit_v046_overnight import load_mt
from tools.audit_v046c_waveA import fz_sd, load_cp_pair
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w
from tools.make_sub_v046c import MT_NAMES as MT8_NAMES, PRESETS
from tools.private_mix_audit import get_mix_weights, wstats

NN = Path("artifacts/nn")
D45 = Path("/data/avito_v045")

GEN3_NAMES = [
    "MT9_full_luo_pre2_knots_rdrop_g3_s959",
    "MT10_poplight_pre2_pseudo_rdrop_g3_s960",
    "MT11_full_luo_pre2_histaux_pseudo_g3_s961",
    "MT12_full_luo_g16_pre2_knots_g3_s962",
]


def load_mt_with_swa(name: str, m_v: np.ndarray, m_t: np.ndarray, swa_w: float = 0.0) -> dict[str, np.ndarray]:
    d = load_mt(name, m_v, m_t)
    rd = D45 / name
    if swa_w > 0.0 and (rd / "val_scores_swa.npy").exists() and (rd / "test_scores_swa.npy").exists():
        sv = fc(np.load(rd / "val_scores_swa.npy").astype(np.float64), m_v)
        st = fc(np.load(rd / "test_scores_swa.npy").astype(np.float64), m_t)
        d["swa_v"], d["swa_t"] = sv, st
        sc = d["tr_v"].std() / (sv.std() + 1e-9)
        d["tr_v"] = fc((1.0 - swa_w) * d["tr_v"] + swa_w * (sv * sc), m_v)
        d["tr_t"] = fc((1.0 - swa_w) * d["tr_t"] + swa_w * (st * sc), m_t)
    return d


def main():
    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r, has_v, has_t = A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    fit_v, tune_v, late_v, w_pub_old = A["fit_v"], A["tune_v"], A["late_v"], A["w_pub"]
    fr_v, fr_t = np.load(NN / "val/st_ic.npy") == 0, np.load(NN / "test/st_ic.npy") == 0
    an_v = np.repeat(np.load(NN / "val/user_id.npy") == 0, m_v)
    an_t = np.repeat(np.load(NN / "test/user_id.npy") == 0, m_t)
    W = get_mix_weights(m_v, m_t, pub_r)
    w_pub, w_priv = W["pub"], W["priv"]
    w_pub_n, w_priv_n = w_pub / w_pub.sum(), w_priv / w_priv.sum()

    avail_g3 = [
        k for k in GEN3_NAMES
        if (D45 / k / "val_scores.npy").exists() and (D45 / f"FT_{k}" / "val_ft_scores.npy").exists()
    ]
    all_names = MT8_NAMES + avail_g3
    print(f"Loaded {len(MT8_NAMES)} Gen-1/2 + {len(avail_g3)} Gen-3 models: {[k.split('_')[0] for k in avail_g3]}", flush=True)

    M = {k: load_mt_with_swa(k, m_v, m_t, swa_w=0.0) for k in all_names}
    M_swa = {k: load_mt_with_swa(k, m_v, m_t, swa_w=0.40) for k in all_names}

    # 1. Single-model Gen-3 table + SWA comparison + slice parity + correlations!
    print("\n=== 1. SINGLE-MODEL GEN-3 AUDIT (vs MT4, MT5, MT8 Benchmarks) ===")
    print(f"{'Model':32s} | {'val':8s} {'pub_mx':8s} {'priv_m':8s} {'late':8s} {'QSM':7s} {'Q_late':7s} | {'ALL_p':6s} {'FR_p':6s} {'WA_p':6s} {'AN_p':6s} | {'ALL_r':6s} {'c_MT5':6s} {'c_MT8':6s}")
    s_mt5 = 0.5 * fz_sd(M["MT5_full_g16_knots_g2_s955"]["tr_v"], m_v)[0] + 0.5 * fz_sd(M["MT5_full_g16_knots_g2_s955"]["ft_v"], m_v)[0]
    s_mt8 = 0.5 * fz_sd(M["MT8_poplight_pseudo_g2_s958"]["tr_v"], m_v)[0] + 0.5 * fz_sd(M["MT8_poplight_pseudo_g2_s958"]["ft_v"], m_v)[0]

    def show_row(tag, v, t):
        nd = ndcg_by_group(y_v, v, m_v, (None,))["ndcg"]
        qa = qsm_loss_np(v, y_v, m_v, m_v > 0)
        ql = qsm_loss_np(v, y_v, m_v, late_v)
        p = lambda mv, mt, pr: 100.0 * t[mt & pr].std() / v[mv].std()
        zv = fz_sd(v, m_v)[0]
        c5 = np.corrcoef(zv, s_mt5)[0, 1]
        c8 = np.corrcoef(zv, s_mt8)[0, 1]
        print(
            f"{tag:32s} | {nd.mean():.6f} {(nd*w_pub_n).sum():.6f} {(nd*w_priv_n).sum():.6f} {nd[late_v].mean():.6f} "
            f"{qa:.5f} {ql:.5f} | {p(np.ones(len(v),bool),np.ones(len(t),bool),pub_r):5.1f}% "
            f"{p(fr_v,fr_t,pub_r):5.1f}% {p(~fr_v,~fr_t,pub_r):5.1f}% {p(an_v,an_t,pub_r):5.1f}% | "
            f"{p(np.ones(len(v),bool),np.ones(len(t),bool),~pub_r):5.1f}% {c5:.4f} {c8:.4f}",
            flush=True,
        )

    for k in ["MT4_full_luo_knots_g2_s954", "MT5_full_g16_knots_g2_s955", "MT8_poplight_pseudo_g2_s958"] + avail_g3:
        short = k.split("_")[0] + "_" + k.split("_")[1]
        v50 = 0.5 * (M[k]["tr_v"] / M[k]["tr_v"].std()) + 0.5 * (M[k]["ft_v"] / M[k]["ft_v"].std())
        t50 = 0.5 * (M[k]["tr_t"] / M[k]["tr_v"].std()) + 0.5 * (M[k]["ft_t"] / M[k]["ft_v"].std())
        if k in avail_g3:
            show_row(short + " (tr_last)", M[k]["tr_v"], M[k]["tr_t"])
            if "swa_v" in M_swa[k]:
                show_row(short + " (tr_SWA)", M_swa[k]["swa_v"], M_swa[k]["swa_t"])
                show_row(short + " (60last+40SWA)", M_swa[k]["tr_v"], M_swa[k]["tr_t"])
        show_row(short + " (50/50 FT)", v50, t50)
        if k in avail_g3 and "swa_v" in M_swa[k]:
            v50s = 0.5 * (M_swa[k]["tr_v"] / M_swa[k]["tr_v"].std()) + 0.5 * (M_swa[k]["ft_v"] / M_swa[k]["ft_v"].std())
            t50s = 0.5 * (M_swa[k]["tr_t"] / M_swa[k]["tr_v"].std()) + 0.5 * (M_swa[k]["ft_t"] / M_swa[k]["ft_v"].std())
            show_row(short + " (50/50 FT+SWA)", v50s, t50s)

    # 2. Exact pub-mix & priv-mix QSM optimal weights across ALL available MT models!
    print(f"\n=== 2. EXACT QSM-OPTIMAL WEIGHTS ACROSS {len(all_names)} MUONTABR MODELS ===", flush=True)
    def per_feed_qsm(sc):
        st = np.r_[0, np.cumsum(m_v[:-1], dtype=np.int64)]
        mx = np.repeat(np.maximum.reduceat(sc, st), m_v)
        ex = np.exp(sc - mx)
        lse = np.log(np.add.reduceat(ex, st)) + mx[st]
        return np.add.reduceat(y_v, st) * lse - np.add.reduceat(y_v * sc, st)

    Z_all = np.column_stack([0.5 * fz_sd(M_swa[k]["tr_v"], m_v)[0] + 0.5 * fz_sd(M_swa[k]["ft_v"], m_v)[0] for k in all_names])
    SD = np.mean([0.5 * fz_sd(M_swa[k]["tr_v"], m_v)[1] + 0.5 * fz_sd(M_swa[k]["ft_v"], m_v)[1] for k in all_names], axis=0)
    n_m = len(all_names)
    for lbl, fw in [("val-QSM", np.ones(len(m_v))/len(m_v)), ("pub-QSM", w_pub_n), ("prv-QSM", w_priv_n)]:
        def obj(p):
            w = np.exp(p[:n_m]); w /= w.sum()
            return float((per_feed_qsm((Z_all @ w) * SD * np.exp(p[n_m])) * fw).sum())
        res = minimize(obj, np.zeros(n_m + 1), method="BFGS")
        w = np.exp(res.x[:n_m]); w /= w.sum()
        print(f"  {lbl:8s} ({res.fun:.5f}): " + " ".join(f"{all_names[i].split('_')[0]}={w[i]:.3f}" for i in range(n_m)), flush=True)

    # 3. Full End-to-End Golden-Law + Public/Private-Mix Audit vs Exact v046c (0.402133 LB)!
    print("\n=== 3. FULL END-TO-END AUDIT VS EXACT v046c (0.402133 LB) ===", flush=True)
    s1_44_v, s1_44_t = fc(A["s1_44a_v"], m_v), fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())
    fj9_v, fj9_t = load_cp_pair(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy", D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy", has_v, has_t, pub_r)
    fj10_v, fj10_t = load_cp_pair(D45 / "f5_traj_v10_bp/val_traj_nn_v10.npy", D45 / "f5_traj_v10_bp/test_traj_nn_v10.npy", has_v, has_t, pub_r)
    lm_v = np.repeat(np.log(m_v.astype(np.float64)), m_v); lm_mu = float(lm_v.mean())
    lm_vc = lm_v - lm_mu
    lm_tc = np.repeat(np.log(m_t.astype(np.float64)), m_t) - lm_mu

    def combine_fzsd(m_dict, w_dict, ftw=0.50):
        wsum = sum(w_dict.values())
        wd = {k: v / wsum for k, v in w_dict.items() if v > 0}
        go = fc(sum(w * ((1-ftw)*(m_dict[k]["tr_v"]/m_dict[k]["tr_v"].std()) + ftw*(m_dict[k]["ft_v"]/m_dict[k]["ft_v"].std())) for k, w in wd.items()), m_v)
        gf = fc(sum(w * ((1-ftw)*(m_dict[k]["tr_v"]/m_dict[k]["tr_v"].std()) + ftw*(m_dict[k]["fw_v"]/m_dict[k]["ft_v"].std())) for k, w in wd.items()), m_v)
        gt = fc(sum(w * ((1-ftw)*(m_dict[k]["tr_t"]/m_dict[k]["tr_v"].std()) + ftw*(m_dict[k]["ft_t"]/m_dict[k]["ft_v"].std())) for k, w in wd.items()), m_t)
        _, sdo = fz_sd(go, m_v); _, sdf = fz_sd(gf, m_v); _, sdt = fz_sd(gt, m_t)
        to_zv = sum(w * fz_sd(m_dict[k]["tr_v"], m_v)[0] for k, w in wd.items())
        ft_zv = sum(w * fz_sd(m_dict[k]["ft_v"], m_v)[0] for k, w in wd.items())
        fw_zv = sum(w * fz_sd(m_dict[k]["fw_v"], m_v)[0] for k, w in wd.items())
        to_zt = sum(w * fz_sd(m_dict[k]["tr_t"], m_t)[0] for k, w in wd.items())
        ft_zt = sum(w * fz_sd(m_dict[k]["ft_t"], m_t)[0] for k, w in wd.items())
        mo = fc(fz_sd((1-ftw)*fz_sd(to_zv,m_v)[0] + ftw*fz_sd(ft_zv,m_v)[0], m_v)[0] * sdo, m_v)
        mf = fc(fz_sd((1-ftw)*fz_sd(to_zv,m_v)[0] + ftw*fz_sd(fw_zv,m_v)[0], m_v)[0] * sdf, m_v)
        mt = fc(fz_sd((1-ftw)*fz_sd(to_zt,m_t)[0] + ftw*fz_sd(ft_zt,m_t)[0], m_t)[0] * sdt, m_t)
        return mo, mf, mt

    ref_c = ref_e = None
    def run_e2e(tag, m_dict, w_dict, a_mt=0.85, use_fj10=False, phys_cp=False):
        nonlocal ref_c, ref_e
        mo, mf, mt = combine_fzsd(m_dict, w_dict)
        sc = s1_std / float(mo.std())
        s1o = (1-a_mt)*s1_44_v + a_mt*(mo*sc)
        s1f = (1-a_mt)*s1_44_v + a_mt*(mf*sc)
        s1t = (1-a_mt)*s1_44_t + a_mt*(mt*sc)
        f = s1_std / float(s1o.std()); s1o *= f; s1f *= f; s1t *= f
        cpv = (0.82*A["cp5_v"]+0.08*fj9_v+0.14*fj10_v) if use_fj10 else (0.88*A["cp5_v"]+0.14*fj9_v)
        cpt = (0.82*A["cp5_t"]+0.08*fj9_t+0.14*fj10_t) if use_fj10 else (0.88*A["cp5_t"]+0.14*fj9_t)
        wv = (0.95 + 0.06*lm_vc) if phys_cp else 0.95
        wt = (0.95 + 0.06*lm_tc) if phys_cp else 0.95
        bco, bcf, bct = s1o+A["resid44a_v"]+wv*cpv, s1f+A["resid44a_v"]+wv*cpv, s1t+A["resid44a_t"]+wt*cpt
        beo, bef = bco+1e3*A["hits_v"]-3.0*A["neg_v"], bcf+1e3*A["hits_v"]-3.0*A["neg_v"]
        o1, t1 = cv_user_qsm(beo, A["XQv"], A["XQt"], y_v, m_v, reg=20000.0)
        o2, t2 = cv_user_qsm(beo, A["XQv"], A["XQt"], y_v, m_v, reg=30000.0)
        wf1 = fit_qsm_w(bef, A["XQv"], y_v, m_v, fit_v | tune_v, reg=20000.0)
        wf2 = fit_qsm_w(bef, A["XQv"], y_v, m_v, fit_v | tune_v, reg=30000.0)
        s2o, s2t = fc(0.55*o1 + 0.45*o2, m_v), fc(0.55*t1 + 0.45*t2, m_t)
        s2f = fc(0.55*(A["XQv"]@wf1) + 0.45*(A["XQv"]@wf2), m_v)
        vc, ve, fcs, fes = bco+s2o, beo+s2o, bcf+s2f, bef+s2f
        obs_pub = pub_r & has_t
        wt_obs = wt[obs_pub] if np.ndim(wt) > 0 else wt
        cp_obs = float((wt_obs * cpt[obs_pub]).std() / (s1t + A["resid44a_t"])[obs_pub].std())
        r = eval_suite(tag, vc, ve, fcs, fes, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub_old,
                       ref_nd_clean=ref_c, ref_nd_eval=ref_e,
                       extra_tag=f" | @1={hit_at_1(y_v,vc,m_v,m_v>0):.5f} cp/b={cp_obs:.3f} s2p={100*s2t.std()/s2o.std():.1f}% PUB_obs={(wt_obs*cpt[obs_pub]).mean():+.4f}")
        if ref_c is None: ref_c, ref_e = r["nd_clean"], r["nd_eval"]
        else:
            dv, sv = wstats(r["nd_clean"]-ref_c); dp, sp = wstats(r["nd_clean"]-ref_c, w_pub); dr, sr = wstats(r["nd_clean"]-ref_c, w_priv)
            print(f"    -> MIX vs v046c: val={dv:+.5f}+-{sv:.5f} | pub_mix={dp:+.5f}+-{sp:.5f} | priv_mix={dr:+.5f}+-{sr:.5f}", flush=True)

    run_e2e("v046c_ref (0.402133 LB)", M, PRESETS["w8_star"], a_mt=0.85, use_fj10=False, phys_cp=False)

    if len(avail_g3) >= 2:
        w10_bal = {
            "MT1_full_luo_s951": 0.05,
            "MT2_poplight_s952": 0.03,
            "MT3_full_luo_pseudo_g2_s953": 0.08,
            "MT4_full_luo_knots_g2_s954": 0.10,
            "MT5_full_g16_knots_g2_s955": 0.22,
            "MT6_poplight_g2_s956": 0.04,
            "MT7_full_luo_d256_3L_g2_s957": 0.04,
            "MT8_poplight_pseudo_g2_s958": 0.10,
            "MT9_full_luo_pre2_knots_rdrop_g3_s959": 0.16,
            "MT10_poplight_pre2_pseudo_rdrop_g3_s960": 0.18,
        }
        w10_g3heavy = {
            "MT1_full_luo_s951": 0.04,
            "MT2_poplight_s952": 0.02,
            "MT3_full_luo_pseudo_g2_s953": 0.06,
            "MT4_full_luo_knots_g2_s954": 0.08,
            "MT5_full_g16_knots_g2_s955": 0.20,
            "MT6_poplight_g2_s956": 0.03,
            "MT7_full_luo_d256_3L_g2_s957": 0.04,
            "MT8_poplight_pseudo_g2_s958": 0.09,
            "MT9_full_luo_pre2_knots_rdrop_g3_s959": 0.21,
            "MT10_poplight_pre2_pseudo_rdrop_g3_s960": 0.23,
        }
        run_e2e("10MT_bal (last) a85", M, w10_bal, a_mt=0.85, use_fj10=False, phys_cp=False)
        run_e2e("10MT_bal (last+SWA) a85", M_swa, w10_bal, a_mt=0.85, use_fj10=False, phys_cp=False)
        run_e2e("10MT_g3heavy (SWA) a85", M_swa, w10_g3heavy, a_mt=0.85, use_fj10=False, phys_cp=False)
        run_e2e("10MT_g3heavy (SWA) a88", M_swa, w10_g3heavy, a_mt=0.88, use_fj10=False, phys_cp=False)
        run_e2e("10MT_g3heavy + fj10+physCP", M_swa, w10_g3heavy, a_mt=0.85, use_fj10=True, phys_cp=True)


if __name__ == "__main__":
    main()
