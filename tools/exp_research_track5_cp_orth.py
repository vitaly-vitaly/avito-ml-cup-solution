"""Track 5 Research:
  5A: Counter-Physics Nonlinear Tail Saturation (asinh / tanh) & Positive/Negative Asymmetry Calibration
      (strictly fit on fit+tune -> evaluated on late + full 5-fold user-grouped Stage-2 QSM!)
  5B: Surgical Non-MuonTabR Anchor Upgrade (KEEP MT=85% untouched, upgrade 15% s1_44a anchor by replacing
      weak DIR1_DeepInt 0.3948 with DIR2_DeepInt_G16 0.3972 + HC1_HierCat_G16 0.3960 + MR3_MegaV2_d384!)
  5C: FT_clean42_MT4 / FT_clean42_MT5 gk26-drift hedging check (80% FT_68 + 20% FT_clean42)!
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
from tools.make_sub_v046c import MT_NAMES, PRESETS
from tools.private_mix_audit import get_mix_weights, wstats

D44 = Path("/data/avito_v044")
D45 = Path("/data/avito_v045")


def main():
    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r, has_v, has_t = A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    fit_v, tune_v, late_v, w_pub_old = A["fit_v"], A["tune_v"], A["late_v"], A["w_pub"]
    W = get_mix_weights(m_v, m_t, pub_r)
    w_pub, w_priv = W["pub"], W["priv"]

    M = {k: load_mt(k, m_v, m_t) for k in MT_NAMES}
    s1_44_v, s1_44_t = fc(A["s1_44a_v"], m_v), fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())
    wts = PRESETS["w8_star"]
    ftw = 0.50

    def combine_mt(m_dict):
        go = fc(sum(w * ((1-ftw)*(m_dict[k]["tr_v"]/m_dict[k]["tr_v"].std()) + ftw*(m_dict[k]["ft_v"]/m_dict[k]["ft_v"].std())) for k, w in wts.items()), m_v)
        gf = fc(sum(w * ((1-ftw)*(m_dict[k]["tr_v"]/m_dict[k]["tr_v"].std()) + ftw*(m_dict[k]["fw_v"]/m_dict[k]["ft_v"].std())) for k, w in wts.items()), m_v)
        gt = fc(sum(w * ((1-ftw)*(m_dict[k]["tr_t"]/m_dict[k]["tr_v"].std()) + ftw*(m_dict[k]["ft_t"]/m_dict[k]["ft_v"].std())) for k, w in wts.items()), m_t)
        _, sdo = fz_sd(go, m_v); _, sdf = fz_sd(gf, m_v); _, sdt = fz_sd(gt, m_t)
        to_zv = sum(w * fz_sd(m_dict[k]["tr_v"], m_v)[0] for k, w in wts.items())
        ft_zv = sum(w * fz_sd(m_dict[k]["ft_v"], m_v)[0] for k, w in wts.items())
        fw_zv = sum(w * fz_sd(m_dict[k]["fw_v"], m_v)[0] for k, w in wts.items())
        to_zt = sum(w * fz_sd(m_dict[k]["tr_t"], m_t)[0] for k, w in wts.items())
        ft_zt = sum(w * fz_sd(m_dict[k]["ft_t"], m_t)[0] for k, w in wts.items())
        mo = fc(fz_sd((1-ftw)*fz_sd(to_zv,m_v)[0] + ftw*fz_sd(ft_zv,m_v)[0], m_v)[0] * sdo, m_v)
        mf = fc(fz_sd((1-ftw)*fz_sd(to_zv,m_v)[0] + ftw*fz_sd(fw_zv,m_v)[0], m_v)[0] * sdf, m_v)
        mt = fc(fz_sd((1-ftw)*fz_sd(to_zt,m_t)[0] + ftw*fz_sd(ft_zt,m_t)[0], m_t)[0] * sdt, m_t)
        return mo, mf, mt

    mt_vo, mt_vf, mt_to = combine_mt(M)
    mt_sc = s1_std / float(mt_vo.std())
    fj9_v, fj9_t = load_cp_pair(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy", D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy", has_v, has_t, pub_r)
    cp_v = 0.88 * A["cp5_v"] + 0.14 * fj9_v
    cp_t = 0.88 * A["cp5_t"] + 0.14 * fj9_t

    ref_c = ref_e = None
    def run_cfg(tag, s1o, s1f, s1t, cpv, cpt):
        nonlocal ref_c, ref_e
        bco, bcf, bct = s1o + A["resid44a_v"] + cpv, s1f + A["resid44a_v"] + cpv, s1t + A["resid44a_t"] + cpt
        beo, bef = bco + 1e3*A["hits_v"] - 3.0*A["neg_v"], bcf + 1e3*A["hits_v"] - 3.0*A["neg_v"]
        o1, t1 = cv_user_qsm(beo, A["XQv"], A["XQt"], y_v, m_v, reg=20000.0)
        o2, t2 = cv_user_qsm(beo, A["XQv"], A["XQt"], y_v, m_v, reg=30000.0)
        wf1 = fit_qsm_w(bef, A["XQv"], y_v, m_v, fit_v | tune_v, reg=20000.0)
        wf2 = fit_qsm_w(bef, A["XQv"], y_v, m_v, fit_v | tune_v, reg=30000.0)
        s2o, s2t = fc(0.55*o1 + 0.45*o2, m_v), fc(0.55*t1 + 0.45*t2, m_t)
        s2f = fc(0.55*(A["XQv"]@wf1) + 0.45*(A["XQv"]@wf2), m_v)
        vc, ve, fcs, fes = bco+s2o, beo+s2o, bcf+s2f, bef+s2f
        obs_pub = pub_r & has_t
        cp_obs = float(cpt[obs_pub].std() / (s1t + A["resid44a_t"])[obs_pub].std())
        r = eval_suite(tag, vc, ve, fcs, fes, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub_old,
                       ref_nd_clean=ref_c, ref_nd_eval=ref_e,
                       extra_tag=f" | @1={hit_at_1(y_v,vc,m_v,m_v>0):.5f} cp/b={cp_obs:.3f} s2p={100*s2t.std()/s2o.std():.1f}% PUB_obs={cpt[obs_pub].mean():+.4f}")
        if ref_c is None: ref_c, ref_e = r["nd_clean"], r["nd_eval"]
        else:
            dv, sv = wstats(r["nd_clean"]-ref_c); dp, sp = wstats(r["nd_clean"]-ref_c, w_pub); dr, sr = wstats(r["nd_clean"]-ref_c, w_priv)
            print(f"    -> MIX vs v046c: val={dv:+.5f}+-{sv:.5f} | pub_mix={dp:+.5f}+-{sp:.5f} | priv_mix={dr:+.5f}+-{sr:.5f}", flush=True)

    s1o_ref = 0.15*s1_44_v + 0.85*(mt_vo*mt_sc)
    s1f_ref = 0.15*s1_44_v + 0.85*(mt_vf*mt_sc)
    s1t_ref = 0.15*s1_44_t + 0.85*(mt_to*mt_sc)
    fac0 = s1_std / float(s1o_ref.std()); s1o_ref *= fac0; s1f_ref *= fac0; s1t_ref *= fac0
    run_cfg("v046c_ref (0.402133 LB)", s1o_ref, s1f_ref, s1t_ref, 0.95*cp_v, 0.95*cp_t)

    # 5A: Fit nonlinear Counter-Physics shaping strictly on fit+tune via QSM!
    b_ft = s1f_ref + A["resid44a_v"]
    ft_mk = fit_v | tune_v
    def shape_cp(x, w_pos, w_neg, k_sat, has_m, ref_m):
        y = np.where(x >= 0, w_pos * k_sat * np.arcsinh(x / k_sat), w_neg * k_sat * np.arcsinh(x / k_sat))
        return np.where(has_m, y - y[ref_m].mean(), 0.0)

    res_sh = minimize(
        lambda p: qsm_loss_np(b_ft + shape_cp(cp_v, p[0], p[1], np.exp(p[2]), has_v, has_v), y_v, m_v, ft_mk),
        [0.95, 0.95, np.log(3.0)], method="Nelder-Mead",
    )
    wp, wn, ks = float(res_sh.x[0]), float(res_sh.x[1]), float(np.exp(res_sh.x[2]))
    print(f"\n=== 5A: Strictly-Forward QSM-Optimal Nonlinear CP Shape (fit+tune ONLY): w_pos={wp:.4f}, w_neg={wn:.4f}, k_sat={ks:.3f} ===", flush=True)
    cp_sh_v = shape_cp(cp_v, wp, wn, ks, has_v, has_v)
    cp_sh_t = shape_cp(cp_t, wp, wn, ks, has_t, pub_r & has_t)
    run_cfg("5A: Nonlinear CP(asinh+asym)", s1o_ref, s1f_ref, s1t_ref, cp_sh_v, cp_sh_t)

    # 5B: Surgical upgrade of the 15% non-MuonTabR anchor (KEEP MT=85% UNTOUCHED!)
    print("\n=== 5B: Surgical 15% Anchor Upgrade (KEEP MT=85% UNTOUCHED!) ===", flush=True)
    dir2_v = fc(0.5*np.load(D45/"DIR2_DeepInt_G16/val_scores.npy") + 0.5*np.load(D45/"DIR2_DeepInt_G16/val_scores_qsm.npy"), m_v)
    dir2_t = fc(0.5*np.load(D45/"DIR2_DeepInt_G16/test_scores.npy") + 0.5*np.load(D45/"DIR2_DeepInt_G16/test_scores_qsm.npy"), m_t)
    hc1_v = fc(np.load(D45/"HC1_HierCat_G16/val_scores.npy").astype(np.float64), m_v)
    hc1_t = fc(np.load(D45/"HC1_HierCat_G16/test_scores.npy").astype(np.float64), m_t)
    _, sd44_v = fz_sd(s1_44_v, m_v); _, sd44_t = fz_sd(s1_44_t, m_t)
    dir2_vn, dir2_tn = fc(fz_sd(dir2_v, m_v)[0]*sd44_v, m_v), fc(fz_sd(dir2_t, m_t)[0]*sd44_t, m_t)
    hc1_vn, hc1_tn = fc(fz_sd(hc1_v, m_v)[0]*sd44_v, m_v), fc(fz_sd(hc1_t, m_t)[0]*sd44_t, m_t)

    for tag, w44, wd2, whc in [
        ("5B: 12%s44+3%DIR2 + 85%MT", 0.12, 0.03, 0.00),
        ("5B: 10%s44+3%DIR2+2%HC1+85MT", 0.10, 0.03, 0.02),
        ("5B: 11%s44+4%DIR2 + 85%MT", 0.11, 0.04, 0.00),
    ]:
        s1o = w44*s1_44_v + wd2*dir2_vn + whc*hc1_vn + 0.85*(mt_vo*mt_sc)
        s1f = w44*s1_44_v + wd2*dir2_vn + whc*hc1_vn + 0.85*(mt_vf*mt_sc)
        s1t = w44*s1_44_t + wd2*dir2_tn + whc*hc1_tn + 0.85*(mt_to*mt_sc)
        f = s1_std / float(s1o.std()); s1o *= f; s1f *= f; s1t *= f
        run_cfg(tag, s1o, s1f, s1t, 0.95*cp_v, 0.95*cp_t)

    # 5C: Blend 20% FT_clean42 into MT4 & MT5 FT to hedge gk26 drift on test_pub/test_priv!
    print("\n=== 5C: FT_clean42 Hedging on MT4 & MT5 (80% FT68 + 20% FT_clean42) ===", flush=True)
    M_c = {k: dict(v) for k, v in M.items()}
    for k, cdir in [("MT4_full_luo_knots_g2_s954", D45/"FT_clean42_MT4"), ("MT5_full_g16_knots_g2_s955", D45/"FT_clean42_MT5")]:
        if (cdir / "val_oof.npy").exists():
            cv = fc(np.load(cdir / "val_oof.npy").astype(np.float64), m_v)
            cf = fc(np.load(cdir / "val_fwd_late.npy").astype(np.float64), m_v)
            ct = fc(np.load(cdir / "test_scores.npy").astype(np.float64), m_t)
            M_c[k]["ft_v"] = 0.80 * M[k]["ft_v"] + 0.20 * cv * (M[k]["ft_v"].std() / cv.std())
            M_c[k]["fw_v"] = 0.80 * M[k]["fw_v"] + 0.20 * cf * (M[k]["ft_v"].std() / cv.std())
            M_c[k]["ft_t"] = 0.80 * M[k]["ft_t"] + 0.20 * ct * (M[k]["ft_v"].std() / cv.std())
    mc_o, mc_f, mc_t = combine_mt(M_c)
    mc_sc = s1_std / float(mc_o.std())
    s1o = 0.15*s1_44_v + 0.85*(mc_o*mc_sc); f = s1_std / float(s1o.std())
    run_cfg("5C: +20% FT_clean42 (MT4/5)", s1o*f, (0.15*s1_44_v + 0.85*(mc_f*mc_sc))*f, (0.15*s1_44_t + 0.85*(mc_t*mc_sc))*f, 0.95*cp_v, 0.95*cp_t)


if __name__ == "__main__":
    main()
