"""Full Golden-Law + Public/Private-Mix Audit for v046c (8x MuonTabR + Feed-Z*SD + Counter-Physics v9 BP + Listwise QSM CP BP + FJ9) vs Exact v046b (0.401990 LB)!"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from avito.megaranker_v2 import qsm_loss_np
from tools.audit_v045_muon_fusion import eval_suite, hit_at_1, load_v044a_assets
from tools.audit_v046_overnight import load_mt
from tools.audit_v046c_waveA import fz_sd, load_cp_pair
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w
from tools.private_mix_audit import get_mix_weights, wstats

D45 = Path("/data/avito_v045")


def main():
    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r, has_v, has_t = A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    fit_v, tune_v, late_v, w_pub_old = A["fit_v"], A["tune_v"], A["late_v"], A["w_pub"]
    W = get_mix_weights(m_v, m_t, pub_r)
    w_pub, w_priv = W["pub"], W["priv"]

    names = [
        "MT1_full_luo_s951", "MT2_poplight_s952", "MT3_full_luo_pseudo_g2_s953",
        "MT4_full_luo_knots_g2_s954", "MT5_full_g16_knots_g2_s955",
        "MT6_poplight_g2_s956", "MT7_full_luo_d256_3L_g2_s957", "MT8_poplight_pseudo_g2_s958",
    ]
    M = {k: load_mt(k, m_v, m_t) for k in names}
    s1_44_v, s1_44_t = fc(A["s1_44a_v"], m_v), fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())

    def combine_mt_glob(wts, ftw=0.50):
        vo = sum(w * ((1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_v"] / M[k]["ft_v"].std())) for k, w in wts.items())
        vf = sum(w * ((1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["fw_v"] / M[k]["ft_v"].std())) for k, w in wts.items())
        to = sum(w * ((1.0 - ftw) * (M[k]["tr_t"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_t"] / M[k]["ft_v"].std())) for k, w in wts.items())
        return fc(vo, m_v), fc(vf, m_v), fc(to, m_t)

    def combine_mt_fzsd(wts, ftw=0.50):
        go, gf, gt = combine_mt_glob(wts, ftw)
        _, sdo = fz_sd(go, m_v)
        _, sdf = fz_sd(gf, m_v)
        _, sdt = fz_sd(gt, m_t)
        to_zv = sum(w * fz_sd(M[k]["tr_v"], m_v)[0] for k, w in wts.items())
        ft_zv = sum(w * fz_sd(M[k]["ft_v"], m_v)[0] for k, w in wts.items())
        fw_zv = sum(w * fz_sd(M[k]["fw_v"], m_v)[0] for k, w in wts.items())
        to_zt = sum(w * fz_sd(M[k]["tr_t"], m_t)[0] for k, w in wts.items())
        ft_zt = sum(w * fz_sd(M[k]["ft_t"], m_t)[0] for k, w in wts.items())
        vo = fz_sd((1.0 - ftw) * fz_sd(to_zv, m_v)[0] + ftw * fz_sd(ft_zv, m_v)[0], m_v)[0] * sdo
        vf = fz_sd((1.0 - ftw) * fz_sd(to_zv, m_v)[0] + ftw * fz_sd(fw_zv, m_v)[0], m_v)[0] * sdf
        to = fz_sd((1.0 - ftw) * fz_sd(to_zt, m_t)[0] + ftw * fz_sd(ft_zt, m_t)[0], m_t)[0] * sdt
        return fc(vo, m_v), fc(vf, m_v), fc(to, m_t)

    # Load all Counter-Physics components strictly centered to PUB_obs = +0.0000!
    fj9_v, fj9_t = load_cp_pair(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy", D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy", has_v, has_t, pub_r)
    v9_d6_v, v9_d6_t = load_cp_pair(D45 / "counter_v9_muon/val_V9_MUON_XGB_d6_BP.npy", D45 / "counter_v9_muon/test_V9_MUON_XGB_d6_BP.npy", has_v, has_t, pub_r)
    v9_lg_v, v9_lg_t = load_cp_pair(D45 / "counter_v9_muon/val_V9_MUON_XGB_lg63_BP.npy", D45 / "counter_v9_muon/test_V9_MUON_XGB_lg63_BP.npy", has_v, has_t, pub_r)
    v9_cb_v, v9_cb_t = load_cp_pair(D45 / "counter_v9_muon/val_V9_MUON_CB7_BP.npy", D45 / "counter_v9_muon/test_V9_MUON_CB7_BP.npy", has_v, has_t, pub_r)
    v9_ens_v, v9_ens_t = load_cp_pair(D45 / "counter_v9_muon/val_V9_MUON_BP_ENS3.npy", D45 / "counter_v9_muon/test_V9_MUON_BP_ENS3.npy", has_v, has_t, pub_r)
    qsm_v, qsm_t = load_cp_pair(D45 / "counter_v9_muon/val_V9_MUON_CB7_QSM.npy", D45 / "counter_v9_muon/test_V9_MUON_CB7_QSM.npy", has_v, has_t, pub_r)
    qsm_bp_v, qsm_bp_t = load_cp_pair(D45 / "counter_v9_muon/val_V9_MUON_CB7_QSM_BP.npy", D45 / "counter_v9_muon/test_V9_MUON_CB7_QSM_BP.npy", has_v, has_t, pub_r)

    # Check diversity & std parity of all new Counter-Physics signals!
    cp_46b_v = 0.88 * A["cp5_v"] + 0.14 * fj9_v
    cp_46b_t = 0.88 * A["cp5_t"] + 0.14 * fj9_t
    print("=== Counter-Physics Component Diversity & Test Parity (has_fut rows) ===", flush=True)
    for nm, vv, tt in [
        ("cp5_old    ", A["cp5_v"], A["cp5_t"]),
        ("fj9_nn     ", fj9_v, fj9_t),
        ("v9_xgb_d6BP", v9_d6_v, v9_d6_t),
        ("v9_xgb_lgBP", v9_lg_v, v9_lg_t),
        ("v9_bp_ens3 ", v9_ens_v, v9_ens_t),
        ("v9_qsm     ", qsm_v, qsm_t),
        ("v9_qsm_bp  ", qsm_bp_v, qsm_bp_t),
    ]:
        c_cp5 = float(np.corrcoef(vv[has_v], A["cp5_v"][has_v])[0, 1])
        c_v9 = float(np.corrcoef(vv[has_v], v9_ens_v[has_v])[0, 1])
        print(
            f"  {nm} | std v={vv[has_v].std():.4f} pub={tt[pub_r&has_t].std():.4f} ({100*tt[pub_r&has_t].std()/vv[has_v].std():.1f}%) "
            f"| corr(cp5)={c_cp5:.4f} corr(v9BP)={c_v9:.4f}",
            flush=True,
        )

    def scale_lock_cp(cv, ct, mult=1.0):
        # Strictly zero-centered on has_v and pub_r & has_t, AND scale-locked to cp_46b std!
        cv = np.where(has_v, cv - cv[has_v].mean(), 0.0)
        ct = np.where(has_t, ct - ct[pub_r & has_t].mean(), 0.0)
        sc = float(cp_46b_v[has_v].std() / cv[has_v].std()) * mult
        return cv * sc, ct * sc

    # Build normalized (std-matched!) Counter-Physics blends so each family contributes cleanly!
    def norm_cp(v, t):
        s = float(v[has_v].std())
        return v / s, t / s

    n_cp5_v, n_cp5_t = norm_cp(A["cp5_v"], A["cp5_t"])
    n_fj9_v, n_fj9_t = norm_cp(fj9_v, fj9_t)
    n_v9_v, n_v9_t = norm_cp(v9_ens_v, v9_ens_t)
    n_v9x_v, n_v9x_t = norm_cp(0.5 * v9_d6_v + 0.5 * v9_lg_v, 0.5 * v9_d6_t + 0.5 * v9_lg_t)
    n_qsm_v, n_qsm_t = norm_cp(0.5 * qsm_v + 0.5 * qsm_bp_v, 0.5 * qsm_t + 0.5 * qsm_bp_t)

    w46b = {
        "MT1_full_luo_s951": 0.65 * 0.215, "MT2_poplight_s952": 0.65 * 0.280,
        "MT3_full_luo_pseudo_g2_s953": 0.65 * 0.245, "MT4_full_luo_knots_g2_s954": 0.65 * 0.260,
        "MT5_full_g16_knots_g2_s955": 0.35,
    }
    w8_pop = {
        "MT1_full_luo_s951": 0.10, "MT2_poplight_s952": 0.09, "MT6_poplight_g2_s956": 0.10,
        "MT8_poplight_pseudo_g2_s958": 0.16, "MT3_full_luo_pseudo_g2_s953": 0.13,
        "MT4_full_luo_knots_g2_s954": 0.14, "MT5_full_g16_knots_g2_s955": 0.22,
        "MT7_full_luo_d256_3L_g2_s957": 0.06,
    }
    w8_bal = {
        "MT1_full_luo_s951": 0.11, "MT2_poplight_s952": 0.08, "MT6_poplight_g2_s956": 0.09,
        "MT8_poplight_pseudo_g2_s958": 0.15, "MT3_full_luo_pseudo_g2_s953": 0.13,
        "MT4_full_luo_knots_g2_s954": 0.14, "MT5_full_g16_knots_g2_s955": 0.25,
        "MT7_full_luo_d256_3L_g2_s957": 0.05,
    }

    ref_c = ref_e = None

    def run_cfg(tag, wts, mode, a_mt, cp_v, cp_t, cp_w=0.95):
        nonlocal ref_c, ref_e
        mt_vo, mt_vf, mt_to = combine_mt_glob(wts) if mode == "glob" else combine_mt_fzsd(wts)
        sc = s1_std / float(mt_vo.std())
        s1_vo = (1.0 - a_mt) * s1_44_v + a_mt * (mt_vo * sc)
        s1_vf = (1.0 - a_mt) * s1_44_v + a_mt * (mt_vf * sc)
        s1_to = (1.0 - a_mt) * s1_44_t + a_mt * (mt_to * sc)
        fac = s1_std / float(s1_vo.std())
        s1_vo *= fac; s1_vf *= fac; s1_to *= fac

        bc_vo = s1_vo + A["resid44a_v"] + cp_w * cp_v
        bc_vf = s1_vf + A["resid44a_v"] + cp_w * cp_v
        bc_to = s1_to + A["resid44a_t"] + cp_w * cp_t
        be_vo = bc_vo + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        be_vf = bc_vf + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        be_to = bc_to + 1e3 * A["hits_t"] - 3.0 * A["neg_t"]

        o1, t1 = cv_user_qsm(be_vo, A["XQv"], A["XQt"], y_v, m_v, reg=20000.0)
        o2, t2 = cv_user_qsm(be_vo, A["XQv"], A["XQt"], y_v, m_v, reg=30000.0)
        wf1 = fit_qsm_w(be_vf, A["XQv"], y_v, m_v, fit_v | tune_v, reg=20000.0)
        wf2 = fit_qsm_w(be_vf, A["XQv"], y_v, m_v, fit_v | tune_v, reg=30000.0)
        s2_o = fc(0.55 * o1 + 0.45 * o2, m_v)
        s2_t = fc(0.55 * t1 + 0.45 * t2, m_t)
        s2_f = fc(0.55 * (A["XQv"] @ wf1) + 0.45 * (A["XQv"] @ wf2), m_v)

        vc, ve, fc_s, fe_s = bc_vo + s2_o, be_vo + s2_o, bc_vf + s2_f, be_vf + s2_f
        obs_pub = pub_r & has_t
        cp_obs = float((cp_w * cp_t[obs_pub]).std() / (s1_to + A["resid44a_t"])[obs_pub].std())
        pub_m = float(cp_t[obs_pub].mean())
        res = eval_suite(
            tag, vc, ve, fc_s, fe_s, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub_old,
            ref_nd_clean=ref_c, ref_nd_eval=ref_e,
            extra_tag=f" | @1={hit_at_1(y_v, vc, m_v, m_v > 0):.5f} cp/b={cp_obs:.3f} s2p={100*s2_t.std()/s2_o.std():.1f}% PUB_obs={pub_m:+.4f}",
        )
        if ref_c is None:
            ref_c, ref_e = res["nd_clean"], res["nd_eval"]
        else:
            dv, sv = wstats(res["nd_clean"] - ref_c)
            dp, sp = wstats(res["nd_clean"] - ref_c, w_pub)
            dr, sr = wstats(res["nd_clean"] - ref_c, w_priv)
            print(f"    -> MIX vs v046b: val={dv:+.5f}+-{sv:.5f} | pub_mix={dp:+.5f}+-{sp:.5f} | priv_mix={dr:+.5f}+-{sr:.5f}", flush=True)

    print("\n=== FULL SCALE-LOCKED v046c AUDIT vs EXACT v046b (0.401990 Public LB!) ===", flush=True)
    run_cfg("v046b_ref (0.401990 LB)", w46b, "glob", 0.85, cp_46b_v, cp_46b_t)
    run_cfg("8MT_pop + old_cp", w8_pop, "fzsd", 0.85, cp_46b_v, cp_46b_t)

    # Scale-locked Next-Gen Counter-Physics blends (5P_CEN + V9_BP + Listwise_QSM_BP + FJ9)!
    blends = [
        ("CP_A (45cp5/25v9BP/20QSM/10fj9)", 0.45, 0.25, 0.20, 0.10, False, 1.02),
        ("CP_B (35cp5/30v9BP/25QSM/10fj9)", 0.35, 0.30, 0.25, 0.10, False, 1.02),
        ("CP_C (30cp5/30v9XGB/30QSM/10fj9)", 0.30, 0.30, 0.30, 0.10, True, 1.02),
        ("CP_D (40cp5/25v9XGB/25QSM/10fj9)", 0.40, 0.25, 0.25, 0.10, True, 1.02),
        ("CP_E (25cp5/30v9BP/35QSM/10fj9)", 0.25, 0.30, 0.35, 0.10, False, 1.02),
    ]
    for tag, wc, wv, wq, wf, use_x, mult in blends:
        vv9, tt9 = (n_v9x_v, n_v9x_t) if use_x else (n_v9_v, n_v9_t)
        cv, ct = scale_lock_cp(wc * n_cp5_v + wv * vv9 + wq * n_qsm_v + wf * n_fj9_v, wc * n_cp5_t + wv * tt9 + wq * n_qsm_t + wf * n_fj9_t, mult)
        run_cfg(f"8MT_pop + {tag}", w8_pop, "fzsd", 0.85, cv, ct)

    # Also test 8MT_bal with CP_B and CP_D!
    for tag, wc, wv, wq, wf, use_x in [
        ("CP_B (35/30v9BP/25QSM/10)", 0.35, 0.30, 0.25, 0.10, False),
        ("CP_D (40/25v9XGB/25QSM/10)", 0.40, 0.25, 0.25, 0.10, True),
    ]:
        vv9, tt9 = (n_v9x_v, n_v9x_t) if use_x else (n_v9_v, n_v9_t)
        cv, ct = scale_lock_cp(wc * n_cp5_v + wv * vv9 + wq * n_qsm_v + wf * n_fj9_v, wc * n_cp5_t + wv * tt9 + wq * n_qsm_t + wf * n_fj9_t, 1.02)
        run_cfg(f"8MT_bal + {tag}", w8_bal, "fzsd", 0.85, cv, ct)


if __name__ == "__main__":
    main()
