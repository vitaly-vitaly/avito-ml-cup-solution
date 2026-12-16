"""Deep Slice-Parity & Golden-Law Audit of MT5_full_g16_knots_g2_s955 (+ FT_MT5) vs exact v046a (0.401854 Public LB)!"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import eval_suite, hit_at_1, load_v044a_assets
from tools.audit_v046_overnight import load_mt
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w

D45 = Path("/data/avito_v045")


def main():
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

    # 1. CRITICAL SLICE PARITY CHECK FOR MT5 (g16 + st_drop=0.25!)
    u_v = np.repeat(np.load("artifacts/nn/val/user_id.npy") == 0, m_v)
    u_t = np.repeat(np.load("artifacts/nn/test/user_id.npy") == 0, m_t)
    mt5_v = 0.5 * M["MT5_full_g16_knots_g2_s955"]["tr_v"] + 0.5 * M["MT5_full_g16_knots_g2_s955"]["ft_v"]
    mt5_t = 0.5 * M["MT5_full_g16_knots_g2_s955"]["tr_t"] + 0.5 * M["MT5_full_g16_knots_g2_s955"]["ft_t"]
    mt5_tr_v, mt5_tr_t = M["MT5_full_g16_knots_g2_s955"]["tr_v"], M["MT5_full_g16_knots_g2_s955"]["tr_t"]
    print("=== MT5_full_g16_knots_g2 Slice Parity (val vs test_pub vs test_priv) ===", flush=True)
    for tag, vv, tt in [("MT5_tr", mt5_tr_v, mt5_tr_t), ("MT5_50/50", mt5_v, mt5_t)]:
        for sn, mv, mp, mr in [
            ("ALL",   np.ones(len(vv), bool), pub_r, ~pub_r),
            ("FRESH", A["fr_v"],  A["fr_t"] & pub_r,  A["fr_t"] & ~pub_r),
            ("WARM",  ~A["fr_v"], ~A["fr_t"] & pub_r, ~A["fr_t"] & ~pub_r),
            ("ANON",  u_v,        u_t & pub_r,        u_t & ~pub_r),
        ]:
            print(
                f"  {tag:9s} {sn:5s} | std v={vv[mv].std():.3f} pub={tt[mp].std():.3f} ({100*tt[mp].std()/vv[mv].std():.1f}%) "
                f"priv={tt[mr].std():.3f} ({100*tt[mr].std()/vv[mv].std():.1f}%) | mean v={vv[mv].mean():+.3f} pub={tt[mp].mean():+.3f} priv={tt[mr].mean():+.3f}",
                flush=True,
            )
    print(f"  corr(MT5_tr, MT1_tr)={np.corrcoef(mt5_tr_v, M['MT1_full_luo_s951']['tr_v'])[0,1]:.4f} "
          f"corr(MT5_tr, MT2_tr)={np.corrcoef(mt5_tr_v, M['MT2_poplight_s952']['tr_v'])[0,1]:.4f} "
          f"corr(MT5_tr, MT4_tr)={np.corrcoef(mt5_tr_v, M['MT4_full_luo_knots_g2_s954']['tr_v'])[0,1]:.4f}", flush=True)

    def combine_mt(wts: dict[str, float], ftw: float):
        vo = sum(w * ((1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_v"] / M[k]["ft_v"].std())) for k, w in wts.items())
        vf = sum(w * ((1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["fw_v"] / M[k]["ft_v"].std())) for k, w in wts.items())
        to = sum(w * ((1.0 - ftw) * (M[k]["tr_t"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_t"] / M[k]["ft_v"].std())) for k, w in wts.items())
        return fc(vo, m_v), fc(vf, m_v), fc(to, m_t)

    # 2. Pure 5-model MuonTabR Stage-1 check
    print("\n=== Pure 5-Model MuonTabR Stage-1 (ZERO Counter-Physics, ZERO legacy S1!) ===", flush=True)
    for tag, w5 in [
        ("w5_mod (MT5=0.25)", dict(MT1_full_luo_s951=0.17, MT2_poplight_s952=0.20, MT3_full_luo_pseudo_g2_s953=0.19, MT4_full_luo_knots_g2_s954=0.19, MT5_full_g16_knots_g2_s955=0.25)),
        ("w5_hi  (MT5=0.35)", dict(MT1_full_luo_s951=0.14, MT2_poplight_s952=0.18, MT3_full_luo_pseudo_g2_s953=0.16, MT4_full_luo_knots_g2_s954=0.17, MT5_full_g16_knots_g2_s955=0.35)),
    ]:
        for ftw in (0.0, 0.50):
            vo, vf, to = combine_mt(w5, ftw)
            nd = ndcg_by_group(y_v, vo, m_v, (None,))["ndcg"]
            ndf = ndcg_by_group(y_v, vf, m_v, (None,))["ndcg"]
            qa = qsm_loss_np(vo, y_v, m_v, m_v > 0)
            qfl = qsm_loss_np(vf, y_v, m_v, late_v)
            print(
                f"  {tag:18s} ft={ftw:.2f} | val={nd.mean():.6f} late={nd[late_v].mean():.5f} FWD->L={ndf[late_v].mean():.5f} "
                f"m<=30={nd[m_v<=30].mean():.5f} m<50={nd[m_v<50].mean():.5f} | QSM={qa:.5f} fwdL={qfl:.5f} "
                f"| par={100*to.std()/vo.std():.1f}% pub={100*to[pub_r].std()/vo.std():.1f}% priv={100*to[~pub_r].std()/vo.std():.1f}%",
                flush=True,
            )

    # 3. Full Stack vs exact v046a (0.401854 Public LB!)
    s1_44_v = fc(A["s1_44a_v"], m_v)
    s1_44_t = fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())
    fj9_v_raw = np.load(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy").astype(np.float64)
    fj9_t_raw = np.load(D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy").astype(np.float64)
    fj9_v = np.where(has_v, fj9_v_raw - fj9_v_raw[has_v].mean(), 0.0)
    fj9_t = np.where(has_t, fj9_t_raw - fj9_t_raw[pub_r & has_t].mean(), 0.0)
    cp_v = 0.88 * A["cp5_v"] + 0.14 * fj9_v
    cp_t = 0.88 * A["cp5_t"] + 0.14 * fj9_t

    def run_full(name, wts, ftw, a_mt, ref_c=None, ref_e=None, cp_w=0.95):
        vo, vf, to = combine_mt(wts, ftw)
        sc = s1_std / float(vo.std())
        s1_vo = (1.0 - a_mt) * s1_44_v + a_mt * (vo * sc)
        s1_vf = (1.0 - a_mt) * s1_44_v + a_mt * (vf * sc)
        s1_to = (1.0 - a_mt) * s1_44_t + a_mt * (to * sc)
        fac = s1_std / float(s1_vo.std())
        s1_vo *= fac; s1_vf *= fac; s1_to *= fac

        bc_vo = s1_vo + A["resid44a_v"] + cp_w * cp_v
        bc_vf = s1_vf + A["resid44a_v"] + cp_w * cp_v
        bc_t = s1_to + A["resid44a_t"] + cp_w * cp_t
        be_vo = bc_vo + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        be_vf = bc_vf + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        be_t = bc_t + 1e3 * A["hits_t"] - 3.0 * A["neg_t"]

        o1, t1 = cv_user_qsm(be_vo, A["XQv"], A["XQt"], y_v, m_v, reg=20000.0)
        o2, t2 = cv_user_qsm(be_vo, A["XQv"], A["XQt"], y_v, m_v, reg=30000.0)
        wf1 = fit_qsm_w(be_vf, A["XQv"], y_v, m_v, fit_v | tune_v, reg=20000.0)
        wf2 = fit_qsm_w(be_vf, A["XQv"], y_v, m_v, fit_v | tune_v, reg=30000.0)
        s2_o = fc(0.55 * o1 + 0.45 * o2, m_v)
        s2_t = fc(0.55 * t1 + 0.45 * t2, m_t)
        s2_f = fc(0.55 * (A["XQv"] @ wf1) + 0.45 * (A["XQv"] @ wf2), m_v)
        obs_pub = pub_r & has_t
        cp_obs = float((cp_w * cp_t[obs_pub]).std() / (s1_to + A["resid44a_t"])[obs_pub].std())
        return eval_suite(
            name, bc_vo + s2_o, be_vo + s2_o, bc_vf + s2_f, be_vf + s2_f,
            y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub,
            ref_nd_clean=ref_c, ref_nd_eval=ref_e,
            extra_tag=f" | @1={hit_at_1(y_v, bc_vo + s2_o, m_v, m_v > 0):.5f} cp/b={cp_obs:.3f} s2p={100*s2_t.std()/s2_o.std():.1f}%",
        )

    print("\n=== Full Stack vs Exact v046a (0.401854 Public LB!) ===", flush=True)
    w4 = dict(MT1_full_luo_s951=0.24, MT2_poplight_s952=0.24, MT3_full_luo_pseudo_g2_s953=0.25, MT4_full_luo_knots_g2_s954=0.27)
    r46a = run_full("v046a_ref (0.401854 LB)", w4, 0.50, 0.78)
    rc, re = r46a["nd_clean"], r46a["nd_eval"]

    for name, w5, a_mt in [
        ("MT5=0.20 a=0.80", dict(MT1_full_luo_s951=0.18, MT2_poplight_s952=0.22, MT3_full_luo_pseudo_g2_s953=0.19, MT4_full_luo_knots_g2_s954=0.21, MT5_full_g16_knots_g2_s955=0.20), 0.80),
        ("MT5=0.28 a=0.82", dict(MT1_full_luo_s951=0.16, MT2_poplight_s952=0.20, MT3_full_luo_pseudo_g2_s953=0.17, MT4_full_luo_knots_g2_s954=0.19, MT5_full_g16_knots_g2_s955=0.28), 0.82),
        ("MT5=0.35 a=0.85", dict(MT1_full_luo_s951=0.14, MT2_poplight_s952=0.18, MT3_full_luo_pseudo_g2_s953=0.16, MT4_full_luo_knots_g2_s954=0.17, MT5_full_g16_knots_g2_s955=0.35), 0.85),
        ("MT5=0.45 a=0.85", dict(MT1_full_luo_s951=0.11, MT2_poplight_s952=0.17, MT3_full_luo_pseudo_g2_s953=0.13, MT4_full_luo_knots_g2_s954=0.14, MT5_full_g16_knots_g2_s955=0.45), 0.85),
    ]:
        run_full(name, w5, 0.50, a_mt, rc, re)


if __name__ == "__main__":
    main()
