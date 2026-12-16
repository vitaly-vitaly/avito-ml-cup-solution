"""Grand Golden-Law + Public/Private-Mix Audit of Wave A (8x MuonTabR + Feed-Z*SD + Counter-Physics v9 BP + Listwise QSM CP + F5Traj v10 BP + R292v4) vs Exact v046b (0.401990 LB)!"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import eval_suite, hit_at_1, load_v044a_assets
from tools.audit_v046_overnight import load_mt
from tools.make_sub_v043 import cv_user_qsm, fc, fit_qsm_w
from tools.private_mix_audit import get_mix_weights, wstats

D45 = Path("/data/avito_v045")


def fz_sd(x: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    x64 = x.astype(np.float64)
    mu = np.repeat(np.add.reduceat(x64, st) / m, m)
    xc = x64 - mu
    sd = np.repeat(np.sqrt(np.add.reduceat(xc * xc, st) / m), m)
    return xc / np.maximum(sd, 1e-6), sd


def center_cp(vp: np.ndarray, tp: np.ndarray, has_v: np.ndarray, has_t: np.ndarray, pub_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = vp.astype(np.float64)
    t = tp.astype(np.float64)
    vc = np.where(has_v, v - v[has_v].mean(), 0.0)
    tc = np.where(has_t, t - t[pub_r & has_t].mean(), 0.0)
    return vc, tc


def load_cp_pair(path_v: Path, path_t: Path, has_v: np.ndarray, has_t: np.ndarray, pub_r: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    if not (path_v.exists() and path_t.exists()):
        return None
    return center_cp(np.load(path_v), np.load(path_t), has_v, has_t, pub_r)


def main():
    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r, has_v, has_t = A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    fit_v, tune_v, late_v, w_pub_old = A["fit_v"], A["tune_v"], A["late_v"], A["w_pub"]
    W = get_mix_weights(m_v, m_t, pub_r)
    w_pub, w_priv = W["pub"], W["priv"]

    names = [
        "MT1_full_luo_s951",
        "MT2_poplight_s952",
        "MT3_full_luo_pseudo_g2_s953",
        "MT4_full_luo_knots_g2_s954",
        "MT5_full_g16_knots_g2_s955",
        "MT6_poplight_g2_s956",
        "MT7_full_luo_d256_3L_g2_s957",
        "MT8_poplight_pseudo_g2_s958",
    ]
    M = {k: load_mt(k, m_v, m_t) for k in names}
    s1_44_v = fc(A["s1_44a_v"], m_v)
    s1_44_t = fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())

    def combine_mt_glob(wts: dict[str, float], ftw: float = 0.50):
        vo = sum(w * ((1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_v"] / M[k]["ft_v"].std())) for k, w in wts.items())
        vf = sum(w * ((1.0 - ftw) * (M[k]["tr_v"] / M[k]["tr_v"].std()) + ftw * (M[k]["fw_v"] / M[k]["ft_v"].std())) for k, w in wts.items())
        to = sum(w * ((1.0 - ftw) * (M[k]["tr_t"] / M[k]["tr_v"].std()) + ftw * (M[k]["ft_t"] / M[k]["ft_v"].std())) for k, w in wts.items())
        return fc(vo, m_v), fc(vf, m_v), fc(to, m_t)

    def combine_mt_fzsd(wts: dict[str, float], ftw: float = 0.50):
        # Scale-preserving within-feed z-score pooling (keeps natural per-feed logit std!)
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

    # Load all Counter-Physics components cleanly centered to PUB_obs = +0.0000!
    fj9_v, fj9_t = load_cp_pair(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy", D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy", has_v, has_t, pub_r)
    cp_46b_v = 0.88 * A["cp5_v"] + 0.14 * fj9_v
    cp_46b_t = 0.88 * A["cp5_t"] + 0.14 * fj9_t

    v9_p1 = load_cp_pair(D45 / "counter_v9_muon/val_V9_MUON_ENS3.npy", D45 / "counter_v9_muon/test_V9_MUON_ENS3.npy", has_v, has_t, pub_r)
    v9_bp = load_cp_pair(D45 / "counter_v9_muon/val_V9_MUON_BP_ENS3.npy", D45 / "counter_v9_muon/test_V9_MUON_BP_ENS3.npy", has_v, has_t, pub_r)
    v9_qsm = load_cp_pair(D45 / "counter_v9_muon/val_V9_MUON_CB7_QSM_BP.npy", D45 / "counter_v9_muon/test_V9_MUON_CB7_QSM_BP.npy", has_v, has_t, pub_r)
    if v9_qsm is None:
        v9_qsm = load_cp_pair(D45 / "counter_v9_muon/val_V9_MUON_CB7_QSM.npy", D45 / "counter_v9_muon/test_V9_MUON_CB7_QSM.npy", has_v, has_t, pub_r)
    fj10 = load_cp_pair(D45 / "f5_traj_v10_bp/val_traj_nn_v10.npy", D45 / "f5_traj_v10_bp/test_traj_nn_v10.npy", has_v, has_t, pub_r)

    print("Loaded Wave A Counter-Physics:",
          f"v9_p1={v9_p1 is not None}, v9_bp={v9_bp is not None}, v9_qsm={v9_qsm is not None}, fj10={fj10 is not None}", flush=True)

    # Check Counter-Physics correlations & individual OBS logloss on v046b base!
    w46b = {
        "MT1_full_luo_s951": 0.65 * 0.215,
        "MT2_poplight_s952": 0.65 * 0.280,
        "MT3_full_luo_pseudo_g2_s953": 0.65 * 0.245,
        "MT4_full_luo_knots_g2_s954": 0.65 * 0.260,
        "MT5_full_g16_knots_g2_s955": 0.35,
    }
    w8_bal = {
        "MT1_full_luo_s951": 0.11,
        "MT2_poplight_s952": 0.08,
        "MT6_poplight_g2_s956": 0.09,
        "MT8_poplight_pseudo_g2_s958": 0.14,
        "MT3_full_luo_pseudo_g2_s953": 0.13,
        "MT4_full_luo_knots_g2_s954": 0.14,
        "MT5_full_g16_knots_g2_s955": 0.25,
        "MT7_full_luo_d256_3L_g2_s957": 0.06,
    }
    w8_pop = {
        "MT1_full_luo_s951": 0.10,
        "MT2_poplight_s952": 0.09,
        "MT6_poplight_g2_s956": 0.10,
        "MT8_poplight_pseudo_g2_s958": 0.16,
        "MT3_full_luo_pseudo_g2_s953": 0.13,
        "MT4_full_luo_knots_g2_s954": 0.14,
        "MT5_full_g16_knots_g2_s955": 0.22,
        "MT7_full_luo_d256_3L_g2_s957": 0.06,
    }

    # Load R292v4 if available!
    r292v4_v = r292v4_t = None
    r4_dir = D45 / "r292_v4_muon"
    if (r4_dir / "val_R292v4_CB_QSM_d7.npy").exists():
        parts_v, parts_t = [], []
        for fn, ww in [("R292v4_XGB_d6", 0.30), ("R292v4_XGB_lg63", 0.30), ("R292v4_CB_QSM_d7", 0.40)]:
            if (r4_dir / f"val_{fn}.npy").exists():
                parts_v.append(ww * np.load(r4_dir / f"val_{fn}.npy").astype(np.float64))
                parts_t.append(ww * np.load(r4_dir / f"test_{fn}.npy").astype(np.float64))
        if parts_v:
            r292v4_v = sum(parts_v)
            r292v4_t = sum(parts_t)
            print(f"Loaded R292v4_ENS3: std v={r292v4_v.std():.4f} t={r292v4_t.std():.4f} ({100*r292v4_t.std()/r292v4_v.std():.1f}%)", flush=True)

    ref_nd_c = ref_nd_e = None

    def run_cfg(tag, wts, mode, a_mt, cp_v, cp_t, cp_w=0.95, resid_v=None, resid_t=None):
        nonlocal ref_nd_c, ref_nd_e
        mt_vo, mt_vf, mt_to = combine_mt_glob(wts) if mode == "glob" else combine_mt_fzsd(wts)
        sc = s1_std / float(mt_vo.std())
        s1_vo = (1.0 - a_mt) * s1_44_v + a_mt * (mt_vo * sc)
        s1_vf = (1.0 - a_mt) * s1_44_v + a_mt * (mt_vf * sc)
        s1_to = (1.0 - a_mt) * s1_44_t + a_mt * (mt_to * sc)
        fac = s1_std / float(s1_vo.std())
        s1_vo *= fac; s1_vf *= fac; s1_to *= fac

        rv = A["resid44a_v"] if resid_v is None else resid_v
        rt = A["resid44a_t"] if resid_t is None else resid_t
        bc_vo = s1_vo + rv + cp_w * cp_v
        bc_vf = s1_vf + rv + cp_w * cp_v
        bc_to = s1_to + rt + cp_w * cp_t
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
        cp_obs = float((cp_w * cp_t[obs_pub]).std() / (s1_to + rt)[obs_pub].std())
        pub_m = float(cp_t[obs_pub].mean())
        res = eval_suite(
            tag, vc, ve, fc_s, fe_s, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub_old,
            ref_nd_clean=ref_nd_c, ref_nd_eval=ref_nd_e,
            extra_tag=f" | @1={hit_at_1(y_v, vc, m_v, m_v > 0):.5f} cp/b={cp_obs:.3f} s2p={100*s2_t.std()/s2_o.std():.1f}% PUB_obs={pub_m:+.4f}",
        )
        if ref_nd_c is None:
            ref_nd_c, ref_nd_e = res["nd_clean"], res["nd_eval"]
        else:
            dv, sv = wstats(res["nd_clean"] - ref_nd_c)
            dp, sp = wstats(res["nd_clean"] - ref_nd_c, w_pub)
            dr, sr = wstats(res["nd_clean"] - ref_nd_c, w_priv)
            print(f"    -> MIX vs v046b: val={dv:+.5f}+-{sv:.5f} | pub_mix={dp:+.5f}+-{sp:.5f} | priv_mix={dr:+.5f}+-{sr:.5f}", flush=True)

    print("\n=== GRAND WAVE A AUDIT vs EXACT v046b (0.401990 Public LB!) ===", flush=True)
    run_cfg("v046b_ref (0.401990 LB)", w46b, "glob", 0.85, cp_46b_v, cp_46b_t)
    run_cfg("+8MT_bal + fzsd (old cp)", w8_bal, "fzsd", 0.85, cp_46b_v, cp_46b_t)
    run_cfg("+8MT_pop + fzsd (old cp)", w8_pop, "fzsd", 0.85, cp_46b_v, cp_46b_t)

    if v9_bp is not None:
        # Build upgraded Counter-Physics blends!
        cp_a_v = 0.45 * A["cp5_v"] + 0.45 * v9_bp[0] + 0.12 * fj9_v
        cp_a_t = 0.45 * A["cp5_t"] + 0.45 * v9_bp[1] + 0.12 * fj9_t
        run_cfg("+8MT_bal + V9_BP (45/45/12)", w8_bal, "fzsd", 0.85, cp_a_v, cp_a_t)

        if v9_qsm is not None and fj10 is not None:
            # Full Next-Gen 4-Family Counter-Physics: 5P_CEN + V9_BP_ENS3 + Listwise QSM_BP + F5Traj_v10_BP!
            for tag_c, w_old, w_v9, w_qsm, w_nn in [
                ("CP_ALL (35/32/15/18)", 0.35, 0.32, 0.15, 0.18),
                ("CP_ALL (30/35/17/18)", 0.30, 0.35, 0.17, 0.18),
                ("CP_ALL (25/35/20/20)", 0.25, 0.35, 0.20, 0.20),
            ]:
                cv = w_old * A["cp5_v"] + w_v9 * v9_bp[0] + w_qsm * v9_qsm[0] + w_nn * (0.35 * fj9_v + 0.65 * fj10[0])
                ct = w_old * A["cp5_t"] + w_v9 * v9_bp[1] + w_qsm * v9_qsm[1] + w_nn * (0.35 * fj9_t + 0.65 * fj10[1])
                # Match exact cp_46b std scale so cp/b_obs >= 0.340 cleanly!
                sc_c = float(cp_46b_v[has_v].std() / cv[has_v].std())
                run_cfg(f"+8MT_bal + {tag_c}", w8_bal, "fzsd", 0.85, cv * sc_c, ct * sc_c)
            # Test pop-heavy weights + R292v4!
            cv_best = 0.30 * A["cp5_v"] + 0.35 * v9_bp[0] + 0.17 * v9_qsm[0] + 0.18 * (0.35 * fj9_v + 0.65 * fj10[0])
            ct_best = 0.30 * A["cp5_t"] + 0.35 * v9_bp[1] + 0.17 * v9_qsm[1] + 0.18 * (0.35 * fj9_t + 0.65 * fj10[1])
            sc_c = float(cp_46b_v[has_v].std() / cv_best[has_v].std())
            cv_best *= sc_c; ct_best *= sc_c
            run_cfg("+8MT_pop + CP_ALL(30/35/17/18)", w8_pop, "fzsd", 0.85, cv_best, ct_best)
            if r292v4_v is not None:
                for alpha_r in (0.15, 0.30, 0.50):
                    run_cfg(
                        f"+8MT_bal + CP_ALL + {alpha_r:.2f}*R292v4",
                        w8_bal, "fzsd", 0.85, cv_best, ct_best,
                        resid_v=A["resid44a_v"] + alpha_r * r292v4_v,
                        resid_t=A["resid44a_t"] + alpha_r * r292v4_t,
                    )
                    run_cfg(
                        f"+8MT_bal + CP_ALL + 0.7r44 + {alpha_r:.2f}*R292v4",
                        w8_bal, "fzsd", 0.85, cv_best, ct_best,
                        resid_v=0.70 * A["resid44a_v"] + alpha_r * r292v4_v,
                        resid_t=0.70 * A["resid44a_t"] + alpha_r * r292v4_t,
                    )


if __name__ == "__main__":
    main()
