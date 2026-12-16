"""Strict Golden-Law Audit of Overnight v045 Harvest (MT1..MT4 + 5-Fold FT + TrajectoryEncoder + F5Traj NN v9)
directly against exact v045b (0.401181 Public LB)!

CRITICAL ZERO-LEAK VERIFICATION:
  - Uses val_ft_scores (5-fold user-grouped OOF, user_id==0 ungrouped) for full val evaluation
  - Uses val_fwd_scores (strict chronological fit+tune -> late ONLY!) inside FWD->L evaluation!
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import eval_suite, hit_at_1, load_v044a_assets, refit_linear_qsm
from tools.exp_v045_stage2_hivaze import build_hivaze_s2_blocks
from tools.make_sub_v043 import fc

D45 = Path("/data/avito_v045")


def load_mt(name: str, m_v: np.ndarray, m_t: np.ndarray):
    d = D45 / name
    ft = D45 / f"FT_{name}"
    tr_v = fc(np.load(d / "val_scores.npy").astype(np.float64), m_v)
    tr_t = fc(np.load(d / "test_scores.npy").astype(np.float64), m_t)
    ft_v = fc(np.load(ft / "val_ft_scores.npy").astype(np.float64), m_v) if (ft / "val_ft_scores.npy").exists() else None
    fw_v = fc(np.load(ft / "val_fwd_scores.npy").astype(np.float64), m_v) if (ft / "val_fwd_scores.npy").exists() else None
    ft_t = fc(np.load(ft / "test_ft_scores.npy").astype(np.float64), m_t) if (ft / "test_ft_scores.npy").exists() else None
    return dict(tr_v=tr_v, tr_t=tr_t, ft_v=ft_v, fw_v=fw_v, ft_t=ft_t)


def main():
    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r, has_v, has_t = A["m_t"], A["pub_r"], A["has_v"], A["has_t"]
    fit_v, tune_v, late_v, w_pub = A["fit_v"], A["tune_v"], A["late_v"], A["w_pub"]

    models = [
        "MT1_full_luo_s951",
        "MT2_poplight_s952",
        "MT3_full_luo_pseudo_g2_s953",
        "MT4_full_luo_knots_g2_s954",
    ]
    if (D45 / "MT5_full_g16_knots_g2_s955/val_scores.npy").exists():
        models.append("MT5_full_g16_knots_g2_s955")

    M = {k: load_mt(k, m_v, m_t) for k in models}
    print("=== Standalone MuonTabR Models (Train-Only vs 50/50 FT) ===", flush=True)
    for k, d in M.items():
        nd0 = ndcg_by_group(y_v, d["tr_v"], m_v, (None,))["ndcg"]
        q0 = qsm_loss_np(d["tr_v"], y_v, m_v, m_v > 0)
        par0 = 100.0 * d["tr_t"].std() / d["tr_v"].std()
        msg = f"  {k:28s} | tr={nd0.mean():.6f} late={nd0[late_v].mean():.5f} QSM={q0:.5f} par={par0:.1f}%"
        if d["ft_v"] is not None:
            mx = 0.5 * d["tr_v"] + 0.5 * d["ft_v"]
            mx_f = 0.5 * d["tr_v"] + 0.5 * d["fw_v"]
            mx_t = 0.5 * d["tr_t"] + 0.5 * d["ft_t"]
            nd1 = ndcg_by_group(y_v, mx, m_v, (None,))["ndcg"]
            ndf = ndcg_by_group(y_v, mx_f, m_v, (None,))["ndcg"]
            q1 = qsm_loss_np(mx, y_v, m_v, m_v > 0)
            par1 = 100.0 * mx_t.std() / mx.std()
            msg += f" | 50/50={nd1.mean():.6f} fwdL={ndf[late_v].mean():.5f} QSM={q1:.5f} par={par1:.1f}%"
        print(msg, flush=True)

    # Pure MuonTabR 4-model ensemble (before legacy S1 & Counter-Physics!)
    def combine_mt(wts: dict[str, float], ft_w: float):
        v_oof = np.zeros(len(y_v), dtype=np.float64)
        v_fwd = np.zeros(len(y_v), dtype=np.float64)
        t_out = np.zeros(int(m_t.sum()), dtype=np.float64)
        for k, w in wts.items():
            d = M[k]
            sd = float(d["tr_v"].std())
            if ft_w > 0.0 and d["ft_v"] is not None:
                sdf = float(d["ft_v"].std())
                vo = (1.0 - ft_w) * (d["tr_v"] / sd) + ft_w * (d["ft_v"] / sdf)
                vf = (1.0 - ft_w) * (d["tr_v"] / sd) + ft_w * (d["fw_v"] / sdf)
                to = (1.0 - ft_w) * (d["tr_t"] / sd) + ft_w * (d["ft_t"] / sdf)
            else:
                vo = d["tr_v"] / sd
                vf = d["tr_v"] / sd
                to = d["tr_t"] / sd
            v_oof += w * vo
            v_fwd += w * vf
            t_out += w * to
        return fc(v_oof, m_v), fc(v_fwd, m_v), fc(t_out, m_t)

    w4_bal = {
        "MT1_full_luo_s951": 0.22,
        "MT2_poplight_s952": 0.24,
        "MT3_full_luo_pseudo_g2_s953": 0.27,
        "MT4_full_luo_knots_g2_s954": 0.27,
    }
    print("\n=== Pure 4-Model MuonTabR Stage-1 Ensemble (ZERO Counter-Physics, ZERO legacy S1!) ===", flush=True)
    for ftw in (0.0, 0.35, 0.50):
        vo, vf, to = combine_mt(w4_bal, ftw)
        nd = ndcg_by_group(y_v, vo, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, vf, m_v, (None,))["ndcg"]
        qa = qsm_loss_np(vo, y_v, m_v, m_v > 0)
        qfl = qsm_loss_np(vf, y_v, m_v, late_v)
        print(
            f"  MT4_ens ft_w={ftw:.2f} | val={nd.mean():.6f} late={nd[late_v].mean():.5f} FWD->L={ndf[late_v].mean():.5f} "
            f"m<=30={nd[m_v<=30].mean():.5f} m<50={nd[m_v<50].mean():.5f} | QSM={qa:.5f} fwdL={qfl:.5f} "
            f"| par={100*to.std()/vo.std():.1f}% pub={100*to[pub_r].std()/vo.std():.1f}% priv={100*to[~pub_r].std()/vo.std():.1f}%",
            flush=True,
        )

    # Load F5Traj NN v9 (centered strictly to PUB_obs = +0.0000!)
    fj9_v_raw = np.load(D45 / "f5_traj_v9_muon/val_traj_nn_v9.npy").astype(np.float64)
    fj9_t_raw = np.load(D45 / "f5_traj_v9_muon/test_traj_nn_v9.npy").astype(np.float64)
    # Center on observed rows using val/pub observed mean matching 5P_CEN convention!
    fj9_v = np.where(has_v, fj9_v_raw - fj9_v_raw[has_v].mean(), 0.0)
    fj9_t = np.where(has_t, fj9_t_raw - fj9_t_raw[pub_r & has_t].mean(), 0.0)
    print(f"\nF5Traj NN v9 centered: v_obs_std={fj9_v[has_v].std():.4f} t_pub_obs={fj9_t[pub_r&has_t].mean():+.4f} corr(cp5)={np.corrcoef(fj9_v[has_v], A['cp5_v'][has_v])[0,1]:.4f}", flush=True)

    # Load Stage-2 TrajectoryEncoder block
    hb = build_hivaze_s2_blocks(m_v, m_t)
    assert "traj_enc" in hb, "traj_enc missing!"
    print(f"Loaded traj_enc Stage-2 block: shape={hb['traj_enc'][0].shape}", flush=True)

    s1_44_v = fc(A["s1_44a_v"], m_v)
    s1_44_t = fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())

    def run_full(name, mt_vo, mt_vf, mt_t, a_mt, cp_v, cp_t, XQv, XQt, cp_w=0.95, ref_c=None, ref_e=None):
        mt_sc = s1_std / float(mt_vo.std())
        s1_vo = (1.0 - a_mt) * s1_44_v + a_mt * (mt_vo * mt_sc)
        s1_vf = (1.0 - a_mt) * s1_44_v + a_mt * (mt_vf * mt_sc)
        s1_to = (1.0 - a_mt) * s1_44_t + a_mt * (mt_t * mt_sc)
        fac = s1_std / float(s1_vo.std())
        s1_vo *= fac; s1_vf *= fac; s1_to *= fac

        bc_vo = s1_vo + A["resid44a_v"] + cp_w * cp_v
        bc_vf = s1_vf + A["resid44a_v"] + cp_w * cp_v
        bc_t = s1_to + A["resid44a_t"] + cp_w * cp_t
        be_vo = bc_vo + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        be_vf = bc_vf + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        be_t = bc_t + 1e3 * A["hits_t"] - 3.0 * A["neg_t"]

        # Fit Linear QSM on OOF base for OOF val, and strictly on FWD base for FWD->late!
        vc, ve, _, _, _, s2o, s2t = refit_linear_qsm(be_vo, bc_vo, be_t, XQv, XQt, y_v, m_v, m_t, fit_v, tune_v)
        _, _, fcc, fe, _, _, _ = refit_linear_qsm(be_vf, bc_vf, be_t, XQv, XQt, y_v, m_v, m_t, fit_v, tune_v)
        obs_pub = pub_r & has_t
        cp_obs = float((cp_w * cp_t[obs_pub]).std() / (s1_to + A["resid44a_t"])[obs_pub].std())
        return eval_suite(
            name, vc, ve, fcc, fe, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub,
            ref_nd_clean=ref_c, ref_nd_eval=ref_e,
            extra_tag=f" | @1={hit_at_1(y_v, vc, m_v, m_v>0):.5f} cp/b={cp_obs:.3f} s2p={100*s2t.std()/s2o.std():.1f}%",
        )

    # Exact v045b reference (0.401181 Public LB!)
    w_45b = {"MT1_full_luo_s951": 0.75, "MT2_poplight_s952": 0.25}
    vo_b, vf_b, to_b = combine_mt(w_45b, 0.0)
    print("\n=== Full Stack vs Exact v045b (0.401181 Public LB!) ===", flush=True)
    r45b = run_full("v045b_ref (0.401181 LB)", vo_b, vf_b, to_b, 0.65, A["cp5_v"], A["cp5_t"], A["XQv"], A["XQt"])
    rc, re = r45b["nd_clean"], r45b["nd_eval"]

    # 1. MT1..MT4 train-only (a=0.75)
    vo0, vf0, to0 = combine_mt(w4_bal, 0.0)
    run_full("MT4_tr_only a=0.75", vo0, vf0, to0, 0.75, A["cp5_v"], A["cp5_t"], A["XQv"], A["XQt"], 0.95, rc, re)

    # 2. MT1..MT4 + 5-fold FT (ft_w=0.35 and 0.50, a=0.75 and 0.80)
    for ftw, a_mt in [(0.35, 0.75), (0.50, 0.75), (0.50, 0.80), (0.50, 0.85)]:
        vo, vf, to = combine_mt(w4_bal, ftw)
        run_full(f"MT4 ft={ftw:.2f} a={a_mt:.2f}", vo, vf, to, a_mt, A["cp5_v"], A["cp5_t"], A["XQv"], A["XQt"], 0.95, rc, re)

    # 3. + F5Traj NN v9 blended into 5P_CEN
    vo, vf, to = combine_mt(w4_bal, 0.50)
    cp_v9 = 0.88 * A["cp5_v"] + 0.14 * fj9_v
    cp_t9 = 0.88 * A["cp5_t"] + 0.14 * fj9_t
    run_full("MT4 ft=0.50 a=0.80 +FJ9", vo, vf, to, 0.80, cp_v9, cp_t9, A["XQv"], A["XQt"], 0.95, rc, re)

    # 4. + TrajectoryEncoder in Stage-2
    XQv_te = np.hstack([A["XQv"], hb["traj_enc"][0]])
    XQt_te = np.hstack([A["XQt"], hb["traj_enc"][1]])
    run_full("MT4 ft=0.50 a=0.80 +S2TE", vo, vf, to, 0.80, A["cp5_v"], A["cp5_t"], XQv_te, XQt_te, 0.95, rc, re)
    run_full("MT4 ft=0.50 +FJ9 +S2TE", vo, vf, to, 0.80, cp_v9, cp_t9, XQv_te, XQt_te, 0.95, rc, re)


if __name__ == "__main__":
    main()
