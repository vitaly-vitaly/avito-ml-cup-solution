"""Full Golden-Law Audit of MT1_full_luo_s951 fused into v044a (0.396334 Public LB)!"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import eval_suite, load_v044a_assets, refit_linear_qsm
from tools.exp_v045_stage2_hivaze import build_hivaze_s2_blocks
from tools.make_sub_v043 import fc

D45 = Path("/data/avito_v045")


def main():
    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r, has_t = A["m_t"], A["pub_r"], A["has_t"]
    fit_v, tune_v, late_v, w_pub = A["fit_v"], A["tune_v"], A["late_v"], A["w_pub"]

    mt_dir = D45 / "MT1_full_luo_s951"
    for tag, vf, tf in [
        ("MT1_last", "val_scores.npy", "test_scores.npy"),
        ("MT1_best", "val_scores_best.npy", "test_scores_best.npy"),
        ("MT1_qsm",  "val_scores_qsm.npy",  "test_scores_qsm.npy"),
    ]:
        v = fc(np.load(mt_dir / vf).astype(np.float64), m_v)
        t = fc(np.load(mt_dir / tf).astype(np.float64), m_t)
        nd = ndcg_by_group(y_v, v, m_v, (None,))["ndcg"]
        qa = qsm_loss_np(v, y_v, m_v, m_v > 0)
        ql = qsm_loss_np(v, y_v, m_v, late_v)
        corr = float(np.corrcoef(v, fc(A["s1_44a_v"], m_v))[0, 1])
        print(
            f"[standalone {tag:8s}] val={nd.mean():.6f} late={nd[late_v].mean():.5f} m<=30={nd[m_v<=30].mean():.5f} m<50={nd[m_v<50].mean():.5f} "
            f"| QSM={qa:.5f} late={ql:.5f} | fc_std v/t={v.std():.3f}/{t.std():.3f} ({100*t.std()/v.std():.1f}%) | corr(s1_44a)={corr:.4f}",
            flush=True,
        )

    # Use unbiased LAST checkpoint (hivaze rule: end of WSD cooldown!)
    mt1_v = fc(np.load(mt_dir / "val_scores.npy").astype(np.float64), m_v)
    mt1_t = fc(np.load(mt_dir / "test_scores.npy").astype(np.float64), m_t)
    s1_44_v = fc(A["s1_44a_v"], m_v)
    s1_44_t = fc(A["s1_44a_t"], m_t)
    s1_std = float(s1_44_v.std())
    mt_std = float(mt1_v.std())
    print(f"\nScale check: fc(s1_44a) std={s1_std:.4f}, fc(MT1_last) std={mt_std:.4f}", flush=True)

    # Pure Stage-1 blend check (before Counter-Physics / Stage-2!)
    for a in (0.0, 0.30, 0.45, 0.55, 0.65, 0.75, 1.0):
        b = (1.0 - a) * s1_44_v + a * (mt1_v * (s1_std / mt_std))
        nd = ndcg_by_group(y_v, b, m_v, (None,))["ndcg"]
        qa = qsm_loss_np(b, y_v, m_v, m_v > 0)
        print(
            f"  S1_only a={a:.2f} | val={nd.mean():.6f} late={nd[late_v].mean():.5f} m<=30={nd[m_v<=30].mean():.5f} m<50={nd[m_v<50].mean():.5f} QSM={qa:.5f}",
            flush=True,
        )
    print("", flush=True)

    def run_full(name, s1_v, s1_t, resid_v, resid_t, cp_v, cp_t, XQv, XQt, ref_c=None, ref_e=None, cp_w=0.90):
        bc_v = s1_v + resid_v + cp_w * cp_v
        bc_t = s1_t + resid_t + cp_w * cp_t
        be_v = bc_v + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        be_t = bc_t + 1e3 * A["hits_t"] - 3.0 * A["neg_t"]
        vc, ve, fcc, fe, te, s2o, s2t = refit_linear_qsm(be_v, bc_v, be_t, XQv, XQt, y_v, m_v, m_t, fit_v, tune_v)
        obs_pub = pub_r & has_t
        cp_obs = float((cp_w * cp_t[obs_pub]).std() / (s1_t + resid_t)[obs_pub].std())
        cp_all = float((cp_w * cp_t[pub_r]).std() / (s1_t + resid_t)[pub_r].std())
        return eval_suite(
            name, vc, ve, fcc, fe, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub,
            ref_nd_clean=ref_c, ref_nd_eval=ref_e,
            extra_tag=f" | cp/b_obs={cp_obs:.3f} all={cp_all:.3f} s2p={100*s2t.std()/s2o.std():.1f}%",
        )

    r0 = run_full("v044a_ref (0.396334)", A["s1_44a_v"], A["s1_44a_t"], A["resid44a_v"], A["resid44a_t"], A["cp5_v"], A["cp5_t"], A["XQv"], A["XQt"])
    ref_c, ref_e = r0["nd_clean"], r0["nd_eval"]

    # Scale-locked blend sweep of MT1 into Stage-1
    mt1_v_sc = mt1_v * (s1_std / mt_std)
    mt1_t_sc = mt1_t * (s1_std / mt_std)
    for a in (0.35, 0.50, 0.60, 0.70, 0.80):
        bl_v = (1.0 - a) * s1_44_v + a * mt1_v_sc
        bl_t = (1.0 - a) * s1_44_t + a * mt1_t_sc
        fac = s1_std / float(bl_v.std())
        bl_v *= fac
        bl_t *= fac
        run_full(f"v044a + MT1 (a={a:.2f})", bl_v, bl_t, A["resid44a_v"], A["resid44a_t"], A["cp5_v"], A["cp5_t"], A["XQv"], A["XQt"], ref_c, ref_e)

    # Check if higher cp_w or +S2_cov_hm_xp helps on top of best a=0.60
    a = 0.60
    bl_v = (1.0 - a) * s1_44_v + a * mt1_v_sc
    bl_t = (1.0 - a) * s1_44_t + a * mt1_t_sc
    fac = s1_std / float(bl_v.std())
    bl_v *= fac
    bl_t *= fac
    run_full("MT1(0.60) cp=1.00", bl_v, bl_t, A["resid44a_v"], A["resid44a_t"], A["cp5_v"], A["cp5_t"], A["XQv"], A["XQt"], ref_c, ref_e, cp_w=1.00)
    run_full("MT1(0.60) cp=0.95 res0.85", bl_v, bl_t, 0.85 * A["resid44a_v"], 0.85 * A["resid44a_t"], A["cp5_v"], A["cp5_t"], A["XQv"], A["XQt"], ref_c, ref_e, cp_w=0.95)
    hb = build_hivaze_s2_blocks(m_v, m_t)
    run_full("MT1(0.60)+S2_cov_hm_xp", bl_v, bl_t, A["resid44a_v"], A["resid44a_t"], A["cp5_v"], A["cp5_t"],
             np.hstack([A["XQv"], hb["cov_hm_xp"][0]]), np.hstack([A["XQt"], hb["cov_hm_xp"][1]]), ref_c, ref_e)


if __name__ == "__main__":
    main()
