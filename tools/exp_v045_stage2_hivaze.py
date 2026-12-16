"""Audit & Ablation Harness for v045:
  1. Exact v044a reference (0.396334 Public LB) on ALL 4 Golden Laws + val_clean (no fixed_hits!)
  2. + DIR2_DeepInt_G16 + HC1_HierCat_G16 in Stage-1 (4-architecture Next-Gen ensemble!)
  3. + hivaze leak-free Stage-2 features (ctx21 + luo11 + covis3 + hmatch3 + xp_imp_c50 + optional traj_enc 11)
     in refit Linear QuerySoftMax Stage-2 (checking reg, val/test parity, FWD->L, @1_FL, Q4, m<=30, m<50, QSM!)
  4. + MuonTabR students (MT1, MT2, FT_MT1, FT_MT2, ...) as soon as they land in /data/avito_v045/!
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import eval_suite, load_v044a_assets, refit_linear_qsm
from tools.make_sub3 import zscore
from tools.make_sub_v043 import fc

D45 = Path("/data/avito_v045")
HF = D45 / "hivaze_feats"


def _feed_rk_z(x: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    co = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    rk = np.empty(len(x), dtype=np.float32)
    z = np.empty(len(x), dtype=np.float32)
    for f in range(len(m)):
        o, k = int(co[f]), int(m[f])
        v = np.nan_to_num(x[o : o + k].astype(np.float64), nan=0.0)
        ord_i = np.argsort(v, kind="mergesort")
        r = np.empty(k, dtype=np.float64)
        r[ord_i] = np.arange(k, dtype=np.float64) / max(1, k - 1)
        rk[o : o + k] = (r - 0.5).astype(np.float32)
        z[o : o + k] = np.clip((v - v.mean()) / (v.std() + 1e-6), -4.0, 4.0).astype(np.float32)
    return rk, z


def build_hivaze_s2_blocks(m_v: np.ndarray, m_t: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build strictly feed-standardized, clip(-4,4), zero-drift Stage-2 feature blocks from hivaze_feats."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def zmat(Xv: np.ndarray, Xt: np.ndarray, log_pos: bool = False) -> tuple[np.ndarray, np.ndarray]:
        Xv = np.asarray(Xv, dtype=np.float64)
        Xt = np.asarray(Xt, dtype=np.float64)
        if Xv.ndim == 1:
            Xv, Xt = Xv[:, None], Xt[:, None]
        cv, ct = [], []
        for j in range(Xv.shape[1]):
            a = np.nan_to_num(Xv[:, j], nan=np.nanmedian(Xv[:, j]) if np.isfinite(Xv[:, j]).any() else 0.0)
            b = np.nan_to_num(Xt[:, j], nan=np.nanmedian(Xt[:, j]) if np.isfinite(Xt[:, j]).any() else 0.0)
            if log_pos:
                a = np.log1p(np.maximum(a, 0.0))
                b = np.log1p(np.maximum(b, 0.0))
            cv.append(np.clip(zscore(a, m_v), -4.0, 4.0).astype(np.float32))
            ct.append(np.clip(zscore(b, m_t), -4.0, 4.0).astype(np.float32))
        return np.column_stack(cv), np.column_stack(ct)

    # 1. ctx21 (10 ctx_nd + centrality + 6 ctx_hn + 4 ctx_hs)
    ctx_v = np.load(HF / "val/ctx21_f32.npy").astype(np.float64)
    ctx_t = np.load(HF / "test/ctx21_f32.npy").astype(np.float64)
    # Heavy-tailed positive competition cols (15=soft05, 17=t10, 18=k128, 19=e1) benefit from log1p before zscore
    for j in (15, 17, 18, 19):
        ctx_v[:, j] = np.log1p(np.maximum(np.nan_to_num(ctx_v[:, j], nan=0.0), 0.0))
        ctx_t[:, j] = np.log1p(np.maximum(np.nan_to_num(ctx_t[:, j], nan=0.0), 0.0))
    out["ctx21"] = zmat(ctx_v, ctx_t, log_pos=False)

    # 2. luo11 + feed rank/z of all_luo (13 cols)
    luo_v = np.load(HF / "val/luo11.npy").astype(np.float64)
    luo_t = np.load(HF / "test/luo11.npy").astype(np.float64)
    lv_z, lt_z = zmat(luo_v, luo_t, log_pos=True)
    rk_lv, _ = _feed_rk_z(np.log1p(np.maximum(luo_v[:, 0], 0.0)), m_v)
    rk_lt, _ = _feed_rk_z(np.log1p(np.maximum(luo_t[:, 0], 0.0)), m_t)
    out["luo"] = (np.column_stack([lv_z, rk_lv]), np.column_stack([lt_z, rk_lt]))

    # 3. covis3 + rank + hmatch3 + xp_imp_c50 (8 cols)
    cv_v = np.load(HF / "val/covis3_f32.npy").astype(np.float64)
    cv_t = np.load(HF / "test/covis3_f32.npy").astype(np.float64)
    hm_v = np.load(HF / "val/hmatch3.npy").astype(np.float64)
    hm_t = np.load(HF / "test/hmatch3.npy").astype(np.float64)
    xp_v = np.load(HF / "val/xp_imp_c50.npy").astype(np.float64)
    xp_t = np.load(HF / "test/xp_imp_c50.npy").astype(np.float64)
    rk_cv, _ = _feed_rk_z(cv_v[:, 0], m_v)
    rk_ct, _ = _feed_rk_z(cv_t[:, 0], m_t)
    cv_vz, cv_tz = zmat(cv_v, cv_t, log_pos=False)
    hm_vz, hm_tz = zmat(hm_v, hm_t, log_pos=False)
    xp_vz, xp_tz = zmat(xp_v, xp_t, log_pos=False)
    out["cov_hm_xp"] = (
        np.column_stack([cv_vz, rk_cv, hm_vz, xp_vz]),
        np.column_stack([cv_tz, rk_ct, hm_tz, xp_tz]),
    )

    # 4. Optional TrajectoryEncoder 11 cols
    if (HF / "traj_enc/val_pre.npy").exists() and (HF / "traj_enc/test_pre.npy").exists():
        pv = np.load(HF / "traj_enc/val_pre.npy").astype(np.float64)
        pt = np.load(HF / "traj_enc/test_pre.npy").astype(np.float64)
        out["traj_enc"] = zmat(pv, pt, log_pos=False)

    return out


def main():
    A = load_v044a_assets()
    y_v, m_v, ts_v = A["y_v"], A["m_v"], A["ts_v"]
    m_t, pub_r = A["m_t"], A["pub_r"]
    fit_v, tune_v, late_v, w_pub = A["fit_v"], A["tune_v"], A["late_v"], A["w_pub"]

    def run_cfg(name, s1_v, s1_t, resid_v, resid_t, cp_v, cp_t, XQv, XQt, ref_c=None, ref_e=None, cp_w=0.90):
        bc_v = s1_v + resid_v + cp_w * cp_v
        bc_t = s1_t + resid_t + cp_w * cp_t
        be_v = bc_v + 1e3 * A["hits_v"] - 3.0 * A["neg_v"]
        be_t = bc_t + 1e3 * A["hits_t"] - 3.0 * A["neg_t"]
        vc, ve, fcc, fe, te, s2o, s2t = refit_linear_qsm(be_v, bc_v, be_t, XQv, XQt, y_v, m_v, m_t, fit_v, tune_v)
        cp_ratio = float((cp_w * cp_t[pub_r]).std() / (s1_t + resid_t)[pub_r].std())
        return eval_suite(
            name, vc, ve, fcc, fe, y_v, m_v, ts_v, fit_v, tune_v, late_v, w_pub,
            ref_nd_clean=ref_c, ref_nd_eval=ref_e,
            extra_tag=f" | cp/b={cp_ratio:.3f} s2p={100*s2t.std()/s2o.std():.1f}%",
        )

    # 0. Exact v044a reference (0.396334 Public LB)
    r0 = run_cfg("v044a_ref (0.396334)", A["s1_44a_v"], A["s1_44a_t"], A["resid44a_v"], A["resid44a_t"], A["cp5_v"], A["cp5_t"], A["XQv"], A["XQt"])
    ref_c, ref_e = r0["nd_clean"], r0["nd_eval"]

    # 1. Inspect new DIR2 + HC1 parity & standalone Stage-1 quality
    dir2_v = 0.50 * np.load(D45 / "DIR2_DeepInt_G16/val_scores.npy").astype(np.float64) + 0.50 * np.load(D45 / "DIR2_DeepInt_G16/val_scores_qsm.npy").astype(np.float64)
    dir2_t = 0.50 * np.load(D45 / "DIR2_DeepInt_G16/test_scores.npy").astype(np.float64) + 0.50 * np.load(D45 / "DIR2_DeepInt_G16/test_scores_qsm.npy").astype(np.float64)
    hc1_v = 0.50 * np.load(D45 / "HC1_HierCat_G16/val_scores.npy").astype(np.float64) + 0.50 * np.load(D45 / "HC1_HierCat_G16/val_scores_qsm.npy").astype(np.float64)
    hc1_t = 0.50 * np.load(D45 / "HC1_HierCat_G16/test_scores.npy").astype(np.float64) + 0.50 * np.load(D45 / "HC1_HierCat_G16/test_scores_qsm.npy").astype(np.float64)
    print(
        f"New NG parity | DIR2 v/t={dir2_v.std():.3f}/{dir2_t.std():.3f} ({100*dir2_t.std()/dir2_v.std():.1f}%) nd={ndcg_by_group(y_v, dir2_v, m_v, (None,))['ndcg'].mean():.6f} "
        f"| HC1 v/t={hc1_v.std():.3f}/{hc1_t.std():.3f} ({100*hc1_t.std()/hc1_v.std():.1f}%) nd={ndcg_by_group(y_v, hc1_v, m_v, (None,))['ndcg'].mean():.6f}",
        flush=True,
    )

    # Blend DIR2 + HC1 into Stage-1 (keeping exact logit scale -> cp/base >= 0.365!)
    s1_ng4_v = 0.72 * A["s1_44a_v"] + 0.19 * dir2_v + 0.14 * hc1_v
    s1_ng4_t = 0.72 * A["s1_44a_t"] + 0.19 * dir2_t + 0.14 * hc1_t
    # Match exact scale of s1_44a_v so cp/base doesn't drift!
    sc_fac = A["s1_44a_v"].std() / s1_ng4_v.std()
    s1_ng4_v *= sc_fac
    s1_ng4_t *= sc_fac
    run_cfg("+DIR2+HC1_S1", s1_ng4_v, s1_ng4_t, A["resid44a_v"], A["resid44a_t"], A["cp5_v"], A["cp5_t"], A["XQv"], A["XQt"], ref_c, ref_e)

    # 2. Test hivaze Stage-2 feature blocks individually & combined!
    hb = build_hivaze_s2_blocks(m_v, m_t)
    for k, (bv, bt) in hb.items():
        run_cfg(f"+S2_{k}", A["s1_44a_v"], A["s1_44a_t"], A["resid44a_v"], A["resid44a_t"], A["cp5_v"], A["cp5_t"],
                np.hstack([A["XQv"], bv]), np.hstack([A["XQt"], bt]), ref_c, ref_e)

    Xall_v = np.hstack([A["XQv"]] + [hb[k][0] for k in hb])
    Xall_t = np.hstack([A["XQt"]] + [hb[k][1] for k in hb])
    run_cfg("+S2_ALL_hivaze", A["s1_44a_v"], A["s1_44a_t"], A["resid44a_v"], A["resid44a_t"], A["cp5_v"], A["cp5_t"], Xall_v, Xall_t, ref_c, ref_e)
    run_cfg("+DIR2+HC1+S2_ALL_hivaze", s1_ng4_v, s1_ng4_t, A["resid44a_v"], A["resid44a_t"], A["cp5_v"], A["cp5_t"], Xall_v, Xall_t, ref_c, ref_e)

    # 3. Also test adding R292v2 + TSG_e (proven Law 4 gold!) with scale-locked cp_w
    res_plus_v = A["resid44a_v"] + 0.14 * A["r2_v"] + 0.10 * A["tsg_e_v"]
    res_plus_t = A["resid44a_t"] + 0.14 * A["r2_t"] + 0.10 * A["tsg_e_t"]
    run_cfg("+NG4+R2+TSGe+S2_hivaze", s1_ng4_v, s1_ng4_t, res_plus_v, res_plus_t, A["cp5_v"], A["cp5_t"], Xall_v, Xall_t, ref_c, ref_e, cp_w=0.95)


if __name__ == "__main__":
    main()
