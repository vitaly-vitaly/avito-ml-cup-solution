"""Deep diagnostic #1: Scorecard of EVERY model/component on disk (val NDCG, QSM, day22, day24, M>100, cold>=40%, no_fut)
+ residual error analysis of v049 (where does y - p_v049 still have predictable signal?!).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from avito.megaranker_v2 import qsm_loss_np
from tools.plateau_lib import base, fc, ld, ndcg_feed, paired, segments

D45 = Path("/data/avito_v045")
D49 = Path("/data/avito_v049_cpu")
NN = Path("artifacts/nn")


def score_vec(name: str, v: np.ndarray, B: dict, seg: dict, ref_nd: np.ndarray | None = None, ref_q: float | None = None):
    m_v, y, cl = B["m_v"], B["y_v"], B["cl"]
    v = fc(np.nan_to_num(v.astype(np.float64), nan=0.0), m_v)
    nd = ndcg_feed(y, v, m_v)
    q = qsm_loss_np(v, y, m_v, m_v > 0)
    ql = qsm_loss_np(v, y, m_v, B["late_v"])
    d22, d24 = seg["day 22"], seg["day 24"]
    m100, c40, nf = seg["M>100"], seg["cold>=40%"], seg["no fut obs"]
    if ref_nd is None:
        print(
            f"{name:38s} | ALL={nd.mean():.5f} Q={q:.5f} Ql={ql:.5f} | d22={nd[d22].mean():.5f} d24={nd[d24].mean():.5f} "
            f"| M>100={nd[m100].mean():.5f} c40={nd[c40].mean():.5f} nf={nd[nf].mean():.5f} | sd={v.std():.3f}",
            flush=True,
        )
    else:
        mu, se = paired(nd - ref_nd, cluster=cl)
        m22, _ = paired((nd - ref_nd)[d22], cluster=cl[d22])
        m24, _ = paired((nd - ref_nd)[d24], cluster=cl[d24])
        m1, _ = paired((nd - ref_nd)[m100], cluster=cl[m100])
        mc, _ = paired((nd - ref_nd)[c40], cluster=cl[c40])
        mn, _ = paired((nd - ref_nd)[nf], cluster=cl[nf])
        dq = q - (ref_q or 0.0)
        print(
            f"{name:38s} | dALL={mu:+.5f}±{se:.5f} dQ={dq:+.5f} | d22={m22:+.5f} d24={m24:+.5f} "
            f"| M>100={m1:+.5f} c40={mc:+.5f} nf={mn:+.5f}",
            flush=True,
        )
    return nd, q, v


def main():
    B = base()
    seg = segments(B)
    m_v, y, has_v, fr_v = B["m_v"], B["y_v"], B["has_v"], B["fr_v"]

    v49_s1 = ld("v049_s1_vo").astype(np.float64)
    v49_rv = ld("rv_v").astype(np.float64)
    v49_cp = ld("wcp_v").astype(np.float64)
    v49_s2 = ld("v049_s2_o").astype(np.float64)
    v49_nocp = v49_s1 + v49_rv + v49_s2
    v49_full = v49_nocp + v49_cp

    print("=== 1. ALL STAGE-1 NEURAL MODELS IN /data/avito_v045 (train-only AND 50/50 +FT) ===")
    mt_dirs = sorted([p.name for p in D45.iterdir() if p.is_dir() and (p / "val_scores.npy").exists()])
    tr_vecs = {}
    for nm in mt_dirs:
        if nm.startswith(("FT", "LUPI")) or nm.endswith("g16ref_v2"):
            continue
        tr = np.load(D45 / nm / "val_scores.npy").astype(np.float64)
        ft_p = D45 / f"FT_{nm}" / "val_ft_scores.npy"
        score_vec(f"{nm[:34]} [tr]", tr, B, seg)
        tr_vecs[nm] = fc(tr, m_v)
        if ft_p.exists():
            ft = np.load(ft_p).astype(np.float64)
            mix = 0.5 * (fc(tr, m_v) / fc(tr, m_v).std()) + 0.5 * (fc(ft, m_v) / fc(ft, m_v).std())
            score_vec(f"{nm[:34]} [50]", mix, B, seg)

    print("\n=== 2. ALL COUNTER-PHYSICS MODELS ON DISK (added to v049_nocp; exact OBS_ll & full NDCG/QSM) ===")
    nd_nocp, q_nocp, _ = score_vec("v049_nocp (base)", v49_nocp, B, seg)
    nd_49, q_49, _ = score_vec("v049_full (cp5+fj9)", v49_full, B, seg, nd_nocp, q_nocp)

    # Check individual CP artifacts
    cp_candidates = [
        ("cp5_v (A['cp5_v'])", ld("A_cp5_v").astype(np.float64)),
        ("fj9_v", ld("fj9_v").astype(np.float64)),
    ]
    for label, p in [
        ("V10_UNB_ENS3", D45 / "counter_v10_unbiased/val_V10_UNB_ENS3.npy"),
        ("V10_UNB_BP_ENS3", D45 / "counter_v10_unbiased/val_V10_UNB_BP_ENS3.npy"),
        ("V11_CAVITY_BP_ENS4", D45 / "counter_v11_cavity/val_V11_CAVITY_BP_ENS4.npy"),
        ("fj11_masked_BiGRU", D45 / "f5_traj_v11_cavity/val_traj_nn_v11.npy"),
        ("V12_PASS1_ENS4", D49 / "counter_v12_clean/val_V12_PASS1_ENS4.npy"),
        ("V12_CAVITY_BP_ENS4", D49 / "counter_v12_clean/val_V12_CAVITY_BP_ENS4.npy"),
        ("V12_XGB_d6", D49 / "counter_v12_clean/val_V12_XGB_d6.npy"),
        ("V12_CB_QSM_d7", D49 / "counter_v12_clean/val_V12_CB_QSM_d7.npy"),
        ("V12_LGB_BCE", D49 / "counter_v12_clean/val_V12_LGB_BCE.npy"),
    ]:
        if p.exists():
            arr = np.load(p).astype(np.float64)
            arr = np.where(has_v, arr - arr[has_v].mean(), 0.0)
            cp_candidates.append((label, arr))

    for label, arr in cp_candidates:
        # Optimal scalar alpha on QSM (1-param diagnostic)
        res = minimize(lambda a: qsm_loss_np(v49_nocp + a[0] * arr, y, m_v, m_v > 0), [1.0], method="Nelder-Mead")
        a_opt = float(res.x[0])
        nd_c = ndcg_feed(y, v49_nocp + a_opt * arr, m_v)
        q_c = qsm_loss_np(v49_nocp + a_opt * arr, y, m_v, m_v > 0)
        # Also test orthogonal addition ON TOP OF v049_full!
        res2 = minimize(lambda a: qsm_loss_np(v49_full + a[0] * arr, y, m_v, m_v > 0), [0.1], method="Nelder-Mead")
        a2 = float(res2.x[0])
        q2 = qsm_loss_np(v49_full + a2 * arr, y, m_v, m_v > 0)
        nd2 = ndcg_feed(y, v49_full + a2 * arr, m_v)
        mu2, se2 = paired(nd2 - nd_49, cluster=B["cl"])
        print(
            f"  {label:22s} | solo a*={a_opt:.2f}: dNDCG={nd_c.mean()-nd_nocp.mean():+.5f} dQ={q_c-q_nocp:+.5f}"
            f" | +on_v049 a={a2:+.2f}: dNDCG={mu2:+.5f}±{se2:.5f} dQ={q2-q_49:+.5f}",
            flush=True,
        )

    print("\n=== 3. ALL OTHER RESIDUAL / STANDALONE MODELS IN /data/avito_v049_cpu (+on_v049) ===")
    other_paths = []
    for sub in ("standalone_v5", "resid_v5_muon", "live_graph/models", "hfut_v2"):
        d = D49 / sub
        if d.exists():
            for p in sorted(d.glob("val_*.npy")):
                other_paths.append((f"{sub.split('/')[0]}/{p.stem[4:]}", p))
    for label, p in other_paths:
        arr = np.nan_to_num(np.load(p).astype(np.float64), nan=0.0)
        arr = fc(arr, m_v)
        sd = arr.std()
        if sd < 1e-8:
            continue
        arr_n = arr / sd
        res2 = minimize(lambda a: qsm_loss_np(v49_full + a[0] * arr_n, y, m_v, m_v > 0), [0.02], method="Nelder-Mead")
        a2 = float(res2.x[0])
        q2 = qsm_loss_np(v49_full + a2 * arr_n, y, m_v, m_v > 0)
        nd2 = ndcg_feed(y, v49_full + a2 * arr_n, m_v)
        mu2, se2 = paired(nd2 - nd_49, cluster=B["cl"])
        m22, _ = paired((nd2 - nd_49)[seg["day 22"]], cluster=B["cl"][seg["day 22"]])
        m24, _ = paired((nd2 - nd_49)[seg["day 24"]], cluster=B["cl"][seg["day 24"]])
        print(
            f"  {label:32s} | a*={a2:+.3f} (sd={sd:.3f}): dALL={mu2:+.5f}±{se2:.5f} dQ={q2-q_49:+.5f} | d22={m22:+.5f} d24={m24:+.5f}",
            flush=True,
        )

    print("\n=== 4. CALIBRATION & TEMPERATURE DIAGNOSTIC OF v049 BY REGIME ===")
    # Inside QSM (softmax per feed), what is the optimal temperature T on each slice?
    # If T != 1.0 differs dramatically across slices (or between S1, rv, cp, s2), v049 is miscalibrated!
    for sname in ("all", "has_fut feed", "no fut obs", "M<=30", "30<M<=100", "M>100", "H=0", "1<=H<=15", "16<=H<=60", "H>60", "cold>=40%", "day 22", "day 24"):
        msk = seg[sname]
        r = minimize(lambda t: qsm_loss_np(t[0] * v49_full, y, m_v, msk), [1.0], method="Nelder-Mead")
        q0 = qsm_loss_np(v49_full, y, m_v, msk)
        q1 = float(r.fun)
        print(f"  {sname:14s}: optimal scale={r.x[0]:.4f}  Q(1.0)={q0:.5f} -> Q(opt)={q1:.5f} (dQ={q1-q0:+.5f})")

    # Joint 4-weight QSM optimal scaling of (s1, rv, cp, s2) + fresh interaction!
    fr_f = fr_v.astype(np.float64)
    def q4(w):
        sc = w[0] * v49_s1 + w[1] * v49_rv + w[2] * v49_cp + w[3] * v49_s2 + w[4] * fr_f + w[5] * (v49_s1 * fr_f) + w[6] * (v49_s1 * has_v)
        return qsm_loss_np(sc, y, m_v, m_v > 0)
    r4 = minimize(q4, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], method="BFGS")
    print(f"\n  Joint scale fit [s1, rv, cp, s2, fr_bias, s1*fr, s1*has]: w={np.round(r4.x, 4)} Q: {q_49:.5f} -> {r4.fun:.5f} (dQ={r4.fun-q_49:+.5f})")
    sc_opt = r4.x[0]*v49_s1 + r4.x[1]*v49_rv + r4.x[2]*v49_cp + r4.x[3]*v49_s2 + r4.x[4]*fr_f + r4.x[5]*(v49_s1*fr_f) + r4.x[6]*(v49_s1*has_v)
    mu, se = paired(ndcg_feed(y, sc_opt, m_v) - nd_49, cluster=B["cl"])
    print(f"  In-sample NDCG delta from 7-param recalibration: {mu:+.5f}±{se:.5f}")


if __name__ == "__main__":
    main()
