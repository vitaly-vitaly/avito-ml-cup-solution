#!/usr/bin/env python3
"""Fast (<30s) complete audit of ALL existing Stage-1/Colab models & freshpack features vs LIVE (0.40386078).

Measures:
1. Every Stage-1 / GPU / Colab model in OUT80 not yet evaluated in our v090 table:
   Val ALL, LATE, QSM, Late QSM, correlation with LIVE, and 1D blend lift (FWD early->late!).
2. Every feature array in OUT80/freshpack/ (including Dec 5 builds):
   Orthogonal Rao-Z strictly ABOVE LIVE (both ALL and LATE, within-(feed, fresh) standardized),
   plus val-vs-test parity (std ratio and fresh-vs-warm gap parity)!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
OUT80 = ROOT / "scratch/v080"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def main():
    t0 = time.time()
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    fr_v = np.load(NN / "val/st_ic.npy") == 0
    fr_t = np.load(NN / "test/st_ic.npy") == 0
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    all_v = m_v > 0
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st_v = co_v[:-1]

    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)
    live_t = fc(np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64), m_t)
    nd0 = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]
    q0 = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql0 = float(qsm_loss_np(live_v, y_v, m_v, late_v))
    print(f"[LIVE REF] ALL={nd0.mean():.5f} LATE={nd0[late_v].mean():.5f} | Q={q0:.5f} Ql={ql0:.5f} | sd_v={live_v.std():.4f} sd_t={live_t.std():.4f}", flush=True)

    # Calibrated softmax residual for Rao-Z
    T_opt = minimize_scalar(lambda T: qsm_loss_np(live_v * T, y_v, m_v, all_v), bounds=(0.5, 2.0), method="bounded").x
    s_cal = live_v * T_opt
    mx = np.repeat(np.maximum.reduceat(s_cal, st_v), m_v)
    ex = np.exp(np.clip(s_cal - mx, -40.0, 0.0))
    p_cal = ex / np.repeat(np.add.reduceat(ex, st_v), m_v)
    K_v = np.add.reduceat(y_v, st_v)
    ok_f = K_v > 0
    y_norm = np.where(np.repeat(ok_f, m_v), y_v / np.maximum(np.repeat(K_v, m_v), 1.0), 0.0)
    resid = np.where(np.repeat(ok_f, m_v), y_norm - p_cal, 0.0)

    # 1. Audit Stage-1 omega_lambdarank / trees_v3 / r16 / colab_outputs
    print("\n" + "=" * 100)
    print("PART 1: UNUSED / RECENT MODELS IN OUT80 (ALL, LATE, QSM, CORR vs LIVE, EARLY->LATE 1D BLEND)")
    print("=" * 100)
    cands = []
    for sub in ["s1_omega_lambdarank", "s1_trees_v3_cleankd", "r16_cleansuper_orth", "cplg_v23_tgv2_bench"]:
        d = OUT80 / sub
        if not d.exists():
            continue
        for vp in sorted(d.glob("val_*.npy")):
            tp = d / ("test_" + vp.name[4:])
            cands.append((f"{sub}/{vp.stem[4:]}", vp, tp))
    for d in sorted((OUT80 / "colab_outputs").iterdir()):
        if not d.is_dir():
            continue
        for vnm, tnm in [("val_ft_scores.npy", "test_ft_fullval_scores.npy"), ("val_pred.npy", "test_pred.npy"), ("val_scores_qsm.npy", "test_scores_qsm.npy"), ("val_oof.npy", "test_pred.npy")]:
            if (d / vnm).exists():
                cands.append((f"co/{d.name}", d / vnm, d / tnm))
                break

    for nm, vp, tp in cands:
        v = np.load(vp).astype(np.float64)
        if v.ndim != 1 or len(v) != len(live_v) or not np.isfinite(v).all():
            continue
        vv = fc(v, m_v)
        sd_v = max(float(vv.std()), 1e-8)
        nd = ndcg_by_group(y_v, vv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(vv, y_v, m_v, all_v))
        ql = float(qsm_loss_np(vv, y_v, m_v, late_v))
        corr = float(np.corrcoef(vv, live_v)[0, 1])
        # Fit optimal 1D blend alpha on EARLY only, test on LATE!
        vn = vv / sd_v * live_v.std()
        a_opt = minimize_scalar(lambda a: qsm_loss_np((1.0 - a) * live_v + a * vn, y_v, m_v, early_v), bounds=(-0.15, 0.45), method="bounded").x
        bl = (1.0 - a_opt) * live_v + a_opt * vn
        nd_b = ndcg_by_group(y_v, bl, m_v, (None,))["ndcg"]
        dql = float(qsm_loss_np(bl, y_v, m_v, late_v)) - ql0
        dla = float(nd_b[late_v].mean() - nd0[late_v].mean())
        dall = float(nd_b.mean() - nd0.mean())
        par_str = ""
        if tp.exists():
            vt = fc(np.load(tp).astype(np.float64), m_t)
            par_str = f" par={100*vt.std()/sd_v:5.1f}%"
        print(
            f"  {nm:48s} | ALL={nd.mean():.5f} LA={nd[late_v].mean():.5f} Q={q:.5f} | r={corr:.4f} | "
            f"a*={a_opt:+.3f} dALL={dall:+.5f} dLA={dla:+.5f} dQl={dql:+.5f}{par_str}",
            flush=True,
        )

    # 2. Audit ALL feature matrices in OUT80/freshpack/
    print("\n" + "=" * 100)
    print("PART 2: EVERY FRESHPACK MATRIX — MAX |RAO-Z| STRICTLY ABOVE LIVE (WITHIN-(FEED, FRESH) Z-SCORED!)")
    print("=" * 100)
    fp_dir = OUT80 / "freshpack"
    # Precompute fast vectorized feed-fresh grouping? Actually we can do vectorized z-score by (feed_id * 2 + is_fresh)!
    feed_idx = np.repeat(np.arange(len(m_v), dtype=np.int64), m_v)
    grp_id = feed_idx * 2 + fr_v.astype(np.int64)
    n_grp = len(m_v) * 2
    g_cnt = np.bincount(grp_id, minlength=n_grp).astype(np.float64)
    g_ok = g_cnt >= 2

    def fast_z_above_live(x: np.ndarray):
        x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        s1 = np.bincount(grp_id, weights=x, minlength=n_grp)
        s2 = np.bincount(grp_id, weights=x * x, minlength=n_grp)
        mu = np.where(g_ok, s1 / np.maximum(g_cnt, 1.0), 0.0)
        var = np.where(g_ok, np.maximum(s2 / np.maximum(g_cnt, 1.0) - mu * mu, 0.0), 0.0)
        sd = np.sqrt(var)
        ok_r = g_ok[grp_id] & (sd[grp_id] > 1e-6)
        xz = np.where(ok_r, np.clip((x - mu[grp_id]) / np.maximum(sd[grp_id], 1e-6), -5.0, 5.0), 0.0)
        gf = np.add.reduceat(resid * xz, st_v)
        ga = gf[ok_f]; gl = gf[ok_f & late_v]
        za = float(ga.mean() / max(ga.std() / np.sqrt(len(ga)), 1e-12))
        zl = float(gl.mean() / max(gl.std() / np.sqrt(len(gl)), 1e-12))
        return za, zl

    for vp in sorted(fp_dir.glob("val_*.npy")):
        tp = fp_dir / ("test_" + vp.name[4:])
        Xv = np.load(vp, mmap_mode="r")
        if Xv.shape[0] != len(live_v):
            continue
        if Xv.ndim == 1:
            Xv = Xv[:, None]
        ncols = Xv.shape[1]
        Xt = np.load(tp, mmap_mode="r") if tp.exists() else None
        if Xt is not None and Xt.ndim == 1:
            Xt = Xt[:, None]
        hits = []
        best_z = (0.0, 0.0, -1)
        for j in range(ncols):
            col = np.asarray(Xv[:, j], dtype=np.float64)
            za, zl = fast_z_above_live(col)
            if abs(za) > abs(best_z[0]):
                best_z = (za, zl, j)
            if abs(za) >= 2.5 or abs(zl) >= 2.2:
                par = ""
                if Xt is not None and j < Xt.shape[1]:
                    ct = np.asarray(Xt[:, j], dtype=np.float64)
                    sv = float(np.nanstd(col)); st = float(np.nanstd(ct))
                    par = f" sd_par={100*st/max(sv,1e-9):.0f}%"
                hits.append(f"c{j}(A={za:+.1f}σ,L={zl:+.1f}σ{par})")
        print(f"  {vp.stem:36s} ({ncols:2d}c) | best c{best_z[2]}: ALL={best_z[0]:+5.2f}σ LA={best_z[1]:+5.2f}σ | sig: {', '.join(hits[:6])}", flush=True)

    print(f"\n[DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
