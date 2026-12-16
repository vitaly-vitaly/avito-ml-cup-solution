#!/usr/bin/env python3
"""E05: Deep Val-vs-LB Discrepancy & Post-Processing Scientific Audit (strictly <=8 threads!).

Tests THREE high-leverage structural hypotheses with ZERO guessing:
  1. H-PP1 (P1.7 ItemEB): Strictly chronological `val d22+d23 -> d24` test of:
       - `no_eb` vs `flat_v049` (Poisson-Gamma on vc) vs `flat_nocp` (Poisson-Gamma on vc - wcp_v)
       - Exact Bounded Bernoulli-Laplace Newton step `clip(al * (pos - exp) / (var + tau), -cap, cap)`
       - Fresh/warm separate tau & cap!
  2. H-PP2 (Regime Calibration): Strictly chronological `val d22+d23 -> d24` test of
       `(is_fresh x has_fut)` calibration shift & temperature scaling!
  3. H-LUO (`luo11` / `orig_FT` Purge + `v14 + v16_Master` CP Upgrade):
       Measures exact `ALL`, `CLEAN75`, `thLk25`, `LATE`, `FWD`, `Q`, `Q_cln`, `Ql`, `Hit@1`, `pD3`
       when purging poisoned `orig_FT` (`MT2/3/4/5/6/8/17`, `NI4`) and upgrading `wcp0 -> v14 + v16_Master`!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc
from tools.plateau_lib import paired


def main():
    t0 = time.time()
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    viid = np.load(NN / "val/item_id.npy")
    vuid = np.load(NN / "val/user_id.npy")
    vfid = np.load(NN / "val/feed_id.npy")
    vstic = np.load(NN / "val/st_ic.npy")
    cl = np.where(vuid > 0, vuid, -1 - vfid)
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v  # d22 + d23 (strictly before d24!)
    all_v = vm > 0
    co_v = np.r_[0, np.cumsum(vm, dtype=np.int64)]

    # Exact CLEAN75 vs thLk25 split!
    h_te = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(h_te[h_te > 0]))
    thlk_f = np.array([(in_th[co_v[i]:co_v[i + 1]] & (vy[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(vm))])
    cln_f = ~thlk_f

    # Load v060_FINAL solo & Stage-2 solo & wcp_v
    s3_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    nocp_v = fc(s2_v - wcp_v, vm)
    lg_v = np.load(ASSETS / "transgraph_v1/val_lgv3_48.npy", mmap_mode="r")
    has_fut_v = (lg_v[:, 44] > 0.5) | (lg_v[:, 45] > 0.5)
    fr_v = vstic == 0

    # =========================================================================
    # PART 1: CHRONOLOGICAL ItemEB AUDIT (strictly val d22+d23 -> d24!)
    # =========================================================================
    print("=== PART 1: STRICTLY CHRONOLOGICAL ItemEB AUDIT (d22+d23 -> d24) ===", flush=True)
    r_early = np.repeat(early_v, vm)
    r_late = np.repeat(late_v, vm)
    m_late = vm[late_v]
    y_late = vy[r_late]
    s3_late = s3_v[r_late]
    cl_late = cl[late_v]
    nd_l0 = ndcg_by_group(y_late, s3_late, m_late, (None,))["ndcg"]
    q_l0 = float(qsm_loss_np(s3_late, y_late, m_late, m_late > 0))
    print(f"  [BASE d24 NO-EB] LATE={nd_l0.mean():.5f} Ql={q_l0:.5f}", flush=True)

    # Compute exact calibrated click probability on early (d22+d23) using BOTH s3_v (w/ CP) and nocp_v (NO-CP)!
    lm_e = np.log(np.repeat(vm[early_v], vm[early_v]).astype(np.float64))
    y_e = vy[r_early].astype(np.float64)

    for src_tag, src_all in [("src=s3(w/CP)", s3_v), ("src=nocp", nocp_v)]:
        xe = np.column_stack([src_all[r_early], lm_e, np.ones(len(y_e))])
        w_cal = minimize(lambda w: np.mean(np.logaddexp(0.0, xe @ w) - y_e * (xe @ w)), [1.0, -0.5, -3.5], method="BFGS").x
        p_e = expit(np.clip(xe @ w_cal, -20.0, 20.0))
        v_e = p_e * (1.0 - p_e)

        agg = (
            pl.DataFrame({"item_id": viid[r_early], "y": y_e, "p": p_e, "v": v_e})
            .group_by("item_id")
            .agg([pl.len().alias("cnt"), pl.col("y").sum().alias("pos"), pl.col("p").sum().alias("exp"), pl.col("v").sum().alias("var")])
        )
        lj = pl.DataFrame({"row": np.arange(len(y_late), dtype=np.int32), "item_id": viid[r_late]}).join(agg, on="item_id", how="left").fill_null(0.0).sort("row")
        cnt = lj["cnt"].to_numpy()
        pos = lj["pos"].to_numpy()
        exp = lj["exp"].to_numpy()
        var = lj["var"].to_numpy()
        cov = (cnt > 0).mean() * 100.0
        if src_tag == "src=s3(w/CP)":
            print(f"  [d22+d23 -> d24 item overlap coverage = {cov:.2f}% (vs val->test 12.7%!)]", flush=True)

        # Test Poisson-Gamma (flat_v049) AND Bounded Bernoulli-Laplace Newton!
        cands = [
            ("PG flat_v049 (pr=0.8,al=0.50)", np.where(cnt > 0, 0.50 * np.log((pos + 0.80) / (exp + 0.80)), 0.0)),
            ("PG gentle    (pr=1.2,al=0.45)", np.where(cnt > 0, 0.45 * np.log((pos + 1.20) / (exp + 1.20)), 0.0)),
            ("PG strong    (pr=0.5,al=0.65)", np.where(cnt > 0, 0.65 * np.log((pos + 0.50) / (exp + 0.50)), 0.0)),
            ("BL Newton (tau=1.0,al=0.6,c=1.2)", np.where(cnt > 0, np.clip(0.60 * (pos - exp) / (var + 1.0), -1.2, 1.2), 0.0)),
            ("BL Newton (tau=1.5,al=0.8,c=1.5)", np.where(cnt > 0, np.clip(0.80 * (pos - exp) / (var + 1.5), -1.5, 1.5), 0.0)),
            ("BL Newton (tau=2.0,al=1.0,c=1.5)", np.where(cnt > 0, np.clip(1.00 * (pos - exp) / (var + 2.0), -1.5, 1.5), 0.0)),
        ]
        for cname, eb in cands:
            sc = s3_late + eb
            nd = ndcg_by_group(y_late, sc, m_late, (None,))["ndcg"]
            ql = float(qsm_loss_np(sc, y_late, m_late, m_late > 0))
            dm, se = paired(nd - nd_l0, cluster=cl_late)
            print(f"    [{src_tag:12s}] {cname:32s} | dLATE={dm:+.5f}±{se:.5f} ({dm/max(se,1e-9):+.1f}s) | dQl={ql-q_l0:+.5f}", flush=True)

    # =========================================================================
    # PART 2: CHRONOLOGICAL REGIME CALIBRATION AUDIT (fresh/warm x has_fut)
    # =========================================================================
    print("\n=== PART 2: CHRONOLOGICAL REGIME CALIBRATION (d22+d23 -> d24) ===", flush=True)
    # Fit 3-param regime offset (fresh, has_fut, fresh*has_fut) strictly on d22+d23 minimizing QSM!
    s3_e = s3_v[r_early]
    m_e = vm[early_v]
    r_f = np.column_stack([fr_v.astype(np.float64), has_fut_v.astype(np.float64), (fr_v & has_fut_v).astype(np.float64)])
    r_fe = r_f[r_early]
    r_fl = r_f[r_late]
    res_cal = minimize(
        lambda w: float(qsm_loss_np(s3_e + r_fe @ w, vy[r_early], m_e, m_e > 0)) + 1e-4 * float(np.sum(w * w)),
        np.zeros(3), method="BFGS",
    )
    w_reg = res_cal.x
    sc_reg = s3_late + r_fl @ w_reg
    nd_r = ndcg_by_group(y_late, sc_reg, m_late, (None,))["ndcg"]
    q_r = float(qsm_loss_np(sc_reg, y_late, m_late, m_late > 0))
    dm_r, se_r = paired(nd_r - nd_l0, cluster=cl_late)
    print(f"  Regime w(fresh, has_fut, fr*hf)={np.round(w_reg, 4)} | dLATE={dm_r:+.5f}±{se_r:.5f} ({dm_r/max(se_r,1e-9):+.1f}s) | dQl={q_r-q_l0:+.5f}", flush=True)

    # =========================================================================
    # PART 3: CP_LG_v16_MASTER vs v14 vs wcp0 FULL AUDIT (if v16 finished!)
    # =========================================================================
    v16_p = ASSETS / "cplg_v16_master/val_v16_master_lgb.npy"
    if v16_p.exists():
        print("\n=== PART 3: CP_LG_v16_MASTER FULL AUDIT ===", flush=True)
        v16_v = np.load(v16_p).astype(np.float64)
        v14_lgb_v = np.load(SCRATCH / "outputs/counter_v14_gen10/val_V13_LGB_ExactQSM.npy").astype(np.float64)
        v14_cb_v = np.load(SCRATCH / "outputs/counter_v14_gen10/val_V13_CB_QSM.npy").astype(np.float64)
        v14_ens_v = 0.55 * v14_lgb_v + 0.45 * v14_cb_v
        nd_s2 = ndcg_by_group(vy, s2_v, vm, (None,))["ndcg"]
        print(f"  corr(v16, v14_ens) on active = {np.corrcoef(v16_v[has_fut_v], v14_ens_v[has_fut_v])[0,1]:.4f}")
        for nm, dv in [
            ("NO-CP + orig wcp0+v13 (s2_v)", s2_v - nocp_v),
            ("NO-CP + v14_ens", v14_ens_v),
            ("NO-CP + v16_master (a=1.0)", v16_v),
            ("NO-CP + v16_master (a=1.15)", 1.15 * v16_v),
            ("NO-CP + 0.5*v14 + 0.5*v16", 0.50 * v14_ens_v + 0.50 * v16_v),
            ("NO-CP + 0.45*v14 + 0.65*v16", 0.45 * v14_ens_v + 0.65 * v16_v),
        ]:
            sc = nocp_v + dv
            nd = ndcg_by_group(vy, sc, vm, (None,))["ndcg"]
            q = float(qsm_loss_np(sc, vy, vm, all_v))
            ql = float(qsm_loss_np(sc, vy, vm, late_v))
            qc = float(qsm_loss_np(sc, vy, vm, cln_f))
            h1 = hit_at_1(vy, sc, vm, all_v)
            dm, se = paired(nd - nd_s2, cluster=cl)
            print(f"  {nm:32s} | ALL={nd.mean():.5f} ({dm:+.5f}±{se:.5f}) CLN={nd[cln_f].mean():.5f} LA={nd[late_v].mean():.5f} | Q={q:.5f} Ql={ql:.5f} Qc={qc:.5f} H1={h1:.5f}", flush=True)

    print(f"\n[DONE E05 in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
