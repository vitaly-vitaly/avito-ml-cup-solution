#!/usr/bin/env python3
"""Test 3 zero-cost physics & Bayes-risk hypotheses on v060m1:
1. BLG24_QSM2 & LIVE4_LGB_QSM strictly masked to ~has_fut + fresh-neutralized (fix dcp=-0.12, dfr=-21%!)
2. Breakthrough #3: Within-Feed Counter-Physics Belief Propagation (exact K>=1 & same-cat CP transfer!)
3. Breakthrough #7: Coupled Expected-NDCG Bayes-Risk Reranking (measure exact E[1/IDCG | y_i=1] vs same-cat mass!)
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, offsets, paired

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"


def fresh_neutralize(s: np.ndarray, fr: np.ndarray, m: np.ndarray) -> np.ndarray:
    out = s.copy()
    for fm in (fr, ~fr):
        if fm.any():
            out[fm] -= out[fm].mean()
    return fc(out, m)


def main():
    t0 = time.time()
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    m_v = np.load(NN / "val/m.npy").astype(np.int64)
    m_t = np.load(NN / "test/m.npy").astype(np.int64)
    uid_v = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    cl = np.where(uid_v > 0, uid_v, -1 - fid_v)
    _, _, late_v = val_splits(str(NN))
    pub_m = m_v > 0
    has_v = plateau_ld("A_has_v") > 0.5
    has_t = plateau_ld("A_has_t") > 0.5
    ts_t = np.load(NN / "test/timestamp.npy").astype(np.int64)
    pub_f = ts_t <= np.quantile(ts_t, 0.30)
    f5_t = np.load(NN / "test/f5.npy").astype(np.float32)
    cp5_t = plateau_ld("A_cp5_t").astype(np.float64)
    fr_v = np.load(NN / "val/st_ic.npy") == 0
    fr_t = np.load(NN / "test/st_ic.npy") == 0
    cat_v = np.load(NN / "val/category_id.npy")
    cat_t = np.load(NN / "test/category_id.npy")

    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    m1_t = np.load(SCRATCH / "clean_anchors/test_v060m1_final.npy").astype(np.float64)
    nd1 = ndcg_by_group(y_v, m1_v, m_v, (None,))["ndcg"]
    q1 = float(qsm_loss_np(m1_v, y_v, m_v, pub_m))
    ql1 = float(qsm_loss_np(m1_v, y_v, m_v, late_v))

    # === TEST 1: BLG24 ~has_fut + fresh-neutralized ===
    md = SCRATCH / "outputs/blg_v060/models"
    blgq_v = fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v)
    blgq_t = fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t)
    lv4_v = fc(np.load(md / "val_LIVE4_LGB_QSM.npy").astype(np.float64), m_v)
    lv4_t = fc(np.load(md / "test_LIVE4_LGB_QSM.npy").astype(np.float64), m_t)

    print("=== [TEST 1] MASKING BLG24 & LIVE4 TO ~has_fut + FRESH NEUTRALIZATION ===", flush=True)
    for nm, dv, dt in [
        ("BLGQ_raw (a=0.25)", 0.25 * blgq_v, 0.25 * blgq_t),
        ("BLGQ_nh  (a=0.25)", 0.25 * np.where(~has_v, blgq_v, 0.0), 0.25 * np.where(~has_t, blgq_t, 0.0)),
        ("BLGQ_nh_fr0 (a=0.25)", 0.25 * np.where(~has_v, fresh_neutralize(blgq_v, fr_v, m_v), 0.0), 0.25 * np.where(~has_t, fresh_neutralize(blgq_t, fr_t, m_t), 0.0)),
        ("BLGQ_nh_fr0 (a=0.35)", 0.35 * np.where(~has_v, fresh_neutralize(blgq_v, fr_v, m_v), 0.0), 0.35 * np.where(~has_t, fresh_neutralize(blgq_t, fr_t, m_t), 0.0)),
        ("LIVE4_nh_fr0 (a=0.25)", 0.25 * np.where(~has_v, fresh_neutralize(lv4_v, fr_v, m_v), 0.0), 0.25 * np.where(~has_t, fresh_neutralize(lv4_t, fr_t, m_t), 0.0)),
    ]:
        sv = m1_v + dv
        st_ = fc(m1_t + dt, m_t)
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, y_v, m_v, pub_m))
        ql = float(qsm_loss_np(sv, y_v, m_v, late_v))
        da, se = paired(nd - nd1, cluster=cl)
        fl = audit_top1_flips_pub(st_, m1_t, m_t, pub_f, f5_t, cp5_t, fr_t)
        print(
            f"  {nm:24s} | dALL={da:+.5f}±{se:.5f} dLATE={nd[late_v].mean()-nd1[late_v].mean():+.5f} "
            f"| dQ={q-q1:+.5f} dQl={ql-ql1:+.5f} | flips={fl['pct']:.2f}% df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%",
            flush=True,
        )

    # === TEST 2: WITHIN-FEED COUNTER-PHYSICS BP ===
    print("\n=== [TEST 2] BREAKTHROUGH #3: WITHIN-FEED COUNTER-PHYSICS BP ===", flush=True)
    wcp0_v = plateau_ld("wcp_v").astype(np.float64)
    v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    sc2 = float(wcp0_v[has_v].std()) / max(float(v13_v[has_v].std()), 1e-8)
    cp_v = 0.65 * wcp0_v + 0.35 * (v13_v * sc2)
    s_nocp_v = m1_v - cp_v
    mu_rv = plateau_ld("A_mu_rv").astype(np.float64)

    cal0 = minimize(lambda w: np.mean(np.logaddexp(0.0, w[0]*s_nocp_v + w[1]*mu_rv + w[2]) - y_v*(w[0]*s_nocp_v + w[1]*mu_rv + w[2])), [1.0, 0.5, -3.5], method="BFGS").x
    cal1 = minimize(lambda w: np.mean(np.logaddexp(0.0, w[0]*m1_v + w[1]*mu_rv + w[2]) - y_v*(w[0]*m1_v + w[1]*mu_rv + w[2])), [1.0, 0.5, -3.5], method="BFGS").x
    p0 = expit(cal0[0]*s_nocp_v + cal0[1]*mu_rv + cal0[2])
    p1 = expit(cal1[0]*m1_v + cal1[1]*mu_rv + cal1[2])

    off_v = offsets(m_v)
    dp = np.where(has_v, p1 - p0, 0.0)
    wf_samecat_dp = np.zeros(len(y_v), dtype=np.float64)
    wf_diffcat_dp = np.zeros(len(y_v), dtype=np.float64)
    samecat_p_mass = np.zeros(len(y_v), dtype=np.float64)
    samecat_cnt = np.zeros(len(y_v), dtype=np.float64)
    for f in range(len(m_v)):
        a, b = int(off_v[f]), int(off_v[f+1])
        c = cat_v[a:b]
        pf = p1[a:b]
        dpf = dp[a:b]
        tot_dp = dpf.sum()
        for uc in np.unique(c):
            cm = c == uc
            s_p = pf[cm].sum()
            samecat_p_mass[a:b][cm] = s_p - pf[cm]
            samecat_cnt[a:b][cm] = cm.sum() - 1.0
            if has_v[a:b].any():
                s_dp = dpf[cm].sum()
                wf_samecat_dp[a:b][cm] = s_dp - dpf[cm]
                wf_diffcat_dp[a:b][cm] = (tot_dp - s_dp)

    # Check empirical correlation of 1/IDCG(K) with samecat_p_mass among TRUE CLICKS (y_v == 1)!
    cdisc = np.r_[0.0, np.cumsum(1.0 / np.log2(np.arange(int(m_v.max()) + 2) + 2.0))]
    K_feed = np.add.reduceat(y_v.astype(np.int64), off_v[:-1])
    inv_idcg_row = np.repeat(1.0 / cdisc[np.maximum(K_feed, 1)], m_v)
    pos_m = y_v > 0.5
    # Within-feed centered correlation between samecat_p_mass and inv_idcg_row on clicked items?
    # Better: check mean inv_idcg_row by quantiles of samecat_p_mass among clicked items!
    q50 = np.median(samecat_p_mass[pos_m])
    q80 = np.quantile(samecat_p_mass[pos_m], 0.80)
    print(
        f"  [CO-CLICK EMPIRICAL CHECK on y==1]: E[1/IDCG] when samecat_p_mass < q50 ({q50:.3f}) = {inv_idcg_row[pos_m & (samecat_p_mass < q50)].mean():.4f} "
        f"| >= q50 = {inv_idcg_row[pos_m & (samecat_p_mass >= q50)].mean():.4f} | >= q80 ({q80:.3f}) = {inv_idcg_row[pos_m & (samecat_p_mass >= q80)].mean():.4f}",
        flush=True,
    )
    print(f"  [CO-CLICK CHECK]: corr(y=1 inv_idcg, samecat_p_mass) = {np.corrcoef(inv_idcg_row[pos_m], samecat_p_mass[pos_m])[0,1]:+.4f}", flush=True)

    for nm, sv in [
        ("WF same-cat CP dp (w=0.5)", m1_v + 0.5 * wf_samecat_dp),
        ("WF same-cat CP dp (w=1.0)", m1_v + 1.0 * wf_samecat_dp),
        ("WF same-cat CP dp (~has, w=1.0)", m1_v + np.where(~has_v, wf_samecat_dp, 0.0)),
        ("WF same-cat CP dp (~has, w=2.0)", m1_v + np.where(~has_v, 2.0 * wf_samecat_dp, 0.0)),
        ("WF diff-cat CP dp (~has, w=-0.5)", m1_v + np.where(~has_v, -0.5 * wf_diffcat_dp, 0.0)),
    ]:
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, y_v, m_v, pub_m))
        da, se = paired(nd - nd1, cluster=cl)
        print(f"  {nm:36s} | dALL={da:+.5f}±{se:.5f} dLATE={nd[late_v].mean()-nd1[late_v].mean():+.5f} | dQ={q-q1:+.5f}", flush=True)

    # === TEST 3: COUPLED EXPECTED-NDCG BAYES-RISK RERANKING ===
    print("\n=== [TEST 3] BREAKTHROUGH #7: COUPLED EXPECTED-NDCG BAYES-RISK RERANKING ===", flush=True)
    # Approximate E[1/IDCG(K) | y_i=1] = 1 / (1 + alpha * samecat_p_mass_i) -> log score shift = -beta * log1p(samecat_p_mass_i)
    for beta in (-0.30, -0.15, -0.08, -0.04, +0.04, +0.08, +0.15, +0.30):
        sv = m1_v + beta * np.log1p(samecat_p_mass)
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, y_v, m_v, pub_m))
        da, se = paired(nd - nd1, cluster=cl)
        print(f"  Bayes-Risk log1p(samecat_p) beta={beta:+.2f} | dALL={da:+.5f}±{se:.5f} dLATE={nd[late_v].mean()-nd1[late_v].mean():+.5f} | dQ={q-q1:+.5f}", flush=True)

    # Also test near-copy cosine > 0.88 co-click penalty/boost!
    print(f"[Done in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
