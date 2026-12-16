#!/usr/bin/env python3
"""Audit Gen-10 NextItem-v2 6.0ep (`ni2_full_g4_e60`) + FT_reg_BASE + FT_reg_LIVE + LUPI v3 on Stage-1 & full stack!"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, paired

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
SCRATCH = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"


def main():
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    m_v = np.load(NN / "val/m.npy").astype(np.int64)
    m_t = np.load(NN / "test/m.npy").astype(np.int64)
    uid_v = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    cl = np.where(uid_v > 0, uid_v, -1 - fid_v)
    _, _, late_v = val_splits(str(NN))
    pub_m = m_v > 0
    ts_t = np.load(NN / "test/timestamp.npy")
    pub_f = ts_t <= np.quantile(ts_t, 0.30)
    pub_r = np.repeat(pub_f, m_t)
    f5_t = np.load(NN / "test/f5.npy").astype(np.float32)
    cp5_t = plateau_ld("A_cp5_t").astype(np.float64)
    fr_t = np.load(NN / "test/st_ic.npy") == 0

    s1_49 = plateau_ld("v049_s1_vo").astype(np.float64)
    s1_49_t = plateau_ld("v049_s1_to").astype(np.float64)
    nd49 = ndcg_by_group(y_v, s1_49, m_v, (None,))["ndcg"]
    q49 = float(qsm_loss_np(s1_49, y_v, m_v, pub_m))
    ql49 = float(qsm_loss_np(s1_49, y_v, m_v, late_v))
    h49 = hit_at_1(y_v, s1_49, m_v, pub_m)

    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    m1_t = np.load(SCRATCH / "clean_anchors/test_v060m1_final.npy").astype(np.float64)
    nd1 = ndcg_by_group(y_v, m1_v, m_v, (None,))["ndcg"]
    q1 = float(qsm_loss_np(m1_v, y_v, m_v, pub_m))
    ql1 = float(qsm_loss_np(m1_v, y_v, m_v, late_v))
    h1 = hit_at_1(y_v, m1_v, m_v, pub_m)

    ni_v = fc(np.load(SCRATCH / "outputs/ni2_full_g4_e60/val_scores_qsm.npy").astype(np.float64), m_v)
    ni_t = fc(np.load(SCRATCH / "outputs/ni2_full_g4_e60/test_scores_qsm.npy").astype(np.float64), m_t)
    fb_v = fc(np.load(SCRATCH / "outputs/ftreg_base_ni2_full_g4_e60/val_ft_scores.npy").astype(np.float64), m_v)
    fb_t = fc(np.load(SCRATCH / "outputs/ftreg_base_ni2_full_g4_e60/test_ft_scores.npy").astype(np.float64), m_t)
    fl_v = fc(np.load(SCRATCH / "outputs/ftreg_live_ni2_full_g4_e60/val_ft_scores.npy").astype(np.float64), m_v)
    fl_t = fc(np.load(SCRATCH / "outputs/ftreg_live_ni2_full_g4_e60/test_ft_scores.npy").astype(np.float64), m_t)
    cands = [
        ("NI2_e60_base", ni_v, ni_t),
        ("NI2_e60_FTbase", fb_v, fb_t),
        ("NI2_e60_FTlive", fl_v, fl_t),
        ("NI2_e60_50b_50ftb", 0.5 * ni_v + 0.5 * fb_v, 0.5 * ni_t + 0.5 * fb_t),
        ("NI2_e60_50b_50ftl", 0.5 * ni_v + 0.5 * fl_v, 0.5 * ni_t + 0.5 * fl_t),
    ]
    lp = SCRATCH / "outputs/lupi3_ni2_full_g4_e60/val_scores.npy"
    if lp.exists():
        lv = fc(np.load(lp).astype(np.float64), m_v)
        lt = fc(np.load(SCRATCH / "outputs/lupi3_ni2_full_g4_e60/test_scores.npy").astype(np.float64), m_t)
        cands.append(("NI2_e60_LUPI3", lv, lt))

    print(f"[REF v049_S1] ALL={nd49.mean():.5f} LATE={nd49[late_v].mean():.5f} H1={h49:.5f} | Q={q49:.5f} Ql={ql49:.5f}")
    print("=== [1] STANDALONE GEN-10 NextItem-v2 6.0ep SCORECARD ===")
    for nm, sv, st_ in cands:
        nd = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, y_v, m_v, pub_m))
        ql = float(qsm_loss_np(sv, y_v, m_v, late_v))
        hc = hit_at_1(y_v, sv, m_v, pub_m)
        c49 = float(np.corrcoef(sv, s1_49)[0, 1])
        ptp = 100.0 * st_[pub_r].std() / sv.std()
        ppr = 100.0 * st_[~pub_r].std() / sv.std()
        print(f"  {nm:18s} | ALL={nd.mean():.5f} LATE={nd[late_v].mean():.5f} H1={hc:.5f} | Q={q:.5f} Ql={ql:.5f} | c49={c49:.4f} par={ptp:.1f}/{ppr:.1f}%")

    print("\n=== [2] BLENDED INTO STAGE-1 (vs v049_S1) ===")
    for nm, sv, st_ in cands:
        for w in (0.20, 0.30, 0.40):
            bv = (1 - w) * s1_49 + w * (sv * (s1_49.std() / sv.std()))
            nd = ndcg_by_group(y_v, bv, m_v, (None,))["ndcg"]
            q = float(qsm_loss_np(bv, y_v, m_v, pub_m))
            ql = float(qsm_loss_np(bv, y_v, m_v, late_v))
            hc = hit_at_1(y_v, bv, m_v, pub_m)
            da, se = paired(nd - nd49, cluster=cl)
            print(f"  S1 + {w:.2f}*{nm:17s} | dALL={da:+.5f}±{se:.5f} dLATE={nd[late_v].mean()-nd49[late_v].mean():+.5f} | dQ={q-q49:+.5f} dQl={ql-ql49:+.5f} dH1={hc-h49:+.5f}")

    print("\n=== [3] STAGE-1 DELTA ADDED ON TOP OF FULL v060m1 (m1_v + w*(NI2 - v049_S1), PRESERVING CP/R7/S2!) ===")
    for nm, sv, st_ in cands:
        dv = (sv * (s1_49.std() / sv.std())) - s1_49
        dt = (st_ * (s1_49_t.std() / st_.std())) - s1_49_t
        for w in (0.15, 0.25, 0.35):
            bv = m1_v + w * dv
            bt = fc(m1_t + w * dt, m_t)
            nd = ndcg_by_group(y_v, bv, m_v, (None,))["ndcg"]
            q = float(qsm_loss_np(bv, y_v, m_v, pub_m))
            ql = float(qsm_loss_np(bv, y_v, m_v, late_v))
            hc = hit_at_1(y_v, bv, m_v, pub_m)
            da, se = paired(nd - nd1, cluster=cl)
            fl = audit_top1_flips_pub(bt, m1_t, m_t, pub_f, f5_t, cp5_t, fr_t)
            print(f"  m1 + {w:.2f}*({nm:15s}-S1) | dALL={da:+.5f}±{se:.5f} dLATE={nd[late_v].mean()-nd1[late_v].mean():+.5f} | dQ={q-q1:+.5f} dQl={ql-ql1:+.5f} dH1={hc-h1:+.5f} | df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}%")


if __name__ == "__main__":
    main()
