#!/usr/bin/env python3
"""Targeted 12-second sweep of fw-aligned Wave-1 Stage-3 configs vs LIVE 0.40386078."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
OUT80 = ROOT / "scratch/v080"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc
from tools.v080.build_v080_stage2_anchors import compute_unbiased_witnesses
from tools.v090.finalize_live_repro import load_meta4, load_sniper5, per_feed_spearman_and_top1
from tools.v090.finalize_v090_omega_sub import fresh_warm_zero_mean


def main():
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    fr_t = (np.load(NN / "test/st_ic.npy") == 0)
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0
    short_v = m_v < 50
    long_v = m_v > 160
    h256_v = (h_v == 256)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    xcold_v = (np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)) >= 0.50

    live_v = np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64)
    live_t = np.load(OUT80 / "test_v080_gen11_gpu_fullval.npy").astype(np.float64)
    live_cp_v = np.load(OUT80 / "stage2_anchors/val_v080_gen11_fullval_cp.npy").astype(np.float64)
    live_nocp_v = live_v - 1.05 * live_cp_v
    nd_l = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]
    q_l0 = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql_l0 = float(qsm_loss_np(live_v, y_v, m_v, late_v))

    s2d = ROOT / "runs/v090/stage2_omega"
    wf_v = fc(np.load(s2d / "val_v090_wave1f_solo.npy").astype(np.float64), m_v)
    wf_f = fc(np.load(s2d / "val_v090_wave1f_solo_fwd.npy").astype(np.float64), m_v)
    wf_t = fc(np.load(s2d / "test_v090_wave1f_solo.npy").astype(np.float64), m_t)
    wf_nc = np.load(s2d / "val_v090_wave1f_solo_nocp.npy").astype(np.float64)
    wf_cp_v = np.load(s2d / "val_v090_wave1f_cp.npy").astype(np.float64)
    wf_cp_t = np.load(s2d / "test_v090_wave1f_cp.npy").astype(np.float64)

    wc_v = fc(np.load(s2d / "val_v090_wave1c_solo.npy").astype(np.float64), m_v)
    wc_f = fc(np.load(s2d / "val_v090_wave1c_solo_fwd.npy").astype(np.float64), m_v)
    wc_t = fc(np.load(s2d / "test_v090_wave1c_solo.npy").astype(np.float64), m_t)
    wc_nc = np.load(s2d / "val_v090_wave1c_solo_nocp.npy").astype(np.float64)
    wc_cp_v = np.load(s2d / "val_v090_wave1c_cp.npy").astype(np.float64)
    wc_cp_t = np.load(s2d / "test_v090_wave1c_cp.npy").astype(np.float64)

    s2a_orig = OUT80 / "stage2_anchors"
    ls2_v = fc(np.load(s2a_orig / "val_v080_gen11_fullval_solo.npy").astype(np.float64), m_v)
    ls2_f = fc(np.load(s2a_orig / "val_v080_gen11_fullval_solo_fwd.npy").astype(np.float64), m_v)
    ls2_t = fc(np.load(s2a_orig / "test_v080_gen11_fullval_solo.npy").astype(np.float64), m_t)
    ls2_nc = np.load(s2a_orig / "val_v080_gen11_fullval_solo_nocp.npy").astype(np.float64)
    ls2_cp_v = live_cp_v
    ls2_cp_t = np.load(s2a_orig / "test_v080_gen11_fullval_cp.npy").astype(np.float64)

    sn6 = ROOT / "runs/v090/tree_sniper_v6_v090_wave1f_k256"
    t5_v = fresh_warm_zero_mean(fc(np.load(sn6 / "tree_v6_ens_val_oof.npy").astype(np.float64) - wf_v, m_v), m_v, fr_v)
    t5_f = fresh_warm_zero_mean(fc(np.load(sn6 / "tree_v6_ens_val_fwd_late.npy").astype(np.float64) - wf_v, m_v), m_v, fr_v)
    t5_t = fresh_warm_zero_mean(fc(np.load(sn6 / "tree_v6_ens_test_pred.npy").astype(np.float64) - wf_t, m_t), m_t, fr_t)

    m7d = ROOT / "runs/v090/gpu2/meta_v7_k256_gen11_solo"
    m7_v = fresh_warm_zero_mean(fc(np.load(m7d / "val_meta_v7_oof.npy").astype(np.float64), m_v), m_v, fr_v)
    m7_f = fresh_warm_zero_mean(fc(np.load(m7d / "val_meta_v7_fwd.npy").astype(np.float64), m_v), m_v, fr_v)
    m7_t = fresh_warm_zero_mean(fc(0.50 * np.load(m7d / "test_meta_v7_5f.npy").astype(np.float64) + 0.50 * np.load(m7d / "test_meta_v7_fullval.npy").astype(np.float64), m_t), m_t, fr_t)

    orig_solo_v = np.load(s2a_orig / "val_v080_gen11_final_solo.npy").astype(np.float64)
    orig_solo_t = np.load(s2a_orig / "test_v080_gen11_final_solo.npy").astype(np.float64)
    orig_priv_v = np.load(s2a_orig / "val_v080_gen11_final_priv.npy").astype(np.float64)
    orig_priv_t = np.load(s2a_orig / "test_v080_gen11_final_priv.npy").astype(np.float64)
    v60_s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    v60_s2_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    dS3_v60_v = fc(v60_v - v60_s2_v, m_v)
    dS3_v60_t = fc(v60_t - v60_s2_t, m_t)
    meta_v, meta_t, meta_f = load_meta4(orig_solo_v, orig_solo_t, m_v, m_t)
    s64 = load_sniper5("gen11_final", 64, orig_solo_v, orig_solo_t, m_v, m_t)
    s24 = load_sniper5("gen11_final", 24, orig_solo_v, orig_solo_t, m_v, m_t)
    s128 = load_sniper5("gen11_final", 128, orig_solo_v, orig_solo_t, m_v, m_t)
    sp64 = load_sniper5("gen11_final_priv", 64, orig_priv_v, orig_priv_t, m_v, m_t)
    tv_use = 0.75 * (0.40 * s64[0] + 0.35 * s24[0] + 0.25 * s128[0]) + 0.25 * (0.50 * sp64[0] + 0.30 * s24[0] + 0.20 * s128[0])
    tt_use = 0.75 * (0.40 * s64[1] + 0.35 * s24[1] + 0.25 * s128[1]) + 0.25 * (0.50 * sp64[1] + 0.30 * s24[1] + 0.20 * s128[1])
    tf_use = 0.75 * (0.40 * s64[2] + 0.35 * s24[2] + 0.25 * s128[2]) + 0.25 * (0.50 * sp64[2] + 0.30 * s24[2] + 0.20 * s128[2])
    leg_v = fresh_warm_zero_mean(fc(0.80 * meta_v + 0.50 * tv_use + 0.50 * dS3_v60_v, m_v), m_v, fr_v)
    leg_f = fresh_warm_zero_mean(fc(0.80 * meta_f + 0.50 * tf_use + 0.50 * dS3_v60_v, m_v), m_v, fr_v)
    leg_t = fresh_warm_zero_mean(fc(0.80 * meta_t + 0.50 * tt_use + 0.50 * dS3_v60_t, m_t), m_t, fr_t)

    md = SCRATCH / "outputs/blg_v060/models"
    blg_v = np.where(~A["has_v"], fc(0.5 * (np.load(md / "val_BLG24_LGB_QSM.npy") + np.load(md / "val_BLG24_CB_QSM.npy")).astype(np.float64), m_v), 0.0)
    blg_t = np.where(~A["has_t"], fc(0.5 * (np.load(md / "test_BLG24_LGB_QSM.npy") + np.load(md / "test_BLG24_CB_QSM.npy")).astype(np.float64), m_t), 0.0)

    hg_v = np.repeat(np.where(h_v == 0, 0.0, np.where(h_v <= 15, 0.30, 1.0)), m_v)
    hg_t = np.repeat(np.where(h_t == 0, 0.0, np.where(h_t <= 15, 0.30, 1.0)), m_t)

    cfgs = [
        ("A: 50wf+50wc + t5(.70)+m7(.35)+leg(.75) cp.07", 0.50, 0.50, 0.00, 0.35, 0.70, 0.75, 0.07),
        ("B: 40wf+40wc+20ls2 + t5(.70)+m7(.35)+leg(.75) cp.07", 0.40, 0.40, 0.20, 0.35, 0.70, 0.75, 0.07),
        ("C: 35wf+35wc+30ls2 + t5(.75)+m7(.35)+leg(.80) cp.07", 0.35, 0.35, 0.30, 0.35, 0.75, 0.80, 0.07),
        ("D: 30wf+30wc+40ls2 + t5(.75)+m7(.35)+leg(.85) cp.07", 0.30, 0.30, 0.40, 0.35, 0.75, 0.85, 0.07),
        ("E: 35wf+35wc+30ls2 + t5(.85)+m7(.45)+leg(.75) cp.07", 0.35, 0.35, 0.30, 0.45, 0.85, 0.75, 0.07),
        ("F: 35wf+35wc+30ls2 + t5(.75)+m7(.45)+leg(.80) cp.06", 0.35, 0.35, 0.30, 0.45, 0.75, 0.80, 0.06),
        ("G: 25wf+25wc+50ls2 + t5(.80)+m7(.40)+leg(.85) cp.06", 0.25, 0.25, 0.50, 0.40, 0.80, 0.85, 0.06),
        ("H: 30wf+30wc+40ls2 + t5(.85)+m7(.45)+leg(.80) cp.06", 0.30, 0.30, 0.40, 0.45, 0.85, 0.80, 0.06),
    ]
    for name, a_wf, a_wc, a_ls2, wm7, wt5, wleg, wcp in cfgs:
        a_v = fc(a_wf * wf_v + a_wc * wc_v + a_ls2 * ls2_v, m_v)
        a_f = fc(a_wf * wf_f + a_wc * wc_f + a_ls2 * ls2_f, m_v)
        a_t = fc(a_wf * wf_t + a_wc * wc_t + a_ls2 * ls2_t, m_t)
        nc_v = a_wf * wf_nc + a_wc * wc_nc + a_ls2 * ls2_nc
        cp_v = a_wf * wf_cp_v + a_wc * wc_cp_v + a_ls2 * ls2_cp_v
        cp_t = a_wf * wf_cp_t + a_wc * wc_cp_t + a_ls2 * ls2_cp_t
        s3v = wm7 * m7_v + wt5 * t5_v + wleg * leg_v
        s3f = wm7 * m7_f + wt5 * t5_f + wleg * leg_f
        s3t = wm7 * m7_t + wt5 * t5_t + wleg * leg_t
        sv = fc(a_v + hg_v * s3v + 0.08 * blg_v + wcp * cp_v, m_v)
        sf = fc(a_f + hg_v * s3f + 0.08 * blg_v + wcp * cp_v, m_v)
        st = fc(a_t + hg_t * s3t + 0.08 * blg_t + wcp * cp_t, m_t)
        nd_v = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"]
        nd_f = ndcg_by_group(y_v, sf, m_v, (None,))["ndcg"]
        qa = float(qsm_loss_np(sv, y_v, m_v, all_v))
        ql = float(qsm_loss_np(sv, y_v, m_v, late_v))
        qlf = float(qsm_loss_np(sf, y_v, m_v, late_v))
        wl = compute_unbiased_witnesses(sv, sf, nc_v + hg_v * s3v + 0.08 * blg_v, (1.0 + wcp) * cp_v, st, live_v, live_t, live_nocp_v, live_cp_v, y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        sp, t1 = per_feed_spearman_and_top1(st, live_t, m_t)
        print(
            f"{name:52s}\n"
            f"  ALL={nd_v.mean():.5f}({nd_v.mean()-nd_l.mean():+.5f}) LA={nd_v[late_v].mean():.5f}({nd_v[late_v].mean()-nd_l[late_v].mean():+.5f}) "
            f"FWD={nd_f[late_v].mean():.5f}({nd_f[late_v].mean()-nd_l[late_v].mean():+.5f}) "
            f"M<50={nd_v[short_v].mean()-nd_l[short_v].mean():+.5f} M>160={nd_v[long_v].mean()-nd_l[long_v].mean():+.5f} "
            f"H256={nd_v[h256_v].mean()-nd_l[h256_v].mean():+.5f} XC={nd_v[xcold_v].mean()-nd_l[xcold_v].mean():+.5f}\n"
            f"  Q={qa:.5f}({qa-q_l0:+.5f}) Ql={ql:.5f}({ql-ql_l0:+.5f}) Qlf={qlf:.5f}({qlf-ql_l0:+.5f}) "
            f"| par={wl['par']:.2f}% dfr={wl['dfr']:+.2f}% dcp={wl['dcp']:+.4f} pD3={wl['pD3']:+.5f} t1={t1:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
