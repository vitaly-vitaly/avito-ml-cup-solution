#!/usr/bin/env python3
"""25-second surgical ablation isolating WHY v080_m0_fp_solo beat v060 on QSM/Qlf/H15/posW
yet lost -0.00146 LA / -0.00261 ~FUT vs v060_S2 (`val_gen10_final_solo.npy`)!
Tests ONE pillar change at a time starting from exact v060_S2!
"""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import copy, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc
from tools.v070.build_v070_clean_stage2_anchors import cv_unified_s2_dual, feed_z, make_exact_fold42
from tools.v080.build_v080_stage2_anchors import align_cp_freshness, compute_unbiased_witnesses


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    fr_t = (np.load(NN / "test/st_ic.npy") == 0)
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0
    folds42 = make_exact_fold42(np.load(NN / "val/user_id.npy"), np.load(NN / "val/feed_id.npy"), 5)

    s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    s2_f = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo_fwd.npy").astype(np.float64)
    s2_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    wcp60_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    wcp60_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_panel.npy")[:, 19].astype(np.float64)
    ref_nocp_v = s2_v - wcp60_v

    def show(lbl, sv, sf, st, cpv=wcp60_v):
        w = compute_unbiased_witnesses(
            sv, sf, sv - cpv, cpv, st, s2_v, s2_t, ref_nocp_v, wcp60_v,
            y_v, m_v, m_t, h_v, late_v, A["has_v"], fr_v, cl, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"],
        )
        print(f"  {lbl:28s} | ALL={w['ALL']:.5f} ({w['dALL']:+.5f}) PUB={w['dPUB']:+.5f} LA={w['dLATE']:+.5f} FWD={w['dFWD']:+.5f} "
              f"M80={w['dM80']:+.5f} ~F={w['dNOFUT']:+.5f} XC={w['dXCOLD']:+.5f} | Q={w['Q']:.5f} Ql={w['Ql']:.5f} Qlf={w['Qlf']:.5f} | dcp={w['dcp']:+.3f} dfr={w['dfr']:+.2f}%", flush=True)

    print("=== SURGICAL ABLATION STARTING FROM EXACT v060_S2 (0.40780 val) ===")
    show("0. Exact v060_S2", s2_v, s2_f, s2_t)

    # Test 1: Swap ONLY CP on top of v060_S2 -> freshness-aligned (0.52*wcp0 + 0.24*v14 + 0.24*v17_al) vs wcp60!
    has_v_m, has_t_m = A["has_v"] > 0.5, A["has_t"] > 0.5
    wcp0_v, wcp0_t = ctx["wcp0"]; wcp0_sd = float(ctx["wcp0_sd"])
    v17_v = np.load(ASSETS / "cplg_v17_bp2_ens3/val_v17_bp2_ens3.npy").astype(np.float64)
    v17_t = np.load(ASSETS / "cplg_v17_bp2_ens3/test_v17_bp2_ens3.npy").astype(np.float64)
    v17_hv, v17_ht = align_cp_freshness(v17_v, v17_t, wcp60_v, wcp60_t, has_v_m, has_t_m, fr_v, fr_t, float(wcp60_v[has_v_m].std()))
    cp_blend_v = 0.75 * wcp60_v + 0.25 * v17_hv
    cp_blend_t = 0.75 * wcp60_t + 0.25 * v17_ht
    cp_blend_v, cp_blend_t = align_cp_freshness(cp_blend_v, cp_blend_t, wcp60_v, wcp60_t, has_v_m, has_t_m, fr_v, fr_t, float(wcp60_v[has_v_m].std()))
    show("1. v060_S2 + 25% v17_al CP", fc(s2_v - wcp60_v + cp_blend_v, m_v), fc(s2_f - wcp60_v + cp_blend_v, m_v), fc(s2_t - wcp60_t + cp_blend_t, m_t), cp_blend_v)

    # Test 2: Add ONLY pruned v080 FreshPack (+g16_v3_delta + hgran20 + crowd8) via QSM vs SumSM Ridge on v060_S2!
    fp_specs = [
        (FRESH / "val_emb_drift14.npy", FRESH / "test_emb_drift14.npy", [1, 2, 3, 4, 5, 6, 7, 10, 12]),
        (FRESH / "val_freshpack_v2_20.npy", FRESH / "test_freshpack_v2_20.npy", [8, 9, 10, 11, 13, 19]),
        (FRESH / "val_edrift_v3_10.npy", FRESH / "test_edrift_v3_10.npy", [2, 3, 4, 5, 6, 7]),
        (FRESH / "val_bdrift10.npy", FRESH / "test_bdrift10.npy", [0, 3, 5, 7]),
        (FRESH / "val_repost_sem20.npy", FRESH / "test_repost_sem20.npy", [5, 8, 13, 16, 17, 19]),
        (FRESH / "val_hist_taste16.npy", FRESH / "test_hist_taste16.npy", [0, 1, 2, 3, 9, 10, 14, 15]),
        (ASSETS / "hgran20_v1/val_hgran20.npy", ASSETS / "hgran20_v1/test_hgran20.npy", [0, 1, 3, 6, 8, 11, 15, 19]),
        (ASSETS / "crowd_f15_v1/val_crowd8.npy", ASSETS / "crowd_f15_v1/test_crowd8.npy", [0, 1, 2, 3, 6]),
    ]
    g16_dv = np.clip(np.load(ASSETS / "g16_v3_clean/val_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/val_g16.npy").astype(np.float32), -5.0, 5.0)
    g16_dt = np.clip(np.load(ASSETS / "g16_v3_clean/test_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/test_g16.npy").astype(np.float32), -5.0, 5.0)
    rs_v = np.load(FRESH / "val_repost_sem20.npy"); rs_t = np.load(FRESH / "test_repost_sem20.npy")
    Fv = np.hstack([feed_z(g16_dv, m_v), feed_z((rs_v[:, 13] - rs_v[:, 8])[:, None], m_v)] + [feed_z(np.load(vp)[:, c], m_v) for vp, _, c in fp_specs]).astype(np.float32)
    Ft = np.hstack([feed_z(g16_dt, m_t), feed_z((rs_t[:, 13] - rs_t[:, 8])[:, None], m_t)] + [feed_z(np.load(tp)[:, c], m_t) for _, tp, c in fp_specs]).astype(np.float32)
    neg_p = -3.0 * A["neg_v"].astype(np.float64)

    for obj, regs in [("qsm", (45000.0, 80000.0)), ("sum_sm", (65000.0, 110000.0))]:
        do, df, dt = cv_unified_s2_dual(s2_v + neg_p, s2_f + neg_p, Fv, Ft, y_v, m_v, folds42, hit_feed, early_v, regs=regs, obj=obj)
        dt = fc(dt, m_t)
        show(f"2. v060_S2 + FP({Fv.shape[1]}f) {obj}", fc(s2_v + do, m_v), fc(s2_f + df, m_v), fc(s2_t + dt, m_t))

    # Test 3: Blend v060_S2 + v080_m0_fp_solo (50/50 and 70/30)!
    m0_v = np.load(OUT80 / "stage2_anchors/val_v080_m0_fp_solo.npy").astype(np.float64)
    m0_f = np.load(OUT80 / "stage2_anchors/val_v080_m0_fp_solo_fwd.npy").astype(np.float64)
    m0_t = np.load(OUT80 / "stage2_anchors/test_v080_m0_fp_solo.npy").astype(np.float64)
    for w0 in (0.30, 0.50):
        show(f"3. {int(100*(1-w0))}v60S2 + {int(100*w0)}m0_fp", fc((1-w0)*s2_v + w0*m0_v, m_v), fc((1-w0)*s2_f + w0*m0_f, m_v), fc((1-w0)*s2_t + w0*m0_t, m_t))

    print(f"[DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
