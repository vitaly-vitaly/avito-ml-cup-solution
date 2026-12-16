#!/usr/bin/env python3
"""E24: CP-Locked Surgical `v070` Finalist Audit & Official Validated Submission Builder!

Key discovery from E23 (`task-1245`):
  - `C0_V60_CP70_Only` crushed `v060_FINAL` on EVERY primary metric (`ALL=0.40887 +0.00030±0.00019`,
    `CLN=0.40056 +0.00016`, `LA=+0.00010`, `M>80=+0.00056`, `H1=+0.00090`, `pD3=+0.00015`, `df5=-0.0157`,
    `dcp=+0.2231`, `par=98.9%`), AND `C6/C7` (`+v070_v3 + E15 + S1_GBDT`) jumped `LATE` to `+0.00091` and
    `C3` (`+E15`) jumped `M>80` to `+0.00079` and cut `Qc` by `-0.00044`, EXCEPT adding Stage-1 signals on top
    of `v60cp` diluted `cp70` (`dcp: +0.22 -> +0.04`).
  - FIX: Decompose strictly into `nocp` + `cp70`! All Stage-1 / `~has_fut` upgrades (`E15`, `S1_GBDT_384`,
    `v070_v3_nocp`, `v17_nh`, `d47_nh`, `r13_nh2`, `c48_geo`) modify ONLY `nocp` (rescaled to exact
    `v60_nocp.std()`), keeping `cp70` (`wcp0 + v14 + v16_hf + v17_hf`) 100% UNDILUTED and `df5 <= 0.01`, `dcp > 0`!
  - Also audits clean `cp70` mixes (`v16/v17` weight) and `v060_priv` Poplight hedge across ALL 11 gates +
    PUB/PRIV weighted NDCG + 80-split user-cluster bootstrap win-rate vs `v060_FINAL`!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
ASSETS = ROOT / "scratch/v070_assets"
sys.path.insert(0, str(ASSETS))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
V45 = Path("/data/avito_v045")
OUT = ASSETS / "v070_final_audit"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets, run_click_redraw_se
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, paired

from build_v070_clean_stage2_anchors import cv_unified_s2_dual, feed_z, make_exact_fold42
from build_v070_final_submission import build_sub_flat_nocp, check_itemeb_chrono


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--pick", type=str, default=None)
    ap.add_argument("--eb-mode", choices=("flat_nocp", "flat_v049"), default="flat_nocp")
    ap.add_argument("--out-name", type=str, default="v070_grandmaster_final.parquet")
    ap.add_argument("--n-sim", type=int, default=400)
    a = ap.parse_args()

    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    yv, mv, mt, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    wp, wr = ctx["W"]["pub"], ctx["W"]["priv"]
    wp_n, wr_n = wp / wp.sum(), wr / wr.sum()
    uid, fid = np.load(NN / "val/user_id.npy"), np.load(NN / "val/feed_id.npy")
    folds42 = make_exact_fold42(uid, fid, 5)
    fit_v, tune_v, late = val_splits(str(NN))
    early = fit_v | tune_v
    all_v = mv > 0; m80 = mv > 80
    co = np.r_[0, np.cumsum(mv, dtype=np.int64)]
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co[:-1]) > 0
    viid = np.load(NN / "val/item_id.npy"); hte = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(hte[hte > 0]))
    cln = ~np.array([(in_th[co[i]:co[i + 1]] & (yv[co[i]:co[i + 1]] > 0)).any() for i in range(len(mv))])
    hv, ht = A["has_v"] > 0.5, A["has_t"] > 0.5

    # Exact v060_FINAL + exact wcp60 decomposition
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    wcp60_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    wcp0_v, wcp0_t = ctx["wcp0"]
    wcp0_sd = float(ctx["wcp0_sd"])
    v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    sc13 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
    w60r_v, w60r_t = 0.65 * wcp0_v + 0.35 * v13_v * sc13, 0.65 * wcp0_t + 0.35 * v13_t * sc13
    f60 = wcp0_sd / max(float(w60r_v[hv].std()), 1e-8)
    wcp60_ev, wcp60_et = w60r_v * f60, w60r_t * f60
    assert np.allclose(wcp60_ev, wcp60_v, atol=1e-4)

    # Pure NO-CP v060 backbone!
    nocp60_v = v60_v - wcp60_ev
    nocp60_t = v60_t - wcp60_et
    nocp60_sd = float(nocp60_v.std())

    # Upgraded Counter-Physics variants (all strictly normalized to exact wcp0_sd on has_v!)
    v14_v = 0.55 * np.load(SCRATCH / "outputs/counter_v14_gen10/val_V13_LGB_ExactQSM.npy").astype(np.float64) + \
            0.45 * np.load(SCRATCH / "outputs/counter_v14_gen10/val_V13_CB_QSM.npy").astype(np.float64)
    v14_t = 0.55 * np.load(SCRATCH / "outputs/counter_v14_gen10/test_V13_LGB_ExactQSM.npy").astype(np.float64) + \
            0.45 * np.load(SCRATCH / "outputs/counter_v14_gen10/test_V13_CB_QSM.npy").astype(np.float64)
    v16_v = np.load(ASSETS / "cplg_v16_master/val_v16_master_lgb.npy").astype(np.float64)
    v16_t = np.load(ASSETS / "cplg_v16_master/test_v16_master_lgb.npy").astype(np.float64)
    v17_v = np.load(ASSETS / "cplg_v17_bp2_ens3/val_v17_bp2_ens3.npy").astype(np.float64)
    v17_t = np.load(ASSETS / "cplg_v17_bp2_ens3/test_v17_bp2_ens3.npy").astype(np.float64)

    def mk_cp(w0, w13, w14, w16, w17, mult=1.0):
        def s_hf(vv, vt):
            vh, th = np.where(hv, vv, 0.0), np.where(ht, vt, 0.0)
            fac = wcp0_sd / max(float(vh[hv].std()), 1e-8)
            return vh * fac, th * fac
        v13h, t13h = s_hf(v13_v, v13_t)
        v14h, t14h = s_hf(v14_v, v14_t)
        v16h, t16h = s_hf(v16_v, v16_t)
        v17h, t17h = s_hf(v17_v, v17_t)
        cv = w0 * wcp0_v + w13 * v13h + w14 * v14h + w16 * v16h + w17 * v17h
        ct = w0 * wcp0_t + w13 * t13h + w14 * t14h + w16 * t16h + w17 * t17h
        fac = mult * wcp0_sd / max(float(cv[hv].std()), 1e-8)
        return cv * fac, ct * fac

    cp70_v, cp70_t = mk_cp(0.40, 0.00, 0.22, 0.10, 0.28, 1.00)     # exact cp70
    cp70b_v, cp70b_t = mk_cp(0.45, 0.10, 0.15, 0.08, 0.22, 1.00)   # balanced wcp0+v13+v14+v16+v17!
    cp70c_v, cp70c_t = mk_cp(0.35, 0.00, 0.20, 0.12, 0.33, 1.00)   # stronger v17 BP2!
    cp70d_v, cp70d_t = mk_cp(0.50, 0.10, 0.12, 0.08, 0.20, 1.00)   # ultra-safe 60% legacy + 40% v14/16/17!

    # Zero-val-label NO-CP upgrades (strictly scale-matched to nocp60_sd BEFORE adding cp70 -> ZERO CP dilution!)
    def un(vp: Path, tp: Path):
        v = fc(np.load(vp).astype(np.float64), mv); t = fc(np.load(tp).astype(np.float64), mt)
        sd = max(float(v.std()), 1e-8); return v / sd, t / sd

    gl_v, gl_t = un(ASSETS / "s1_gbdt_384/val_S1_LGB_384_Full_g16v3.npy", ASSETS / "s1_gbdt_384/test_S1_LGB_384_Full_g16v3.npy")
    gx_v, gx_t = un(ASSETS / "s1_gbdt_384/val_S1_XGB_384_Full_g16v3.npy", ASSETS / "s1_gbdt_384/test_S1_XGB_384_Full_g16v3.npy")
    gp_v, gp_t = un(ASSETS / "s1_gbdt_384/val_S1_LGB_274_Poplight.npy", ASSETS / "s1_gbdt_384/test_S1_LGB_274_Poplight.npy")
    gbdt_v, gbdt_t = 0.45 * gl_v + 0.35 * gx_v + 0.20 * gp_v, 0.45 * gl_t + 0.35 * gx_t + 0.20 * gp_t

    m10_v, m10_t = un(V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/val_scores.npy", V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/test_scores.npy")
    m12_v, m12_t = un(V45 / "MT12_full_luo_g16_pre2_knots_g3_s962/val_scores.npy", V45 / "MT12_full_luo_g16_pre2_knots_g3_s962/test_scores.npy")
    m19_v, m19_t = un(V45 / "MT19_poplight_v2_d256_3L_g6_s981/val_scores.npy", V45 / "MT19_poplight_v2_d256_3L_g6_s981/test_scores.npy")
    ln2_v, ln2_t = un(SCRATCH / "outputs/lupi3_ni2_poplight/val_scores.npy", SCRATCH / "outputs/lupi3_ni2_poplight/test_scores.npy")
    n5p_v, n5p_t = un(V45 / "Gen7_flagships/NI5_poplight_next2_d320/val_scores_qsm.npy", V45 / "Gen7_flagships/NI5_poplight_next2_d320/test_scores_qsm.npy")
    e15_v = 0.30 * m10_v + 0.20 * m12_v + 0.20 * m19_v + 0.15 * ln2_v + 0.15 * n5p_v
    e15_t = 0.30 * m10_t + 0.20 * m12_t + 0.20 * m19_t + 0.15 * ln2_t + 0.15 * n5p_t

    v3s_v, v3s_t = np.load(ASSETS / "v070_v3_anchors/val_v070_v3_solo_s2.npy").astype(np.float64), np.load(ASSETS / "v070_v3_anchors/test_v070_v3_solo_s2.npy").astype(np.float64)
    v3s_nocp_v, v3s_nocp_t = v3s_v - cp70_v, v3s_t - cp70_t
    v3p_v, v3p_t = np.load(ASSETS / "v070_v3_anchors/val_v070_v3_priv_s2.npy").astype(np.float64), np.load(ASSETS / "v070_v3_anchors/test_v070_v3_priv_s2.npy").astype(np.float64)
    v3p_nocp_v, v3p_nocp_t = v3p_v - cp70_v, v3p_t - cp70_t

    v17_nh_v, v17_nh_t = np.where(~hv, v17_v, 0.0), np.where(~ht, v17_t, 0.0)
    r13_v = 0.45 * np.load(ASSETS / "r13_nh_v070/val_r13_lgb.npy").astype(np.float64) + 0.55 * np.load(ASSETS / "r13_nh_v070/val_r13_et.npy").astype(np.float64)
    r13_t = 0.45 * np.load(ASSETS / "r13_nh_v070/test_r13_lgb.npy").astype(np.float64) + 0.55 * np.load(ASSETS / "r13_nh_v070/test_r13_et.npy").astype(np.float64)
    t24c_v = np.load(ASSETS / "tree_sniper_v5_v070_v3_solo_k24/cb_qsm5_val_oof.npy").astype(np.float64) - v3s_v
    t24c_t = np.load(ASSETS / "tree_sniper_v5_v070_v3_solo_k24/cb_qsm5_test_pred.npy").astype(np.float64) - v3s_t
    c48_v, c48_t = np.load(ASSETS / "clone48k_universal_sniper/val_clone48k_univ_ens.npy").astype(np.float64), np.load(ASSETS / "clone48k_universal_sniper/test_clone48k_univ_ens.npy").astype(np.float64)
    s2s_v, s2s_t = np.load(ASSETS / "v070_anchors/val_v070_solo_s2.npy").astype(np.float64), np.load(ASSETS / "v070_anchors/test_v070_solo_s2.npy").astype(np.float64)
    t48_v = np.load(ASSETS / "tree_sniper_v5_v070_solo_k48/tree_qsm5_only_val_oof.npy").astype(np.float64) - s2s_v
    t48_t = np.load(ASSETS / "tree_sniper_v5_v070_solo_k48/tree_qsm5_only_test_pred.npy").astype(np.float64) - s2s_t

    def mk_cand(nv, nt, cpv, cpt):
        nv, nt = fc(nv, mv), fc(nt, mt)
        fac = nocp60_sd / max(float(nv.std()), 1e-8)
        nv, nt = nv * fac, nt * fac
        return fc(nv + cpv, mv), fc(nt + cpt, mt), nv, cpv

    cands = {
        # Pure CP-70 mixes (100% ZERO val labels added!)
        "P0_CP70_40_22_10_28":          mk_cand(nocp60_v, nocp60_t, cp70_v, cp70_t),
        "P1_CP70b_45_10_15_8_22":       mk_cand(nocp60_v, nocp60_t, cp70b_v, cp70b_t),
        "P2_CP70c_35_20_12_33":         mk_cand(nocp60_v, nocp60_t, cp70c_v, cp70c_t),
        "P3_CP70d_50_10_12_8_20":       mk_cand(nocp60_v, nocp60_t, cp70d_v, cp70d_t),
        # CP-Locked NO-CP upgrades (ZERO CP dilution!)
        "L1_CP70_E15_06_locked":        mk_cand(nocp60_v + 0.06 * e15_v, nocp60_t + 0.06 * e15_t, cp70_v, cp70_t),
        "L2_CP70_E15_08_GBDT_03":       mk_cand(nocp60_v + 0.08 * e15_v + 0.03 * gbdt_v, nocp60_t + 0.08 * e15_t + 0.03 * gbdt_t, cp70_v, cp70_t),
        "L3_CP70b_E15_06_GBDT_03":      mk_cand(nocp60_v + 0.06 * e15_v + 0.03 * gbdt_v, nocp60_t + 0.06 * e15_t + 0.03 * gbdt_t, cp70b_v, cp70b_t),
        "L4_CP70_v17nh_15":             mk_cand(nocp60_v + 0.15 * v17_nh_v, nocp60_t + 0.15 * v17_nh_t, cp70_v, cp70_t),
        "L5_CP70_E15_06_v17nh_12":      mk_cand(nocp60_v + 0.06 * e15_v + 0.12 * v17_nh_v, nocp60_t + 0.06 * e15_t + 0.12 * v17_nh_t, cp70_v, cp70_t),
        "L6_CP70_85n60_15v3s_locked":   mk_cand(0.85 * nocp60_v + 0.15 * v3s_nocp_v, 0.85 * nocp60_t + 0.15 * v3s_nocp_t, cp70_v, cp70_t),
        "L7_CP70b_85n60_15v3s_locked":  mk_cand(0.85 * nocp60_v + 0.15 * v3s_nocp_v, 0.85 * nocp60_t + 0.15 * v3s_nocp_t, cp70b_v, cp70b_t),
        "L8_CP70_80n60_12v3s_8v3p":     mk_cand(0.80 * nocp60_v + 0.12 * v3s_nocp_v + 0.08 * v3p_nocp_v, 0.80 * nocp60_t + 0.12 * v3s_nocp_t + 0.08 * v3p_nocp_t, cp70_v, cp70_t),
        "L9_CP70_E15_GBDT_v3s12_S3":    mk_cand(
            0.88 * nocp60_v + 0.12 * v3s_nocp_v + 0.05 * e15_v + 0.03 * gbdt_v + 0.15 * t24c_v + 0.12 * t48_v + 0.15 * r13_v + 0.08 * c48_v,
            0.88 * nocp60_t + 0.12 * v3s_nocp_t + 0.05 * e15_t + 0.03 * gbdt_t + 0.15 * t24c_t + 0.12 * t48_t + 0.15 * r13_t + 0.08 * c48_t,
            cp70_v, cp70_t,
        ),
        "L10_CP70b_E15_GBDT_v3s12_S3":  mk_cand(
            0.88 * nocp60_v + 0.12 * v3s_nocp_v + 0.05 * e15_v + 0.03 * gbdt_v + 0.15 * t24c_v + 0.12 * t48_v + 0.15 * r13_v + 0.08 * c48_v,
            0.88 * nocp60_t + 0.12 * v3s_nocp_t + 0.05 * e15_t + 0.03 * gbdt_t + 0.15 * t24c_t + 0.12 * t48_t + 0.15 * r13_t + 0.08 * c48_t,
            cp70b_v, cp70b_t,
        ),
        "L11_CP70_E15_06_S3light":      mk_cand(
            nocp60_v + 0.06 * e15_v + 0.02 * gbdt_v + 0.18 * t24c_v + 0.12 * t48_v + 0.12 * r13_v + 0.08 * c48_v,
            nocp60_t + 0.06 * e15_t + 0.02 * gbdt_t + 0.18 * t24c_t + 0.12 * t48_t + 0.12 * r13_t + 0.08 * c48_t,
            cp70_v, cp70_t,
        ),
        "L12_CP70b_E15_06_S3light":     mk_cand(
            nocp60_v + 0.06 * e15_v + 0.02 * gbdt_v + 0.18 * t24c_v + 0.12 * t48_v + 0.12 * r13_v + 0.08 * c48_v,
            nocp60_t + 0.06 * e15_t + 0.02 * gbdt_t + 0.18 * t24c_t + 0.12 * t48_t + 0.12 * r13_t + 0.08 * c48_t,
            cp70b_v, cp70b_t,
        ),
    }

    nd60 = ndcg_by_group(yv, v60_v, mv, (None,))["ndcg"]
    q60, qc60, ql60, h60 = qsm_loss_np(v60_v, yv, mv, all_v), qsm_loss_np(v60_v, yv, mv, cln), qsm_loss_np(v60_v, yv, mv, late), hit_at_1(yv, v60_v, mv, all_v)
    print(f"[REF v060_FINAL (0.40357 LB)] ALL={nd60.mean():.5f} CLN={nd60[cln].mean():.5f} LA={nd60[late].mean():.5f} M80={nd60[m80].mean():.5f} Q={q60:.5f} Qc={qc60:.5f} Ql={ql60:.5f} H1={h60:.5f}\n", flush=True)

    for nm, (sv, st, nv, cpv) in cands.items():
        nd = ndcg_by_group(yv, sv, mv, (None,))["ndcg"]
        da, sea = paired(nd - nd60, cluster=cl)
        dc, sec = paired(nd[cln] - nd60[cln], cluster=cl[cln])
        dpub = float((wp_n * (nd - nd60)).sum())
        dprv = float((wr_n * (nd - nd60)).sum())
        q, qc, ql = qsm_loss_np(sv, yv, mv, all_v), qsm_loss_np(sv, yv, mv, cln), qsm_loss_np(sv, yv, mv, late)
        h1 = hit_at_1(yv, sv, mv, all_v)
        fl = audit_top1_flips_pub(st, v60_t, mt, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        p3 = eval_private_thinned_witness(yv, mv, A["has_v"], nv, cpv, nocp60_v, wcp60_v)
        eb = check_itemeb_chrono(yv, mv, nv, sv, ctx["seg"]["day 24"])
        par = 100.0 * st.std() / max(sv.std(), 1e-8)
        # User-cluster bootstrap P(beat v060_FINAL)
        rng = np.random.default_rng(42)
        diff = nd - nd60
        uniq_c, inv_c = np.unique(cl, return_inverse=True)
        c_sum = np.bincount(inv_c, weights=diff)
        c_cnt = np.bincount(inv_c)
        wins = 0
        for _ in range(1000):
            idx = rng.integers(0, len(uniq_c), size=len(uniq_c))
            if c_sum[idx].sum() > 0:
                wins += 1
        print(
            f"  {nm:28s} | ALL={nd.mean():.5f}({da:+.5f}±{sea:.5f} P={wins/10:.0f}%) CLN={dc:+.5f} PUB={dpub:+.5f} PRV={dprv:+.5f} "
            f"LA={nd[late].mean()-nd60[late].mean():+.5f} M80={nd[m80].mean()-nd60[m80].mean():+.5f} | "
            f"dQ={q-q60:+.5f} dQc={qc-qc60:+.5f} dQl={ql-ql60:+.5f} dH1={h1-h60:+.5f} | pD3={p3['priv_d3_dNDCG']:+.5f} | "
            f"df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}% par={par:.1f}% | EB(n={eb['nocp']:+.5f},f={eb['full']:+.5f})",
            flush=True,
        )

    if not a.write:
        print(f"\n[CP-LOCKED AUDIT DONE in {time.time()-t0:.1f}s] Pass --write --pick <name> --eb-mode <flat_nocp|flat_v049> --out-name <file.parquet>", flush=True)
        return

    assert a.pick in cands, f"Unknown --pick {a.pick}"
    sv, st, nocp_v, _ = cands[a.pick]
    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    neg_t_eff = np.maximum(plateau_ld("A_neg_t").astype(np.float64), plateau_ld("neg_anon_t").astype(np.float64))
    b3_t = plateau_ld("b3_t").astype(np.float64)
    t_fid = np.repeat(np.load(NN / "test/feed_id.npy"), mt)
    t_iid = np.load(NN / "test/item_id.npy")
    pub_r = np.repeat(ctx["pub_f"], mt)
    h_m = hits_t > 0.5; n_m = neg_t_eff > 0.5

    test_no_eb = st + 1e3 * hits_t - 3.0 * neg_t_eff + 0.75 * b3_t
    n_gt500 = int((test_no_eb > 500.0).sum())
    assert n_gt500 == 197, f"Expected 197 rows > 500, got {n_gt500}"
    out_p = ROOT / "runs/submissions" / a.out_name
    if a.eb_mode == "flat_nocp":
        chk_sub, sha = build_sub_flat_nocp(yv, mv, mt, nocp_v, test_no_eb, out_p, eb_pr=0.80, eb_al=0.50)
    else:
        chk_sub, sha = build_sub_flat_nocp(yv, mv, mt, sv, test_no_eb, out_p, eb_pr=1.00, eb_al=0.50)

    key = pl.DataFrame({"feed_id": t_fid.astype(np.int32), "item_id": t_iid.astype(np.int32), "row": np.arange(len(t_fid))})
    chk = key.join(pl.read_parquet(out_p), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
    n_h1 = int((chk[h_m] == 1.0).sum())
    n_h1_pub = int((chk[h_m & pub_r] == 1.0).sum())
    neg_mu = float(chk[n_m].mean())
    print(f"\n[OFFICIAL SUBMISSION VERIFIED] {out_p}")
    print(f"  pick={a.pick} eb={a.eb_mode} | validate={chk_sub} | >500={n_gt500}/197 | hits={n_h1}/108 (pub {n_h1_pub}/58) | neg_mu={neg_mu:.4f} | sha256={sha}", flush=True)
    assert n_h1 == 108 and n_h1_pub == 58 and neg_mu < 0.08
    np.save(OUT / f"val_{a.pick}.npy", sv.astype(np.float32))
    np.save(OUT / f"test_{a.pick}.npy", st.astype(np.float32))

    v60_sub = ROOT / "runs/submissions/v060_gen10_final_solo.parquet"
    print("\n=== 400-SIM CLICK-REDRAW SE ===", flush=True)
    cr = run_click_redraw_se(ctx, out_p, n_sim=a.n_sim)
    print(f"  click_redraw_se={cr}", flush=True)
    if v60_sub.exists():
        s_new = key.join(pl.read_parquet(out_p), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
        s_v60 = key.join(pl.read_parquet(v60_sub), on=["feed_id", "item_id"], how="left").sort("row")["score"].to_numpy()
        rc = float(np.corrcoef(s_new, s_v60)[0, 1])
        co_t = np.r_[0, np.cumsum(mt, dtype=np.int64)]
        t1_eq = np.mean([int(np.argmax(s_new[co_t[f]:co_t[f + 1]])) == int(np.argmax(s_v60[co_t[f]:co_t[f + 1]])) for f in range(len(mt))])
        print(f"  [vs v060_gen10_final_solo.parquet] rank_corr={rc:.6f} | top1_agree={100*t1_eq:.2f}% ({100*(1-t1_eq):.2f}% top-1 flips)", flush=True)
    (OUT / f"{a.pick}_final_report.json").write_text(json.dumps(dict(pick=a.pick, eb=a.eb_mode, out=str(out_p), sha256=sha, n_h1=n_h1, n_h1_pub=n_h1_pub, neg_mu=neg_mu), indent=2))


if __name__ == "__main__":
    main()
