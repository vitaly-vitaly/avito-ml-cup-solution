#!/usr/bin/env python3
"""E23: Surgical 11-Gate Audit & Official Submission Generator for `v070` Grandmaster Candidates!

Combines ONLY verified, zero-`df5`-inflation, `dcp`-positive `v070` breakthroughs cleanly on top of our
upgraded `v60_cp70` (`+0.00030 ALL / +0.00056 M>80 / +0.00090 H1`) + `v070_v3` clean anchors:
  1. `cp70` (`0.40*wcp0 + 0.22*v14 + 0.10*v16_hf + 0.28*v17_hf` Pass-2 Cavity BP + `crowd8` + `lgv3`)
  2. `d47_new_v070_S2` (strictly unified `fold42` `~hit_feed` dual-reg `sum_sm` Ridge ONLY on the 47 BRAND-NEW
     `v070` features: `g16_v3_delta(17) + crowd8(7) + lgv3(14) + hgran20(8) + v16_nh + v17_nh`, with strict `FWD` gate!)
  3. `S1_GBDT_384` (100% pure non-neural `S1_LGB_384_Full + S1_XGB_384_Full + S1_LGB_274_Poplight`, zero val labels!)
  4. `E15` Clean Neural Flagships (`MT10_pop + MT12_tr + MT19_pop + LUPI3_NI2_pop + NI5_pop`, zero val labels!)
  5. Clean Zero-`orig_FT` `v070_v3_solo` + `v070_v3_priv` (`46%` Poplight!) + conservative multi-scale `Tree Sniper v5.5`
     (`tv3_24_cb`, `t48_qsm`, `t24_qsm`, `t128_cb`) + `CLONE-48K Pure-Geo` (`par=99.9%`, zero val labels!) + `R13_NH2`!
  6. Supports `--write --pick <name> --eb-mode <flat_nocp|flat_v049> --out-name <file.parquet> --n-sim 400`
     with full hard override assertions (`197 > 500`, `108/108` hits, `58/58` pub hits, `neg < 0.08`),
     official `validate_submission`, SHA256, rank correlation/top-1 flips vs `v060_FINAL`, and 400-sim Click-Redraw SE!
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

    # Exact v060_FINAL (0.4035723 LB) + exact wcp60 -> cp70 upgrade
    v60_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    v60_t = np.load(SCRATCH / "clean_anchors/test_v060_solo_final.npy").astype(np.float64)
    wcp60_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    wcp0_v, wcp0_t = ctx["wcp0"]
    v13_v = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    v13_t = np.load(SCRATCH / "outputs/counter_v13_v060/test_V13_CAVITY_BP2_ENS5.npy").astype(np.float64)
    sc13 = float(wcp0_v[hv].std()) / max(float(v13_v[hv].std()), 1e-8)
    w60r_v, w60r_t = 0.65 * wcp0_v + 0.35 * v13_v * sc13, 0.65 * wcp0_t + 0.35 * v13_t * sc13
    f60 = float(ctx["wcp0_sd"]) / max(float(w60r_v[hv].std()), 1e-8)
    wcp60_ev, wcp60_et = w60r_v * f60, w60r_t * f60
    assert np.allclose(wcp60_ev, wcp60_v, atol=1e-4)

    cp70_v = np.load(ASSETS / "v070_anchors/val_v070_cp.npy").astype(np.float64)
    cp70_t = np.load(ASSETS / "v070_anchors/test_v070_cp.npy").astype(np.float64)
    v60cp_v = fc(v60_v - wcp60_ev + cp70_v, mv)
    v60cp_t = fc(v60_t - wcp60_et + cp70_t, mt)

    # 1. Fit ONLY the 47 BRAND-NEW v070 zero-lag features directly on top of v60cp via unified fold42 sum_sm Ridge!
    v16_v, v16_t = np.load(ASSETS / "cplg_v16_master/val_v16_master_lgb.npy").astype(np.float32), np.load(ASSETS / "cplg_v16_master/test_v16_master_lgb.npy").astype(np.float32)
    v17_v, v17_t = np.load(ASSETS / "cplg_v17_bp2_ens3/val_v17_bp2_ens3.npy").astype(np.float32), np.load(ASSETS / "cplg_v17_bp2_ens3/test_v17_bp2_ens3.npy").astype(np.float32)
    g16_dv = np.clip(np.load(ASSETS / "g16_v3_clean/val_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/val_g16.npy").astype(np.float32), -5, 5)
    g16_dt = np.clip(np.load(ASSETS / "g16_v3_clean/test_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/test_g16.npy").astype(np.float32), -5, 5)
    xp_dv = np.clip(np.load(ASSETS / "g16_v3_clean/val_xp_imp_c50_ref.npy").astype(np.float32) - np.load("/data/avito_v049_cpu/hfeat/val/xp_imp_c50.npy").astype(np.float32), -5, 5)[:, None]
    xp_dt = np.clip(np.load(ASSETS / "g16_v3_clean/test_xp_imp_c50_ref.npy").astype(np.float32) - np.load("/data/avito_v049_cpu/hfeat/test/xp_imp_c50.npy").astype(np.float32), -5, 5)[:, None]
    c8_v, c8_t = np.load(ASSETS / "crowd_f15_v1/val_crowd8.npy").astype(np.float32)[:, :7], np.load(ASSETS / "crowd_f15_v1/test_crowd8.npy").astype(np.float32)[:, :7]
    lg_cols = [1, 2, 3, 5, 6, 12, 13, 21, 22, 23, 25, 26, 42, 43]
    lg_v, lg_t = np.load(ASSETS / "transgraph_v1/val_lgv3_48.npy").astype(np.float32)[:, lg_cols], np.load(ASSETS / "transgraph_v1/test_lgv3_48.npy").astype(np.float32)[:, lg_cols]
    hg_cols = [0, 1, 3, 6, 8, 11, 15, 19]
    hg_v, hg_t = np.load(ASSETS / "hgran20_v1/val_hgran20.npy").astype(np.float32)[:, hg_cols], np.load(ASSETS / "hgran20_v1/test_hgran20.npy").astype(np.float32)[:, hg_cols]
    X47_v = feed_z(np.hstack([g16_dv, xp_dv, np.where(~hv, v16_v, 0)[:, None], np.where(~hv, v17_v, 0)[:, None], c8_v, lg_v, hg_v]), mv)
    X47_t = feed_z(np.hstack([g16_dt, xp_dt, np.where(~ht, v16_t, 0)[:, None], np.where(~ht, v17_t, 0)[:, None], c8_t, lg_t, hg_t]), mt)
    neg_pen = -3.0 * A["neg_v"].astype(np.float64)
    d47_o, d47_f, d47_t = cv_unified_s2_dual(v60cp_v + neg_pen, v60cp_v + neg_pen, X47_v, X47_t, yv, mv, folds42, hit_feed, early, regs=(45000.0, 80000.0), obj="sum_sm")
    d47_t = fc(d47_t, mt)

    # 2. Pure Zero-Val-Label S1_GBDT_384 + E15 Clean Neural Flagships + v070_v3 Anchors + Clean Stage-3 Deltas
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
    v3p_v, v3p_t = np.load(ASSETS / "v070_v3_anchors/val_v070_v3_priv_s2.npy").astype(np.float64), np.load(ASSETS / "v070_v3_anchors/test_v070_v3_priv_s2.npy").astype(np.float64)
    s2s_v, s2s_t = np.load(ASSETS / "v070_anchors/val_v070_solo_s2.npy").astype(np.float64), np.load(ASSETS / "v070_anchors/test_v070_solo_s2.npy").astype(np.float64)
    t24c_v = np.load(ASSETS / "tree_sniper_v5_v070_v3_solo_k24/cb_qsm5_val_oof.npy").astype(np.float64) - v3s_v
    t24c_t = np.load(ASSETS / "tree_sniper_v5_v070_v3_solo_k24/cb_qsm5_test_pred.npy").astype(np.float64) - v3s_t
    t24s_v = np.load(ASSETS / "tree_sniper_v5_v070_solo_k24/tree_qsm5_only_val_oof.npy").astype(np.float64) - s2s_v
    t24s_t = np.load(ASSETS / "tree_sniper_v5_v070_solo_k24/tree_qsm5_only_test_pred.npy").astype(np.float64) - s2s_t
    t48_v = np.load(ASSETS / "tree_sniper_v5_v070_solo_k48/tree_qsm5_only_val_oof.npy").astype(np.float64) - s2s_v
    t48_t = np.load(ASSETS / "tree_sniper_v5_v070_solo_k48/tree_qsm5_only_test_pred.npy").astype(np.float64) - s2s_t
    t128c_v = np.load(ASSETS / "tree_sniper_v5_v070_solo_k128/cb_qsm5_val_oof.npy").astype(np.float64) - s2s_v
    t128c_t = np.load(ASSETS / "tree_sniper_v5_v070_solo_k128/cb_qsm5_test_pred.npy").astype(np.float64) - s2s_t
    c48_v, c48_t = np.load(ASSETS / "clone48k_universal_sniper/val_clone48k_univ_ens.npy").astype(np.float64), np.load(ASSETS / "clone48k_universal_sniper/test_clone48k_univ_ens.npy").astype(np.float64)
    r13_v = 0.45 * np.load(ASSETS / "r13_nh_v070/val_r13_lgb.npy").astype(np.float64) + 0.55 * np.load(ASSETS / "r13_nh_v070/val_r13_et.npy").astype(np.float64)
    r13_t = 0.45 * np.load(ASSETS / "r13_nh_v070/test_r13_lgb.npy").astype(np.float64) + 0.55 * np.load(ASSETS / "r13_nh_v070/test_r13_et.npy").astype(np.float64)
    mlp_v, mlp_t = np.load(ASSETS / "neural_mlp_v070_v070_solo_k128/val_mlp_ens_delta.npy").astype(np.float64), np.load(ASSETS / "neural_mlp_v070_v070_solo_k128/test_mlp_ens_delta.npy").astype(np.float64)
    # Also check v060_priv_final (for Private-Shield balance!)
    v60p_v = np.load(SCRATCH / "clean_anchors/val_v060_priv_final.npy").astype(np.float64) if (SCRATCH / "clean_anchors/val_v060_priv_final.npy").exists() else v60_v
    v60p_t = np.load(SCRATCH / "clean_anchors/test_v060_priv_final.npy").astype(np.float64) if (SCRATCH / "clean_anchors/test_v060_priv_final.npy").exists() else v60_t
    v60pcp_v = fc(v60p_v - wcp60_ev + cp70_v, mv)
    v60pcp_t = fc(v60p_t - wcp60_et + cp70_t, mt)

    nd60 = ndcg_by_group(yv, v60_v, mv, (None,))["ndcg"]
    q60, qc60, ql60, h60 = qsm_loss_np(v60_v, yv, mv, all_v), qsm_loss_np(v60_v, yv, mv, cln), qsm_loss_np(v60_v, yv, mv, late), hit_at_1(yv, v60_v, mv, all_v)
    print(f"[REF v060_FINAL (0.40357 LB)] ALL={nd60.mean():.5f} CLN={nd60[cln].mean():.5f} LA={nd60[late].mean():.5f} M80={nd60[m80].mean():.5f} Q={q60:.5f} Qc={qc60:.5f} Ql={ql60:.5f} H1={h60:.5f}")
    nd_fw = ndcg_by_group(yv, v60cp_v + d47_f, mv, (None,))["ndcg"][late].mean()
    nd_cp_la = ndcg_by_group(yv, v60cp_v, mv, (None,))["ndcg"][late].mean()
    print(f"[d47_v070 STRICT FWD] LATE={nd_fw:.5f} (vs v60cp {nd_fw - nd_cp_la:+.5f}, vs v60 {nd_fw - nd60[late].mean():+.5f}) Qlf={qsm_loss_np(v60cp_v + d47_f, yv, mv, late):.5f} ({qsm_loss_np(v60cp_v + d47_f, yv, mv, late) - ql60:+.5f})\n", flush=True)

    # Candidate suite — every single component cleanly scale-matched to v60_v.std()!
    def sm(sv, st):
        sv, st = fc(sv, mv), fc(st, mt)
        fac = v60_v.std() / max(float(sv.std()), 1e-8)
        return sv * fac, st * fac

    raw_cands = {
        "C0_V60_CP70_Only":           (v60cp_v, v60cp_t),
        "C1_V60_CP70_d47":            sm(v60cp_v + d47_o, v60cp_t + d47_t),
        "C2_V60_CP70_GBDT5":          sm(v60cp_v + 0.05 * gbdt_v, v60cp_t + 0.05 * gbdt_t),
        "C3_V60_CP70_E15_08":         sm(v60cp_v + 0.08 * e15_v, v60cp_t + 0.08 * e15_t),
        "C4_V60_CP70_d47_GBDT_E15":   sm(v60cp_v + d47_o + 0.05 * gbdt_v + 0.08 * e15_v, v60cp_t + d47_t + 0.05 * gbdt_t + 0.08 * e15_t),
        "C5_V60_CP70_d47_GBDT_E15_S3": sm(
            v60cp_v + d47_o + 0.05 * gbdt_v + 0.08 * e15_v + 0.25 * t24c_v + 0.20 * t24s_v + 0.15 * t48_v + 0.12 * t128c_v + 0.10 * r13_v + 0.08 * c48_v + 0.05 * mlp_v,
            v60cp_t + d47_t + 0.05 * gbdt_t + 0.08 * e15_t + 0.25 * t24c_t + 0.20 * t24s_t + 0.15 * t48_t + 0.12 * t128c_t + 0.10 * r13_t + 0.08 * c48_t + 0.05 * mlp_t,
        ),
        "C6_GM_78v60cp_22v3s_Full":   sm(
            0.78 * (v60cp_v + d47_o + 0.04 * gbdt_v + 0.07 * e15_v) + 0.22 * (v3s_v + 0.45 * t24c_v + 0.30 * t24s_v + 0.25 * t48_v + 0.15 * c48_v),
            0.78 * (v60cp_t + d47_t + 0.04 * gbdt_t + 0.07 * e15_t) + 0.22 * (v3s_t + 0.45 * t24c_t + 0.30 * t24s_t + 0.25 * t48_t + 0.15 * c48_t),
        ),
        "C7_GM_70v60cp_22v3s_8v3p":   sm(
            0.70 * (v60cp_v + d47_o + 0.05 * gbdt_v + 0.08 * e15_v) + 0.22 * (v3s_v + 0.45 * t24c_v + 0.30 * t24s_v + 0.25 * t48_v) + 0.08 * v3p_v,
            0.70 * (v60cp_t + d47_t + 0.05 * gbdt_t + 0.08 * e15_t) + 0.22 * (v3s_t + 0.45 * t24c_t + 0.30 * t24s_t + 0.25 * t48_t) + 0.08 * v3p_t,
        ),
        "C8_GM_60v60cp_20v60p_20v3s": sm(
            0.60 * (v60cp_v + d47_o + 0.05 * gbdt_v + 0.08 * e15_v) + 0.20 * (v60pcp_v + d47_o) + 0.20 * (v3s_v + 0.45 * t24c_v + 0.30 * t24s_v + 0.25 * t48_v),
            0.60 * (v60cp_t + d47_t + 0.05 * gbdt_t + 0.08 * e15_t) + 0.20 * (v60pcp_t + d47_t) + 0.20 * (v3s_t + 0.45 * t24c_t + 0.30 * t24s_t + 0.25 * t48_t),
        ),
        "C9_GM_65v60cp_25v3s_10s2s":  sm(
            0.65 * (v60cp_v + d47_o + 0.04 * gbdt_v + 0.07 * e15_v) + 0.25 * (v3s_v + 0.40 * t24c_v + 0.25 * t48_v) + 0.10 * (s2s_v + 0.40 * t128c_v + 0.35 * t48_v + 0.35 * t24s_v),
            0.65 * (v60cp_t + d47_t + 0.04 * gbdt_t + 0.07 * e15_t) + 0.25 * (v3s_t + 0.40 * t24c_t + 0.25 * t48_t) + 0.10 * (s2s_t + 0.40 * t128c_t + 0.35 * t48_t + 0.35 * t24s_t),
        ),
        "C10_GM_ZeroS3_UltraClean":   sm(
            0.78 * (v60cp_v + d47_o + 0.05 * gbdt_v + 0.09 * e15_v) + 0.22 * v3s_v,
            0.78 * (v60cp_t + d47_t + 0.05 * gbdt_t + 0.09 * e15_t) + 0.22 * v3s_t,
        ),
    }

    print("=== SURGICAL 11-GATE AUDIT (vs v060_FINAL 0.4035723 LB) ===", flush=True)
    for nm, (sv, st) in raw_cands.items():
        nd = ndcg_by_group(yv, sv, mv, (None,))["ndcg"]
        da, sea = paired(nd - nd60, cluster=cl)
        dc, sec = paired(nd[cln] - nd60[cln], cluster=cl[cln])
        q, qc, ql = qsm_loss_np(sv, yv, mv, all_v), qsm_loss_np(sv, yv, mv, cln), qsm_loss_np(sv, yv, mv, late)
        h1 = hit_at_1(yv, sv, mv, all_v)
        fl = audit_top1_flips_pub(st, v60_t, mt, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        nocp_v = sv - cp70_v
        p3 = eval_private_thinned_witness(yv, mv, A["has_v"], nocp_v, cp70_v, v60_v - wcp60_v, wcp60_v)
        eb = check_itemeb_chrono(yv, mv, nocp_v, sv, ctx["seg"]["day 24"])
        par = 100.0 * st.std() / max(sv.std(), 1e-8)
        print(
            f"  {nm:28s} | ALL={nd.mean():.5f}({da:+.5f}±{sea:.5f}) CLN={nd[cln].mean():.5f}({dc:+.5f}±{sec:.5f}) "
            f"LA={nd[late].mean()-nd60[late].mean():+.5f} M80={nd[m80].mean()-nd60[m80].mean():+.5f} | "
            f"dQ={q-q60:+.5f} dQc={qc-qc60:+.5f} dQl={ql-ql60:+.5f} dH1={h1-h60:+.5f} | pD3={p3['priv_d3_dNDCG']:+.5f} | "
            f"df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}% par={par:.1f}% | EB(n={eb['nocp']:+.5f},f={eb['full']:+.5f})",
            flush=True,
        )

    if not a.write:
        print(f"\n[SURGICAL AUDIT DONE in {time.time()-t0:.1f}s] Pass --write --pick <name> --eb-mode <flat_nocp|flat_v049> --out-name <file.parquet>", flush=True)
        return

    assert a.pick in raw_cands, f"Unknown --pick {a.pick}"
    sv, st = raw_cands[a.pick]
    nocp_v = sv - cp70_v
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

    # 400-sim Click-Redraw SE + direct rank correlation / top-1 agreement vs v060_gen10_final_solo.parquet!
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
