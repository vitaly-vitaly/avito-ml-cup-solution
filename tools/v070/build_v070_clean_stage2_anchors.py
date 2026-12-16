#!/usr/bin/env python3
"""E16-v2: `v070` GRANDMASTER 5-PILLAR CLEAN STAGE-2 SUPER-ANCHOR BUILDER (46 Clean Models, ZERO `orig_FT/luo11`, Unified `fold42`, `sum_sm`!)

Synthesizes EVERY verified zero-leak pillar from `v060` + EVERY `v070` breakthrough (E01–E15b):
  PILLAR 1 — 34-Model Clean Stage-1 Backbone (`s1_std`-calibrated, ZERO `orig_FT`/`luo11`!):
      - 10 Clean `FT_reg` models (`NI2_E60_FTg4`, `NI1_FTreg`, `NI3_FTreg`, `NI4_FTreg`, `MT18_FTbase_gsvd`,
        `NI2_POP_FTbase`, `DCN_W1_FTbase`, `DCN_E60_FTbase`, `SIM_E34_FTbase`, `SLATE_FTg4`)
      - 10 Lag-Proof Zero-Val-Label Poplight Flagships (`MT22`, `MT10`, `MT8`, `LUPI3_NI2_pop`,
        `NI5_pop`, `NI2_pop_fm`, `MT19`, `MT6`, `MT2`, `S1_LGB_274_Poplight`)
      - 14 Zero-Val-Label Full + LUPI + Pure Non-Neural GBDT Flagships (`MT20`, `MT5`, `LUPI_MT5`, `MT12`,
        `MT11`, `MT9`, `MT4`, `MT3`, `MT17`, `DCN1`, `LUPI3_DCN_e60`, `LUPI3_SLATE`, `S1_LGB_384_Full`, `S1_XGB_384_Full`, + `s1_44a`!)
      - Unit-std standardized before strictly non-negative `fold42` OOF `sum_sm` Simplex (`reg_l2=250`),
        shrunk toward flagship Poplight-protected prior (`Solo ~35% Pop`, `PrivShield ~45% Pop`)!
  PILLAR 2 — Upgraded 13-Model Multi-Family Orthogonal Residual Suite (`rv0` + `R11` + `R12` + `R7` + `R8` + `R9`!):
      - Keeps legacy `rv0` + blends unit-std `R11_LGB_Full/Pop`, `R12_XGB/CB`, `R7_LGB/XGB/CB/POP`,
        `R8_ET/XGB_LG`, `R9_POP_ET/CB` calibrated cleanly to `rv0.std()`!
  PILLAR 3 — Scale-Matched Upgraded Counter-Physics (`wcp0_sd`-calibrated!):
      - `0.35 * wcp0 (cp5 + fj9 BiGRU) + 0.25 * v14_ens + 0.10 * v16_hf + 0.30 * v17_hf` (+ `TransGraph-Net v1` if available!)
      - Strictly normalized to `wcp0_sd` on `has_v` -> preserves `fj9` neural diversity + injects Pass-2 Cavity BP
        `v16/v17 + crowd8 + lgv3` with ZERO over-scaling (`dcp ~ 0`, `dfr ~ 0%`)!
  PILLAR 4 — Zero-Val-Label Live Physics (`0.45 * LG_ENS3 + 0.35 * SLG_all` + `v16_nh/v17_nh` in Stage-2!)
  PILLAR 5 — Unified `fold42` Dual-Reg `sum_sm` Stage-2 Ridge (`regs=(45k, 75k)`, `~hit_feed`, `-3.0 * neg_v`) on
      `XQv + GoldS2 + g16_v3_delta(17) + crowd8(7) + lgv3(14) + hgran20(8) + v16_nh + v17_nh` + H-Gating!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCRATCH = ROOT / "scratch/gpu_v060"
SCR = SCRATCH / "outputs"
V45 = Path("/data/avito_v045")
ASSETS = ROOT / "scratch/v070_assets"
OUT = ASSETS / "v070_anchors"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.audit_private_simulator import eval_private_thinned_witness
from tools.audit_v045_muon_fusion import hit_at_1
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc, fit_qsm_w
from tools.plateau_lib import paired


def make_exact_fold42(uid: np.ndarray, fid: np.ndarray, n_folds: int = 5) -> np.ndarray:
    cl = np.where(uid > 0, uid, -1 - fid)
    uniq = np.unique(cl)
    perm = np.random.default_rng(42).permutation(uniq)
    c2f = {int(c): int(i % n_folds) for i, c in enumerate(perm)}
    return np.array([c2f[int(c)] for c in cl], dtype=np.int32)


def feed_z(X: np.ndarray, m: np.ndarray) -> np.ndarray:
    X = np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if X.ndim == 1:
        X = X[:, None]
    out = np.empty_like(X)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        b = X[s:e]
        out[s:e] = np.clip((b - b.mean(0, keepdims=True)) / np.maximum(b.std(0, keepdims=True), 1e-4), -5.0, 5.0)
    return out


def fit_nonneg_simplex(S: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray,
                       w_prior: np.ndarray, is_pop: np.ndarray, pop_tgt: float,
                       reg_l2: float = 250.0, offset: np.ndarray | None = None) -> np.ndarray:
    """Strictly non-negative `sum_sm` linear stacker on unit-std columns with soft Poplight share lock."""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    fids = np.flatnonzero(mask_f)
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    mf = m[fids]
    Sf = S[rows].astype(np.float64)
    yf = y[rows].astype(np.float64)
    off = offset[rows].astype(np.float64) if offset is not None else np.zeros(len(rows), dtype=np.float64)
    st = np.r_[0, np.cumsum(mf, dtype=np.int64)][:-1]
    K = np.add.reduceat(yf, st)
    ok = K > 0
    wf = np.where(ok, K, 0.0)
    wf_r = np.repeat(wf, mf)
    reg_eff = reg_l2 * (float(wf.sum()) / max(float(ok.sum()), 1.0))
    pop_vec = np.where(is_pop, 1.0 - pop_tgt, -pop_tgt).astype(np.float64)
    pop_pen = 25000.0

    def lg(w):
        s = off + Sf @ w
        mx = np.repeat(np.maximum.reduceat(s, st), mf)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mf)
        p = ex / np.maximum(sm, 1e-12)
        lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
        diff = w - w_prior
        p_err = float(np.dot(pop_vec, w))
        loss = (np.sum(wf * lse) - np.sum(yf * s)) + 0.5 * reg_eff * np.dot(diff, diff) + 0.5 * pop_pen * (p_err ** 2)
        grad = Sf.T @ (wf_r * p - yf) + reg_eff * diff + pop_pen * p_err * pop_vec
        return loss, grad

    bounds = [(0.0, 0.30) for _ in range(S.shape[1])]
    return minimize(lg, w_prior.copy(), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 140}).x


def fit_sum_sm_w(base_v, Xv, y_v, m_v, mask_f, reg=60000.0):
    co = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    fids = np.flatnonzero(mask_f)
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    mf = m_v[fids]
    bf = base_v[rows].astype(np.float64)
    Xf = Xv[rows].astype(np.float64)
    yf = y_v[rows].astype(np.float64)
    st = np.r_[0, np.cumsum(mf, dtype=np.int64)][:-1]
    K = np.add.reduceat(yf, st)
    ok = K > 0
    wf = np.where(ok, K, 0.0)
    wf_row = np.repeat(wf, mf)
    reg_eff = reg * (float(wf.sum()) / max(float(ok.sum()), 1.0))

    def lg(w):
        s = bf + Xf @ w
        mx = np.repeat(np.maximum.reduceat(s, st), mf)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mf)
        p = ex / np.maximum(sm, 1e-12)
        lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
        loss = (np.sum(wf * lse) - np.sum(yf * s)) + 0.5 * reg_eff * np.dot(w, w)
        grad = Xf.T @ (wf_row * p - yf) + reg_eff * w
        return loss, grad

    return minimize(lg, np.zeros(Xf.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 80}).x


def cv_unified_s2_dual(base_v, base_w, Xv, Xt, y_v, m_v, folds, hit_feed_mask, early_mask,
                       regs=(45000.0, 75000.0), obj="sum_sm"):
    co = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    fit_fn = fit_sum_sm_w if obj == "sum_sm" else fit_qsm_w
    oofs, fwds, tsts = [], [], []
    for reg in regs:
        s2_oof = np.zeros(len(y_v), dtype=np.float64)
        w_folds = []
        for k in range(5):
            w = fit_fn(base_v, Xv, y_v, m_v, (folds != k) & (~hit_feed_mask), reg=reg)
            w_folds.append(w)
            pk = Xv @ w
            for f in np.flatnonzero(folds == k):
                sl = slice(int(co[f]), int(co[f + 1]))
                s2_oof[sl] = pk[sl]
        w_fwd = fit_fn(base_w, Xv, y_v, m_v, early_mask & (~hit_feed_mask), reg=reg)
        w_full = fit_fn(base_v, Xv, y_v, m_v, ~hit_feed_mask, reg=reg * 1.25)
        w_t = 0.50 * np.mean(w_folds, axis=0) + 0.50 * w_full
        oofs.append(fc(s2_oof, m_v))
        fwds.append(fc(Xv @ w_fwd, m_v))
        tsts.append(fc(Xt @ w_t, m_t=None) if False else (Xt @ w_t))
    return 0.55 * oofs[0] + 0.45 * oofs[1], 0.55 * fwds[0] + 0.45 * fwds[1], 0.55 * tsts[0] + 0.45 * tsts[1]


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A, B = ctx["A"], ctx["B"]
    y_v, m_v, m_t, cl = A["y_v"], A["m_v"], A["m_t"], B["cl"]
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    uid_v = np.load(NN / "val/user_id.npy")
    fid_v = np.load(NN / "val/feed_id.npy")
    folds42 = make_exact_fold42(uid_v, fid_v, 5)
    np.save(OUT / "val_folds42.npy", folds42)

    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    all_v = m_v > 0
    m80_v = m_v > 80
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    hit_feed = np.add.reduceat((A["hits_v"] > 0.5).astype(np.int32), co_v[:-1]) > 0
    late_row_mask = np.repeat(late_v, m_v)

    viid = np.load(NN / "val/item_id.npy")
    h_te = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(viid, np.unique(h_te[h_te > 0]))
    thlk_f = np.array([(in_th[co_v[i]:co_v[i + 1]] & (y_v[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(m_v))])
    cln_f = ~thlk_f

    s2_ref_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    s2_ref_t = np.load(SCRATCH / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    s3_ref_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    ref_wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    nd_s2_ref = ndcg_by_group(y_v, s2_ref_v, m_v, (None,))["ndcg"]
    nd_s3_ref = ndcg_by_group(y_v, s3_ref_v, m_v, (None,))["ndcg"]
    print(f"[REF v060_S2] ALL={nd_s2_ref.mean():.5f} CLN={nd_s2_ref[cln_f].mean():.5f} LA={nd_s2_ref[late_v].mean():.5f} M>80={nd_s2_ref[m80_v].mean():.5f} Q={qsm_loss_np(s2_ref_v,y_v,m_v,all_v):.5f} Qc={qsm_loss_np(s2_ref_v,y_v,m_v,cln_f):.5f} Ql={qsm_loss_np(s2_ref_v,y_v,m_v,late_v):.5f}")
    print(f"[REF v060_S3] ALL={nd_s3_ref.mean():.5f} CLN={nd_s3_ref[cln_f].mean():.5f} LA={nd_s3_ref[late_v].mean():.5f} M>80={nd_s3_ref[m80_v].mean():.5f} Q={qsm_loss_np(s3_ref_v,y_v,m_v,all_v):.5f} Qc={qsm_loss_np(s3_ref_v,y_v,m_v,cln_f):.5f} Ql={qsm_loss_np(s3_ref_v,y_v,m_v,late_v):.5f}", flush=True)

    # =========================================================================
    # PILLAR 1: 35-Model Clean Stage-1 Backbone (ZERO orig_FT / luo11!)
    # Tuple: (name, is_pop, prior_hint, val_p, fwd_p, test_p)
    # =========================================================================
    s1_catalog = [
        # Clean FT_reg_GOLD4 / FT_reg (seed=42, zero orig_FT!)
        ("NI2_E60_FTg4",      False, 0.085, SCR / "ftreg_gold4_ni2_e60/val_ft_scores.npy", SCR / "ftreg_gold4_ni2_e60/val_fwd_scores.npy", SCR / "ftreg_gold4_ni2_e60/test_ft_scores.npy"),
        ("NI4_FTreg",         False, 0.065, V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_ft_scores.npy", V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/val_fwd_scores.npy", V45 / "Gen7_flagships/FT_reg_NI4_full_luo_g16_next2_d320/test_ft_scores.npy"),
        ("NI1_FTreg",         False, 0.035, V45 / "Gen7_flagships/FT_reg_NI1_full_g16_next/val_ft_scores.npy", V45 / "Gen7_flagships/FT_reg_NI1_full_g16_next/val_fwd_scores.npy", V45 / "Gen7_flagships/FT_reg_NI1_full_g16_next/test_ft_scores.npy"),
        ("NI3_FTreg",         False, 0.030, V45 / "Gen7_flagships/FT_reg_NI3_full_g16_next_deep/val_ft_scores.npy", V45 / "Gen7_flagships/FT_reg_NI3_full_g16_next_deep/val_fwd_scores.npy", V45 / "Gen7_flagships/FT_reg_NI3_full_g16_next_deep/test_ft_scores.npy"),
        ("MT18_FTbase_gsvd",  False, 0.025, SCR / "ft_mt18_base_gsvd/val_ft_scores.npy", SCR / "ft_mt18_base_gsvd/val_fwd_scores.npy", SCR / "ft_mt18_base_gsvd/test_ft_scores.npy"),
        ("NI2_POP_FTbase",    True,  0.070, SCR / "ftreg_base_ni2_poplight/val_ft_scores.npy", SCR / "ftreg_base_ni2_poplight/val_fwd_scores.npy", SCR / "ftreg_base_ni2_poplight/test_ft_scores.npy"),
        ("DCN_W1_FTbase",     False, 0.020, SCR / "ftreg_base_dcn_v2_full_g16/val_ft_scores.npy", SCR / "ftreg_base_dcn_v2_full_g16/val_fwd_scores.npy", SCR / "ftreg_base_dcn_v2_full_g16/test_ft_scores.npy"),
        ("DCN_E60_FTbase",    False, 0.025, SCR / "ftreg_base_dcn_v2_g4_e60/val_ft_scores.npy", SCR / "ftreg_base_dcn_v2_g4_e60/val_fwd_scores.npy", SCR / "ftreg_base_dcn_v2_g4_e60/test_ft_scores.npy"),
        ("SIM_E34_FTbase",    False, 0.015, SCR / "ftreg_base_sim_qsm_g4_e34/val_ft_scores.npy", SCR / "ftreg_base_sim_qsm_g4_e34/val_fwd_scores.npy", SCR / "ftreg_base_sim_qsm_g4_e34/test_ft_scores.npy"),
        ("SLATE_FTg4",        False, 0.015, SCR / "ftreg_gold4_slate_e52/val_ft_scores.npy", SCR / "ftreg_gold4_slate_e52/val_fwd_scores.npy", SCR / "ftreg_gold4_slate_e52/test_ft_scores.npy"),
        # Lag-Proof Zero-Val-Label Poplight Flagships
        ("MT22_pop",          True,  0.080, V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_scores.npy", None, V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/test_scores.npy"),
        ("MT10_pop",          True,  0.055, V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/val_scores.npy", None, V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/test_scores.npy"),
        ("MT8_pop",           True,  0.055, V45 / "MT8_poplight_pseudo_g2_s958/val_scores.npy", None, V45 / "MT8_poplight_pseudo_g2_s958/test_scores.npy"),
        ("LUPI3_NI2_pop",     True,  0.030, SCR / "lupi3_ni2_poplight/val_scores.npy", None, SCR / "lupi3_ni2_poplight/test_scores.npy"),
        ("NI5_pop",           True,  0.025, V45 / "Gen7_flagships/NI5_poplight_next2_d320/val_scores_qsm.npy", None, V45 / "Gen7_flagships/NI5_poplight_next2_d320/test_scores_qsm.npy"),
        ("NI2_pop_fm",        True,  0.025, V45 / "Gen7_flagships/NI2_poplight_next_fm/val_scores_qsm.npy", None, V45 / "Gen7_flagships/NI2_poplight_next_fm/test_scores_qsm.npy"),
        ("MT19_pop",          True,  0.020, V45 / "MT19_poplight_v2_d256_3L_g6_s981/val_scores.npy", None, V45 / "MT19_poplight_v2_d256_3L_g6_s981/test_scores.npy"),
        ("MT6_pop",           True,  0.015, V45 / "MT6_poplight_g2_s956/val_scores.npy", None, V45 / "MT6_poplight_g2_s956/test_scores.npy"),
        ("MT2_pop",           True,  0.010, V45 / "MT2_poplight_s952/val_scores.npy", None, V45 / "MT2_poplight_s952/test_scores.npy"),
        ("S1_LGB_274_Pop",    True,  0.020, ASSETS / "s1_gbdt_384/val_S1_LGB_274_Poplight.npy", None, ASSETS / "s1_gbdt_384/test_S1_LGB_274_Poplight.npy"),
        # Clean Zero-Val-Label Full g16 + LUPI + Pure Non-Neural Stage-1 GBDT Flagships
        ("MT20_tr",           False, 0.085, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/val_scores.npy", None, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/test_scores.npy"),
        ("MT5_tr",            False, 0.040, V45 / "MT5_full_g16_knots_g2_s955/val_scores.npy", None, V45 / "MT5_full_g16_knots_g2_s955/test_scores.npy"),
        ("LUPI_MT5",          False, 0.025, V45 / "LUPI_MT5_full_g16_knots_g2_s955/val_scores.npy", None, V45 / "LUPI_MT5_full_g16_knots_g2_s955/test_scores.npy"),
        ("MT12_tr",           False, 0.030, V45 / "MT12_full_luo_g16_pre2_knots_g3_s962/val_scores.npy", None, V45 / "MT12_full_luo_g16_pre2_knots_g3_s962/test_scores.npy"),
        ("MT11_tr",           False, 0.025, V45 / "MT11_full_luo_pre2_histaux_pseudo_g3_s961/val_scores.npy", None, V45 / "MT11_full_luo_pre2_histaux_pseudo_g3_s961/test_scores.npy"),
        ("MT9_tr",            False, 0.015, V45 / "MT9_full_luo_pre2_knots_rdrop_g3_s959/val_scores.npy", None, V45 / "MT9_full_luo_pre2_knots_rdrop_g3_s959/test_scores.npy"),
        ("MT4_tr",            False, 0.015, V45 / "MT4_full_luo_knots_g2_s954/val_scores.npy", None, V45 / "MT4_full_luo_knots_g2_s954/test_scores.npy"),
        ("MT3_tr",            False, 0.010, V45 / "MT3_full_luo_pseudo_g2_s953/val_scores.npy", None, V45 / "MT3_full_luo_pseudo_g2_s953/test_scores.npy"),
        ("MT17_tr",           False, 0.015, V45 / "MT17_edge_luo_g16_clean_s971/val_scores.npy", None, V45 / "MT17_edge_luo_g16_clean_s971/test_scores.npy"),
        ("DCN1_tr",           False, 0.015, V45 / "DCN1_full_g16_d256_tabm16_g6_s991/val_scores.npy", None, V45 / "DCN1_full_g16_d256_tabm16_g6_s991/test_scores.npy"),
        ("LUPI3_DCN_e60",     False, 0.020, SCR / "lupi3_dcn_v2_g4_e60/val_scores.npy", None, SCR / "lupi3_dcn_v2_g4_e60/test_scores.npy"),
        ("LUPI3_SLATE",       False, 0.015, SCR / "lupi3_slatepair_v2_g4_e52/val_scores.npy", None, SCR / "lupi3_slatepair_v2_g4_e52/test_scores.npy"),
        ("S1_LGB_384_Full",   False, 0.035, ASSETS / "s1_gbdt_384/val_S1_LGB_384_Full_g16v3.npy", None, ASSETS / "s1_gbdt_384/test_S1_LGB_384_Full_g16v3.npy"),
        ("S1_XGB_384_Full",   False, 0.030, ASSETS / "s1_gbdt_384/val_S1_XGB_384_Full_g16v3.npy", None, ASSETS / "s1_gbdt_384/test_S1_XGB_384_Full_g16v3.npy"),
    ]
    # Auto-detect optional Colab GPU Wave-1/Wave-2 breakthroughs if downloaded!
    g5_dir = ASSETS / "wave1_rescore_gold5"
    if g5_dir.exists():
        for sub in sorted(g5_dir.glob("gold5_*")):
            vp, fp, tp = sub / "val_ft_scores.npy", sub / "val_fwd_scores.npy", sub / "test_ft_scores.npy"
            if vp.exists() and tp.exists():
                s1_catalog.append((sub.name, "pop" in sub.name, 0.04, vp, fp if fp.exists() else None, tp))

    names, is_pop, p_hints = [], [], []
    Sv_cols, Sw_cols, St_cols = [], [], []
    by_name = {}
    for nm, ip, ph, vp, fp, tp in s1_catalog:
        if not (vp.exists() and tp.exists()):
            continue
        vv_raw = np.load(vp).astype(np.float64)
        vt_raw = np.load(tp).astype(np.float64)
        vv = fc(vv_raw, m_v)
        vt = fc(vt_raw, m_t)
        if fp is not None and fp.exists():
            fw_raw = np.load(fp).astype(np.float64)
            vw = fc(np.where(late_row_mask, fw_raw, vv_raw), m_v)
        else:
            vw = vv
        sd = max(float(vv.std()), 1e-8)
        names.append(nm); is_pop.append(ip); p_hints.append(ph)
        Sv_cols.append(vv / sd); Sw_cols.append(vw / sd); St_cols.append(vt / sd)
        by_name[nm] = (vv, vw, vt)

    # Also include v044a 44-model multi-paradigm backbone (`s1_44a`) directly in the simplex!
    s44_v, s44_t = ctx["s1_44_v"], ctx["s1_44_t"]
    sd44 = max(float(s44_v.std()), 1e-8)
    names.append("s1_44a"); is_pop.append(False); p_hints.append(0.10)
    Sv_cols.append(s44_v / sd44); Sw_cols.append(s44_v / sd44); St_cols.append(s44_t / sd44)
    by_name["s1_44a"] = (s44_v, s44_v, s44_t)

    Sv = np.column_stack(Sv_cols); Sw = np.column_stack(Sw_cols); St = np.column_stack(St_cols)
    is_pop = np.array(is_pop); p_hints = np.array(p_hints, dtype=np.float64)
    print(f"[PILLAR 1 S1] Loaded {len(names)} clean Stage-1 models ({is_pop.sum()} Poplight, unit-std normalized, ZERO orig_FT!)", flush=True)

    # =========================================================================
    # PILLAR 2: 13-Model Multi-Family Orthogonal Residual Suite (`rv0` + `R7/8/9/11/12`!)
    # =========================================================================
    ni2_tr_ref = fc(np.load(SCR / "ni2_full_g4_e60/val_scores_qsm.npy").astype(np.float64), m_v)
    def pick_r11(base_nm: str):
        p3v, p3t = ASSETS / f"r11_v070_orth/val_{base_nm}_g16v3.npy", ASSETS / f"r11_v070_orth/test_{base_nm}_g16v3.npy"
        pov, pot = ASSETS / f"r11_v070_orth/val_{base_nm}_oldg16.npy", ASSETS / f"r11_v070_orth/test_{base_nm}_oldg16.npy"
        if not p3v.exists():
            return None, None
        if pov.exists():
            q3 = qsm_loss_np(ni2_tr_ref + 0.25 * fc(np.load(p3v).astype(np.float64), m_v), y_v, m_v, late_v)
            qo = qsm_loss_np(ni2_tr_ref + 0.25 * fc(np.load(pov).astype(np.float64), m_v), y_v, m_v, late_v)
            return (pov, pot) if qo < q3 else (p3v, p3t)
        return p3v, p3t

    res_specs = [
        ("R11_LGB_Full", 0.16, False, *pick_r11("R11_LGB_Full")),
        ("R12_XGB_Full", 0.14, False, *pick_r11("R12_XGB_Full")),
        ("R12_CB_Full",  0.10, False, *pick_r11("R12_CB_Full")),
        ("R11_POP",      0.10, True,  ASSETS / "r11_v070_orth/val_R11_LGB_Poplight.npy", ASSETS / "r11_v070_orth/test_R11_LGB_Poplight.npy"),
        ("R7_LGB",       0.10, False, SCR / "r7_v060_orth/val_R7_LGB_ExactQSM.npy", SCR / "r7_v060_orth/test_R7_LGB_ExactQSM.npy"),
        ("R7_XGB",       0.08, False, SCR / "r7_v060_orth/val_R7_XGB_ExactQSM_d6.npy", SCR / "r7_v060_orth/test_R7_XGB_ExactQSM_d6.npy"),
        ("R7_CB",        0.09, False, SCR / "r7_v060_orth/val_R7_CB_QSM_d7.npy", SCR / "r7_v060_orth/test_R7_CB_QSM_d7.npy"),
        ("R7_POP",       0.06, True,  SCR / "r7_v060_orth/val_R7_POPLIGHT_LGB_QSM.npy", SCR / "r7_v060_orth/test_R7_POPLIGHT_LGB_QSM.npy"),
        ("R8_ET",        0.06, False, SCR / "r8_v060_ndcg/val_R8_LGB_ExtraTrees_QSM.npy", SCR / "r8_v060_ndcg/test_R8_LGB_ExtraTrees_QSM.npy"),
        ("R8_XGB_LG",    0.05, False, SCR / "r8_v060_ndcg/val_R8_XGB_LossGuide_QSM.npy", SCR / "r8_v060_ndcg/test_R8_XGB_LossGuide_QSM.npy"),
        ("R9_POP_ET",    0.03, True,  SCR / "r9_v060_poplight_et/val_R9_POPLIGHT_ExtraTrees_QSM.npy", SCR / "r9_v060_poplight_et/test_R9_POPLIGHT_ExtraTrees_QSM.npy"),
        ("R9_POP_CB",    0.03, True,  SCR / "r9_v060_poplight_et/val_R9_POPLIGHT_CB_QSM.npy", SCR / "r9_v060_poplight_et/test_R9_POPLIGHT_CB_QSM.npy"),
    ]
    rv0_v, rv0_t = ctx["rv0"]
    rv0_sd = float(rv0_v.std())
    res_parts = {}
    r_solo_v = np.zeros_like(rv0_v); r_solo_t = np.zeros_like(rv0_t); wsum_s = 0.0
    r_priv_v = np.zeros_like(rv0_v); r_priv_t = np.zeros_like(rv0_t); wsum_p = 0.0
    for nm, wt, ip, vp, tp in res_specs:
        if vp is None or not (vp.exists() and tp.exists()):
            continue
        vv = fc(np.load(vp).astype(np.float64), m_v)
        vt = fc(np.load(tp).astype(np.float64), m_t)
        sc = 1.0 / max(float(vv.std()), 1e-8)
        vv_u, vt_u = vv * sc, vt * sc
        res_parts[nm] = (vv_u, vt_u)
        by_name[nm] = (vv, vv, vt)
        r_solo_v += wt * vv_u; r_solo_t += wt * vt_u; wsum_s += wt
        wp_ = wt * (1.8 if ip else 0.75)
        r_priv_v += wp_ * vv_u; r_priv_t += wp_ * vt_u; wsum_p += wp_
    r_solo_v /= wsum_s; r_solo_t /= wsum_s
    r_priv_v /= wsum_p; r_priv_t /= wsum_p
    # Calibrate 12-model residual ensemble to rv0_sd and add at w_res=0.32 (up from 0.22 because 12 diverse models!)
    rv_solo_v = rv0_v + 0.32 * (r_solo_v * (rv0_sd / max(float(r_solo_v.std()), 1e-8)))
    rv_solo_t = rv0_t + 0.32 * (r_solo_t * (rv0_sd / max(float(r_solo_v.std()), 1e-8)))
    rv_priv_v = rv0_v + 0.32 * (r_priv_v * (rv0_sd / max(float(r_priv_v.std()), 1e-8)))
    rv_priv_t = rv0_t + 0.32 * (r_priv_t * (rv0_sd / max(float(r_priv_v.std()), 1e-8)))
    print(f"[PILLAR 2 RES] rv0 (sd={rv0_sd:.4f}) + {len(res_parts)} orthogonal 292k residuals (w=0.32)", flush=True)

    # =========================================================================
    # PILLAR 3: Scale-Matched Counter-Physics (`wcp0 + v14 + v16_hf + v17_hf`, exact `wcp0_sd`!)
    # =========================================================================
    has_v_m, has_t_m = A["has_v"] > 0.5, A["has_t"] > 0.5
    wcp0_v, wcp0_t = ctx["wcp0"]
    wcp0_sd = float(ctx["wcp0_sd"])
    v14_v = 0.55 * np.load(SCR / "counter_v14_gen10/val_V13_LGB_ExactQSM.npy").astype(np.float64) + \
            0.45 * np.load(SCR / "counter_v14_gen10/val_V13_CB_QSM.npy").astype(np.float64)
    v14_t = 0.55 * np.load(SCR / "counter_v14_gen10/test_V13_LGB_ExactQSM.npy").astype(np.float64) + \
            0.45 * np.load(SCR / "counter_v14_gen10/test_V13_CB_QSM.npy").astype(np.float64)
    v16_v = np.load(ASSETS / "cplg_v16_master/val_v16_master_lgb.npy").astype(np.float64)
    v16_t = np.load(ASSETS / "cplg_v16_master/test_v16_master_lgb.npy").astype(np.float64)
    v17_v = np.load(ASSETS / "cplg_v17_bp2_ens3/val_v17_bp2_ens3.npy").astype(np.float64)
    v17_t = np.load(ASSETS / "cplg_v17_bp2_ens3/test_v17_bp2_ens3.npy").astype(np.float64)

    def scale_hf(vv, vt):
        v_hf = np.where(has_v_m, vv, 0.0); t_hf = np.where(has_t_m, vt, 0.0)
        fac = wcp0_sd / max(float(v_hf[has_v_m].std()), 1e-8)
        return v_hf * fac, t_hf * fac

    v14_hv, v14_ht = scale_hf(v14_v, v14_t)
    v16_hv, v16_ht = scale_hf(v16_v, v16_t)
    v17_hv, v17_ht = scale_hf(v17_v, v17_t)
    v16_nh_v, v16_nh_t = np.where(~has_v_m, v16_v, 0.0), np.where(~has_t_m, v16_t, 0.0)
    v17_nh_v, v17_nh_t = np.where(~has_v_m, v17_v, 0.0), np.where(~has_t_m, v17_t, 0.0)

    cp_raw_v = 0.40 * wcp0_v + 0.22 * v14_hv + 0.10 * v16_hv + 0.28 * v17_hv
    cp_raw_t = 0.40 * wcp0_t + 0.22 * v14_ht + 0.10 * v16_ht + 0.28 * v17_ht
    cp_fac = wcp0_sd / max(float(cp_raw_v[has_v_m].std()), 1e-8)
    cp_v, cp_t = cp_raw_v * cp_fac, cp_raw_t * cp_fac
    print(f"[PILLAR 3 CP ] 0.40*wcp0 + 0.22*v14 + 0.10*v16_hf + 0.28*v17_hf (exact wcp0_sd={wcp0_sd:.4f} calibrated!)", flush=True)

    # =========================================================================
    # PILLAR 4: Zero-Val-Label Live Physics (`0.45 * LG_ENS3 + 0.35 * SLG_all`!)
    # =========================================================================
    live_v = 0.45 * ctx["live"]["LG_ENS3"][0] + 0.35 * ctx["live"]["SLG_all"][0]
    live_t = 0.45 * ctx["live"]["LG_ENS3"][1] + 0.35 * ctx["live"]["SLG_all"][1]
    print(f"[PILLAR 4 LIV] 0.45*LG_ENS3 + 0.35*SLG_all (sd={live_v.std():.4f})", flush=True)

    # =========================================================================
    # PILLAR 5: Rich Stage-2 Feature Matrix (`XQv + GoldS2 + g16_v3_delta + crowd8 + lgv3 + hgran20 + v16_nh + v17_nh`!)
    # =========================================================================
    pack_specs = [
        (SCRATCH / "v060_feats_fp16/val_ind_ex10.npy", SCRATCH / "v060_feats_fp16/test_ind_ex10.npy", None),
        (SCRATCH / "v060_feats_fp16/val_behav_ind.npy", SCRATCH / "v060_feats_fp16/test_behav_ind.npy", None),
        (SCRATCH / "v060_feats_fp16/val_cat_horizon6.npy", SCRATCH / "v060_feats_fp16/test_cat_horizon6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_ui_ind6.npy", SCRATCH / "v060_feats_fp16/test_ui_ind6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_sem_markov.npy", SCRATCH / "v060_feats_fp16/test_sem_markov.npy", None),
        (SCRATCH / "v060_feats_fp16/val_fdecomp6.npy", SCRATCH / "v060_feats_fp16/test_fdecomp6.npy", None),
        (SCRATCH / "v060_feats_fp16/val_markov4.npy", SCRATCH / "v060_feats_fp16/test_markov4.npy", None),
        (SCRATCH / "v060_feats_fp16/val_slatephys11.npy", SCRATCH / "v060_feats_fp16/test_slatephys11.npy", None),
        (SCR / "foundation_rope_584m/val_found12.npy", SCR / "foundation_rope_584m/test_found12.npy", [0, 1, 4, 6, 8]),
        (SCR / "behav_metric/val_behav12.npy", SCR / "behav_metric/test_behav12.npy", [6, 7, 8]),
        (SCRATCH / "r7_v060_feats/val_v060_40c.npy", SCRATCH / "r7_v060_feats/test_v060_40c.npy", list(range(33, 40))),
        (SCRATCH / "v060_feats_fp16/val_pos_coec10.npy", SCRATCH / "v060_feats_fp16/test_pos_coec10.npy", [0, 1, 2, 3, 4, 5, 6, 9]),
        (ASSETS / "crowd_f15_v1/val_crowd8.npy", ASSETS / "crowd_f15_v1/test_crowd8.npy", [0, 1, 2, 3, 4, 5, 6]),
        (ASSETS / "transgraph_v1/val_lgv3_48.npy", ASSETS / "transgraph_v1/test_lgv3_48.npy", [1, 2, 3, 5, 6, 12, 13, 21, 22, 23, 25, 26, 42, 43]),
        (ASSETS / "hgran20_v1/val_hgran20.npy", ASSETS / "hgran20_v1/test_hgran20.npy", [0, 1, 3, 6, 8, 11, 15, 19]),
    ]
    ex_v, ex_t = [], []
    g16_dv = np.clip(np.load(ASSETS / "g16_v3_clean/val_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/val_g16.npy").astype(np.float32), -5.0, 5.0)
    g16_dt = np.clip(np.load(ASSETS / "g16_v3_clean/test_g16.npy").astype(np.float32) - np.load("/data/avito_v042/global16/test_g16.npy").astype(np.float32), -5.0, 5.0)
    xp_dv = np.clip(np.load(ASSETS / "g16_v3_clean/val_xp_imp_c50_ref.npy").astype(np.float32) - np.load("/data/avito_v049_cpu/hfeat/val/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
    xp_dt = np.clip(np.load(ASSETS / "g16_v3_clean/test_xp_imp_c50_ref.npy").astype(np.float32) - np.load("/data/avito_v049_cpu/hfeat/test/xp_imp_c50.npy").astype(np.float32), -5.0, 5.0)[:, None]
    ex_v.append(feed_z(np.hstack([g16_dv, xp_dv, v16_nh_v[:, None], v17_nh_v[:, None]]), m_v))
    ex_t.append(feed_z(np.hstack([g16_dt, xp_dt, v16_nh_t[:, None], v17_nh_t[:, None]]), m_t))
    for vp, tp, cols in pack_specs:
        if not (vp.exists() and tp.exists()):
            continue
        av, at = np.load(vp).astype(np.float32), np.load(tp).astype(np.float32)
        if cols is not None:
            av, at = av[:, cols], at[:, cols]
        ex_v.append(feed_z(av, m_v))
        ex_t.append(feed_z(at, m_t))
    XQv = np.hstack([A["XQv"]] + ex_v).astype(np.float32)
    XQt = np.hstack([A["XQt"]] + ex_t).astype(np.float32)
    print(f"[PILLAR 5 S2 ] XQv={XQv.shape} XQt={XQt.shape} (unified fold42 + ~hit_feed + -3*neg_v + E11b sum_sm!)", flush=True)

    # Structural H-Gating (exact proven Gen-10 H-Gating!)
    sl_v, _, sl_t = by_name["SLATE_FTg4"]
    dc_v, _, dc_t = by_name["DCN_W1_FTbase"]
    si_v, _, si_t = by_name["SIM_E34_FTbase"]
    ni2_v, _, ni2_t = by_name["NI2_E60_FTg4"]
    m20_v, _, m20_t = by_name["MT20_tr"]
    mh0_v = np.repeat((h_v == 0).astype(np.float64), m_v); mh0_t = np.repeat((h_t == 0).astype(np.float64), m_t)
    mh1_v = np.repeat(((h_v >= 1) & (h_v <= 15)).astype(np.float64), m_v); mh1_t = np.repeat(((h_t >= 1) & (h_t <= 15)).astype(np.float64), m_t)
    hg_v = fc(0.32 * mh0_v * (0.50 * sl_v + 0.25 * dc_v + 0.15 * si_v + 0.10 * s44_v - ni2_v) + 0.10 * mh1_v * (0.65 * m20_v + 0.35 * si_v - ni2_v), m_v)
    hg_t = fc(0.32 * mh0_t * (0.50 * sl_t + 0.25 * dc_t + 0.15 * si_t + 0.10 * s44_t - ni2_t) + 0.10 * mh1_t * (0.65 * m20_t + 0.35 * si_t - ni2_t), m_t)

    # Build Solo (~35% pop) & PrivShield (~45% pop) strictly OOF inside fold42!
    s1_std_tgt = float(ctx["s1_std"])
    neg_v_pen = -3.0 * A["neg_v"].astype(np.float64)

    for tag, pop_tgt, reg_s1, rv_v, rv_t in [
        ("v070_solo", 0.36, 250.0, rv_solo_v, rv_solo_t),
        ("v070_priv", 0.46, 400.0, rv_priv_v, rv_priv_t),
    ]:
        # Scale flagship prior hints so Poplight sum == pop_tgt & total sum == s1_std_tgt!
        w_pr = p_hints.copy()
        w_pr[is_pop] *= pop_tgt / max(w_pr[is_pop].sum(), 1e-8)
        w_pr[~is_pop] *= (1.0 - pop_tgt) / max(w_pr[~is_pop].sum(), 1e-8)
        w_pr *= s1_std_tgt  # because Sv columns are unit-std, S @ w_pr has std ~ s1_std_tgt!

        s1_oof = np.zeros(len(y_v), dtype=np.float64)
        ws = []
        off_v = rv_v + cp_v + live_v + neg_v_pen
        for k in range(5):
            wk = fit_nonneg_simplex(Sv, y_v, m_v, (folds42 != k) & (~hit_feed), w_pr, is_pop, pop_tgt, reg_l2=reg_s1, offset=off_v)
            ws.append(wk)
            pk = Sv @ wk
            for f in np.flatnonzero(folds42 == k):
                s1_oof[co_v[f]:co_v[f + 1]] = pk[co_v[f]:co_v[f + 1]]
        w_fw = fit_nonneg_simplex(Sw, y_v, m_v, early_v & (~hit_feed), w_pr, is_pop, pop_tgt, reg_l2=reg_s1, offset=off_v)
        w_mu = np.mean(ws, axis=0)
        # Rescale strictly to s1_std_tgt (matches v060 exact logit scale!)
        fac_s1 = s1_std_tgt / max(float(s1_oof.std()), 1e-8)
        s1_oof = fc(s1_oof * fac_s1, m_v)
        s1_fwd = fc((Sw @ w_fw) * (s1_std_tgt / max(float((Sw @ w_fw).std()), 1e-8)), m_v)
        s1_tst = fc((St @ w_mu) * fac_s1, m_t)
        pop_sh = w_mu[is_pop].sum() / max(w_mu.sum(), 1e-8)
        gbdt_sh = sum(w_mu[i] for i, nm in enumerate(names) if nm.startswith("S1_")) / max(w_mu.sum(), 1e-8)

        bvo = s1_oof + rv_v + cp_v + live_v
        bvf = s1_fwd + rv_v + cp_v + live_v
        bto = s1_tst + rv_t + cp_t + live_t
        evo = bvo + neg_v_pen
        evf = bvf + neg_v_pen

        # Compare Dual-Reg QSM vs E11b sum_sm on Stage-2 Ridge (regs=(45k, 75k))!
        dq_o, dq_f, dq_t = cv_unified_s2_dual(evo, evf, XQv, XQt, y_v, m_v, folds42, hit_feed, early_v, regs=(45000.0, 75000.0), obj="qsm")
        ds_o, ds_f, ds_t = cv_unified_s2_dual(evo, evf, XQv, XQt, y_v, m_v, folds42, hit_feed, early_v, regs=(45000.0, 75000.0), obj="sum_sm")
        dq_t = fc(dq_t, m_t); ds_t = fc(ds_t, m_t)

        nd_q = ndcg_by_group(y_v, fc(bvo + dq_o + hg_v, m_v), m_v, (None,))["ndcg"]
        nd_s = ndcg_by_group(y_v, fc(bvo + ds_o + hg_v, m_v), m_v, (None,))["ndcg"]
        nd_qf = ndcg_by_group(y_v, fc(bvf + dq_f + hg_v, m_v), m_v, (None,))["ndcg"]
        nd_sf = ndcg_by_group(y_v, fc(bvf + ds_f + hg_v, m_v), m_v, (None,))["ndcg"]
        use_sum = (nd_s[cln_f].mean() + nd_sf[late_v].mean()) >= (nd_q[cln_f].mean() + nd_qf[late_v].mean())
        d_oof, d_fwd, d_tst = (ds_o, ds_f, ds_t) if use_sum else (dq_o, dq_f, dq_t)

        anc_v = fc(bvo + d_oof + hg_v, m_v)
        anc_f = fc(bvf + d_fwd + hg_v, m_v)
        anc_t = fc(bto + d_tst + hg_t, m_t)
        nocp_v = fc(s1_oof + rv_v + live_v + d_oof + hg_v, m_v)

        nd = ndcg_by_group(y_v, anc_v, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, anc_f, m_v, (None,))["ndcg"]
        q = float(qsm_loss_np(anc_v, y_v, m_v, all_v))
        qc = float(qsm_loss_np(anc_v, y_v, m_v, cln_f))
        ql = float(qsm_loss_np(anc_v, y_v, m_v, late_v))
        qlf = float(qsm_loss_np(anc_f, y_v, m_v, late_v))
        h1 = hit_at_1(y_v, anc_v, m_v, all_v)
        da, sea = paired(nd - nd_s2_ref, cluster=cl)
        dc, sec = paired(nd[cln_f] - nd_s2_ref[cln_f], cluster=cl[cln_f])
        p3 = eval_private_thinned_witness(y_v, m_v, A["has_v"], nocp_v, cp_v, s2_ref_v - ref_wcp_v, ref_wcp_v)
        fl = audit_top1_flips_pub(anc_t, s2_ref_t, m_t, ctx["pub_f"], ctx["f5_t"], A["cp5_t"], A["fr_t"])
        par = 100.0 * anc_t.std() / max(anc_v.std(), 1e-8)
        w_norm = w_mu / max(w_mu.sum(), 1e-8)
        top_w = sorted(zip(names, w_norm), key=lambda x: -x[1])[:12]
        top_w_str = ", ".join(f"{nm}:{100*w:.1f}%" for nm, w in top_w)
        print(
            f"\n[{tag:10s} pop={100*pop_sh:4.1f}% gbdt={100*gbdt_sh:4.1f}% obj={'SUM_SM' if use_sum else 'QSM'}]\n"
            f"  TOP-W : {top_w_str}\n"
            f"  S2 OBJ: QSM(ALL={nd_q.mean():.5f} CLN={nd_q[cln_f].mean():.5f} FWD={nd_qf[late_v].mean():.5f}) vs SUM_SM(ALL={nd_s.mean():.5f} CLN={nd_s[cln_f].mean():.5f} FWD={nd_sf[late_v].mean():.5f})\n"
            f"  SCORE : ALL={nd.mean():.5f} ({da:+.5f}±{sea:.5f}) CLN={nd[cln_f].mean():.5f} ({dc:+.5f}±{sec:.5f}) LA={nd[late_v].mean():.5f} FWD={ndf[late_v].mean():.5f} M>80={nd[m80_v].mean():.5f}\n"
            f"  QSM   : Q={q:.5f} Qc={qc:.5f} Ql={ql:.5f} Qlf={qlf:.5f} H1={h1:.5f} | pD3={p3['priv_d3_dNDCG']:+.5f}\n"
            f"  PARITY: df5={fl['df5']:+.4f} dcp={fl['dcp']:+.4f} dfr={fl['dfr']:+.2f}% par={par:.1f}%",
            flush=True,
        )
        np.save(OUT / f"val_{tag}_s2.npy", anc_v.astype(np.float32))
        np.save(OUT / f"val_{tag}_s2_fwd.npy", anc_f.astype(np.float32))
        np.save(OUT / f"val_{tag}_s2_nocp.npy", nocp_v.astype(np.float32))
        np.save(OUT / f"test_{tag}_s2.npy", anc_t.astype(np.float32))
    np.save(OUT / "val_v070_cp.npy", cp_v.astype(np.float32))
    np.save(OUT / "test_v070_cp.npy", cp_t.astype(np.float32))

    # Export Rich 68-Col Panel for Tree Sniper v5.5 Top-128 & Neural Meta Top-128!
    panel_keys = [
        "NI2_E60_FTg4", "NI4_FTreg", "NI1_FTreg", "NI3_FTreg", "MT20_tr", "MT22_pop", "MT10_pop", "MT19_pop",
        "NI2_POP_FTbase", "DCN_E60_FTbase", "DCN_W1_FTbase", "SLATE_FTg4", "SIM_E34_FTbase",
        "MT18_FTbase_gsvd", "MT5_tr", "LUPI_MT5", "MT12_tr", "LUPI3_DCN_e60", "LUPI3_SLATE", "s1_44a",
        "S1_LGB_384_Full", "S1_XGB_384_Full", "S1_LGB_274_Pop",
        "R7_LGB", "R7_XGB", "R7_CB", "R8_ET", "R8_XGB_LG", "R7_POP", "R11_LGB_Full", "R11_POP", "R12_XGB_Full", "R12_CB_Full",
    ]
    pv_list = [by_name[k][0] for k in panel_keys if k in by_name] + [rv0_v, wcp0_v, v14_v, v16_v, cp_v, live_v]
    pt_list = [by_name[k][2] for k in panel_keys if k in by_name] + [rv0_t, wcp0_t, v14_t, v16_t, cp_t, live_t]
    for vk in ("lgb", "xgb", "cb", "bp2_ens3"):
        pvv, pvt = ASSETS / f"cplg_v17_bp2_ens3/val_v17_{vk}.npy", ASSETS / f"cplg_v17_bp2_ens3/test_v17_{vk}.npy"
        if pvv.exists() and pvt.exists():
            pv_list.append(np.load(pvv).astype(np.float64)); pt_list.append(np.load(pvt).astype(np.float64))
    if (SCR / "r10_nh_zerolag_qsm/val_r10_ens3_nh.npy").exists():
        pv_list.append(np.load(SCR / "r10_nh_zerolag_qsm/val_r10_ens3_nh.npy").astype(np.float64))
        pt_list.append(np.load(SCR / "r10_nh_zerolag_qsm/test_r10_ens3_nh.npy").astype(np.float64))
    lg_v = np.load(ASSETS / "transgraph_v1/val_lgv3_48.npy"); lg_t = np.load(ASSETS / "transgraph_v1/test_lgv3_48.npy")
    cr_v = np.load(ASSETS / "crowd_f15_v1/val_crowd8.npy"); cr_t = np.load(ASSETS / "crowd_f15_v1/test_crowd8.npy")
    pv_mat = np.column_stack(pv_list + [lg_v[:, [0, 1, 2, 3, 5, 6, 12, 23, 35, 36, 40, 42, 44, 45]], cr_v]).astype(np.float32)
    pt_mat = np.column_stack(pt_list + [lg_t[:, [0, 1, 2, 3, 5, 6, 12, 23, 35, 36, 40, 42, 44, 45]], cr_t]).astype(np.float32)
    np.save(OUT / "val_v070_panel.npy", pv_mat)
    np.save(OUT / "test_v070_panel.npy", pt_mat)
    print(f"\n[SAVED v070 5-PILLAR SUPER-ANCHORS & {pv_mat.shape[1]}-col Panel in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    main()
