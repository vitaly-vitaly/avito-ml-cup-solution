#!/usr/bin/env python3
"""E15b: Exact Clean Zero-luo11 Stage-1 + Orthogonal Residual Simplex Optimization Audit!

Compares:
  1. `v060` Stage-1 + R7 (with luo11-poisoned orig_FT)
  2. `v070` Hand-Prior (19 models)
  3. `v070` Full Clean 28-Model Zoo (adding newly discovered MT10/MT12/MT11/MT19/NI2_pop/NI5_pop/LUPI3_NI2_pop/FT_reg_NI1+NI3/ft_mt18_base_gsvd/DCN1/LUPI_MT5/S1_LGB_384 + R7_CB + R8_ET + R8_XGB_LG + R9_POP!)
     optimized via strictly unified fold42 + FWD-verified non-negative L2-regularized QSM/SumSM Simplex!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCR = ROOT / "scratch/gpu_v060/outputs"
V45 = Path("/data/avito_v045")
V70 = ROOT / "scratch/v070_assets"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld, paired


def make_fold42(uid, fid):
    cl = np.where(uid > 0, uid, -1 - fid)
    u = np.unique(cl)
    perm = np.random.default_rng(42).permutation(u)
    mp = {int(c): int(i % 5) for i, c in enumerate(perm)}
    return np.array([mp[int(c)] for c in cl], dtype=np.int32)


def fit_nonneg_qsm_weights(S: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray,
                           w_prior: np.ndarray, reg_l2: float = 1500.0, use_sum_sm: bool = True) -> np.ndarray:
    """Strictly non-negative QSM/SumSM linear stacker shrunk toward lag-safe `w_prior`!"""
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    fids = np.flatnonzero(mask_f)
    rows = np.concatenate([np.arange(co[f], co[f + 1], dtype=np.int64) for f in fids])
    mf = m[fids]
    Sf = S[rows].astype(np.float64)
    yf = y[rows].astype(np.float64)
    st = np.r_[0, np.cumsum(mf, dtype=np.int64)][:-1]
    K = np.add.reduceat(yf, st)
    ok = K > 0
    if use_sum_sm:
        wf = np.where(ok, K, 0.0)
        tf = yf
        reg_eff = reg_l2 * (float(wf.sum()) / max(float(ok.sum()), 1.0))
    else:
        wf = np.where(ok, 1.0, 0.0)
        tf = np.where(np.repeat(ok, mf), yf / np.maximum(np.repeat(K, mf), 1.0), 0.0)
        reg_eff = reg_l2
    wf_r = np.repeat(wf, mf)

    def lg(w):
        s = Sf @ w
        mx = np.repeat(np.maximum.reduceat(s, st), mf)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mf)
        p = ex / np.maximum(sm, 1e-12)
        lse = np.log(np.maximum(np.add.reduceat(ex, st), 1e-12)) + mx[st]
        diff = w - w_prior
        loss = (np.sum(wf * lse) - np.sum(tf * s)) + 0.5 * reg_eff * np.dot(diff, diff)
        grad = Sf.T @ (wf_r * p - tf) + reg_eff * diff
        return loss, grad

    bounds = [(0.0, 0.50) for _ in range(S.shape[1])]
    res = minimize(lg, w_prior.copy(), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 100})
    return res.x


def main():
    t0 = time.time()
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    uid = np.load(NN / "val/user_id.npy"); fid = np.load(NN / "val/feed_id.npy")
    cl = np.where(uid > 0, uid, -1 - fid)
    folds = make_fold42(uid, fid)
    fit_v, tune_v, late_v = val_splits(str(NN))
    early_v = fit_v | tune_v
    all_v = m_v > 0
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    hits_v = plateau_ld("A_hits_v")
    hit_f = np.add.reduceat((hits_v > 0.5).astype(np.int32), co_v[:-1]) > 0

    hte = np.load(NN / "test/history__item_id.npy")
    in_th = np.isin(np.load(NN / "val/item_id.npy"), np.unique(hte[hte > 0]))
    cln_f = ~np.array([(in_th[co_v[i]:co_v[i + 1]] & (y_v[co_v[i]:co_v[i + 1]] > 0)).any() for i in range(len(m_v))])

    # Clean 30-model Stage-1 + Residual catalog (ZERO luo11 orig_FT!)
    # (name, is_pop, is_resid, val_path)
    catalog = [
        # Clean FT_reg_GOLD4 / base (seed=42, zero luo11!)
        ("NI2_E60_FTg4",      False, False, SCR / "ftreg_gold4_ni2_e60/val_ft_scores.npy"),
        ("NI1_FTreg",         False, False, V45 / "Gen7_flagships/FT_reg_NI1_full_g16_next/val_ft_scores.npy"),
        ("NI3_FTreg",         False, False, V45 / "Gen7_flagships/FT_reg_NI3_full_g16_next_deep/val_ft_scores.npy"),
        ("MT18_FTbase_gsvd",  False, False, SCR / "ft_mt18_base_gsvd/val_ft_scores.npy"),
        ("NI2_POP_FTbase",    True,  False, SCR / "ftreg_base_ni2_poplight/val_ft_scores.npy"),
        ("DCN_W1_FTbase",     False, False, SCR / "ftreg_base_dcn_v2_full_g16/val_ft_scores.npy"),
        ("DCN_E60_FTbase",    False, False, SCR / "ftreg_base_dcn_v2_g4_e60/val_ft_scores.npy"),
        ("SIM_E34_FTbase",    False, False, SCR / "ftreg_base_sim_qsm_g4_e34/val_ft_scores.npy"),
        ("SLATE_FTg4",        False, False, SCR / "ftreg_gold4_slate_e52/val_ft_scores.npy"),
        # Clean Zero-Val-Label Poplight Flagships (LAG-PROOF PRIVATE SHIELD!)
        ("MT22_pop",          True,  False, V45 / "MT22_poplight_v2_tabm8_d256_g6_nopseudo_s984/val_scores.npy"),
        ("MT10_pop",          True,  False, V45 / "MT10_poplight_pre2_pseudo_rdrop_g3_s960/val_scores.npy"),
        ("MT8_pop",           True,  False, V45 / "MT8_poplight_pseudo_g2_s958/val_scores.npy"),
        ("LUPI3_NI2_pop",     True,  False, SCR / "lupi3_ni2_poplight/val_scores.npy"),
        ("NI5_pop",           True,  False, V45 / "Gen7_flagships/NI5_poplight_next2_d320/val_scores_qsm.npy"),
        ("NI2_pop_fm",        True,  False, V45 / "Gen7_flagships/NI2_poplight_next_fm/val_scores_qsm.npy"),
        ("MT19_pop",          True,  False, V45 / "MT19_poplight_v2_d256_3L_g6_s981/val_scores.npy"),
        ("MT6_pop",           True,  False, V45 / "MT6_poplight_g2_s956/val_scores.npy"),
        ("MT2_pop",           True,  False, V45 / "MT2_poplight_s952/val_scores.npy"),
        # Clean Zero-Val-Label Full g16 & LUPI Flagships
        ("MT20_tr",           False, False, V45 / "MT20_full_g16_v2_d256_3L_g6_s982/val_scores.npy"),
        ("MT5_tr",            False, False, V45 / "MT5_full_g16_knots_g2_s955/val_scores.npy"),
        ("LUPI_MT5",          False, False, V45 / "LUPI_MT5_full_g16_knots_g2_s955/val_scores.npy"),
        ("MT12_tr",           False, False, V45 / "MT12_full_luo_g16_pre2_knots_g3_s962/val_scores.npy"),
        ("MT11_tr",           False, False, V45 / "MT11_full_luo_pre2_histaux_pseudo_g3_s961/val_scores.npy"),
        ("MT9_tr",            False, False, V45 / "MT9_full_luo_pre2_knots_rdrop_g3_s959/val_scores.npy"),
        ("MT3_tr",            False, False, V45 / "MT3_full_luo_pseudo_g2_s953/val_scores.npy"),
        ("NI4_tr_best",       False, False, V45 / "Gen7_flagships/NI4_full_luo_g16_next2_d320/val_scores_best.npy"),
        ("DCN1_tr",           False, False, V45 / "DCN1_full_g16_d256_tabm16_g6_s991/val_scores.npy"),
        ("LUPI3_DCN_e60",     False, False, SCR / "lupi3_dcn_v2_g4_e60/val_scores.npy"),
        ("LUPI3_SLATE",       False, False, SCR / "lupi3_slatepair_v2_g4_e52/val_scores.npy"),
        # Pure Non-Neural Stage-1 GBDT!
        ("S1_LGB_384",        False, False, V70 / "s1_gbdt_384/val_S1_LGB_384_Full_g16v3.npy"),
        # Orthogonal 292k Residuals (all zero val labels!)
        ("R7_LGB",            False, True,  SCR / "r7_v060_orth/val_R7_LGB_ExactQSM.npy"),
        ("R7_XGB",            False, True,  SCR / "r7_v060_orth/val_R7_XGB_ExactQSM_d6.npy"),
        ("R7_CB",             False, True,  SCR / "r7_v060_orth/val_R7_CB_QSM_d7.npy"),
        ("R7_POP",            True,  True,  SCR / "r7_v060_orth/val_R7_POPLIGHT_LGB_QSM.npy"),
        ("R8_ET",             False, True,  SCR / "r8_v060_ndcg/val_R8_LGB_ExtraTrees_QSM.npy"),
        ("R8_XGB_LG",         False, True,  SCR / "r8_v060_ndcg/val_R8_XGB_LossGuide_QSM.npy"),
        ("R9_POP_ET",         True,  True,  SCR / "r9_v060_poplight_et/val_R9_POPLIGHT_ExtraTrees_QSM.npy"),
        ("R9_POP_CB",         True,  True,  SCR / "r9_v060_poplight_et/val_R9_POPLIGHT_CB_QSM.npy"),
    ]

    names, is_pop, is_res, cols = [], [], [], []
    for nm, ip, ir, p in catalog:
        if p.exists():
            names.append(nm); is_pop.append(ip); is_res.append(ir)
            cols.append(fc(np.load(p).astype(np.float64), m_v))
    S = np.column_stack(cols)
    is_pop = np.array(is_pop); is_res = np.array(is_res)
    M_s1 = (~is_res).sum(); M_res = is_res.sum()
    print(f"[Loaded {len(names)} clean models: {M_s1} Stage-1 ({is_pop[~is_res].sum()} Poplight) + {M_res} Residuals]")

    # Compare against v060 Stage-2 NO-CP!
    g10 = np.load(SCR.parent / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    wcp = np.load(SCR.parent / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    v60_nocp = fc(g10 - wcp, m_v)
    nd_ref = ndcg_by_group(y_v, v60_nocp, m_v, (None,))["ndcg"]
    print(f"[REF v060_S2 NO-CP (has Stage-2 XQv!)] ALL={nd_ref.mean():.5f} CLN={nd_ref[cln_f].mean():.5f} LA={nd_ref[late_v].mean():.5f} Q={qsm_loss_np(v60_nocp,y_v,m_v,all_v):.5f} Qc={qsm_loss_np(v60_nocp,y_v,m_v,cln_f):.5f} Ql={qsm_loss_np(v60_nocp,y_v,m_v,late_v):.5f}")

    # Lag-safe prior: 38% Poplight S1, 62% Full S1, 0.24 total Residual!
    w_prior = np.zeros(len(names), dtype=np.float64)
    w_prior[(~is_res) & is_pop] = 0.38 / ((~is_res) & is_pop).sum()
    w_prior[(~is_res) & (~is_pop)] = 0.62 / ((~is_res) & (~is_pop)).sum()
    w_prior[is_res] = 0.24 / is_res.sum()

    s_pr = fc(S @ w_prior, m_v)
    nd_pr = ndcg_by_group(y_v, s_pr, m_v, (None,))["ndcg"]
    print(f"[CLEAN 38-MODEL PRIOR (ZERO S2 XQv!)]  ALL={nd_pr.mean():.5f} CLN={nd_pr[cln_f].mean():.5f} LA={nd_pr[late_v].mean():.5f} Q={qsm_loss_np(s_pr,y_v,m_v,all_v):.5f} Qc={qsm_loss_np(s_pr,y_v,m_v,cln_f):.5f} Ql={qsm_loss_np(s_pr,y_v,m_v,late_v):.5f}")

    # Unified fold42 + FWD regularized non-negative simplex optimization (ONLY on ~hit_f!)
    for reg_l2 in (3000.0, 8000.0, 20000.0):
        oof = np.zeros(len(y_v), dtype=np.float64)
        ws = []
        for k in range(5):
            w = fit_nonneg_qsm_weights(S, y_v, m_v, (folds != k) & (~hit_f), w_prior, reg_l2=reg_l2, use_sum_sm=True)
            ws.append(w)
            pk = S @ w
            for f in np.flatnonzero(folds == k):
                oof[co_v[f]:co_v[f + 1]] = pk[co_v[f]:co_v[f + 1]]
        w_fw = fit_nonneg_qsm_weights(S, y_v, m_v, early_v & (~hit_f), w_prior, reg_l2=reg_l2, use_sum_sm=True)
        fwd = fc(S @ w_fw, m_v)
        oof = fc(oof, m_v)
        w_mu = np.mean(ws, axis=0)
        pop_share = w_mu[(~is_res) & is_pop].sum() / max(w_mu[~is_res].sum(), 1e-8)
        res_ratio = w_mu[is_res].sum() / max(w_mu[~is_res].sum(), 1e-8)
        nd = ndcg_by_group(y_v, oof, m_v, (None,))["ndcg"]
        ndf = ndcg_by_group(y_v, fwd, m_v, (None,))["ndcg"]
        dc, sec = paired(nd[cln_f] - nd_ref[cln_f], cluster=cl[cln_f])
        print(
            f"[OPT reg={int(reg_l2):5d} pop={100*pop_share:4.1f}% res={res_ratio:.2f}] "
            f"ALL={nd.mean():.5f} CLN={nd[cln_f].mean():.5f} (vs v60S2={dc:+.5f}±{sec:.5f}) LA={nd[late_v].mean():.5f} FWD={ndf[late_v].mean():.5f} "
            f"| Q={qsm_loss_np(oof,y_v,m_v,all_v):.5f} Qc={qsm_loss_np(oof,y_v,m_v,cln_f):.5f} Ql={qsm_loss_np(oof,y_v,m_v,late_v):.5f}",
            flush=True,
        )
        if reg_l2 == 8000.0:
            print("  --- Learned top weights (reg=8000) ---")
            for idx in np.argsort(-w_mu):
                if w_mu[idx] >= 0.005:
                    print(f"    {names[idx]:20s} ({'POP' if is_pop[idx] else 'FUL'}/{'RES' if is_res[idx] else 'S1 '}): {w_mu[idx]:.4f}")
    print(f"[DONE E15b in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
