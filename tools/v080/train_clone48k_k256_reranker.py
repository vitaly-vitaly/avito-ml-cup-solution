#!/usr/bin/env python3
"""v080 STEP 6C: Zero-Val-Label `CLONE-48K` Universal Full-Slate (`K=256`) Reranker!

Why this is a massive anti-overfitting multiplier for Stage-3:
  - Trains on **48,951 exact-test-density feeds** (4.2x bigger than a val fold!) with **ZERO val labels ever touched**!
  - Uses ONLY strictly stationary, identical-distribution Full-Slate `K=256` features:
      1. 32 Slate-Geometry + Near-Duplicate Cannibalization (`cos > 0.85/0.92`, `dup_df3/df4/df5`, `rk_cat`, `psum_cat`)
      2. Model Disagreement across ALL v080 Zero-Val-Label Stage-1 + TransGraph paradigms:
         (`S1_TabM420_KD`, `S1_TabM310_Pop`, `S1_LGB_KD420`, `S1_XGB_KD420`, `S1_CB_KD420`,
          `S1_LGB_KD310_Pop`, `S1_CB_KD310_Pop`, `TransGraph-Net v2`, `S1_LGB_384`, `S1_XGB_384`, `R11`, `v17`)
      3. Stationary Physics (`hist_taste16`, `hgran20`, `crowd8`, `lgv3` summary cols)
  - Trains 3 orthogonal tree families (`LGB Exact-QSM`, `XGB Exact-QSM`, `CatBoost QuerySoftMax`) using 80/20
    window-split smooth QSM early stopping inside `CLONE-48K`, and scores `val` & `test` zero-shot!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "12"
os.environ["OPENBLAS_NUM_THREADS"] = "12"

import argparse
import ctypes
import gc
import json
import math
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COMP = ROOT / "data/competition"
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
TG = ASSETS / "transgraph_v1"
CROWD = ASSETS / "crowd_f15_v1"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"
OUT = OUT80 / "clone48k_k256_reranker"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.v080.train_stage3_fullslate_k256_cpu import load_qsm_cpp, open_emb, scatter_k_to_full


def build_k256_universal(name: str, m: np.ndarray, y: np.ndarray | None,
                         base_s: np.ndarray, extra_raw: np.ndarray,
                         f1: np.ndarray, f2: np.ndarray, f3: np.ndarray, f4: np.ndarray, f5: np.ndarray,
                         cat: np.ndarray, stic: np.ndarray, ei: np.ndarray, emb: np.ndarray,
                         K: int = 256):
    t0 = time.time()
    N_GEO = 30
    d_ex = extra_raw.shape[1]
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    groups = np.minimum(m, K).astype(np.int32)
    tot = int(groups.sum())
    X = np.empty((tot, N_GEO + d_ex), dtype=np.float32)
    row_idx = np.empty(tot, dtype=np.int64)
    base_top = np.empty(tot, dtype=np.float32)
    y_top = np.empty(tot, dtype=np.float32) if y is not None else None

    pos = 0
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        M = e - s
        kk = int(groups[f])
        bf = base_s[s:e]
        ord_f = np.argsort(-bf, kind="mergesort")
        sel = s + ord_f[:kk]
        bs = bf[ord_f[:kk]].astype(np.float32)
        row_idx[pos:pos + kk] = sel
        base_top[pos:pos + kk] = bs
        if y is not None:
            y_top[pos:pos + kk] = y[sel]

        ex = np.exp(np.clip(bs - bs[0], -30.0, 0.0))
        psm = ex / max(float(ex.sum()), 1e-12)
        ent = float(-np.sum(psm * np.log(np.maximum(psm, 1e-12))))
        rk = np.arange(kk, dtype=np.float32)
        bs_mu, bs_sd = float(bs.mean()), float(bs.std()) + 1e-4

        eif = ei[sel]
        has_e = eif >= 0
        em = np.asarray(emb[np.maximum(eif, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= has_e[:, None].astype(np.float32)
        cos_m = em @ em.T
        cats = cat[sel]
        same_c = cats[:, None] == cats[None, :]
        upper = np.triu(np.ones((kk, kk), dtype=bool), k=1).T

        cos_hi = np.where(upper, cos_m, -2.0)
        max_hi_cos = np.where(rk > 0, np.maximum(cos_hi.max(axis=1), 0.0), 0.0)
        cnt_hi85 = (upper & (cos_m > 0.85)).sum(axis=1).astype(np.float32)
        cnt_hi92 = (upper & (cos_m > 0.92)).sum(axis=1).astype(np.float32)
        hi_bs_85 = np.where(upper & (cos_m > 0.85), bs[None, :], -1e6).max(axis=1)
        gap_hi_85 = np.where(cnt_hi85 > 0, bs - hi_bs_85, 0.0)
        hi_bs_92 = np.where(upper & (cos_m > 0.92), bs[None, :], -1e6).max(axis=1)
        gap_hi_92 = np.where(cnt_hi92 > 0, bs - hi_bs_92, 0.0)

        dup_m = (cos_m > 0.85); np.fill_diagonal(dup_m, False)
        dup_cnt = dup_m.sum(axis=1).astype(np.float32)
        f3s, f4s, f5s = f3[sel], f4[sel], f5[sel]
        dup_df3 = np.where(dup_cnt > 0, f3s - (dup_m @ f3s) / np.maximum(dup_cnt, 1.0), 0.0)
        dup_df4 = np.where(dup_cnt > 0, f4s - (dup_m @ f4s) / np.maximum(dup_cnt, 1.0), 0.0)
        dup_df5 = np.where(dup_cnt > 0, f5s - (dup_m @ f5s) / np.maximum(dup_cnt, 1.0), 0.0)

        rk_cat = (upper & same_c).sum(axis=1).astype(np.float32)
        cat_best = np.where(same_c, bs[None, :], -1e6).max(axis=1)
        gap_cat = bs - cat_best
        psum_cat = (same_c * psm[None, :]).sum(axis=1)
        f1s, f2s = f1[sel], f2[sel]
        sf2_hi = (upper & (np.abs(f2s[:, None] - f2s[None, :]) < 1e-5) & (f2s[:, None] > 1e-5)).sum(axis=1).astype(np.float32)
        sf1_hi = (upper & same_c & (np.abs(f1s[:, None] - f1s[None, :]) < 1e-5)).sum(axis=1).astype(np.float32)

        def _z(a): return np.clip((a - a.mean()) / (a.std() + 1e-4), -5.0, 5.0)

        geo = np.column_stack([
            bs, (bs - bs_mu) / bs_sd, bs - bs[0], bs - (bs[1] if kk > 1 else bs[0]),
            bs - bs[min(4, kk - 1)], psm, np.log1p(rk), rk / max(kk, 1),
            np.full(kk, ent, dtype=np.float32), np.full(kk, math.log(max(M, 1)), dtype=np.float32),
            (stic[sel] == 0).astype(np.float32), np.log1p(np.maximum(stic[sel], 0.0)),
            max_hi_cos, np.log1p(cnt_hi85), np.log1p(cnt_hi92), gap_hi_85, gap_hi_92,
            np.log1p(dup_cnt), dup_df3, dup_df4, dup_df5,
            np.log1p(rk_cat), gap_cat, psum_cat, np.log1p(sf2_hi), np.log1p(sf1_hi),
            _z(f1s), _z(f4s), _z(f5s), _z(f3s),
        ]).astype(np.float32)
        X[pos:pos + kk, :N_GEO] = geo
        X[pos:pos + kk, N_GEO:] = np.clip(extra_raw[sel], -8.0, 8.0)
        pos += kk

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  [clone48k_K{K}:{name:8s}] tot={tot:,} X={X.shape} in {time.time()-t0:.1f}s", flush=True)
    return X, groups, row_idx, base_top, y_top


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2-tag", default="v080_s2")
    ap.add_argument("--mode", default="solo")
    ap.add_argument("--tg-tag", default="tgv22_exactnull_s42")
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    t0 = time.time()

    # Load CLONE-48K slice (shard % 6 == 0)
    m292 = np.load(TG / "train_292k_m.npy").astype(np.int32)
    ws = np.load(TG / "train_292k_win_shard.npy")
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    ho_ws = ws[ho_f]
    ho_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    ho_m = m292[ho_f]
    ho_y = np.load(TG / "train_292k_y.npy")[ho_rows]
    ho_pr = fc(np.load(TG / "train_292k_l6m6_prior.npy")[ho_rows].astype(np.float64), ho_m)

    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy")
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    _, _, late_v = val_splits(str(NN))

    anc_v = fc(np.load(OUT80 / f"stage2_anchors/val_{a.s2_tag}_{a.mode}.npy").astype(np.float64), vm)
    anc_t = fc(np.load(OUT80 / f"stage2_anchors/test_{a.s2_tag}_{a.mode}.npy").astype(np.float64), tm)

    # Collect aligned zero-val-label model disagreements across CLONE-48K, Val, Test!
    m_specs = [
        ("TabM420_KD",
         OUT80 / "s1_tabm_dcn_kd/clone48k_S1_TabM420_Full_KD_ens2.npy" if (OUT80 / "s1_tabm_dcn_kd/clone48k_S1_TabM420_Full_KD_ens2.npy").exists()
         else OUT80 / "s1_tabm_dcn_kd/clone48k_S1_TabM420_Full_KD_s101.npy",
         OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_KD_ens2.npy" if (OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_KD_ens2.npy").exists()
         else OUT80 / "s1_tabm_dcn_kd/val_S1_TabM420_Full_KD_s101.npy",
         OUT80 / "s1_tabm_dcn_kd/test_S1_TabM420_Full_KD_ens2.npy" if (OUT80 / "s1_tabm_dcn_kd/test_S1_TabM420_Full_KD_ens2.npy").exists()
         else OUT80 / "s1_tabm_dcn_kd/test_S1_TabM420_Full_KD_s101.npy"),
        ("TabM310_Pop",
         OUT80 / "s1_tabm_dcn_kd/clone48k_S1_TabM310_Pop_KD_ens2.npy" if (OUT80 / "s1_tabm_dcn_kd/clone48k_S1_TabM310_Pop_KD_ens2.npy").exists()
         else OUT80 / "s1_tabm_dcn_kd/clone48k_S1_TabM310_Pop_KD_s301.npy",
         OUT80 / "s1_tabm_dcn_kd/val_S1_TabM310_Pop_KD_ens2.npy" if (OUT80 / "s1_tabm_dcn_kd/val_S1_TabM310_Pop_KD_ens2.npy").exists()
         else OUT80 / "s1_tabm_dcn_kd/val_S1_TabM310_Pop_KD_s301.npy",
         OUT80 / "s1_tabm_dcn_kd/test_S1_TabM310_Pop_KD_ens2.npy" if (OUT80 / "s1_tabm_dcn_kd/test_S1_TabM310_Pop_KD_ens2.npy").exists()
         else OUT80 / "s1_tabm_dcn_kd/test_S1_TabM310_Pop_KD_s301.npy"),
        ("LGB_KD420", OUT80 / "s1_trees_kd_420/clone48k_S1_LGB_KD420_Full.npy", OUT80 / "s1_trees_kd_420/val_S1_LGB_KD420_Full.npy", OUT80 / "s1_trees_kd_420/test_S1_LGB_KD420_Full.npy"),
        ("XGB_KD420", OUT80 / "s1_trees_kd_420/clone48k_S1_XGB_KD420_Full.npy", OUT80 / "s1_trees_kd_420/val_S1_XGB_KD420_Full.npy", OUT80 / "s1_trees_kd_420/test_S1_XGB_KD420_Full.npy"),
        ("CB_KD420", OUT80 / "s1_trees_kd_420/clone48k_S1_CB_KD420_Full.npy", OUT80 / "s1_trees_kd_420/val_S1_CB_KD420_Full.npy", OUT80 / "s1_trees_kd_420/test_S1_CB_KD420_Full.npy"),
        ("LGB_KD310_P", OUT80 / "s1_trees_kd_420/clone48k_S1_LGB_KD310_Pop.npy", OUT80 / "s1_trees_kd_420/val_S1_LGB_KD310_Pop.npy", OUT80 / "s1_trees_kd_420/test_S1_LGB_KD310_Pop.npy"),
        ("CB_KD310_P", OUT80 / "s1_trees_kd_420/clone48k_S1_CB_KD310_Pop.npy", OUT80 / "s1_trees_kd_420/val_S1_CB_KD310_Pop.npy", OUT80 / "s1_trees_kd_420/test_S1_CB_KD310_Pop.npy"),
        ("R14_LGB", OUT80 / "r14_422_orth/clone48k_R14_LGB_422_Full.npy", OUT80 / "r14_422_orth/val_R14_LGB_422_Full.npy", OUT80 / "r14_422_orth/test_R14_LGB_422_Full.npy"),
        ("R14_XGB", OUT80 / "r14_422_orth/clone48k_R14_XGB_422_Full.npy", OUT80 / "r14_422_orth/val_R14_XGB_422_Full.npy", OUT80 / "r14_422_orth/test_R14_XGB_422_Full.npy"),
        ("R14_CB", OUT80 / "r14_422_orth/clone48k_R14_CB_422_Full.npy", OUT80 / "r14_422_orth/val_R14_CB_422_Full.npy", OUT80 / "r14_422_orth/test_R14_CB_422_Full.npy"),
        ("TGv2", OUT80 / f"{a.tg_tag}/clone48k_tgv2.npy", OUT80 / f"{a.tg_tag}/val_tgv2.npy", OUT80 / f"{a.tg_tag}/test_tgv2.npy"),
        ("LGB_384", ASSETS / "s1_gbdt_384/clone48k_S1_LGB_384_Full_g16v3.npy", ASSETS / "s1_gbdt_384/val_S1_LGB_384_Full_g16v3.npy", ASSETS / "s1_gbdt_384/test_S1_LGB_384_Full_g16v3.npy"),
        ("XGB_384", ASSETS / "s1_gbdt_384/clone48k_S1_XGB_384_Full_g16v3.npy", ASSETS / "s1_gbdt_384/val_S1_XGB_384_Full_g16v3.npy", ASSETS / "s1_gbdt_384/test_S1_XGB_384_Full_g16v3.npy"),
        ("LGB_274_P", ASSETS / "s1_gbdt_384/clone48k_S1_LGB_274_Poplight.npy", ASSETS / "s1_gbdt_384/val_S1_LGB_274_Poplight.npy", ASSETS / "s1_gbdt_384/test_S1_LGB_274_Poplight.npy"),
    ]
    ho_ex, va_ex, te_ex, used = [], [], [], []
    # Also form strong CLONE-48K base score by blending ho_pr + available v080 OOF models!
    ho_base = ho_pr.copy()
    for nm, hp, vp, tp in m_specs:
        if not (hp.exists() and vp.exists() and tp.exists()):
            continue
        ah = np.load(hp).astype(np.float64)
        av = np.load(vp).astype(np.float64)
        at = np.load(tp).astype(np.float64)
        if nm == "TGv2":
            ho_base = ho_base + 0.35 * ah
            ho_ex.append(ah[:, None]); va_ex.append(av[:, None]); te_ex.append(at[:, None])
        else:
            ah_c = fc(ah, ho_m); av_c = fc(av, vm); at_c = fc(at, tm)
            ho_ex.append((ah_c - ho_pr)[:, None]); va_ex.append((av_c - anc_v)[:, None]); te_ex.append((at_c - anc_t)[:, None])
        used.append(nm)
    ho_base = fc(ho_base, ho_m)

    # Append identical stationary physics: hist_taste16 + hgran20 + crowd8 + lgv3 summary!
    lg_cols = [0, 1, 2, 3, 5, 6, 12, 23, 35, 36, 40, 42, 44, 45]
    ho_ex.extend([
        np.load(FRESH / "train_292k_hist_taste16.npy", mmap_mode="r")[ho_rows],
        np.load(FRESH / "train_292k_hgran20.npy", mmap_mode="r")[ho_rows],
        np.load(CROWD / "train_292k_crowd8.npy", mmap_mode="r")[ho_rows],
        np.load(TG / "train_292k_lgv3_48.npy", mmap_mode="r")[ho_rows][:, lg_cols],
    ])
    va_ex.extend([
        np.load(FRESH / "val_hist_taste16.npy"),
        np.load(ASSETS / "hgran20_v1/val_hgran20.npy"),
        np.load(CROWD / "val_crowd8.npy"),
        np.load(TG / "val_lgv3_48.npy")[:, lg_cols],
    ])
    te_ex.extend([
        np.load(FRESH / "test_hist_taste16.npy"),
        np.load(ASSETS / "hgran20_v1/test_hgran20.npy"),
        np.load(CROWD / "test_crowd8.npy"),
        np.load(TG / "test_lgv3_48.npy")[:, lg_cols],
    ])
    E_ho = np.hstack(ho_ex).astype(np.float32)
    E_va = np.hstack(va_ex).astype(np.float32)
    E_te = np.hstack(te_ex).astype(np.float32)
    print(f"=== v080 CLONE-48K Universal K=256 Reranker | models={used} | extra={E_ho.shape[1]} ===", flush=True)

    X_ho, g_ho, r_ho, b_ho, y_ho = build_k256_universal(
        "clone48k", ho_m, ho_y, ho_base, E_ho,
        np.load(TG / "train_292k_f1.npy", mmap_mode="r")[ho_rows],
        np.load(TG / "train_292k_f2.npy", mmap_mode="r")[ho_rows],
        np.load(TG / "train_292k_f3.npy", mmap_mode="r")[ho_rows],
        np.load(TG / "train_292k_f4.npy", mmap_mode="r")[ho_rows],
        np.load(TG / "train_292k_f5.npy", mmap_mode="r")[ho_rows],
        np.load(TG / "train_292k_cat.npy", mmap_mode="r")[ho_rows],
        np.load(TG / "train_292k_stic.npy", mmap_mode="r")[ho_rows],
        np.load(TG / "train_292k_eidx_compact.npy", mmap_mode="r")[ho_rows],
        np.load(TG / "train_292k_emb_compact.npy"), K=256,
    )
    X_va, g_va, r_va, b_va, _ = build_k256_universal(
        "val", vm, None, anc_v, E_va,
        np.load(F32 / "val_f1.npy"), np.load(F32 / "val_f2.npy"), np.load(F32 / "val_f3.npy"),
        np.load(F32 / "val_f4.npy"), np.load(F32 / "val_f5.npy"),
        np.load(NN / "val/category_id.npy"), np.load(NN / "val/st_ic.npy"),
        np.load(NN / "val/item_id__embedding_idx.npy"), open_emb("val"), K=256,
    )
    X_te, g_te, r_te, b_te, _ = build_k256_universal(
        "test", tm, None, anc_t, E_te,
        np.load(F32 / "test_f1.npy"), np.load(F32 / "test_f2.npy"), np.load(F32 / "test_f3.npy"),
        np.load(F32 / "test_f4.npy"), np.load(F32 / "test_f5.npy"),
        np.load(NN / "test/category_id.npy"), np.load(NN / "test/st_ic.npy"),
        np.load(NN / "test/item_id__embedding_idx.npy"), open_emb("test"), K=256,
    )

    # Split CLONE-48K 80/20 internally by window (strictly ZERO val labels!)
    u_ws = np.unique(ho_ws)
    es_ws = u_ws[-max(1, len(u_ws) // 5):]
    is_es = np.isin(ho_ws, es_ws)
    co_kh = np.r_[0, np.cumsum(g_ho, dtype=np.int64)]
    tr_f = np.flatnonzero(~is_es); es_f = np.flatnonzero(is_es)
    tr_r = np.concatenate([np.arange(co_kh[f], co_kh[f + 1], dtype=np.int64) for f in tr_f])
    es_r = np.concatenate([np.arange(co_kh[f], co_kh[f + 1], dtype=np.int64) for f in es_f])
    g_tr, g_es = g_ho[tr_f], g_ho[es_f]
    obj_l, obj_x = load_qsm_cpp(g_tr, y_ho[tr_r], threads=a.threads)

    # 1. LGB Exact-QSM
    dtr = lgb.Dataset(X_ho[tr_r], label=y_ho[tr_r], init_score=b_ho[tr_r].astype(np.float64), free_raw_data=True)
    des = lgb.Dataset(X_ho[es_r], label=y_ho[es_r], init_score=b_ho[es_r].astype(np.float64), reference=dtr, free_raw_data=True)
    bl = lgb.train(
        dict(objective=obj_l, boosting_type="gbdt", num_leaves=63, max_depth=8, min_data_in_leaf=300,
             learning_rate=0.035, feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=50.0, max_bin=127, num_threads=a.threads, seed=8081, verbose=-1),
        dtr, num_boost_round=1000, valid_sets=[des],
        feval=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), y_ho[es_r], g_es, g_es > 0)), False),
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(200)],
    )
    pl_v = scatter_k_to_full(bl.predict(X_va, num_iteration=bl.best_iteration), r_va, len(vy), vm)
    pl_t = scatter_k_to_full(bl.predict(X_te, num_iteration=bl.best_iteration), r_te, int(tm.sum()), tm)

    # 2. XGB Exact-QSM
    dtr_x = xgb.DMatrix(X_ho[tr_r], label=y_ho[tr_r], base_margin=b_ho[tr_r])
    des_x = xgb.DMatrix(X_ho[es_r], label=y_ho[es_r], base_margin=b_ho[es_r])
    bx = xgb.train(
        dict(tree_method="hist", max_depth=6, min_child_weight=200.0, eta=0.035, subsample=0.80,
             colsample_bytree=0.50, reg_lambda=55.0, max_bin=128, nthread=a.threads, seed=8082, disable_default_eval_metric=1),
        dtr_x, num_boost_round=900, obj=obj_x,
        custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), y_ho[es_r], g_es, g_es > 0))),
        evals=[(des_x, "es")], early_stopping_rounds=50, verbose_eval=200,
    )
    bix = bx.best_iteration + 1
    px_v = scatter_k_to_full(bx.predict(xgb.DMatrix(X_va), iteration_range=(0, bix)), r_va, len(vy), vm)
    px_t = scatter_k_to_full(bx.predict(xgb.DMatrix(X_te), iteration_range=(0, bix)), r_te, int(tm.sum()), tm)

    # 3. CatBoost QuerySoftMax (exact per-feed normalized QSM!)
    tr_pos = np.add.reduceat(y_ho[tr_r].astype(np.float64), np.r_[0, np.cumsum(g_tr[:-1], dtype=np.int64)])
    es_pos = np.add.reduceat(y_ho[es_r].astype(np.float64), np.r_[0, np.cumsum(g_es[:-1], dtype=np.int64)])
    tr_lbl = np.where(np.repeat(tr_pos > 0, g_tr), y_ho[tr_r] / np.maximum(np.repeat(tr_pos, g_tr), 1.0).astype(np.float32), 0.0)
    es_lbl = np.where(np.repeat(es_pos > 0, g_es), y_ho[es_r] / np.maximum(np.repeat(es_pos, g_es), 1.0).astype(np.float32), 0.0)
    p_tr_cb = Pool(X_ho[tr_r], label=tr_lbl, group_id=np.repeat(np.arange(len(g_tr), dtype=np.int32), g_tr), weight=np.repeat((tr_pos > 0).astype(np.float32), g_tr), baseline=b_ho[tr_r])
    p_es_cb = Pool(X_ho[es_r], label=es_lbl, group_id=np.repeat(np.arange(len(g_es), dtype=np.int32), g_es), weight=np.repeat((es_pos > 0).astype(np.float32), g_es), baseline=b_ho[es_r])
    cb = CatBoostRanker(
        loss_function="QuerySoftMax", eval_metric="QuerySoftMax", iterations=1000, learning_rate=0.04,
        depth=6, l2_leaf_reg=35.0, rsm=0.55, border_count=128, thread_count=a.threads, random_seed=8083, verbose=200,
    )
    cb.fit(p_tr_cb, eval_set=p_es_cb, early_stopping_rounds=60, use_best_model=True)
    pc_v = scatter_k_to_full(cb.predict(X_va), r_va, len(vy), vm)
    pc_t = scatter_k_to_full(cb.predict(X_te), r_te, int(tm.sum()), tm)

    ens_v = 0.40 * pl_v + 0.30 * px_v + 0.30 * pc_v
    ens_t = 0.40 * pl_t + 0.30 * px_t + 0.30 * pc_t
    np.save(OUT / f"val_clone48k_k256_{a.s2_tag}_{a.mode}.npy", ens_v.astype(np.float32))
    np.save(OUT / f"test_clone48k_k256_{a.s2_tag}_{a.mode}.npy", ens_t.astype(np.float32))

    # Zero-shot evaluation on VAL!
    nd0 = ndcg_by_group(vy, anc_v, vm, (None,))["ndcg"]
    q0 = float(qsm_loss_np(anc_v, vy, vm, vm > 0))
    for wt in (0.15, 0.30, 0.50):
        sv = anc_v + wt * ens_v
        nd1 = ndcg_by_group(vy, sv, vm, (None,))["ndcg"]
        q1 = float(qsm_loss_np(sv, vy, vm, vm > 0))
        print(f"  [ZERO-SHOT VAL +{wt:.2f}*CLONE48K_K256] ALL={nd1.mean():.5f} ({nd1.mean()-nd0.mean():+.5f}) LA={nd1[late_v].mean()-nd0[late_v].mean():+.5f} dQ={q1-q0:+.5f}", flush=True)
    print(f"[DONE CLONE-48K K=256 Reranker in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
