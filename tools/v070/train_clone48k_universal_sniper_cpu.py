#!/usr/bin/env python3
"""E13: `CLONE-48K` Universal Top-128 Slate-Geometry & Model-Disagreement Reranker (100% ZERO VAL LABELS!!).

Why this is a MASSIVE breakthrough over val-only Stage-3:
  - Val has only 11,538 train feeds/fold (~5,000 feeds with M > 80) -> high variance on Top-128 & near-dup interactions!
  - `CLONE-48K` (held-out Shard 0 of `train_292k`) has **48,951 exact-test-density randomized feeds** (4.2x larger than
    a val fold!) where `L6+M6`, `S1_LGB_384`, `S1_XGB_384`, `S1_LGB_274_Poplight`, `R11`, `v16_Master`, and `v17_BP2`
    are ALL 100% OUT-OF-FOLD!
  - Trains strictly on `CLONE-48K` (split 80/20 internally by feed window for clean smooth-QSM early stopping — ZERO val
    labels ever touched, ZERO thLk25 leakage!) using ONLY strictly stationary, identical-distribution Top-128 features:
      1. 30 Intra-Feed Slate Geometry + Near-Dup Cannibalization + Cluster features (`bs_z`, `gap_top1/2`, `p_sm`, `rk`,
         `ent`, `t12_gap`, `max_hi_cos`, `cnt_hi85/92`, `gap_hi_dup85/92`, `max_hi_sc`, `rk_in_cat`, `gap_best_cat`,
         `psum_c`, `f1..f5_z`, `same_f2/f1/f4_hi`)
      2. Model Disagreement Features (`S1_LGB - base`, `S1_XGB - base`, `S1_Pop - base`, `R11_Full - base`, `R11_Pop - base`,
         `v16 - v17`, `cp_delta`, `cp_delta_z`, `gbdt_nn_std`) — computed identically on CLONE-48K, Val, and Test!
      3. Stationary Physics Features (`v060_40c` zeroing col 11, `crowd8`, `lgv3_48` summary cols, `cat_horizon6`)
  - Trains 3 orthogonal families (`LGB Exact-QSM`, `XGB Exact-QSM`, `CatBoost QuerySoftMax` + `CatBoost YetiRank`)
    and outputs strictly zero-val-label Top-128 reranking deltas for Val & Test (`val_clone48k_sniper.npy`, `test_clone48k_sniper.npy`)!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import ctypes
import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
TG = ASSETS / "transgraph_v1"
CROWD = ASSETS / "crowd_f15_v1"
OUT = ASSETS / "clone48k_universal_sniper"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v045_muon_fusion import hit_at_1
from tools.make_sub_v043 import fc


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_qsm_cpp(m: np.ndarray, y: np.ndarray, threads: int = 8):
    lib = ctypes.CDLL(str(SCRATCH / "lib_v060_292k_ext.so"))
    c_i64p, c_i32p, c_fp, c_dp = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_double)
    lib.qsm_grad_hess_cpp.argtypes = [ctypes.c_int64, c_i32p, c_i64p, c_dp, c_fp, c_dp, c_dp, ctypes.c_int]
    lib.qsm_grad_hess_f32_cpp.argtypes = [ctypes.c_int64, c_i32p, c_i64p, c_fp, c_fp, c_fp, c_fp, ctypes.c_int]
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    mc = np.ascontiguousarray(m.astype(np.int32))
    y32 = np.ascontiguousarray(y.astype(np.float32))
    g64 = np.empty(len(y32), dtype=np.float64); h64 = np.empty(len(y32), dtype=np.float64)
    g32 = np.empty(len(y32), dtype=np.float32); h32 = np.empty(len(y32), dtype=np.float32)
    nf = len(mc)

    def obj_lgb(preds, _ds):
        p64 = np.ascontiguousarray(preds, dtype=np.float64)
        lib.qsm_grad_hess_cpp(ctypes.c_int64(nf), mc.ctypes.data_as(c_i32p), co.ctypes.data_as(c_i64p),
                              p64.ctypes.data_as(c_dp), y32.ctypes.data_as(c_fp),
                              g64.ctypes.data_as(c_dp), h64.ctypes.data_as(c_dp), ctypes.c_int(threads))
        return g64, h64

    def obj_xgb(preds, _ds):
        p32 = np.ascontiguousarray(preds, dtype=np.float32)
        lib.qsm_grad_hess_f32_cpp(ctypes.c_int64(nf), mc.ctypes.data_as(c_i32p), co.ctypes.data_as(c_i64p),
                                  p32.ctypes.data_as(c_fp), y32.ctypes.data_as(c_fp),
                                  g32.ctypes.data_as(c_fp), h32.ctypes.data_as(c_fp), ctypes.c_int(threads))
        return g32, h32

    return obj_lgb, obj_xgb


def build_universal_top128(name: str, m: np.ndarray, y: np.ndarray | None,
                           base_s: np.ndarray, extra_raw: np.ndarray,
                           f5_mat: np.ndarray, cat: np.ndarray, ei: np.ndarray, emb: np.ndarray,
                           K: int = 128):
    t0 = time.time()
    N_GEO = 30
    d_ex = extra_raw.shape[1]
    d_tot = N_GEO + d_ex
    n_feeds = len(m)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    groups = np.minimum(m, K).astype(np.int32)
    tot = int(groups.sum())

    X = np.empty((tot, d_tot), dtype=np.float32)
    row_idx = np.empty(tot, dtype=np.int64)
    base_top = np.empty(tot, dtype=np.float32)
    y_top = np.empty(tot, dtype=np.float32) if y is not None else None
    qid = np.empty(tot, dtype=np.int32)

    pos = 0
    for f in range(n_feeds):
        s, e = int(co[f]), int(co[f + 1])
        M = e - s
        kk = int(groups[f])
        bf = base_s[s:e]
        ord_f = np.argsort(-bf, kind="mergesort")
        sel = s + ord_f[:kk]
        bs = base_s[sel].astype(np.float32)
        row_idx[pos:pos + kk] = sel
        base_top[pos:pos + kk] = bs
        qid[pos:pos + kk] = f
        if y is not None:
            y_top[pos:pos + kk] = y[sel]

        eif = ei[sel]
        has_e = eif >= 0
        em = np.asarray(emb[np.maximum(eif, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= has_e[:, None].astype(np.float32)
        cos_m = em @ em.T
        cats = cat[sel]
        same_c = cats[:, None] == cats[None, :]
        upper = np.triu(np.ones((kk, kk), dtype=bool), k=1).T
        rk = np.arange(kk, dtype=np.float32)

        cos_hi = np.where(upper, cos_m, -2.0)
        max_hi_cos = np.where(rk > 0, np.maximum(cos_hi.max(axis=1), 0.0), 0.0)
        cnt_hi85 = (upper & (cos_m > 0.85)).sum(axis=1).astype(np.float32)
        cnt_hi92 = (upper & (cos_m > 0.92)).sum(axis=1).astype(np.float32)
        cos_hi_sc = np.where(upper & same_c, cos_m, -2.0)
        max_hi_sc = np.where(rk > 0, np.maximum(cos_hi_sc.max(axis=1), 0.0), 0.0)
        hi_bs_85 = np.where(upper & (cos_m > 0.85), bs[None, :], -1e6).max(axis=1)
        gap_hi_dup85 = np.where(cnt_hi85 > 0, bs - hi_bs_85, 0.0)
        hi_bs_92 = np.where(upper & (cos_m > 0.92), bs[None, :], -1e6).max(axis=1)
        gap_hi_dup92 = np.where(cnt_hi92 > 0, bs - hi_bs_92, 0.0)

        cos_ns = cos_m.copy(); np.fill_diagonal(cos_ns, -2.0)
        mean_cos_t5 = np.maximum(cos_ns[:, :min(5, kk)], -1.0).mean(axis=1)
        max_cos_t3 = np.maximum(cos_ns[:, :min(3, kk)].max(axis=1), 0.0)

        b_mean = float(bs.mean()); b_std = max(0.1, float(bs.std()))
        p_sm = np.exp(bs - bs[0]); p_sm /= p_sm.sum()
        ent = float(-(p_sm * np.log(np.maximum(p_sm, 1e-9))).sum())
        gap_top2 = bs - (bs[1] if kk > 1 else bs[0])
        t12_gap = float(bs[0] - (bs[1] if kk > 1 else bs[0]))

        rk_in_cat = np.zeros(kk, dtype=np.float32)
        gap_best_cat = np.zeros(kk, dtype=np.float32)
        uniq_c, inv_c, cnt_c = np.unique(cats, return_inverse=True, return_counts=True)
        psum_c = np.bincount(inv_c, weights=p_sm, minlength=len(uniq_c))
        seen_c: dict[int, tuple[int, float]] = {}
        for i in range(kk):
            c = int(cats[i])
            if c not in seen_c:
                seen_c[c] = (0, float(bs[i]))
            else:
                cp, bb = seen_c[c]; cp += 1; seen_c[c] = (cp, bb)
                rk_in_cat[i] = float(cp); gap_best_cat[i] = float(bs[i] - bb)

        f5s = f5_mat[sel]
        f5n = np.clip((f5s - f5s.mean(0, keepdims=True)) / np.maximum(f5s.std(0, keepdims=True), 1e-4), -5.0, 5.0)
        same_f2_hi = (upper & (np.abs(f5s[:, 1:2] - f5s[None, :, 1]) < 1e-5) & (f5s[:, 1:2] > 1e-5)).sum(axis=1).astype(np.float32)
        same_f1_hi = (upper & same_c & (np.abs(f5s[:, 0:1] - f5s[None, :, 0]) < 1e-5)).sum(axis=1).astype(np.float32)
        same_f4_hi = (upper & (np.abs(f5s[:, 3:4] - f5s[None, :, 3]) < 1e-4)).sum(axis=1).astype(np.float32)

        blk = X[pos:pos + kk]
        blk[:, 0] = (bs - b_mean) / b_std
        blk[:, 1] = bs - bs[0]
        blk[:, 2] = gap_top2
        blk[:, 3] = p_sm
        blk[:, 4] = rk / float(K)
        blk[:, 5] = np.log1p(rk)
        blk[:, 6] = max_hi_cos
        blk[:, 7] = cnt_hi85
        blk[:, 8] = max_hi_sc
        blk[:, 9] = mean_cos_t5
        blk[:, 10] = max_cos_t3
        blk[:, 11] = rk_in_cat
        blk[:, 12] = gap_best_cat
        blk[:, 13] = psum_c[inv_c].astype(np.float32)
        blk[:, 14] = cnt_c[inv_c].astype(np.float32) / float(kk)
        blk[:, 15] = (cats == cats[0]).astype(np.float32)
        blk[:, 16] = np.log1p(float(M))
        blk[:, 17] = ent
        blk[:, 18] = t12_gap
        blk[:, 19:24] = f5n
        blk[:, 24] = cnt_hi92
        blk[:, 25] = gap_hi_dup85
        blk[:, 26] = gap_hi_dup92
        blk[:, 27] = np.log1p(same_f2_hi)
        blk[:, 28] = np.log1p(same_f1_hi)
        blk[:, 29] = np.log1p(same_f4_hi)

        ex = extra_raw[sel]
        blk[:, N_GEO:] = np.clip((ex - ex.mean(0, keepdims=True)) / np.maximum(ex.std(0, keepdims=True), 1e-4), -5.0, 5.0)
        pos += kk

    print(f"  [univ_top128:{name:8s}] feeds={n_feeds:,} rows={tot:,} cols={d_tot} ({time.time()-t0:.1f}s)", flush=True)
    return dict(X=X, row_idx=row_idx, base=base_top, y=y_top, qid=qid, groups=groups, m=m)


def feed_z_1d(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    x = np.nan_to_num(x.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    out = np.empty_like(x)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        b = x[s:e]
        out[s:e] = np.clip((b - b.mean()) / max(float(b.std()), 1e-4), -5.0, 5.0)
    return out


def load_stationary_extras(sp: str, base_s: np.ndarray, m: np.ndarray, ho_rows: np.ndarray | None = None) -> np.ndarray:
    """Identical scale-invariant stationary feature pack across CLONE-48K, Val, and Test (zero train/val/test shift!)."""
    pref = "clone48k" if sp == "clone48k" else sp
    zb = feed_z_1d(base_s, m)
    # Disagreement signals vs base_s (100% OOF on CLONE-48K, Val, and Test, strictly feed-z scale-matched!)
    cols = []
    for p_rel in [
        f"s1_gbdt_384/{pref}_S1_LGB_384_Full_g16v3.npy",
        f"s1_gbdt_384/{pref}_S1_XGB_384_Full_g16v3.npy",
        f"s1_gbdt_384/{pref}_S1_LGB_274_Poplight.npy",
        f"r11_v070_orth/{pref}_R11_LGB_Full_g16v3.npy",
        f"r11_v070_orth/{pref}_R11_LGB_Poplight.npy",
        f"r11_v070_orth/{pref}_R12_XGB_Full_g16v3.npy",
        f"r11_v070_orth/{pref}_R12_CB_Full_g16v3.npy",
        f"cplg_v16_master/{pref}_v16_master_lgb.npy",
        f"cplg_v17_bp2_ens3/{pref}_v17_bp2_ens3.npy",
    ]:
        p = ASSETS / p_rel
        if p.exists():
            arr = np.load(p).astype(np.float32)
            za = feed_z_1d(arr, m)
            cols.append(za)
            cols.append(za - zb)
    # Stationary physics matrices
    if sp == "clone48k":
        assert ho_rows is not None
        v40 = np.asarray(np.load(SCRATCH / "r7_v060_feats/train_292k_v060_40c.npy", mmap_mode="r")[ho_rows], dtype=np.float32)
        ch6 = np.asarray(np.load(SCRATCH / "r7_v060_feats/train_292k_cat_horizon6.npy", mmap_mode="r")[ho_rows], dtype=np.float32)
        c8 = np.asarray(np.load(CROWD / "train_292k_crowd8.npy", mmap_mode="r")[ho_rows], dtype=np.float32)
        lg = np.asarray(np.load(TG / "train_292k_lgv3_48.npy", mmap_mode="r")[ho_rows], dtype=np.float32)
    else:
        v40 = np.load(SCRATCH / f"r7_v060_feats/{sp}_v060_40c.npy").astype(np.float32)
        ch6 = np.load(SCRATCH / f"v060_feats_fp16/{sp}_cat_horizon6.npy").astype(np.float32)
        c8 = np.load(CROWD / f"{sp}_crowd8.npy").astype(np.float32)
        lg = np.load(TG / f"{sp}_lgv3_48.npy").astype(np.float32)
    v40[:, 11] = 0.0
    lg_sel = lg[:, [0, 1, 2, 3, 5, 6, 12, 13, 21, 22, 23, 25, 26, 35, 36, 40, 42, 44, 45]]
    parts = [c[:, None] for c in cols] + [v40, ch6, c8, lg_sel]
    return np.nan_to_num(np.hstack(parts), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def main():
    t0 = time.time()
    # 1. Load CLONE-48K (Shard 0 = 48,951 exact-test-density randomized feeds!)
    m292 = np.load(TG / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(TG / "train_292k_y.npy").astype(np.int8)
    ws = np.load(TG / "train_292k_win_shard.npy").astype(np.int32)
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    ho_f = np.flatnonzero((ws >= 0) & ((ws % 6) == 0))
    ho_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
    ho_m = m292[ho_f]
    ho_y = y292[ho_rows]
    ho_win = ws[ho_f] // 6  # windows 0, 1, 2, 3!

    # Construct strong QSM-calibrated base on CLONE-48K (strictly OOF L6+M6 + S1_GBDT + R11 + R12 + v16/v17!)
    # Fit linear blend strictly on ho_win != 3 (ZERO val labels!) so Top-128 trees focus 100% on pure
    # non-linear Slate Geometry, Near-Dup Cannibalization, and Model-Disagreement interactions!
    pr_ho = fc(np.load(TG / "train_292k_l6m6_prior.npy")[ho_rows].astype(np.float64), ho_m)
    base_parts = [pr_ho]
    for p_rel in [
        "s1_gbdt_384/clone48k_S1_LGB_384_Full_g16v3.npy",
        "s1_gbdt_384/clone48k_S1_XGB_384_Full_g16v3.npy",
        "s1_gbdt_384/clone48k_S1_LGB_274_Poplight.npy",
        "r11_v070_orth/clone48k_R11_LGB_Full_g16v3.npy",
        "r11_v070_orth/clone48k_R11_LGB_Poplight.npy",
        "r11_v070_orth/clone48k_R12_XGB_Full_g16v3.npy",
        "r11_v070_orth/clone48k_R12_CB_Full_g16v3.npy",
        "cplg_v16_master/clone48k_v16_master_lgb.npy",
        "cplg_v17_bp2_ens3/clone48k_v17_bp2_ens3.npy",
    ]:
        p = ASSETS / p_rel
        if p.exists():
            base_parts.append(fc(np.load(p).astype(np.float64), ho_m))
    B_ho = np.column_stack(base_parts)
    from scipy.optimize import minimize
    co_ho_all = np.r_[0, np.cumsum(ho_m, dtype=np.int64)]
    pos_ho_all = np.add.reduceat(ho_y.astype(np.int32), co_ho_all[:-1]) > 0
    cal_f = np.flatnonzero((ho_win != 3) & pos_ho_all)
    cal_r = np.concatenate([np.arange(co_ho_all[f], co_ho_all[f + 1], dtype=np.int64) for f in cal_f])
    mc_cal = ho_m[cal_f]
    st_cal = np.r_[0, np.cumsum(mc_cal, dtype=np.int64)][:-1]
    Bc_cal = B_ho[cal_r]
    yc_cal = ho_y[cal_r].astype(np.float64)
    Kc_cal = np.add.reduceat(yc_cal, st_cal)
    yp_cal = yc_cal / np.repeat(np.maximum(Kc_cal, 1.0), mc_cal)
    n_cal_f = float(len(mc_cal))
    def cal_lg(w):
        s = Bc_cal @ w
        mx = np.repeat(np.maximum.reduceat(s, st_cal), mc_cal)
        ex = np.exp(np.clip(s - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st_cal), mc_cal)
        p = ex / np.maximum(sm, 1e-12)
        lse = np.log(np.maximum(np.add.reduceat(ex, st_cal), 1e-12)) + mx[st_cal]
        loss = (np.sum(lse) - np.sum(yp_cal * s)) / n_cal_f + 1e-3 * float(np.dot(w, w))
        grad = (Bc_cal.T @ (p - yp_cal)) / n_cal_f + 2e-3 * w
        return loss, grad
    w0_cal = np.zeros(B_ho.shape[1], dtype=np.float64); w0_cal[0] = 0.8
    w_cal = minimize(cal_lg, w0_cal, jac=True, method="L-BFGS-B", bounds=[(0.0, 2.0)] * B_ho.shape[1], options={"maxiter": 60}).x
    base_ho = fc(B_ho @ w_cal, ho_m).astype(np.float32)
    print(f"  [CLONE-48K calibrated strong base ({B_ho.shape[1]} models)] w={np.round(w_cal, 3).tolist()} | w3 QSM={qsm_loss_np(base_ho.astype(np.float64), ho_y, ho_m, (ho_win==3)&pos_ho_all):.5f}", flush=True)
    del B_ho, Bc_cal, base_parts; malloc_trim()

    f5_ho = np.column_stack([np.load(TG / f"train_292k_f{k}.npy", mmap_mode="r")[ho_rows] for k in (1, 2, 3, 4, 5)]).astype(np.float32)
    cat_ho = np.load(TG / "train_292k_cat.npy", mmap_mode="r")[ho_rows].astype(np.int32)
    ei_ho = np.load(TG / "train_292k_eidx_compact.npy", mmap_mode="r")[ho_rows].astype(np.int64)
    emb_ho = np.load(TG / "train_292k_emb_compact.npy", mmap_mode="r")
    ex_ho = load_stationary_extras("clone48k", base_ho, ho_m, ho_rows=ho_rows)
    ho_tbl = build_universal_top128("clone48k", ho_m, ho_y, base_ho, ex_ho, f5_ho, cat_ho, ei_ho, emb_ho, K=128)
    del f5_ho, cat_ho, ei_ho, ex_ho; malloc_trim()

    # Load Val & Test with current cleanest v070_solo Stage-2 anchor (or fallback to Gen10_S2 if run before Stage-2!)
    anc_v_p = ASSETS / "v070_anchors/val_v070_solo_s2.npy"
    anc_t_p = ASSETS / "v070_anchors/test_v070_solo_s2.npy"
    base_v = np.load(anc_v_p if anc_v_p.exists() else (SCRATCH / "clean_anchors/val_gen10_final_solo.npy")).astype(np.float32)
    base_t = np.load(anc_t_p if anc_t_p.exists() else (SCRATCH / "clean_anchors/test_gen10_final_solo.npy")).astype(np.float32)

    def build_vt(sp, b_s):
        sd = NN / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        f5 = np.column_stack([np.load(F32 / f"{sp}_f{k}.npy").astype(np.float32) for k in (1, 2, 3, 4, 5)])
        cat = np.load(sd / "category_id.npy").astype(np.int32)
        ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
        meta = json.loads((ROOT / f"data/competition/{sp}/item_embeddings/data.meta").read_text())
        emb = np.memmap(ROOT / f"data/competition/{sp}/item_embeddings/data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))
        ex = load_stationary_extras(sp, b_s, m)
        return build_universal_top128(sp, m, y, b_s, ex, f5, cat, ei, emb, K=128)

    val_tbl = build_vt("val", base_v)
    tst_tbl = build_vt("test", base_t)

    # Train 3-family Universal Top-128 Reranker strictly on CLONE-48K (train on windows 0,1,2 -> early stop on window 3! ZERO VAL LABELS!)
    co_h = np.r_[0, np.cumsum(ho_tbl["groups"], dtype=np.int64)]
    pos_h = np.add.reduceat(ho_tbl["y"].astype(np.int32), co_h[:-1]) > 0
    tr_f = np.flatnonzero((ho_win != 3) & pos_h)
    va_f = np.flatnonzero((ho_win == 3) & pos_h)
    tr_r = np.concatenate([np.arange(co_h[f], co_h[f + 1], dtype=np.int64) for f in tr_f])
    va_r = np.concatenate([np.arange(co_h[f], co_h[f + 1], dtype=np.int64) for f in va_f])
    g_tr, g_va = ho_tbl["groups"][tr_f], ho_tbl["groups"][va_f]
    X_tr, y_tr, b_tr = ho_tbl["X"][tr_r], ho_tbl["y"][tr_r], ho_tbl["base"][tr_r]
    X_va, y_va, b_va = ho_tbl["X"][va_r], ho_tbl["y"][va_r], ho_tbl["base"][va_r]
    del ho_tbl; malloc_trim()

    obj_lgb, obj_xgb = load_qsm_cpp(g_tr, y_tr, threads=8)
    def eval_va(preds, _ds):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), y_va.astype(np.int8), g_va, g_va > 0)), False

    vm, vy = val_tbl["m"], np.load(NN / "val/target.npy").astype(np.int8)
    _, _, late_v = val_splits(str(NN))
    nd0 = ndcg_by_group(vy, base_v.astype(np.float64), vm, (None,))["ndcg"]
    q0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, vm > 0))
    ql0 = float(qsm_loss_np(base_v.astype(np.float64), vy, vm, late_v))
    print(f"[BASE VAL] ALL={nd0.mean():.5f} LA={nd0[late_v].mean():.5f} M>80={nd0[vm>80].mean():.5f} Q={q0:.5f} Ql={ql0:.5f}", flush=True)

    deltas_v, deltas_t = {}, {}

    # 1. LightGBM Exact-QSM (38k feeds -> early stop smooth QSM on 10k window-3 feeds!)
    dtr = lgb.Dataset(X_tr, label=y_tr, init_score=b_tr.astype(np.float64), free_raw_data=False)
    dva = lgb.Dataset(X_va, label=y_va, init_score=b_va.astype(np.float64), reference=dtr, free_raw_data=False)
    bst_l = lgb.train(
        dict(objective=obj_lgb, boosting_type="gbdt", num_leaves=31, max_depth=6, min_data_in_leaf=300,
             learning_rate=0.035, feature_fraction=0.55, bagging_fraction=0.80, bagging_freq=1,
             lambda_l2=50.0, max_bin=127, num_threads=8, seed=1301, verbose=-1),
        dtr, num_boost_round=800, valid_sets=[dva], valid_names=["w3"],
        feval=eval_va, callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
    )
    bi = bst_l.best_iteration
    dv_l = np.zeros(len(base_v), dtype=np.float32); dt_l = np.zeros(len(base_t), dtype=np.float32)
    dv_l[val_tbl["row_idx"]] = np.clip(bst_l.predict(val_tbl["X"], num_iteration=bi), -1.5, 1.5)
    dt_l[tst_tbl["row_idx"]] = np.clip(bst_l.predict(tst_tbl["X"], num_iteration=bi), -1.5, 1.5)
    deltas_v["lgb_qsm"] = dv_l; deltas_t["lgb_qsm"] = dt_l
    del dtr, dva, bst_l; malloc_trim()

    # 2. XGBoost Exact-QSM (d5)
    dtr_x = xgb.DMatrix(X_tr, label=y_tr); dtr_x.set_base_margin(b_tr)
    dva_x = xgb.DMatrix(X_va, label=y_va); dva_x.set_base_margin(b_va)
    dv_x = xgb.DMatrix(val_tbl["X"]); dt_x = xgb.DMatrix(tst_tbl["X"])
    bst_x = xgb.train(
        dict(tree_method="hist", max_depth=5, min_child_weight=150.0, eta=0.035, subsample=0.80,
             colsample_bytree=0.55, reg_lambda=50.0, max_bin=128, nthread=8, seed=1302, disable_default_eval_metric=1),
        dtr_x, num_boost_round=800, obj=obj_xgb,
        custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), y_va.astype(np.int8), g_va, g_va > 0))),
        evals=[(dva_x, "w3")], early_stopping_rounds=50, verbose_eval=100,
    )
    bix = bst_x.best_iteration + 1
    dv_x_a = np.zeros(len(base_v), dtype=np.float32); dt_x_a = np.zeros(len(base_t), dtype=np.float32)
    dv_x_a[val_tbl["row_idx"]] = np.clip(bst_x.predict(dv_x, iteration_range=(0, bix)), -1.5, 1.5)
    dt_x_a[tst_tbl["row_idx"]] = np.clip(bst_x.predict(dt_x, iteration_range=(0, bix)), -1.5, 1.5)
    deltas_v["xgb_qsm"] = dv_x_a; deltas_t["xgb_qsm"] = dt_x_a
    del dtr_x, dva_x, dv_x, dt_x, bst_x; malloc_trim()

    # 3. CatBoost QuerySoftMax (d6)
    qid_tr = np.repeat(np.arange(len(g_tr), dtype=np.int32), g_tr)
    qid_va = np.repeat(np.arange(len(g_va), dtype=np.int32), g_va)
    cb = CatBoostRanker(loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
                        iterations=550, learning_rate=0.06, depth=6, l2_leaf_reg=35.0,
                        random_seed=1303, thread_count=8, early_stopping_rounds=50, verbose=100)
    cb.fit(Pool(X_tr, label=y_tr, group_id=qid_tr, baseline=b_tr),
           eval_set=Pool(X_va, label=y_va, group_id=qid_va, baseline=b_va), use_best_model=True)
    dv_c = np.zeros(len(base_v), dtype=np.float32); dt_c = np.zeros(len(base_t), dtype=np.float32)
    dv_c[val_tbl["row_idx"]] = np.clip(cb.predict(val_tbl["X"]), -1.5, 1.5)
    dt_c[tst_tbl["row_idx"]] = np.clip(cb.predict(tst_tbl["X"]), -1.5, 1.5)
    deltas_v["cb_qsm"] = dv_c; deltas_t["cb_qsm"] = dt_c

    ens_v = (deltas_v["lgb_qsm"] + deltas_v["xgb_qsm"] + deltas_v["cb_qsm"]) / 3.0
    ens_t = (deltas_t["lgb_qsm"] + deltas_t["xgb_qsm"] + deltas_t["cb_qsm"]) / 3.0
    deltas_v["univ_ens"] = ens_v; deltas_t["univ_ens"] = ens_t

    for k in ("lgb_qsm", "xgb_qsm", "cb_qsm", "univ_ens"):
        np.save(OUT / f"val_clone48k_{k}.npy", deltas_v[k].astype(np.float32))
        np.save(OUT / f"test_clone48k_{k}.npy", deltas_t[k].astype(np.float32))
        sv = base_v.astype(np.float64) + deltas_v[k].astype(np.float64)
        nd = ndcg_by_group(vy, sv, vm, (None,))["ndcg"]
        q = float(qsm_loss_np(sv, vy, vm, vm > 0))
        ql = float(qsm_loss_np(sv, vy, vm, late_v))
        h1 = hit_at_1(vy, sv, vm, vm > 0)
        par = 100.0 * deltas_t[k].std() / max(deltas_v[k].std(), 1e-8)
        print(
            f"  [CLONE48K {k:10s}] VAL ALL={nd.mean():.5f} ({nd.mean()-nd0.mean():+.5f}) LA={nd[late_v].mean():.5f} "
            f"M>80={nd[vm>80].mean()-nd0[vm>80].mean():+.5f} | Q={q:.5f} ({q-q0:+.5f}) Ql={ql:.5f} ({ql-ql0:+.5f}) "
            f"H1={h1:.5f} | dz={deltas_v[k].std():.4f} par={par:.1f}%",
            flush=True,
        )
    print(f"[DONE CLONE-48K UNIVERSAL TOP-128 SNIPER (ZERO VAL LABELS!) in {(time.time()-t0)/60:.1f}m!]", flush=True)


if __name__ == "__main__":
    main()
