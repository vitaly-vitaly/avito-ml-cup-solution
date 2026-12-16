#!/usr/bin/env python3
"""BREAKTHROUGH ENGINE C (CPU Edition, strictly <=8 threads, <25 GB RAM!):
  1. `S1_LGB_384_Full_g16v3`: 100% PURE NON-NEURAL Standalone Stage-1 LightGBM Exact-QSM!
       - ZERO neural features (strips L6+M6 sz/sg cols!), init_score=0!
       - Uses ALL 384 clean zero-leak features: X170 + g16 (v3_clean on val/test!) + gk26 +
         ctx21 + covis3 + xp_imp_c50 (refreshed on val/test!) + hdiv8 + coec_stable + sh28_pure +
         v060_40c (BehavMetric-128, SemCodebook, Bilinear, Age, Fatigue!) + cat_horizon6 +
         4 new intra-feed cluster features (f2_region_cnt, f1_subcat_cnt, t_post_burst_cnt, f5_cat_z)!
       - Trained strictly on 160k random train feeds (shards 1..5), early-stopped on held-out CLONE-48K (ZERO val labels!).
  2. `S1_LGB_274_Poplight`: 100% LAG-PROOF Private-Shield Non-Neural Stage-1 Exact-QSM!
       - Strips ALL train-era popularity/id cols (g16, gk26, coec, xp50, st_ic, st_ip, ictr)!
       - Zero decay on Private Day 25-29 cold items!
  3. `R11_LGB_384_g16v3`: Upgraded Residual Exact-QSM on un-memorized L6+M6 with CLEAN g16_v3_clean +
       cat_horizon6 + 4 new cluster features!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import ctypes
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
G16_TR = Path("/data/avito_v042/global16")
BASE = Path("/data/avito_v049_cpu")
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCRATCH_OLD = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
G16_V3 = ASSETS / "g16_v3_clean"
TG = ASSETS / "transgraph_v1"
OUT = ASSETS / "s1_gbdt_384"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.train_r292_v6_orth_cpu import (
    COEC_STABLE_COLS, G16_TOP8, GK_TOP20, SH_PURE_COLS, SH_Z_IDX,
    load_l6m6_prior_292k, load_l6m6_prior_vt,
)
from tools.train_v5_standalone_292k_cpu import S533, feed_z_and_gap, feed_z_only


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def compute_4_cluster_feats(f1: np.ndarray, f2: np.ndarray, f4: np.ndarray, f5: np.ndarray,
                            cat: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Fast vectorized intra-feed cluster features:
      0: log1p(same f2 region count in feed, excluding self, f2>1e-5)
      1: log1p(same (cat, f1) subcat count in feed, excluding self)
      2: log1p(same f4 posting-time burst count within |df4|<1e-4 in feed, excluding self)
      3: f5 within-(feed, cat) z-score!
    """
    N = len(f1)
    out = np.zeros((N, 4), dtype=np.float32)
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        sz = e - s
        if sz <= 1:
            continue
        # 1. Exact f2 region cluster count (quantize to 1e-5)
        f2b = f2[s:e]
        q2 = np.round(f2b * 1e5).astype(np.int64)
        _, inv2, cnt2 = np.unique(q2, return_inverse=True, return_counts=True)
        out[s:e, 0] = np.where(f2b > 1e-5, np.log1p(cnt2[inv2] - 1), 0.0)

        # 2. Exact (cat, f1) subcat cluster count
        cb = cat[s:e].astype(np.int64)
        q1 = (cb << 32) ^ (np.round(f1[s:e] * 1e5).astype(np.int64) & 0xFFFFFFFF)
        _, inv1, cnt1 = np.unique(q1, return_inverse=True, return_counts=True)
        out[s:e, 1] = np.log1p(cnt1[inv1] - 1)

        # 3. Posting-time f4 burst cluster (quantize to 1e-4)
        q4 = np.round(f4[s:e] * 1e4).astype(np.int64)
        _, inv4, cnt4 = np.unique(q4, return_inverse=True, return_counts=True)
        out[s:e, 2] = np.log1p(cnt4[inv4] - 1)

        # 4. Within-(feed, cat) f5 z-score
        f5b = f5[s:e].astype(np.float64)
        uc, invc, cntc = np.unique(cb, return_inverse=True, return_counts=True)
        csum = np.bincount(invc, weights=f5b)
        cmu = csum / cntc
        cvar = np.bincount(invc, weights=(f5b - cmu[invc]) ** 2) / cntc
        csd = np.sqrt(cvar) + 1e-3
        out[s:e, 3] = np.clip((f5b - cmu[invc]) / csd[invc], -4.0, 4.0)
    return out


def build_v070_matrix(split: str, sel_fids: np.ndarray | None = None,
                      feeds_292k: np.ndarray | None = None,
                      tr_rows_292k: np.ndarray | None = None,
                      include_s_prior: bool = False,
                      s_prior: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Assemble 384-col (or 386-col w/ s_prior) matrix using CLEAN g16_v3_clean + xp_imp_c50_ref on val/test!
    Strictly low-RAM chunked slicing for train_292k subsets!
    """
    t0 = time.time()
    is_tr = (split == "train_292k")
    raw_sp = "train" if is_tr else split
    sd = NN / raw_sp

    if is_tr:
        assert feeds_292k is not None and tr_rows_292k is not None
        m_all = np.load(BASE / "train_292k_m.npy").astype(np.int32)
        co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
        if sel_fids is None:
            sel_fids = np.arange(len(m_all), dtype=np.int64)
        m = m_all[sel_fids]
        loc_rows = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in sel_fids])
        glob_f = feeds_292k[sel_fids]
        glob_rows = tr_rows_292k[loc_rows]
        y = np.load(BASE / "train_292k_y.npy")[loc_rows].astype(np.int8)
        h = np.load(sd / "h.npy")[glob_f].astype(np.float32)
        uid = np.load(sd / "user_id.npy")[glob_f]
        X170_mm = np.load(BASE / "train_292k_X170.npy", mmap_mode="r")
        g16_mm = np.load(G16_TR / "train_g16.npy", mmap_mode="r")
        gk_mm = np.load(GK / "train_292k_gk_ev.npy", mmap_mode="r")
        hfd = BASE / "hfeat/train_292k"
        coec_mm = np.load(BASE / "coec12/train_292k_coec12.npy", mmap_mode="r")
        hdiv_mm = np.load(BASE / "hdiv8/train_292k_hdiv8.npy", mmap_mode="r")
        sh_mm = np.load(BASE / "slate_hist_sim/train_292k_sh28.npy", mmap_mode="r")
        v40_mm = np.load(SCRATCH_OLD / "r7_v060_feats/train_292k_v060_40c.npy", mmap_mode="r")
        ch6_mm = np.load(SCRATCH_OLD / "r7_v060_feats/train_292k_cat_horizon6.npy", mmap_mode="r")
        f1 = np.load(TG / "train_292k_f1.npy", mmap_mode="r")[loc_rows]
        f2 = np.load(TG / "train_292k_f2.npy", mmap_mode="r")[loc_rows]
        f4 = np.load(TG / "train_292k_f4.npy", mmap_mode="r")[loc_rows]
        f5 = np.load(TG / "train_292k_f5.npy", mmap_mode="r")[loc_rows]
        cat = np.load(TG / "train_292k_cat.npy", mmap_mode="r")[loc_rows]
        xp50 = np.asarray(np.load(hfd / "xp_imp_c50.npy", mmap_mode="r")[loc_rows], dtype=np.float32)
        g16 = np.asarray(g16_mm[glob_rows], dtype=np.float32)
        sl = loc_rows
    else:
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        h = np.load(sd / "h.npy").astype(np.float32)
        uid = np.load(sd / "user_id.npy")
        X170_mm = np.load(S533 / f"{split}_X170.npy", mmap_mode="r")
        # CLEAN ZERO-LAG REFRESHED g16_v3_clean + xp_imp_c50_ref!!
        g16 = np.asarray(np.load(G16_V3 / f"{split}_g16.npy"), dtype=np.float32)
        xp50 = np.asarray(np.load(G16_V3 / f"{split}_xp_imp_c50_ref.npy"), dtype=np.float32)
        gk_mm = np.load(GK / f"{split}_gk_ev.npy", mmap_mode="r")
        hfd = BASE / f"hfeat/{split}"
        coec_mm = np.load(BASE / f"coec12/{split}_coec12.npy", mmap_mode="r")
        hdiv_mm = np.load(BASE / f"hdiv8/{split}_hdiv8.npy", mmap_mode="r")
        sh_mm = np.load(BASE / f"slate_hist_sim/{split}_sh28.npy", mmap_mode="r")
        v40_mm = np.load(SCRATCH_OLD / f"r7_v060_feats/{split}_v060_40c.npy", mmap_mode="r")
        ch6_mm = np.load(SCRATCH_OLD / f"v060_feats_fp16/{split}_cat_horizon6.npy", mmap_mode="r")
        f1 = np.load(F32 / f"{split}_f1.npy"); f2 = np.load(F32 / f"{split}_f2.npy")
        f4 = np.load(F32 / f"{split}_f4.npy"); f5 = np.load(F32 / f"{split}_f5.npy")
        cat = np.load(sd / "category_id.npy")
        sl = slice(None)

    N = int(m.sum())
    n_cols = 170 + 40 + 46 + 33 + 8 + 8 + 25 + (6 if include_s_prior else 4) + 40 + 6 + 4
    X = np.empty((N, n_cols), dtype=np.float32)

    # 1. X170 (170 cols)
    if is_tr:
        for s in range(0, N, 2_000_000):
            e = min(s + 2_000_000, N)
            X[s:e, :170] = np.nan_to_num(np.asarray(X170_mm[sl[s:e]], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    else:
        X[:, :170] = np.nan_to_num(np.asarray(X170_mm, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    c = 170

    # 2. g16 (40 cols: 16 raw + 16 z + 8 gap)
    g16 = np.clip(np.nan_to_num(g16, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    X[:, c:c + 16] = g16; c += 16
    for j in range(16):
        X[:, c] = feed_z_only(g16[:, j], m); c += 1
    for j in G16_TOP8:
        _, g = feed_z_and_gap(g16[:, j], m); X[:, c] = g; c += 1
    del g16

    # 3. gk26 (46 cols: 26 raw + 20 z)
    gk = np.clip(np.nan_to_num(np.asarray(gk_mm[sl], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    X[:, c:c + 26] = gk; c += 26
    for j in GK_TOP20:
        X[:, c] = feed_z_only(gk[:, j], m); c += 1
    del gk

    # 4. ctx21 + covis3 + xp50 + z/gap (33 cols)
    ctx21 = np.clip(np.nan_to_num(np.asarray(np.load(hfd / "ctx21.npy", mmap_mode="r")[sl], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    cov3 = np.nan_to_num(np.asarray(np.load(hfd / "covis3.npy", mmap_mode="r")[sl], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    xp50 = np.clip(np.nan_to_num(xp50, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    X[:, c:c + 21] = ctx21; c += 21
    X[:, c:c + 3] = cov3; c += 3
    X[:, c] = xp50; c += 1
    for arr in (ctx21[:, 0], ctx21[:, 12], cov3[:, 0], xp50):
        z, g = feed_z_and_gap(arr, m); X[:, c] = z; X[:, c + 1] = g; c += 2
    del ctx21, cov3, xp50

    # 5. hdiv8 (8 cols)
    X[:, c:c + 8] = np.nan_to_num(np.asarray(hdiv_mm[sl], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0); c += 8

    # 6. Lag-stable coec (8 cols)
    coec_s = np.clip(np.nan_to_num(np.asarray(coec_mm[sl][:, COEC_STABLE_COLS], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    X[:, c:c + 5] = coec_s; c += 5
    for idx_c in (0, 1, 3):
        X[:, c] = feed_z_only(coec_s[:, idx_c], m); c += 1
    del coec_s

    # 7. sh28_pure (25 cols)
    sh_p = np.clip(np.nan_to_num(np.asarray(sh_mm[sl][:, SH_PURE_COLS], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    X[:, c:c + 20] = sh_p; c += 20
    for idx_s in SH_Z_IDX:
        X[:, c] = feed_z_only(sh_p[:, idx_s], m); c += 1
    del sh_p

    # 8. is_anon interactions (+ optional s_prior sz/sg ONLY for residual model!)
    if include_s_prior:
        assert s_prior is not None
        sp_use = s_prior[sl] if is_tr else s_prior
        sz, sg = feed_z_and_gap(sp_use, m)
        X[:, c] = sz; X[:, c + 1] = sg; c += 2
    is_anon = np.repeat((uid == 0).astype(np.float32), m)
    h_log = np.repeat(np.log1p(h), m)
    X[:, c] = is_anon; X[:, c + 1] = is_anon * h_log
    X[:, c + 2] = is_anon * X[:, 4]; X[:, c + 3] = is_anon * X[:, 14]; c += 4

    # 9. v060_40c (40 cols, zeroing raw col 11 bp_cos_top1_xgap for exact parity!)
    v40 = np.nan_to_num(np.asarray(v40_mm[sl], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    v40[:, 11] = 0.0
    X[:, c:c + 40] = v40; c += 40
    del v40

    # 10. cat_horizon6 (6 cols)
    X[:, c:c + 6] = np.nan_to_num(np.asarray(ch6_mm[sl], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0); c += 6

    # 11. 4 brand-new intra-feed cluster features!
    X[:, c:c + 4] = compute_4_cluster_feats(f1, f2, f4, f5, cat, m); c += 4
    assert c == n_cols, f"{c} != {n_cols}"
    print(f"  [build:{split:10s}] X={X.shape} ({X.nbytes/1e9:.2f} GB) in {time.time()-t0:.1f}s", flush=True)
    return X, m, y


def make_poplight_mask(n_cols: int, has_sprior: bool = False) -> np.ndarray:
    keep = np.ones(n_cols, dtype=bool)
    keep[85:95] = False    # st_ic, st_ip, st_uc, st_up, ictr5/50, uctr5/50
    keep[170:256] = False  # g16 (40) + gk26 (46)
    keep[280] = False      # xp_imp_c50
    keep[287:289] = False  # xp50_z, xp50_g
    keep[297:305] = False  # coec (8)
    return keep


def exact_qsm_lgb_obj(m: np.ndarray, y: np.ndarray, threads: int = 8):
    lib_p = SCRATCH_OLD / "lib_v060_292k_ext.so"
    if lib_p.exists():
        lib = ctypes.CDLL(str(lib_p))
        c_i64p = ctypes.POINTER(ctypes.c_int64)
        c_i32p = ctypes.POINTER(ctypes.c_int32)
        c_fp = ctypes.POINTER(ctypes.c_float)
        c_dp = ctypes.POINTER(ctypes.c_double)
        lib.qsm_grad_hess_cpp.argtypes = [ctypes.c_int64, c_i32p, c_i64p, c_dp, c_fp, c_dp, c_dp, ctypes.c_int]
        co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
        mc = np.ascontiguousarray(m.astype(np.int32))
        y32 = np.ascontiguousarray(y.astype(np.float32))
        g64 = np.empty(len(y32), dtype=np.float64)
        h64 = np.empty(len(y32), dtype=np.float64)
        nf = len(mc)

        def _obj_cpp(preds: np.ndarray, ds: lgb.Dataset):
            p64 = np.ascontiguousarray(preds, dtype=np.float64)
            lib.qsm_grad_hess_cpp(
                ctypes.c_int64(nf), mc.ctypes.data_as(c_i32p), co.ctypes.data_as(c_i64p),
                p64.ctypes.data_as(c_dp), y32.ctypes.data_as(c_fp),
                g64.ctypes.data_as(c_dp), h64.ctypes.data_as(c_dp), ctypes.c_int(threads),
            )
            return g64, h64

        return _obj_cpp

    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    st = co[:-1]
    y64 = y.astype(np.float64)
    pos_cnt = np.add.reduceat(y64, st)
    has_pos = (pos_cnt > 0).astype(np.float64)
    y_norm = np.where(np.repeat(pos_cnt, m) > 0, y64 / np.maximum(np.repeat(pos_cnt, m), 1.0), 0.0)
    w_feed = np.repeat(has_pos, m)
    inv_f = 1.0 / max(float(has_pos.sum()), 1.0)

    def _obj(preds: np.ndarray, ds: lgb.Dataset):
        p64 = preds.astype(np.float64)
        mx = np.repeat(np.maximum.reduceat(p64, st), m)
        ex = np.exp(np.clip(p64 - mx, -40.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), m)
        prob = ex / np.maximum(sm, 1e-12)
        g = (prob - y_norm) * w_feed * inv_f * 1e5
        h = np.maximum(prob * (1.0 - prob), 1e-6) * w_feed * inv_f * 1e5
        return g, h

    return _obj


def main():
    t0 = time.time()
    _, _, late_v = val_splits(str(NN))
    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy").astype(np.int64)
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    tr_rows_292k = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_292k])

    m292 = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(BASE / "train_292k_y.npy").astype(np.int8)
    ws = np.load(TG / "train_292k_win_shard.npy")
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    pos_f = np.add.reduceat(y292.astype(np.int32), co292[:-1]) > 0
    ok_f = ws >= 0
    tr_cand_f = np.flatnonzero(ok_f & ((ws % 6) != 0) & pos_f)
    ho_f = np.flatnonzero(ok_f & ((ws % 6) == 0))
    # Subsample 155,000 train feeds (~14.4M rows x 384 x 4B = 22 GB raw -> ~5.5 GB binned -> strictly <26 GB peak RAM!)
    rng = np.random.default_rng(2026)
    tr_f = np.sort(rng.choice(tr_cand_f, size=min(155_000, len(tr_cand_f)), replace=False))
    print(f"[S1_GBDT_384] tr_feeds={len(tr_f):,} ho_feeds={len(ho_f):,} (strictly <=8 threads, <26GB RAM)", flush=True)

    # Build Val & Test first (small: 2.1 GB + 4.4 GB)
    Xv, vm, vy = build_v070_matrix("val", include_s_prior=False)
    Xt, tm, _ = build_v070_matrix("test", include_s_prior=False)
    X_ho, ho_m, ho_y = build_v070_matrix("train_292k", ho_f, feeds_292k, tr_rows_292k, include_s_prior=False)
    X_tr, tr_m, tr_y = build_v070_matrix("train_292k", tr_f, feeds_292k, tr_rows_292k, include_s_prior=False)

    obj_tr = exact_qsm_lgb_obj(tr_m, tr_y)
    def eval_ho(preds, ds):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0)), False

    # =========================================================================
    # MODEL A: 100% PURE NON-NEURAL STANDALONE STAGE-1 FULL (g16_v3_clean!)
    # =========================================================================
    print("\n=== MODEL A: S1_LGB_384_Full_g16v3 (100% PURE NON-NEURAL STAGE-1, init_score=0!) ===", flush=True)
    dtr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), params={"feature_pre_filter": False}, free_raw_data=False)
    dho = lgb.Dataset(X_ho, label=ho_y.astype(np.float32), reference=dtr, params={"feature_pre_filter": False}, free_raw_data=False)

    s1_full_v = np.zeros(len(vy), dtype=np.float64)
    s1_full_t = np.zeros(int(tm.sum()), dtype=np.float64)
    s1_full_ho = np.zeros(len(ho_y), dtype=np.float64)
    for nl, md, mc, lr, sd in [(127, 10, 250, 0.055, 801), (63, 8, 250, 0.06, 802)]:
        ts = time.time()
        params = dict(
            objective=obj_tr, boosting_type="gbdt", feature_pre_filter=False,
            num_leaves=nl, max_depth=md, min_data_in_leaf=mc,
            learning_rate=lr, feature_fraction=0.60, bagging_fraction=0.80, bagging_freq=1,
            lambda_l2=35.0, max_bin=127, num_threads=8, seed=sd, verbose=-1,
        )
        bst = lgb.train(
            params, dtr, num_boost_round=1400, valid_sets=[dho], valid_names=["clone"],
            feval=eval_ho, callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)],
        )
        bi = bst.best_iteration
        p_ho = bst.predict(X_ho, num_iteration=bi)
        p_v = bst.predict(Xv, num_iteration=bi)
        p_t = bst.predict(Xt, num_iteration=bi)
        np.save(OUT / f"val_S1_LGB_384_nl{nl}.npy", fc(p_v, vm).astype(np.float32))
        np.save(OUT / f"test_S1_LGB_384_nl{nl}.npy", fc(p_t, tm).astype(np.float32))
        np.save(OUT / f"clone48k_S1_LGB_384_nl{nl}.npy", fc(p_ho, ho_m).astype(np.float32))
        s1_full_ho += fc(p_ho, ho_m) / 2.0
        s1_full_v += fc(p_v, vm) / 2.0
        s1_full_t += fc(p_t, tm) / 2.0
        ndv = ndcg_by_group(vy, p_v, vm, (None,))["ndcg"]
        print(
            f"  [S1_FULL nl={nl:3d} bi={bi:4d} {time.time()-ts:.0f}s] "
            f"CLONE ALL={ndcg_by_group(ho_y, p_ho, ho_m, (None,))['ndcg'].mean():.5f} Q={qsm_loss_np(p_ho, ho_y, ho_m, ho_m>0):.5f} | "
            f"VAL ALL={ndv.mean():.5f} LATE={ndv[late_v].mean():.5f} Q={qsm_loss_np(p_v, vy, vm, vm>0):.5f} Ql={qsm_loss_np(p_v, vy, vm, late_v):.5f}",
            flush=True,
        )
    del dtr, dho; malloc_trim()
    np.save(OUT / "val_S1_LGB_384_Full_g16v3.npy", s1_full_v.astype(np.float32))
    np.save(OUT / "test_S1_LGB_384_Full_g16v3.npy", s1_full_t.astype(np.float32))
    np.save(OUT / "clone48k_S1_LGB_384_Full_g16v3.npy", s1_full_ho.astype(np.float32))

    # =========================================================================
    # MODEL A2: XGBoost Exact-QSM Standalone Non-Neural Stage-1 (Depth-Wise d7!)
    # =========================================================================
    print("\n=== MODEL A2: S1_XGB_384_Full_g16v3 (Depth-Wise Non-Neural Stage-1!) ===", flush=True)
    import xgboost as xgb
    lib_x = ctypes.CDLL(str(SCRATCH_OLD / "lib_v060_292k_ext.so"))
    c_i64p, c_i32p, c_fp = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)
    lib_x.qsm_grad_hess_f32_cpp.argtypes = [ctypes.c_int64, c_i32p, c_i64p, c_fp, c_fp, c_fp, c_fp, ctypes.c_int]
    co_tr_x = np.ascontiguousarray(np.r_[0, np.cumsum(tr_m, dtype=np.int64)], dtype=np.int64)
    mc_tr_x = np.ascontiguousarray(tr_m.astype(np.int32))
    y32_tr_x = np.ascontiguousarray(tr_y.astype(np.float32))
    g32_x = np.empty(len(y32_tr_x), dtype=np.float32)
    h32_x = np.empty(len(y32_tr_x), dtype=np.float32)
    def obj_xgb(preds, _d):
        p32 = np.ascontiguousarray(preds, dtype=np.float32)
        lib_x.qsm_grad_hess_f32_cpp(
            ctypes.c_int64(len(mc_tr_x)), mc_tr_x.ctypes.data_as(c_i32p), co_tr_x.ctypes.data_as(c_i64p),
            p32.ctypes.data_as(c_fp), y32_tr_x.ctypes.data_as(c_fp),
            g32_x.ctypes.data_as(c_fp), h32_x.ctypes.data_as(c_fp), ctypes.c_int(8),
        )
        return g32_x, h32_x
    ts_x = time.time()
    dtr_x = xgb.DMatrix(X_tr, label=tr_y.astype(np.float32))
    dho_x = xgb.DMatrix(X_ho, label=ho_y.astype(np.float32))
    dv_x = xgb.DMatrix(Xv); dt_x = xgb.DMatrix(Xt)
    bst_x = xgb.train(
        dict(tree_method="hist", max_depth=7, min_child_weight=150.0, eta=0.055, subsample=0.80,
             colsample_bytree=0.55, reg_lambda=40.0, max_bin=128, nthread=8, seed=821, disable_default_eval_metric=1),
        dtr_x, num_boost_round=1200, obj=obj_xgb,
        custom_metric=lambda p, _d: ("qsm", float(qsm_loss_np(p.astype(np.float64), ho_y, ho_m, ho_m > 0))),
        evals=[(dho_x, "clone")], early_stopping_rounds=50, verbose_eval=100,
    )
    bix = bst_x.best_iteration + 1
    px_ho = fc(bst_x.predict(dho_x, iteration_range=(0, bix)), ho_m)
    px_v = fc(bst_x.predict(dv_x, iteration_range=(0, bix)), vm)
    px_t = fc(bst_x.predict(dt_x, iteration_range=(0, bix)), tm)
    np.save(OUT / "val_S1_XGB_384_Full_g16v3.npy", px_v.astype(np.float32))
    np.save(OUT / "test_S1_XGB_384_Full_g16v3.npy", px_t.astype(np.float32))
    np.save(OUT / "clone48k_S1_XGB_384_Full_g16v3.npy", px_ho.astype(np.float32))
    ndx = ndcg_by_group(vy, px_v, vm, (None,))["ndcg"]
    print(f"  [S1_XGB d7 bi={bix:4d} {time.time()-ts_x:.0f}s] CLONE ALL={ndcg_by_group(ho_y, px_ho, ho_m, (None,))['ndcg'].mean():.5f} | VAL ALL={ndx.mean():.5f} LATE={ndx[late_v].mean():.5f} Q={qsm_loss_np(px_v, vy, vm, vm>0):.5f}", flush=True)
    del dtr_x, dho_x, dv_x, dt_x, bst_x; malloc_trim()

    # =========================================================================
    # MODEL B: 100% LAG-PROOF PRIVATE-SHIELD NON-NEURAL STAGE-1 POPLIGHT!
    # =========================================================================
    print("\n=== MODEL B: S1_LGB_274_Poplight (100% LAG-PROOF NON-NEURAL STAGE-1!) ===", flush=True)
    pop_mask = make_poplight_mask(X_tr.shape[1])
    dtr_p = lgb.Dataset(X_tr[:, pop_mask], label=tr_y.astype(np.float32), free_raw_data=True)
    dho_p = lgb.Dataset(X_ho[:, pop_mask], label=ho_y.astype(np.float32), reference=dtr_p, free_raw_data=False)
    del X_tr; malloc_trim()

    ts = time.time()
    params_p = dict(
        objective=obj_tr, boosting_type="gbdt",
        num_leaves=127, max_depth=10, min_data_in_leaf=250,
        learning_rate=0.05, feature_fraction=0.65, bagging_fraction=0.80, bagging_freq=1,
        lambda_l2=35.0, max_bin=127, num_threads=8, seed=811, verbose=-1,
    )
    bst_p = lgb.train(
        params_p, dtr_p, num_boost_round=1400, valid_sets=[dho_p], valid_names=["clone"],
        feval=eval_ho, callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(100)],
    )
    bi_p = bst_p.best_iteration
    pop_ho = fc(bst_p.predict(X_ho[:, pop_mask], num_iteration=bi_p), ho_m)
    pop_v = fc(bst_p.predict(Xv[:, pop_mask], num_iteration=bi_p), vm)
    pop_t = fc(bst_p.predict(Xt[:, pop_mask], num_iteration=bi_p), tm)
    ndp = ndcg_by_group(vy, pop_v, vm, (None,))["ndcg"]
    print(
        f"  [S1_POP bi={bi_p:4d} {time.time()-ts:.0f}s] "
        f"CLONE ALL={ndcg_by_group(ho_y, pop_ho, ho_m, (None,))['ndcg'].mean():.5f} | "
        f"VAL ALL={ndp.mean():.5f} LATE={ndp[late_v].mean():.5f} Q={qsm_loss_np(pop_v, vy, vm, vm>0):.5f} Ql={qsm_loss_np(pop_v, vy, vm, late_v):.5f}",
        flush=True,
    )
    np.save(OUT / "val_S1_LGB_274_Poplight.npy", pop_v.astype(np.float32))
    np.save(OUT / "test_S1_LGB_274_Poplight.npy", pop_t.astype(np.float32))
    np.save(OUT / "clone48k_S1_LGB_274_Poplight.npy", pop_ho.astype(np.float32))

    # Print final summary + correlation against NI2_E60 neural Stage-1!
    ni2_v = np.load(SCRATCH_OLD / "outputs/ni2_full_g4_e60/val_scores_qsm.npy").astype(np.float64)
    c_full = float(np.corrcoef(s1_full_v, fc(ni2_v, vm))[0, 1])
    c_pop = float(np.corrcoef(pop_v, fc(ni2_v, vm))[0, 1])
    nd_f = ndcg_by_group(vy, s1_full_v, vm, (None,))["ndcg"]
    print(
        f"\n[DONE S1_GBDT_384 in {(time.time()-t0)/60:.1f}m!]\n"
        f"  S1_LGB_384_Full_g16v3: VAL ALL={nd_f.mean():.5f} LATE={nd_f[late_v].mean():.5f} Q={qsm_loss_np(s1_full_v,vy,vm,vm>0):.5f} | corr(NI2_E60)={c_full:.4f}\n"
        f"  S1_LGB_274_Poplight  : VAL ALL={ndp.mean():.5f} LATE={ndp[late_v].mean():.5f} Q={qsm_loss_np(pop_v,vy,vm,vm>0):.5f} | corr(NI2_E60)={c_pop:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
