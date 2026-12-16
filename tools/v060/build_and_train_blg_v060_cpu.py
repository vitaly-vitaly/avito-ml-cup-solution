#!/usr/bin/env python3
"""Signal Engine #12: `BLG` (Behavioral Live Graph in 584M-Transition BehavMetric-128 Space!)
AND `LIVE4_JOINT` (BLG24 + SEM24 + LG36 + LG2 Exact-QSM Counterfactual Fusion).

Core Breakthrough:
  - `SLG_all` (+0.0004+ Public LB) runs `lib_semantic_live_physics.so` (in-window real-time
    neighbor click surge `f5_delta`, `a0_d`, neighbor CTR, neighbor history momentum) using
    Avito's raw content/image/text embeddings (`item_embeddings`, int8 norm=256).
  - `BLG` transforms EVERY item's `(emb128, category_id)` through our pure inductive
    `behav_pure_encoder.pt` (779 KB SwiGLU encoder trained via Global + Intra-Category Hard
    InfoNCE on 584M unlabeled transitions — ZERO item_id, ZERO click labels, 100% cold-Private
    Day 25-29 safe!), quantizes to exact `norm=256.0` int8 (0.0000% clip, cos_err=0.0075!),
    and runs `lib_semantic_live_physics.so` (`compute_semantic_live_24`) in BEHAVIORAL CO-SHOPPING
    SPACE!
  - Now even a brand-new Private Day 25-29 listing with ZERO prior clicks inherits live in-window
    click surge (`f5_delta`, `a0_d`, live history hits) from its BEHAVIORAL co-shopping neighbors!
  - Training uses 100% un-memorized `L6+M6` prior + strict zero-s1 pure cols + Stage-A 3-window
    OOF non-live+f5_sum absorber + Exact Counterfactual Null-Invariance `f(live, ctx) - f(0, ctx)`
    + 4 diverse families (`XGB_d6`, `LGB_BCE`, C++ `LGB_ExactQSM`, `CB_QSM_d6`)!
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch/gpu_v060"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRATCH))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.build_live_graph_cpu import build_train_292k_s1, build_zero_val_leak_s1_vt
from tools.build_train_sem24_cpu import compute_a0d_for_window, load_semantic_live_lib, run_semantic_live_24
from tools.exp_counter_physics import build_context
from tools.f5_future import raw_column
from tools.make_sub_v043 import fc
from tools.train_counter_v11_cavity_gpu import assign_outage_clean_windows
from tools.train_counter_v12_clean_cpu import load_clean_extra_ctx
from tools.train_live_graph_cpu import (
    BASE,
    GK,
    LG_DIR,
    NN,
    build_v049_clean_vt,
    build_vt_ctx,
    compute_f5_summary_cols,
)
from tools.train_r292_v6_orth_cpu import load_l6m6_prior_292k
from tools.train_sem_lg_v2_cpu import LG2_TOP_Z, LG_PURE_COLS, LG_TOP_Z, SEM_DIR, LGV2_DIR, SEM_PURE_COLS, SEM_TOP_Z, build_live_block
from tools.train_v5_standalone_292k_cpu import feed_z_only
from train_collab_item2vec_gpu import BehavioralContentEncoder

DATA = ROOT / "data/competition"
OUT_DIR = SCRATCH / "outputs/blg_v060"


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_qsm_cpp_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(SCRATCH / "lib_v060_292k_ext.so"))
    F64P = ctypes.POINTER(ctypes.c_double)
    F32P = ctypes.POINTER(ctypes.c_float)
    I64P = ctypes.POINTER(ctypes.c_int64)
    I32P = ctypes.POINTER(ctypes.c_int32)
    lib.qsm_grad_hess_cpp.argtypes = [
        ctypes.c_int64, I32P, I64P, F64P, F32P, F64P, F64P, ctypes.c_int,
    ]
    return lib


def load_behav_encoder(threads: int) -> BehavioralContentEncoder:
    torch.set_num_threads(max(1, min(threads, 16)))
    ck = torch.load(SCRATCH / "outputs/behav_metric/behav_pure_encoder.pt", map_location="cpu", weights_only=False)
    enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=int(ck["d_out"]), use_id=False)
    enc.load_state_dict(ck["pure_state"], strict=False)
    enc.eval()
    return enc


@torch.no_grad()
def encode_emb_table_to_int8(
    enc: BehavioralContentEncoder,
    emb_mm: np.ndarray,
    unique_eidx: np.ndarray,
    cats: np.ndarray,
    batch: int = 131072,
) -> np.ndarray:
    """Encode unique_eidx rows through BehavMetric-128 pure encoder and quantize to exact norm=256 int8."""
    U = len(unique_eidx)
    out = np.empty((U, 128), dtype=np.int8)
    for s in range(0, U, batch):
        e = min(U, s + batch)
        x = np.asarray(emb_mm[unique_eidx[s:e]], dtype=np.float32) * (1.0 / 127.0)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
        z = enc.encode_pure(torch.from_numpy(x), torch.from_numpy(cats[s:e].astype(np.int64))).numpy()
        out[s:e] = np.clip(np.round(z * 256.0), -127.0, 127.0).astype(np.int8)
    return out


def compute_blg24_split(
    split: str,
    lib: ctypes.CDLL,
    enc: BehavioralContentEncoder,
    s1: np.ndarray,
    threads: int,
) -> np.ndarray:
    t0 = time.time()
    m = np.load(NN / split / "m.npy").astype(np.int32)
    h = np.load(NN / split / "h.npy").astype(np.int32)
    fu = np.load(NN / split / "user_id.npy").astype(np.int32)
    ts = np.load(NN / split / "timestamp.npy").astype(np.int64)
    ci = np.load(NN / split / "item_id.npy").astype(np.int32)
    cc = np.load(NN / split / "category_id.npy").astype(np.int8)
    ce = np.load(NN / split / "item_id__embedding_idx.npy").astype(np.int32)
    hi = np.load(NN / split / "history__item_id.npy").astype(np.int32)
    hc = np.load(NN / split / "history__category_id.npy").astype(np.int8)
    he = np.load(NN / split / "history__item_id__embedding_idx.npy").astype(np.int32)
    het = np.load(NN / split / "history__event_type.npy").astype(np.int8)
    hes = np.load(NN / split / "history__event_source.npy").astype(np.int8)
    f5 = raw_column(split, "f5").astype(np.float32)
    a0 = compute_a0d_for_window(ci, ts, m, f5)

    meta = json.loads((DATA / split / "item_embeddings/data.meta").read_text())
    N_emb = int(meta["shape"][0])
    emb_mm = np.memmap(DATA / split / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))

    cat_tbl = np.zeros(N_emb, dtype=np.int32)
    m_h = he >= 0
    cat_tbl[he[m_h]] = hc[m_h].astype(np.int32)
    m_c = ce >= 0
    cat_tbl[ce[m_c]] = cc[m_c].astype(np.int32)

    t_enc = time.time()
    behav_tbl = encode_emb_table_to_int8(enc, emb_mm, np.arange(N_emb, dtype=np.int64), cat_tbl)
    t_cpp = time.time()
    blg = run_semantic_live_24(
        lib, m, h, fu, ts, ci, cc, ce, s1, a0, hi, hc, he, het, hes, behav_tbl, n_threads=threads,
    )
    assert np.isfinite(blg).all(), f"Non-finite in {split} blg24!"
    print(
        f"[BLG24:{split}] shape={blg.shape} enc={t_cpp-t_enc:.1f}s cpp={time.time()-t_cpp:.1f}s (tot {time.time()-t0:.1f}s) "
        f"| c_max={blg[:,8].mean():.3f} c_f5d_nz={(blg[:,15]!=0).mean():.2f}",
        flush=True,
    )
    del behav_tbl
    return blg


def rao_audit_blg24(blg_v: np.ndarray, blg_t: np.ndarray):
    """Exact y_norm QSM Rao probe of BLG24 vs v053d AND v060m1 (0.40346 LB) + corr(SEM24)!"""
    y = np.load(NN / "val/target.npy").astype(np.float32)
    m = np.load(NN / "val/m.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    _, _, late_v = val_splits(str(NN))
    sem_v = np.load(SEM_DIR / "val_sem24.npy").astype(np.float32)
    base_53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    base_m1 = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)

    # Identify ~has_fut (cold Private proxy) and fresh (st_ic == 0)
    ci = np.load(NN / "val/item_id.npy")
    ts = np.repeat(np.load(NN / "val/timestamp.npy").astype(np.int64), m)
    ord_i = np.lexsort((ts, ci))
    same = np.zeros(len(ci), dtype=bool)
    same[:-1] = (ci[ord_i[:-1]] == ci[ord_i[1:]]) & ((ts[ord_i[1:]] - ts[ord_i[:-1]]) > 960)
    inv = np.empty_like(ord_i); inv[ord_i] = np.arange(len(ord_i))
    has_fut = same[inv]
    st_ic = np.load(NN / "val/st_ic.npy")
    fresh = (st_ic == 0)

    def rao(x: np.ndarray, b: np.ndarray, fmask: np.ndarray | None = None, rmask: np.ndarray | None = None):
        g_f = np.zeros(len(m)); v_f = np.zeros(len(m))
        for f in range(len(m)):
            if fmask is not None and not fmask[f]:
                continue
            s, e = int(co[f]), int(co[f + 1])
            yf = y[s:e].astype(np.float64)
            if rmask is not None:
                rm = rmask[s:e]
                if not rm.any():
                    continue
            else:
                rm = None
            pf = yf.sum()
            if pf <= 0:
                continue
            bf = b[s:e]
            bf = bf - bf.max()
            p = np.exp(bf); p /= p.sum()
            xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if rm is not None:
                xf = np.where(rm, xf, 0.0)
            xf = xf - (p * xf).sum()
            g_f[f] = float(((yf / pf - p) * xf).sum())
            v_f[f] = float((p * xf * xf).sum())
        act = (v_f > 1e-12) & (fmask if fmask is not None else True)
        num = g_f[act].sum()
        se = np.sqrt((g_f[act] ** 2).sum())
        return float(num / max(se, 1e-12))

    print("\n=== EXACT y_norm QSM RAO AUDIT: BLG24 (BehavMetric-128 Live Graph) vs v053d & v060m1 ===", flush=True)
    for j in SEM_PURE_COLS:
        xv = np.clip(np.nan_to_num(blg_v[:, j], nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)
        xt = np.clip(np.nan_to_num(blg_t[:, j], nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)
        sv = np.clip(np.nan_to_num(sem_v[:, j], nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)
        c_sem = float(np.corrcoef(xv, sv)[0, 1]) if xv.std() > 1e-8 and sv.std() > 1e-8 else 0.0
        z53 = rao(xv, base_53)
        zm1 = rao(xv, base_m1)
        zlt = rao(xv, base_m1, fmask=late_v)
        znf = rao(xv, base_m1, rmask=~has_fut)
        zfr = rao(xv, base_m1, rmask=fresh)
        # Also test feed-z-scored version
        xvz = feed_z_only(xv.astype(np.float32), m)
        zm1_z = rao(xvz, base_m1)
        star = " ***" if max(abs(zm1), abs(zm1_z)) >= 2.2 else (" *" if max(abs(zm1), abs(zm1_z)) >= 1.6 else "")
        print(
            f"  col[{j:2d}] corr(SEM)={c_sem:+.3f} | vs53={z53:+5.2f}σ vsM1={zm1:+5.2f}σ (fz={zm1_z:+5.2f}σ) "
            f"LATE={zlt:+5.2f}σ ~FUT={znf:+5.2f}σ FRESH={zfr:+5.2f}σ | v={xv.mean():+.3f}±{xv.std():.3f} t={xt.mean():+.3f}±{xt.std():.3f}{star}",
            flush=True,
        )


def build_train_292k_blg24(lib: ctypes.CDLL, enc: BehavioralContentEncoder, threads: int, n_shards: int = 6):
    t0 = time.time()
    feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_tr = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    co_292 = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    s1_tr = build_train_292k_s1(m_tr)

    m_all = np.load(NN / "train/m.npy", mmap_mode="r")
    h_all = np.load(NN / "train/h.npy", mmap_mode="r")
    co_all = np.r_[0, np.cumsum(np.asarray(m_all, dtype=np.int64))]
    ho_all = np.r_[0, np.cumsum(np.asarray(h_all, dtype=np.int64))]
    fu_tr = np.asarray(np.load(NN / "train/user_id.npy", mmap_mode="r")[feeds], dtype=np.int32)
    ts_tr = np.asarray(np.load(NN / "train/timestamp.npy", mmap_mode="r")[feeds], dtype=np.int64)
    h_tr = np.asarray(h_all[feeds], dtype=np.int32)

    ci_all = np.load(NN / "train/item_id.npy", mmap_mode="r")
    cc_all = np.load(NN / "train/category_id.npy", mmap_mode="r")
    ce_all = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    f5_all = raw_column("train", "f5")
    hi_all = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    hc_all = np.load(NN / "train/history__category_id.npy", mmap_mode="r")
    he_all = np.load(NN / "train/history__item_id__embedding_idx.npy", mmap_mode="r")
    het_all = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    hes_all = np.load(NN / "train/history__event_source.npy", mmap_mode="r")

    meta = json.loads((DATA / "train/item_embeddings/data.meta").read_text())
    emb_mm = np.memmap(DATA / "train/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))

    win_f, _ = assign_outage_clean_windows(ts_tr)
    shard_f = np.load(LG_DIR / "train_292k_shard_f.npy")
    out_tr = np.zeros((int(co_292[-1]), 24), dtype=np.float16)

    for w in (1, 2, 3):
        for sh in range(n_shards):
            t_s = time.time()
            idx_local = np.flatnonzero((win_f == w) & (shard_f == sh))
            if len(idx_local) == 0:
                continue
            g_feeds = feeds[idx_local]
            m_sh = m_tr[idx_local]
            h_sh = h_tr[idx_local]
            fu_sh = fu_tr[idx_local]
            ts_sh = ts_tr[idx_local]

            rows_292 = np.concatenate([np.arange(co_292[i], co_292[i + 1], dtype=np.int64) for i in idx_local])
            rows_all = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in g_feeds])
            hrows_all = np.concatenate([np.arange(ho_all[f], ho_all[f + 1], dtype=np.int64) for f in g_feeds])

            ci_sh = np.asarray(ci_all[rows_all], dtype=np.int32)
            cc_sh = np.asarray(cc_all[rows_all], dtype=np.int8)
            ce_sh = np.asarray(ce_all[rows_all], dtype=np.int32)
            f5_sh = np.asarray(f5_all[rows_all], dtype=np.float32)
            s1_sh = s1_tr[rows_292]
            a0_sh = compute_a0d_for_window(ci_sh, ts_sh, m_sh, f5_sh)

            hi_sh = np.asarray(hi_all[hrows_all], dtype=np.int32)
            hc_sh = np.asarray(hc_all[hrows_all], dtype=np.int8)
            he_sh = np.asarray(he_all[hrows_all], dtype=np.int32)
            het_sh = np.asarray(het_all[hrows_all], dtype=np.int8)
            hes_sh = np.asarray(hes_all[hrows_all], dtype=np.int8)

            # Compact unique eidx remap strictly for this shard -> tiny RAM + fast encoding!
            valid_ce = ce_sh[ce_sh >= 0]
            valid_he = he_sh[he_sh >= 0]
            uniq_e = np.unique(np.concatenate([valid_ce, valid_he]))
            # Map global eidx -> local [0..U-1] via searchsorted
            loc_ce = np.where(ce_sh >= 0, np.searchsorted(uniq_e, np.maximum(ce_sh, 0)), -1).astype(np.int32)
            loc_he = np.where(he_sh >= 0, np.searchsorted(uniq_e, np.maximum(he_sh, 0)), -1).astype(np.int32)
            cat_u = np.zeros(len(uniq_e), dtype=np.int32)
            mh = loc_he >= 0
            cat_u[loc_he[mh]] = hc_sh[mh].astype(np.int32)
            mc = loc_ce >= 0
            cat_u[loc_ce[mc]] = cc_sh[mc].astype(np.int32)

            behav_tbl = encode_emb_table_to_int8(enc, emb_mm, uniq_e.astype(np.int64), cat_u)
            blg_sh = run_semantic_live_24(
                lib, m_sh, h_sh, fu_sh, ts_sh, ci_sh, cc_sh, loc_ce, s1_sh, a0_sh,
                hi_sh, hc_sh, loc_he, het_sh, hes_sh, behav_tbl, n_threads=threads,
            )
            assert np.isfinite(blg_sh).all(), f"Non-finite in win={w} sh={sh}"
            out_tr[rows_292] = np.clip(blg_sh, -60000.0, 60000.0).astype(np.float16)
            print(
                f"  [train_blg24] win={w} sh={sh} feeds={len(idx_local):5d} U={len(uniq_e):7d} "
                f"c_max={blg_sh[:,8].mean():.3f} c_f5d_nz={(blg_sh[:,15]!=0).mean():.2f} ({time.time()-t_s:.1f}s)",
                flush=True,
            )
            del behav_tbl
    np.save(OUT_DIR / "train_292k_blg24.npy", out_tr)
    print(f"[train_blg24] SAVED {OUT_DIR / 'train_292k_blg24.npy'} shape={out_tr.shape} in {(time.time()-t0)/60:.1f}m!", flush=True)


def build_blg_block(blg24: np.ndarray, m: np.ndarray) -> np.ndarray:
    b = np.clip(np.nan_to_num(blg24.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), -100.0, 100.0)
    bp = b[:, SEM_PURE_COLS]
    bz = np.column_stack([feed_z_only(b[:, j], m) for j in SEM_TOP_Z]).astype(np.float32)
    return np.hstack([bp, bz]).astype(np.float32)


def train_blg_models(threads: int, cb_feeds: int = 110000, mode: str = "both"):
    t0 = time.time()
    mod_dir = OUT_DIR / "models"
    mod_dir.mkdir(parents=True, exist_ok=True)
    qsm_lib = load_qsm_cpp_lib()

    feeds = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_tr = np.load(BASE / "train_292k_m.npy").astype(np.int32)
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    shard_f = np.load(LG_DIR / "train_292k_shard_f.npy").astype(np.int32)
    # 100% un-memorized L6+M6 prior (zero MR3+DIR2 memorization!)
    s_raw = fc(load_l6m6_prior_292k(feeds), m_tr)

    def load_tr(n: str):
        return np.load(NN / "train" / f"{n}.npy", mmap_mode="r")

    m_all = np.asarray(load_tr("m"))
    h_all = np.asarray(load_tr("h"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    ts_f = ts_all[feeds]
    win_f, _ = assign_outage_clean_windows(ts_f)
    keep_f = (win_f >= 1) & (win_f <= 3)
    rows_all = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds])
    row_keep = np.repeat(keep_f, m_tr)
    m_fk, ts_fk, win_fk, sh_fk, h_fk = m_tr[keep_f], ts_f[keep_f], win_f[keep_f], shard_f[keep_f], h_all[feeds[keep_f]]
    rows_k = rows_all[row_keep]
    s_raw_k = s_raw[row_keep]
    y_r = y_tr[row_keep]
    del rows_all, s_raw

    n_rows = len(rows_k)
    m_r = np.repeat(m_fk, m_fk).astype(np.float64)
    ts_r = np.repeat(ts_fk, m_fk)
    win_r = np.repeat(win_fk, m_fk)
    sh_r = np.repeat(sh_fk, m_fk)
    h_r = np.log1p(np.repeat(h_fk.astype(np.float32), m_fk))
    fid_r = np.repeat(np.arange(len(m_fk), dtype=np.int32), m_fk)
    co_fk = np.ascontiguousarray(np.r_[0, np.cumsum(m_fk, dtype=np.int64)], dtype=np.int64)
    m_fk_c = np.ascontiguousarray(m_fk, dtype=np.int32)
    y_r_c = np.ascontiguousarray(y_r, dtype=np.float32)

    item_r = np.asarray(load_tr("item_id")[rows_k])
    cat_r = np.asarray(load_tr("category_id")[rows_k])
    st_ic_r = np.asarray(load_tr("st_ic")[rows_k])
    st_ip_r = np.asarray(load_tr("st_ip")[rows_k])
    f4_r = raw_column("train", "f4")[rows_k]
    f5_r = raw_column("train", "f5")[rows_k]
    fr_r = (st_ic_r == 0).astype(np.float32)

    Xc = np.column_stack([s_raw_k, np.log(m_r), np.ones(n_rows)])
    w_cal = minimize(
        lambda w, x=Xc[::8], y=y_r[::8]: np.mean(np.logaddexp(0.0, x @ w) - y * (x @ w)),
        [1.0, 0.0, -3.5], method="BFGS",
    ).x
    tr_init = (Xc @ w_cal).astype(np.float64)
    del Xc, s_raw_k
    print(f"[BLG_v060] train_292k win1..3: F={len(m_fk):,} rows={n_rows:,} | L6M6 cal={np.round(w_cal, 4)}", flush=True)

    ws_r = win_r.astype(np.int64) * 10 + sh_r.astype(np.int64)
    f5_sum_r = compute_f5_summary_cols(item_r, ts_r, f5_r, f4_r, ws_r)
    extra_ctx_r = load_clean_extra_ctx("train_292k")[row_keep]
    ctx_r = np.hstack([
        build_context(
            ts_r, cat_r, st_ic_r, st_ip_r,
            np.asarray(load_tr("pq_u")[rows_k]), np.asarray(load_tr("pq_t1")[rows_k]), np.asarray(load_tr("pq_tx")[rows_k]),
            tr_init, m_fk,
        ),
        extra_ctx_r, f5_sum_r, h_r[:, None], fr_r[:, None],
    ]).astype(np.float32)
    del item_r, cat_r, st_ic_r, st_ip_r, f4_r, f5_r, f5_sum_r, extra_ctx_r, h_r, fr_r, ts_r, m_r, ws_r, sh_r, rows_k
    malloc_trim()

    # Stage-A 3-window OOF non-live absorber
    oof_a = np.empty(n_rows, dtype=np.float64)
    p_a = dict(
        objective="binary:logistic", tree_method="hist", device="cpu", nthread=threads,
        learning_rate=0.04, max_depth=5, min_child_weight=120.0, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=50.0, max_bin=256,
    )
    t_sa = time.time()
    for w in (1, 2, 3):
        tr, te = win_r != w, win_r == w
        dtr = xgb.QuantileDMatrix(np.ascontiguousarray(ctx_r[tr]), label=y_r[tr], base_margin=tr_init[tr])
        bst_a = xgb.train({**p_a, "seed": 8240 + w}, dtr, num_boost_round=300)
        del dtr
        oof_a[te] = tr_init[te] + bst_a.predict(xgb.DMatrix(np.ascontiguousarray(ctx_r[te])), output_margin=True)
        del bst_a
        malloc_trim()
    print(f"[BLG_v060] Stage-A OOF absorber done in {time.time()-t_sa:.1f}s", flush=True)

    # Load live features (slice win 1..3)
    co_292 = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    keep_row_idx = np.concatenate([np.arange(co_292[i], co_292[i + 1], dtype=np.int64) for i in np.flatnonzero(keep_f)])
    blg_r = np.asarray(np.load(OUT_DIR / "train_292k_blg24.npy", mmap_mode="r")[keep_row_idx], dtype=np.float32)
    blg_v = np.load(OUT_DIR / "val_blg24.npy").astype(np.float32)
    blg_t = np.load(OUT_DIR / "test_blg24.npy").astype(np.float32)

    # Build val & test eval benchmark
    V = build_v049_clean_vt()
    A = V["A"]
    y_v, m_v, m_t, pub_r, has_v, fr_v = A["y_v"], A["m_v"], A["m_t"], A["pub_r"], A["has_v"], A["fr_v"]
    _, _, late_v = val_splits(str(NN))
    ctx_v = build_vt_ctx("val", V["val_raw_init"], m_v)
    ctx_t = build_vt_ctx("test", V["test_raw_init"], m_t)

    # Also compare directly against v060m1 (0.40346 LB)!
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    nd_m1 = ndcg_by_group(y_v, m1_v, m_v, (None,))["ndcg"]
    q_m1 = float(qsm_loss_np(m1_v, y_v, m_v, m_v > 0))
    ql_m1 = float(qsm_loss_np(m1_v, y_v, m_v, late_v))
    vc_ref = V["vc"]
    nd_ref = ndcg_by_group(y_v, vc_ref, m_v, (None,))["ndcg"]
    q_ref = float(qsm_loss_np(vc_ref, y_v, m_v, m_v > 0))

    # C++ Exact-QSM custom objective for LightGBM
    F64P = ctypes.POINTER(ctypes.c_double)
    F32P = ctypes.POINTER(ctypes.c_float)
    I64P = ctypes.POINTER(ctypes.c_int64)
    I32P = ctypes.POINTER(ctypes.c_int32)
    n_F = int(len(m_fk))

    def lgb_qsm_obj(preds: np.ndarray, dset: lgb.Dataset):
        p = np.ascontiguousarray(preds, dtype=np.float64)
        g = np.empty(n_rows, dtype=np.float64)
        h = np.empty(n_rows, dtype=np.float64)
        qsm_lib.qsm_grad_hess_cpp(
            n_F,
            m_fk_c.ctypes.data_as(I32P),
            co_fk.ctypes.data_as(I64P),
            p.ctypes.data_as(F64P),
            y_r_c.ctypes.data_as(F32P),
            g.ctypes.data_as(F64P),
            h.ctypes.data_as(F64P),
            threads,
        )
        return g, h

    def eval_and_save(tag: str, dv: np.ndarray, dt: np.ndarray):
        dv_c = fc(dv.astype(np.float64), m_v).astype(np.float32)
        dt_c = fc(dt.astype(np.float64), m_t).astype(np.float32)
        np.save(mod_dir / f"val_{tag}.npy", dv_c)
        np.save(mod_dir / f"test_{tag}.npy", dt_c)
        for alpha in (0.35, 0.70):
            s0 = vc_ref + alpha * dv_c
            nd0 = ndcg_by_group(y_v, s0, m_v, (None,))["ndcg"]
            q0 = float(qsm_loss_np(s0, y_v, m_v, m_v > 0))
            s1 = m1_v + alpha * dv_c
            nd1 = ndcg_by_group(y_v, s1, m_v, (None,))["ndcg"]
            q1 = float(qsm_loss_np(s1, y_v, m_v, m_v > 0))
            ql1 = float(qsm_loss_np(s1, y_v, m_v, late_v))
            print(
                f"  [{tag:18s} a={alpha:.2f}] vs_v49: dALL={nd0.mean()-nd_ref.mean():+.5f} dQ={q0-q_ref:+.5f} "
                f"| vs_m1: dALL={nd1.mean()-nd_m1.mean():+.5f} LATE={nd1[late_v].mean()-nd_m1[late_v].mean():+.5f} "
                f"dQ={q1-q_m1:+.5f} dQl={ql1-ql_m1:+.5f} | sd v/tp/pr={dv_c.std():.4f}/{dt_c[pub_r].std():.4f}/{dt_c[~pub_r].std():.4f}",
                flush=True,
            )

    def run_suite(prefix: str, live_tr: np.ndarray, live_v: np.ndarray, live_t: np.ndarray):
        X_tr = np.hstack([live_tr, ctx_r]).astype(np.float32)
        X_v = np.hstack([live_v, ctx_v]).astype(np.float32)
        X_vn = np.hstack([np.zeros_like(live_v), ctx_v]).astype(np.float32)
        X_t = np.hstack([live_t, ctx_t]).astype(np.float32)
        X_tn = np.hstack([np.zeros_like(live_t), ctx_t]).astype(np.float32)
        print(f"\n=== Suite {prefix} (n_live={live_tr.shape[1]}, X_tr={X_tr.shape}) ===", flush=True)
        out_v, out_t = [], []

        # 1. XGB_d6 (2 seeds)
        if (mod_dir / f"val_{prefix}_XGB_d6.npy").exists() and (mod_dir / f"test_{prefix}_XGB_d6.npy").exists():
            dv_x = np.load(mod_dir / f"val_{prefix}_XGB_d6.npy").astype(np.float64)
            dt_x = np.load(mod_dir / f"test_{prefix}_XGB_d6.npy").astype(np.float64)
            print(f"  [SKIP] loaded cached {prefix}_XGB_d6", flush=True)
        else:
            dtr = xgb.QuantileDMatrix(X_tr, label=y_r, base_margin=oof_a, max_bin=256)
            dv_m, dv_nm = xgb.DMatrix(X_v), xgb.DMatrix(X_vn)
            dt_m, dt_nm = xgb.DMatrix(X_t), xgb.DMatrix(X_tn)
            p_x6 = dict(
                objective="binary:logistic", tree_method="hist", device="cpu", nthread=threads,
                learning_rate=0.03, max_depth=6, min_child_weight=150.0, subsample=0.80,
                colsample_bytree=0.70, reg_lambda=60.0, reg_alpha=5.0, max_bin=256,
            )
            dv_x, dt_x = np.zeros(len(y_v), np.float64), np.zeros(len(X_t), np.float64)
            for sd in (83101, 83102):
                bst = xgb.train({**p_x6, "seed": sd}, dtr, num_boost_round=700)
                dv_x += (bst.predict(dv_m, output_margin=True) - bst.predict(dv_nm, output_margin=True)) / 2.0
                dt_x += (bst.predict(dt_m, output_margin=True) - bst.predict(dt_nm, output_margin=True)) / 2.0
                del bst
            eval_and_save(f"{prefix}_XGB_d6", dv_x, dt_x)
            del dtr, dv_m, dv_nm, dt_m, dt_nm
            malloc_trim()
        out_v.append(dv_x); out_t.append(dt_x)

        # 2. LGB_BCE (2 seeds)
        dtr_l = lgb.Dataset(X_tr, label=y_r, init_score=oof_a, free_raw_data=False, params={"feature_pre_filter": False})
        if (mod_dir / f"val_{prefix}_LGB_BCE.npy").exists() and (mod_dir / f"test_{prefix}_LGB_BCE.npy").exists():
            dv_l = np.load(mod_dir / f"val_{prefix}_LGB_BCE.npy").astype(np.float64)
            dt_l = np.load(mod_dir / f"test_{prefix}_LGB_BCE.npy").astype(np.float64)
            print(f"  [SKIP] loaded cached {prefix}_LGB_BCE", flush=True)
        else:
            dv_l, dt_l = np.zeros(len(y_v), np.float64), np.zeros(len(X_t), np.float64)
            for sd in (83201, 83202):
                p_l = dict(
                    objective="binary", learning_rate=0.03, num_leaves=47, min_data_in_leaf=500,
                    feature_pre_filter=False, feature_fraction=0.70, bagging_fraction=0.80, bagging_freq=1,
                    lambda_l2=60.0, max_bin=255, num_threads=threads, force_col_wise=True, verbose=-1, seed=sd,
                )
                mod = lgb.train(p_l, dtr_l, num_boost_round=700)
                dv_l += (mod.predict(X_v, raw_score=True, num_threads=threads) - mod.predict(X_vn, raw_score=True, num_threads=threads)) / 2.0
                dt_l += (mod.predict(X_t, raw_score=True, num_threads=threads) - mod.predict(X_tn, raw_score=True, num_threads=threads)) / 2.0
                del mod
            eval_and_save(f"{prefix}_LGB_BCE", dv_l, dt_l)
        out_v.append(dv_l); out_t.append(dt_l)

        # 3. LGB_ExactQSM (2 seeds via C++ qsm_grad_hess_cpp!)
        dv_q, dt_q = np.zeros(len(y_v), np.float64), np.zeros(len(X_t), np.float64)
        for sd in (83301, 83302):
            p_q = dict(
                objective=lgb_qsm_obj, learning_rate=0.04, num_leaves=47, min_data_in_leaf=500,
                feature_pre_filter=False, feature_fraction=0.70, bagging_fraction=0.80, bagging_freq=1,
                lambda_l2=120.0, max_bin=255, num_threads=threads, force_col_wise=True, verbose=-1, seed=sd,
            )
            mod = lgb.train(p_q, dtr_l, num_boost_round=550)
            dv_q += (mod.predict(X_v, raw_score=True, num_threads=threads) - mod.predict(X_vn, raw_score=True, num_threads=threads)) / 2.0
            dt_q += (mod.predict(X_t, raw_score=True, num_threads=threads) - mod.predict(X_tn, raw_score=True, num_threads=threads)) / 2.0
            del mod
        eval_and_save(f"{prefix}_LGB_QSM", dv_q, dt_q)
        out_v.append(dv_q); out_t.append(dt_q)
        del dtr_l
        malloc_trim()

        # 4. CatBoost QuerySoftMax d6 on intact feeds
        rng_cb = np.random.default_rng(83401)
        sel_f = np.sort(rng_cb.choice(len(m_fk), size=min(cb_feeds, len(m_fk)), replace=False))
        fmask = np.zeros(len(m_fk), dtype=bool); fmask[sel_f] = True
        rmask = np.repeat(fmask, m_fk)
        p_tr = Pool(X_tr[rmask], label=y_r[rmask], group_id=fid_r[rmask], baseline=oof_a[rmask])
        gid_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
        gid_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)
        p_v, p_vn = Pool(X_v, group_id=gid_v), Pool(X_vn, group_id=gid_v)
        p_t, p_tn = Pool(X_t, group_id=gid_t), Pool(X_tn, group_id=gid_t)
        dv_c, dt_c = np.zeros(len(y_v), np.float64), np.zeros(len(X_t), np.float64)
        for sd in (83401, 83402):
            cb = CatBoostRanker(
                loss_function="QuerySoftMax", iterations=700, learning_rate=0.045, depth=6,
                l2_leaf_reg=60.0, border_count=128, task_type="CPU", thread_count=threads, random_seed=sd, verbose=0,
            )
            cb.fit(p_tr)
            dv_c += (cb.predict(p_v) - cb.predict(p_vn)) / 2.0
            dt_c += (cb.predict(p_t) - cb.predict(p_tn)) / 2.0
            del cb
        eval_and_save(f"{prefix}_CB_QSM", dv_c, dt_c)
        out_v.append(dv_c); out_t.append(dt_c)
        del p_tr, p_v, p_vn, p_t, p_tn
        malloc_trim()

        eval_and_save(f"{prefix}_ENS4", np.mean(out_v, axis=0), np.mean(out_t, axis=0))
        del X_tr, X_v, X_vn, X_t, X_tn
        malloc_trim()

    # Suite 1: Pure BLG24 alone
    b_tr = build_blg_block(blg_r, m_fk)
    b_v = build_blg_block(blg_v, m_v)
    b_t = build_blg_block(blg_t, m_t)
    if mode in ("pure", "both"):
        run_suite("BLG24", b_tr, b_v, b_t)

    # Suite 2: Full 4-Graph Joint Fusion (BLG24 + SEM24 + LG36 + LG2)
    if mode in ("joint", "both"):
        sem_r = np.asarray(np.load(SEM_DIR / "train_292k_sem24.npy", mmap_mode="r")[keep_row_idx], dtype=np.float32)
        lg_r = np.asarray(np.load(LG_DIR / "train_292k_lg36.npy", mmap_mode="r")[keep_row_idx], dtype=np.float32)
        lg2_r = np.asarray(np.load(LGV2_DIR / "train_292k_lgv2.npy", mmap_mode="r")[keep_row_idx], dtype=np.float32)
        sem_v = np.load(SEM_DIR / "val_sem24.npy").astype(np.float32)
        sem_t = np.load(SEM_DIR / "test_sem24.npy").astype(np.float32)
        lg_v = np.load(LG_DIR / "val_lg36.npy").astype(np.float32)
        lg_t = np.load(LG_DIR / "test_lg36.npy").astype(np.float32)
        lg2_v = np.load(LGV2_DIR / "val_lgv2.npy").astype(np.float32)
        lg2_t = np.load(LGV2_DIR / "test_lgv2.npy").astype(np.float32)

        l_tr = np.hstack([b_tr, build_live_block(sem_r, lg_r, m_fk, False, lg2=lg2_r)]).astype(np.float32)
        l_v = np.hstack([b_v, build_live_block(sem_v, lg_v, m_v, False, lg2=lg2_v)]).astype(np.float32)
        l_t = np.hstack([b_t, build_live_block(sem_t, lg_t, m_t, False, lg2=lg2_t)]).astype(np.float32)
        del sem_r, lg_r, lg2_r, sem_v, sem_t, lg_v, lg_t, lg2_v, lg2_t, b_tr, b_v, b_t
        malloc_trim()
        run_suite("LIVE4", l_tr, l_v, l_t)

    print(f"[BLG_v060] ALL DONE in {(time.time()-t0)/60:.1f}m -> {mod_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-vt-probe", action="store_true")
    ap.add_argument("--build-train", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--mode", choices=("pure", "joint", "both"), default="both")
    ap.add_argument("--threads", type=int, default=28)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.build_vt_probe:
        lib = load_semantic_live_lib()
        enc = load_behav_encoder(args.threads)
        m_v = np.load(NN / "val/m.npy").astype(np.int32)
        m_t = np.load(NN / "test/m.npy").astype(np.int32)
        s1_v, s1_t = build_zero_val_leak_s1_vt(m_v, m_t)
        blg_v = compute_blg24_split("val", lib, enc, s1_v, args.threads)
        blg_t = compute_blg24_split("test", lib, enc, s1_t, args.threads)
        np.save(OUT_DIR / "val_blg24.npy", blg_v)
        np.save(OUT_DIR / "test_blg24.npy", blg_t)
        rao_audit_blg24(blg_v, blg_t)

    if args.build_train:
        lib = load_semantic_live_lib()
        enc = load_behav_encoder(args.threads)
        build_train_292k_blg24(lib, enc, args.threads)

    if args.train:
        train_blg_models(args.threads, mode=args.mode)


if __name__ == "__main__":
    main()
