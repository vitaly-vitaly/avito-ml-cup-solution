#!/usr/bin/env python3
"""Build 40 brand-new, 100% ZERO-LEAK, ZERO-MEMORIZATION v060 inductive features identically across
`train_292k` (292,754 randomized feeds = 27.2M rows), `val` (1.39M), and `test` (2.90M)!

Every fitted auxiliary table (ui_ind4, sem_markov PMI/CLIFT, item f4/f5 lookup) is fit STRICTLY
on `train \\ feeds_292k` (ZERO overlap with `feeds_292k`, ZERO val labels!) so there is 0.00%
memorization when training R7_v060_ORTH on `train_292k`!
"""
from __future__ import annotations

import ctypes
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch/gpu_v060"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRATCH))

from tools.train_r292_v6_orth_cpu import load_l6m6_prior_292k, load_l6m6_prior_vt
from tools.train_v5_standalone_292k_cpu import BASE, GK, NN, feed_z_only
from train_collab_item2vec_gpu import BehavioralContentEncoder

OUT = SCRATCH / "r7_v060_feats"
N_CATS = 54
K1, K2 = 128, 64

FEAT_NAMES = [
    # 16 raw C++ BehavMetric-128 + behavioral slate + raw es>=4
    "bp_max1", "bp_top3", "bp_rec12", "bp_sharp", "bp_samecat_max",
    "bp_et2p_max", "bp_es4p_max", "bp_delta_vs_raw",
    "bp_slate_max_any", "bp_slate_mean", "bp_cos_top1", "bp_cos_top1_xgap",
    "bp_max_hi", "bp_cnt_hi85", "raw_es4_max1", "raw_es4_top3",
    # 8 within-feed z-scores of strongest BehavMetric cols
    "bp_max1_z", "bp_top3_z", "bp_sharp_z", "bp_samecat_max_z",
    "bp_delta_vs_raw_z", "bp_cos_top1_xgap_z", "bp_max_hi_z", "bp_es4p_max_z",
    # 5 semantic 8192-codebook Markov (strictly out-of-292k!)
    "c2_exact_rec", "c2_exact_et2p", "c2_slate_dup", "c1_pmi_max", "c1_clift_max",
    # 4 user_embedding -> cat & bilinear (strictly out-of-292k!)
    "ucat_ridge", "ucat_surplus", "bilin_raw", "bilin_wh",
    # 4 f4/f5 history profile & exact decoded age physics
    "hist_f5_absdiff", "samecat_hist_f4_absdiff", "exact_age_days_log", "f5_age_resid",
    # 3 exact causal past same-(user_id, item_id) ad-fatigue
    "past_ui_imp_log", "past_ui_skip_top10", "past_ui_clk",
]
Z_SRC_IDX = [0, 1, 3, 4, 7, 11, 12, 6]


def load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(SCRATCH / "lib_v060_292k_ext.so"))
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i16p = ctypes.POINTER(ctypes.c_int16)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_fp = ctypes.POINTER(ctypes.c_float)
    lib.extract_behav_and_slate_cpp.argtypes = [
        ctypes.c_int64, c_i32p, c_i32p, c_i64p, c_i64p,
        c_i32p, c_i32p, c_i8p, c_i8p, c_i8p, c_i8p,
        c_fp, c_i8p, c_fp, c_i8p, c_fp, c_fp, ctypes.c_int,
    ]
    lib.extract_sem_markov_cpp.argtypes = [
        ctypes.c_int64, c_i32p, c_i32p, c_i64p, c_i64p,
        c_i16p, c_i16p, c_i8p, c_fp, c_fp, c_fp, ctypes.c_int,
    ]
    return lib


def open_emb(split: str) -> np.ndarray:
    d = ROOT / "data/competition" / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def fit_out_of_292k_tables(feeds_292k: np.ndarray, c1_cent: np.ndarray):
    """Fit ui_ind4, sem_markov (PMI_c1, CLIFT_c1), and f5_age_cat STRICTLY on train \\ feeds_292k!"""
    t0 = time.time()
    sd = NN / "train"
    m_all = np.load(sd / "m.npy").astype(np.int64)
    h_all = np.load(sd / "h.npy").astype(np.int64)
    co = np.r_[0, np.cumsum(m_all)]
    hco = np.r_[0, np.cumsum(h_all)]
    n_feeds = len(m_all)
    in_292 = np.zeros(n_feeds, dtype=bool)
    in_292[feeds_292k] = True
    non292 = np.flatnonzero(~in_292)

    ue_all = np.load(sd / "user_embedding.npy", mmap_mode="r")
    y_all = np.load(sd / "target.npy", mmap_mode="r")
    ei_all = np.load(sd / "item_id__embedding_idx.npy", mmap_mode="r")
    cat_all = np.load(sd / "category_id.npy", mmap_mode="r")
    cl_all = np.load(sd / "cl.npy", mmap_mode="r")
    hei_all = np.load(sd / "history__item_id__embedding_idx.npy", mmap_mode="r")
    f4_all = np.load("/data/avito_v042/f32/train_f4.npy", mmap_mode="r")
    f5_all = np.load("/data/avito_v042/f32/train_f5.npy", mmap_mode="r")
    emb_tr = open_emb("train")

    # 1. Sample 450,000 non-292k feeds for ui_ind4 (W_ucat_ridge, W_bilin_raw, W_bilin_wh) + f5_age_cat + CLIFT_c1
    rng = np.random.default_rng(20261201)
    sel = np.sort(rng.choice(non292, size=min(450_000, len(non292)), replace=False))

    C_uv = np.zeros((128, 128), dtype=np.float64)
    S_u = np.zeros((128, 128), dtype=np.float64)
    S_dv = np.zeros((128, 128), dtype=np.float64)
    u_cat_diff = np.zeros((N_CATS, 128), dtype=np.float64)
    u_cat_cov = np.zeros((128, 128), dtype=np.float64)

    f5_ac_sum = np.zeros((16, N_CATS), dtype=np.float64)
    f5_ac_cnt = np.zeros((16, N_CATS), dtype=np.float64)

    # Coarse c1 transition & click-lift counts
    tr_c1 = np.zeros((K1, K1), dtype=np.float64)
    cl_pos = np.zeros((K1, K1), dtype=np.float64)
    cl_all_c = np.zeros((K1, K1), dtype=np.float64)

    c1_t = torch.from_numpy(c1_cent.astype(np.float32))  # [128, 128]

    # Process in feed chunks for blazing speed!
    B = 25000
    for bs in range(0, len(sel), B):
        bf = sel[bs : bs + B]
        # Gather user embeddings
        ue = np.asarray(ue_all[bf], dtype=np.float32)
        un = np.linalg.norm(ue, axis=1, keepdims=True)
        has_u = (un[:, 0] > 1e-4)
        ue = np.where(has_u[:, None], ue / np.maximum(un, 1e-6), 0.0)

        for idx_l, f in enumerate(bf):
            s, e = int(co[f]), int(co[f + 1])
            yf = np.asarray(y_all[s:e], dtype=np.float64)
            cf = np.clip(np.asarray(cat_all[s:e], dtype=np.int32), 0, N_CATS - 1)
            f4f = np.asarray(f4_all[s:e], dtype=np.float64)
            f5f = np.asarray(f5_all[s:e], dtype=np.float64)
            # f5_by_age_cat
            b4 = np.clip((f4f * 16.0).astype(np.int32), 0, 15)
            np.add.at(f5_ac_sum, (b4, cf), f5f)
            np.add.at(f5_ac_cnt, (b4, cf), 1.0)

            pf = yf.sum()
            if pf <= 0.0:
                continue
            if has_u[idx_l]:
                u = ue[idx_l].astype(np.float64)
                M = e - s
                # Category contrast
                pos_c = np.bincount(cf, weights=yf / pf, minlength=N_CATS)
                all_c = np.bincount(cf, minlength=N_CATS) / float(M)
                u_cat_diff += np.outer(pos_c - all_c, u)
                u_cat_cov += np.outer(u, u)
                # Bilinear contrast on positive & 1 random negative
                ef = np.asarray(ei_all[s:e], dtype=np.int64)
                pos_r = np.flatnonzero((yf > 0) & (ef >= 0))
                neg_r = np.flatnonzero((yf == 0) & (ef >= 0))
                if len(pos_r) > 0 and len(neg_r) > 0:
                    vp = np.asarray(emb_tr[ef[pos_r[0]]], dtype=np.float64)
                    vp /= max(np.linalg.norm(vp), 1e-6)
                    vn = np.asarray(emb_tr[ef[neg_r[idx_l % len(neg_r)]]], dtype=np.float64)
                    vn /= max(np.linalg.norm(vn), 1e-6)
                    dv = vp - vn
                    C_uv += np.outer(u, dv)
                    S_u += np.outer(u, u)
                    S_dv += np.outer(dv, dv)

            # Coarse c1 click-lift (sample every 2nd positive feed for speed -> ~200k feeds)
            if (idx_l & 1) == 0:
                hs, he = int(hco[f]), int(hco[f + 1])
                if he > hs:
                    # Last 8 history items
                    h_lo = max(hs, he - 8)
                    hef = np.asarray(hei_all[h_lo:he], dtype=np.int64)
                    okh = hef >= 0
                    if okh.any():
                        hv = np.asarray(emb_tr[hef[okh]], dtype=np.float32)
                        hv /= np.maximum(np.linalg.norm(hv, axis=1, keepdims=True), 1e-6)
                        hc1 = (hv @ c1_cent.T).argmax(1)
                        # Consecutive transitions inside recent history
                        if len(hc1) >= 2:
                            np.add.at(tr_c1, (hc1[:-1], hc1[1:]), 1.0)
                        # Click lift from last history item to candidates
                        last_c1 = int(hc1[-1])
                        cc_raw = np.asarray(cl_all[s:e], dtype=np.int32)
                        okc = (cc_raw >= 0) & (cc_raw < 8192)
                        if okc.any():
                            cc1 = cc_raw[okc] >> 6
                            np.add.at(cl_all_c[last_c1], cc1, 1.0)
                            np.add.at(cl_pos[last_c1], cc1, yf[okc])

    # Solve Ridge & Whitened Bilinear
    n_uc = max(1.0, np.trace(u_cat_cov) / 128.0)
    W_ucat_ridge = np.linalg.solve(u_cat_cov + (0.05 * n_uc + 50.0) * np.eye(128), u_cat_diff.T).T.astype(np.float32)
    W_bilin_raw = (C_uv / max(np.linalg.norm(C_uv), 1e-6)).astype(np.float32)
    eu, Vu = np.linalg.eigh(S_u / max(np.trace(S_u), 1e-6) + 1e-2 * np.eye(128))
    ev, Vv = np.linalg.eigh(S_dv / max(np.trace(S_dv), 1e-6) + 1e-2 * np.eye(128))
    Iu = Vu @ np.diag(1.0 / np.sqrt(np.maximum(eu, 1e-4))) @ Vu.T
    Iv = Vv @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-4))) @ Vv.T
    W_wh = Iu @ (C_uv / max(np.linalg.norm(C_uv), 1e-6)) @ Iv
    W_bilin_wh = (W_wh / max(np.linalg.norm(W_wh), 1e-6)).astype(np.float32)

    # PMI_c1 & CLIFT_c1
    tr_s = tr_c1 + 2.0
    p_ab = tr_s / tr_s.sum()
    p_a = p_ab.sum(1, keepdims=True)
    p_b = p_ab.sum(0, keepdims=True)
    pmi_c1 = np.clip(np.log(p_ab / np.maximum(p_a * p_b, 1e-12)), -4.0, 4.0).astype(np.float32)

    base_ctr = cl_pos.sum() / max(cl_all_c.sum(), 1.0)
    clift_c1 = np.clip(np.log((cl_pos + 10.0 * base_ctr) / (cl_all_c + 10.0) / max(base_ctr, 1e-6)), -3.0, 3.0).astype(np.float32)

    f5_ac_mean = ((f5_ac_sum + 5.0 * 0.25) / (f5_ac_cnt + 5.0)).astype(np.float32)

    print(f"[tables] Fitted strictly out-of-292k tables on {len(sel):,} feeds in {time.time()-t0:.1f}s!", flush=True)
    return {
        "W_ucat_ridge": W_ucat_ridge, "W_bilin_raw": W_bilin_raw, "W_bilin_wh": W_bilin_wh,
        "pmi_c1": pmi_c1, "clift_c1": clift_c1, "f5_ac_mean": f5_ac_mean,
    }


def build_item_f45_lookup(needed_items: np.ndarray, feeds_292k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute item_mean (f4, f5) strictly on train \\ feeds_292k for all needed history items."""
    t0 = time.time()
    sd = NN / "train"
    m_all = np.load(sd / "m.npy").astype(np.int64)
    co = np.r_[0, np.cumsum(m_all)]
    in_292 = np.zeros(len(m_all), dtype=bool)
    in_292[feeds_292k] = True

    iid_tr = np.load(sd / "item_id.npy", mmap_mode="r")
    f4_tr = np.load("/data/avito_v042/f32/train_f4.npy", mmap_mode="r")
    f5_tr = np.load("/data/avito_v042/f32/train_f5.npy", mmap_mode="r")

    Nu = len(needed_items)
    cnt = np.zeros(Nu, dtype=np.int32)
    s4 = np.zeros(Nu, dtype=np.float64)
    s5 = np.zeros(Nu, dtype=np.float64)

    N_tr = int(co[-1])
    CHUNK = 20_000_000
    for s in range(0, N_tr, CHUNK):
        e = min(N_tr, s + CHUNK)
        sub_id = np.asarray(iid_tr[s:e])
        idx = np.searchsorted(needed_items, sub_id)
        ok = (idx < Nu)
        ok[ok] &= (needed_items[idx[ok]] == sub_id[ok])
        if not ok.any():
            continue
        rows = np.flatnonzero(ok)
        fids = np.searchsorted(co, s + rows, side="right") - 1
        keep = ~in_292[fids]
        if not keep.any():
            continue
        rows = rows[keep]
        gi = idx[rows]
        np.add.at(cnt, gi, 1)
        np.add.at(s4, gi, np.asarray(f4_tr[s:e])[rows].astype(np.float64))
        np.add.at(s5, gi, np.asarray(f5_tr[s:e])[rows].astype(np.float64))

    has = cnt > 0
    m4 = np.where(has, s4 / np.maximum(cnt, 1), 0.0).astype(np.float32)
    m5 = np.where(has, s5 / np.maximum(cnt, 1), 0.0).astype(np.float32)
    print(f"[item_f45] Built out-of-292k lookup for {Nu:,} hist items (cov={has.mean()*100:.1f}%) in {time.time()-t0:.1f}s", flush=True)
    return has, m4, m5


def build_causal_ad_fatigue(feeds_292k: np.ndarray) -> dict[str, np.ndarray]:
    """Compute exact CAUSAL past same-(uid>0, item_id) impressions, top-10 skips, and clicks
    for train_292k (from strictly earlier train feeds), val (train + earlier val), test (train + val + earlier test)."""
    t0 = time.time()
    # Collect all uid > 0 appearing in train_292k, val, test
    uid_tr = np.load(NN / "train/user_id.npy")
    ts_tr = np.load(NN / "train/timestamp.npy")
    m_tr = np.load(NN / "train/m.npy").astype(np.int64)
    co_tr = np.r_[0, np.cumsum(m_tr)]
    iid_tr = np.load(NN / "train/item_id.npy", mmap_mode="r")
    y_tr = np.load(NN / "train/target.npy", mmap_mode="r")
    pos_tr = np.load(NN / "train/pos.npy", mmap_mode="r")

    uid_v = np.load(NN / "val/user_id.npy"); ts_v = np.load(NN / "val/timestamp.npy")
    m_v = np.load(NN / "val/m.npy").astype(np.int64); co_v = np.r_[0, np.cumsum(m_v)]
    iid_v = np.load(NN / "val/item_id.npy")

    uid_t = np.load(NN / "test/user_id.npy"); ts_t = np.load(NN / "test/timestamp.npy")
    m_t = np.load(NN / "test/m.npy").astype(np.int64); co_t = np.r_[0, np.cumsum(m_t)]
    iid_t = np.load(NN / "test/item_id.npy")

    # Target user set (all uid > 0 in train_292k, val, test)
    target_uids = np.unique(np.concatenate([
        uid_tr[feeds_292k][uid_tr[feeds_292k] > 0],
        uid_v[uid_v > 0],
        uid_t[uid_t > 0],
    ]))

    # Index feeds chronologically per target user across train (src=0), val (src=1), test (src=2)
    tr_sel = np.flatnonzero(np.isin(uid_tr, target_uids))
    v_sel = np.flatnonzero(uid_v > 0)
    t_sel = np.flatnonzero(uid_t > 0)

    # Map train feed_id -> index in feeds_292k (-1 if not in 292k)
    f292_pos = np.full(len(m_tr), -1, dtype=np.int32)
    f292_pos[feeds_292k] = np.arange(len(feeds_292k), dtype=np.int32)
    co_292 = np.r_[0, np.cumsum(m_tr[feeds_292k], dtype=np.int64)]

    out_292 = np.zeros((int(co_292[-1]), 3), dtype=np.float32)
    out_v = np.zeros((len(iid_v), 3), dtype=np.float32)
    out_t = np.zeros((len(iid_t), 3), dtype=np.float32)

    # Concatenate (uid, ts, src, fid) and sort by (uid, ts, src)
    all_u = np.concatenate([uid_tr[tr_sel], uid_v[v_sel], uid_t[t_sel]])
    all_ts = np.concatenate([ts_tr[tr_sel], ts_v[v_sel], ts_t[t_sel]])
    all_src = np.concatenate([
        np.zeros(len(tr_sel), dtype=np.int8),
        np.ones(len(v_sel), dtype=np.int8),
        np.full(len(t_sel), 2, dtype=np.int8),
    ])
    all_fid = np.concatenate([tr_sel.astype(np.int32), v_sel.astype(np.int32), t_sel.astype(np.int32)])
    ord_a = np.lexsort((all_src, all_ts, all_u))
    all_u = all_u[ord_a]; all_ts = all_ts[ord_a]; all_src = all_src[ord_a]; all_fid = all_fid[ord_a]

    # Only users with >=2 total feeds can have past same-(u,i) impressions!
    chg = np.r_[True, all_u[1:] != all_u[:-1]]
    gs = np.flatnonzero(chg); ge = np.r_[gs[1:], len(all_u)]
    multi = np.flatnonzero(ge - gs >= 2)
    print(f"[ad_fatigue] Processing {len(multi):,} multi-feed users across train+val+test...", flush=True)

    y_v = np.load(NN / "val/target.npy")
    for gi in multi:
        s0, e0 = int(gs[gi]), int(ge[gi])
        seen: dict[int, list[int]] = {}  # item_id -> [imp_cnt, skip_t10_cnt, clk_cnt]
        for p in range(s0, e0):
            src = int(all_src[p]); f = int(all_fid[p])
            if src == 0:
                rs, re = int(co_tr[f]), int(co_tr[f + 1])
                items = np.asarray(iid_tr[rs:re])
                p292 = int(f292_pos[f])
                if p292 >= 0 and seen:
                    os0 = int(co_292[p292])
                    for k, it in enumerate(items):
                        st = seen.get(int(it))
                        if st is not None:
                            out_292[os0 + k, 0] = np.log1p(st[0])
                            out_292[os0 + k, 1] = float(st[1] > 0)
                            out_292[os0 + k, 2] = float(st[2] > 0)
                yf = np.asarray(y_tr[rs:re])
                pf = np.asarray(pos_tr[rs:re])
                for k, it in enumerate(items):
                    it_i = int(it)
                    st = seen.get(it_i)
                    if st is None:
                        st = [0, 0, 0]
                        seen[it_i] = st
                    st[0] += 1
                    if yf[k] == 1:
                        st[2] += 1
                    elif pf[k] < 10:
                        st[1] += 1
            elif src == 1:
                rs, re = int(co_v[f]), int(co_v[f + 1])
                items = iid_v[rs:re]
                if seen:
                    for k, it in enumerate(items):
                        st = seen.get(int(it))
                        if st is not None:
                            out_v[rs + k, 0] = np.log1p(st[0])
                            out_v[rs + k, 1] = float(st[1] > 0)
                            out_v[rs + k, 2] = float(st[2] > 0)
                # Update seen for strictly future val/test feeds (NOTE: no val labels used for test! Only imp!)
                for k, it in enumerate(items):
                    it_i = int(it)
                    st = seen.get(it_i)
                    if st is None:
                        st = [0, 0, 0]
                        seen[it_i] = st
                    st[0] += 1
            else:
                rs, re = int(co_t[f]), int(co_t[f + 1])
                items = iid_t[rs:re]
                if seen:
                    for k, it in enumerate(items):
                        st = seen.get(int(it))
                        if st is not None:
                            out_t[rs + k, 0] = np.log1p(st[0])
                            out_t[rs + k, 1] = float(st[1] > 0)
                            out_t[rs + k, 2] = float(st[2] > 0)
                for k, it in enumerate(items):
                    it_i = int(it)
                    st = seen.get(it_i)
                    if st is None:
                        st = [0, 0, 0]
                        seen[it_i] = st
                    st[0] += 1

    print(
        f"[ad_fatigue] Done in {time.time()-t0:.1f}s | nz%: 292k={(out_292[:,0]>0).mean()*100:.2f}% "
        f"val={(out_v[:,0]>0).mean()*100:.2f}% test={(out_t[:,0]>0).mean()*100:.2f}%",
        flush=True,
    )
    return {"train_292k": out_292, "val": out_v, "test": out_t}


@torch.no_grad()
def extract_split(
    split: str,
    lib: ctypes.CDLL,
    enc: BehavioralContentEncoder,
    c1_cent: np.ndarray,
    c2_cent: np.ndarray,
    tables: dict,
    item_lut: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ad_fat: np.ndarray,
    s_prior: np.ndarray,
    feeds_292k: np.ndarray | None = None,
    n_threads: int = 30,
) -> np.ndarray:
    t0 = time.time()
    raw_sp = "train" if split == "train_292k" else split
    sd = NN / raw_sp
    emb_mm = open_emb(raw_sp)

    if split == "train_292k":
        assert feeds_292k is not None
        m_all = np.load(sd / "m.npy").astype(np.int32)
        h_all = np.load(sd / "h.npy").astype(np.int32)
        co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
        hco_all = np.r_[0, np.cumsum(h_all, dtype=np.int64)]
        m = m_all[feeds_292k].astype(np.int32)
        h = h_all[feeds_292k].astype(np.int32)
        rows = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds_292k])
        hrows = np.concatenate([np.arange(hco_all[f], hco_all[f + 1], dtype=np.int64) for f in feeds_292k])
        cat = np.asarray(np.load(sd / "category_id.npy", mmap_mode="r")[rows], dtype=np.int8)
        ei = np.asarray(np.load(sd / "item_id__embedding_idx.npy", mmap_mode="r")[rows], dtype=np.int64)
        cl_c = np.asarray(np.load(sd / "cl.npy", mmap_mode="r")[rows], dtype=np.int16)
        f4 = np.asarray(np.load("/data/avito_v042/f32/train_f4.npy", mmap_mode="r")[rows], dtype=np.float32)
        f5 = np.asarray(np.load("/data/avito_v042/f32/train_f5.npy", mmap_mode="r")[rows], dtype=np.float32)
        hcat = np.asarray(np.load(sd / "history__category_id.npy", mmap_mode="r")[hrows], dtype=np.int8)
        hei = np.asarray(np.load(sd / "history__item_id__embedding_idx.npy", mmap_mode="r")[hrows], dtype=np.int64)
        het = np.asarray(np.load(sd / "history__event_type.npy", mmap_mode="r")[hrows], dtype=np.int8)
        hes = np.asarray(np.load(sd / "history__event_source.npy", mmap_mode="r")[hrows], dtype=np.int8)
        hiid = np.asarray(np.load(sd / "history__item_id.npy", mmap_mode="r")[hrows], dtype=np.int64)
        ue = np.asarray(np.load(sd / "user_embedding.npy", mmap_mode="r")[feeds_292k], dtype=np.float32)
        del rows, hrows
    else:
        m = np.load(sd / "m.npy").astype(np.int32)
        h = np.load(sd / "h.npy").astype(np.int32)
        cat = np.load(sd / "category_id.npy").astype(np.int8)
        ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
        cl_c = np.load(sd / "cl.npy").astype(np.int16)
        f4 = np.load(f"/data/avito_v042/f32/{split}_f4.npy").astype(np.float32)
        f5 = np.load(f"/data/avito_v042/f32/{split}_f5.npy").astype(np.float32)
        hcat = np.load(sd / "history__category_id.npy").astype(np.int8)
        hei = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)
        het = np.load(sd / "history__event_type.npy").astype(np.int8)
        hes = np.load(sd / "history__event_source.npy").astype(np.int8)
        hiid = np.load(sd / "history__item_id.npy").astype(np.int64)
        ue = np.load(sd / "user_embedding.npy").astype(np.float32)

    n_feeds = len(m)
    N = int(m.sum())
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    hco = np.r_[0, np.cumsum(h, dtype=np.int64)]
    print(f"[{split}] Loaded arrays: feeds={n_feeds:,} rows={N:,} hrows={len(hei):,} ({time.time()-t0:.1f}s)", flush=True)

    # 1. Deduplicate valid (ei, cat) keys so BehavMetric-128 & clusters.pt run ONLY on unique items!
    c_ok = ei >= 0
    h_ok = hei >= 0
    c_key = np.where(c_ok, (ei << 7) | np.clip(cat.astype(np.int64), 0, 127), -1)
    h_key = np.where(h_ok, (hei << 7) | np.clip(hcat.astype(np.int64), 0, 127), -1)
    u_keys = np.unique(np.concatenate([c_key[c_ok], h_key[h_ok]]))
    Nu = len(u_keys)
    u_ei = (u_keys >> 7).astype(np.int64)
    u_cat = (u_keys & 127).astype(np.int64)
    print(f"[{split}] Unique valid (emb_idx, cat) pairs: {Nu:,} ({time.time()-t0:.1f}s)", flush=True)

    c_uidx = np.full(N, -1, dtype=np.int32)
    c_uidx[c_ok] = np.searchsorted(u_keys, c_key[c_ok]).astype(np.int32)
    h_uidx = np.full(len(hei), -1, dtype=np.int32)
    h_uidx[h_ok] = np.searchsorted(u_keys, h_key[h_ok]).astype(np.int32)
    del c_key, h_key, u_keys

    # Encode unique items -> B_emb(int8), B_inv(f32), R_emb(int8), R_inv(f32), u_cl(int16)
    B_emb = np.empty((Nu, 128), dtype=np.int8)
    B_inv = np.empty(Nu, dtype=np.float32)
    R_emb = np.empty((Nu, 128), dtype=np.int8)
    R_inv = np.empty(Nu, dtype=np.float32)
    u_cl = np.full(Nu, 8192, dtype=np.int16)

    torch.set_num_threads(n_threads)
    c1_t = torch.from_numpy(c1_cent.astype(np.float32))
    c2_t = torch.from_numpy(c2_cent.astype(np.float32))
    B = 262144
    for s in range(0, Nu, B):
        e = min(Nu, s + B)
        raw = np.asarray(emb_mm[u_ei[s:e]], dtype=np.float32) * (1.0 / 127.0)
        rn = np.linalg.norm(raw, axis=1, keepdims=True)
        valid_r = rn[:, 0] > 1e-6
        ru = np.where(valid_r[:, None], raw / np.maximum(rn, 1e-6), 0.0)
        # Quantize raw unit to int8
        rq = np.clip(np.rint(ru * 127.0), -127, 127).astype(np.int8)
        R_emb[s:e] = rq
        R_inv[s:e] = np.where(valid_r, 1.0 / np.maximum(np.linalg.norm(rq.astype(np.float32), axis=1), 1e-6), 0.0)
        # BehavMetric-128 pure projection
        zt = enc.encode_pure(torch.from_numpy(ru), torch.from_numpy(u_cat[s:e]))
        zn = zt.numpy()
        bq = np.clip(np.rint(zn * 127.0), -127, 127).astype(np.int8)
        B_emb[s:e] = bq
        B_inv[s:e] = np.where(valid_r, 1.0 / np.maximum(np.linalg.norm(bq.astype(np.float32), axis=1), 1e-6), 0.0)
        # 8192 semantic codebook assignment (only needed for history items, cheap to do for all!)
        vt = torch.from_numpy(ru)
        top = (vt @ c1_t.T).argmax(1)
        sub = torch.einsum("nd,nkd->nk", vt, c2_t[top]).argmax(1)
        u_cl[s:e] = np.where(valid_r, (top * K2 + sub).numpy(), 8192).astype(np.int16)

    print(f"[{split}] Encoded {Nu:,} unique items (BehavMetric-128 + 8192-codebook) in {time.time()-t0:.1f}s", flush=True)

    # 2. C++ BehavMetric + Behavioral Slate + Raw es>=4 (16 cols)
    out_beh = np.empty((N, 16), dtype=np.float32)
    s_p32 = np.ascontiguousarray(s_prior.astype(np.float32))
    lib.extract_behav_and_slate_cpp(
        ctypes.c_int64(n_feeds),
        m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        hco.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        c_uidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        h_uidx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        hcat.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        het.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        hes.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        s_p32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        B_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        B_inv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        R_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        R_inv.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_beh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(n_threads),
    )
    print(f"[{split}] C++ BehavMetric+Slate done ({time.time()-t0:.1f}s) | bp_max1 mean={out_beh[:,0].mean():.4f} bp_max_hi mean={out_beh[:,12].mean():.4f}", flush=True)

    # 3. C++ Semantic 8192-Codebook Markov (5 cols)
    h_cl = np.where(h_uidx >= 0, u_cl[np.maximum(h_uidx, 0)], 8192).astype(np.int16)
    c_cl_use = np.where((cl_c >= 0) & (cl_c < 8192), cl_c, 8192).astype(np.int16)
    pmi_c1 = np.ascontiguousarray(tables["pmi_c1"], dtype=np.float32)
    clift_c1 = np.ascontiguousarray(tables["clift_c1"], dtype=np.float32)
    out_sem = np.empty((N, 5), dtype=np.float32)
    lib.extract_sem_markov_cpp(
        ctypes.c_int64(n_feeds),
        m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        hco.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        c_cl_use.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        h_cl.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        het.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        pmi_c1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        clift_c1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_sem.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(n_threads),
    )
    del B_emb, B_inv, u_cl, h_cl, c_cl_use, h_uidx
    print(f"[{split}] C++ SemMarkov done ({time.time()-t0:.1f}s) | c2_et2p>0={(out_sem[:,1]>0).mean()*100:.2f}%", flush=True)

    # 4. ui_ind4 (4 cols: ucat_ridge, ucat_surplus, bilin_raw, bilin_wh)
    un = np.linalg.norm(ue, axis=1, keepdims=True)
    has_u = un[:, 0] > 1e-4
    ue_u = np.where(has_u[:, None], ue / np.maximum(un, 1e-6), 0.0).astype(np.float32)
    # Feed-level category scores [n_feeds, 54]
    ucat_mat = ue_u @ tables["W_ucat_ridge"].T  # [n_feeds, 54]
    u_bil_raw = ue_u @ tables["W_bilin_raw"]    # [n_feeds, 128]
    u_bil_wh = ue_u @ tables["W_bilin_wh"]      # [n_feeds, 128]

    # Compute history category share per feed for ucat_surplus
    qid = np.repeat(np.arange(n_feeds, dtype=np.int32), m)
    cat_i = np.clip(cat.astype(np.int32), 0, N_CATS - 1)
    out_ui = np.zeros((N, 4), dtype=np.float32)
    out_ui[:, 0] = ucat_mat[qid, cat_i]
    # Fast history category share lookup
    hqid = np.repeat(np.arange(n_feeds, dtype=np.int32), h)
    hcat_i = np.clip(hcat.astype(np.int32), 0, N_CATS - 1)
    hc_cnt = np.zeros((n_feeds, N_CATS), dtype=np.float32)
    np.add.at(hc_cnt, (hqid, hcat_i), 1.0)
    hc_share = hc_cnt / np.maximum(h[:, None].astype(np.float32), 1.0)
    out_ui[:, 1] = out_ui[:, 0] - hc_share[qid, cat_i] * 0.15
    del hc_cnt, hc_share, ucat_mat

    # Chunked bilinear dot with R_emb
    for s in range(0, N, 1_500_000):
        e = min(N, s + 1_500_000)
        cu = c_uidx[s:e]
        ok = cu >= 0
        if not ok.any():
            continue
        loc = np.flatnonzero(ok)
        u_id = qid[s:e][loc]
        rv = R_emb[cu[loc]].astype(np.float32) * R_inv[cu[loc], None]
        out_ui[s + loc, 2] = (u_bil_raw[u_id] * rv).sum(1)
        out_ui[s + loc, 3] = (u_bil_wh[u_id] * rv).sum(1)
    del R_emb, R_inv, c_uidx, u_bil_raw, u_bil_wh
    print(f"[{split}] ui_ind4 done ({time.time()-t0:.1f}s)", flush=True)

    # 5. f4/f5 History Profile Match + Exact Decoded Age Physics (4 cols)
    lut_ids, lut_has, lut_m4, lut_m5 = item_lut
    hi_pos = np.searchsorted(lut_ids, hiid)
    hi_ok = (hi_pos < len(lut_ids))
    hi_ok[hi_ok] &= (lut_ids[hi_pos[hi_ok]] == hiid[hi_ok])
    hi_ok[hi_ok] &= lut_has[hi_pos[hi_ok]]

    # Recency weight per history row
    h_rel = np.arange(len(hiid), dtype=np.int64) - np.repeat(hco[:-1], h)
    h_dist = np.repeat(h, h) - 1 - h_rel
    hw = np.where(hi_ok, np.exp(-0.15 * np.minimum(h_dist, 64)).astype(np.float64), 0.0)
    hm4 = np.where(hi_ok, lut_m4[np.minimum(hi_pos, len(lut_ids) - 1)], 0.0).astype(np.float64)
    hm5 = np.where(hi_ok, lut_m5[np.minimum(hi_pos, len(lut_ids) - 1)], 0.0).astype(np.float64)

    w_f = np.bincount(hqid, weights=hw, minlength=n_feeds)
    u_f5 = np.where(w_f > 0, np.bincount(hqid, weights=hw * hm5, minlength=n_feeds) / np.maximum(w_f, 1e-9), 0.0).astype(np.float32)
    u_has_f = (w_f > 0).astype(np.float32)

    # Same-category user history f4 via flat (feed*54 + cat) bincount!
    hc_key = hqid.astype(np.int64) * N_CATS + hcat_i.astype(np.int64)
    ok_h = hw > 0
    # Aggregate only active (feed, cat) pairs cleanly via flat array (n_feeds * 54 * 4B <= 63 MB!)
    fc_w = np.bincount(hc_key[ok_h], weights=hw[ok_h], minlength=n_feeds * N_CATS)
    fc_s4 = np.bincount(hc_key[ok_h], weights=(hw * hm4)[ok_h], minlength=n_feeds * N_CATS)
    c_key_fc = qid.astype(np.int64) * N_CATS + cat_i.astype(np.int64)
    cw_r = fc_w[c_key_fc]
    cm4_r = np.where(cw_r > 0, fc_s4[c_key_fc] / np.maximum(cw_r, 1e-9), 0.0).astype(np.float32)

    out_f45 = np.empty((N, 4), dtype=np.float32)
    out_f45[:, 0] = u_has_f[qid] * np.abs(f5 - u_f5[qid])
    out_f45[:, 1] = np.where(cw_r > 0, np.abs(f4 - cm4_r), 0.0).astype(np.float32)
    out_f45[:, 2] = np.log1p(np.maximum(np.exp(7.0 * np.clip(f4, 0.0, 1.0)) - 1.0, 0.0)).astype(np.float32)
    b4 = np.clip((f4 * 16.0).astype(np.int32), 0, 15)
    out_f45[:, 3] = (f5 - tables["f5_ac_mean"][b4, cat_i]).astype(np.float32)
    del fc_w, fc_s4, hqid, qid

    # 6. Assemble all 40 cols (including 8 within-feed z-scores of BehavMetric!)
    X40 = np.empty((N, 40), dtype=np.float16)
    X40[:, 0:16] = np.clip(np.nan_to_num(out_beh, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0).astype(np.float16)
    for j, idx_z in enumerate(Z_SRC_IDX):
        X40[:, 16 + j] = np.clip(feed_z_only(out_beh[:, idx_z], m), -5.0, 5.0).astype(np.float16)
    X40[:, 24:29] = np.clip(np.nan_to_num(out_sem, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0).astype(np.float16)
    X40[:, 29:33] = np.clip(np.nan_to_num(out_ui, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0).astype(np.float16)
    X40[:, 33:37] = np.clip(np.nan_to_num(out_f45, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0).astype(np.float16)
    X40[:, 37:40] = np.clip(np.nan_to_num(ad_fat, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0).astype(np.float16)

    del out_beh, out_sem, out_ui, out_f45
    gc.collect()
    print(f"[{split}] DONE 40 cols shape={X40.shape} ({X40.nbytes/1e9:.2f} GB) in {time.time()-t0:.1f}s!", flush=True)
    return X40


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    lib = load_lib()
    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)

    # Load BehavMetric-128 pure encoder
    ck = torch.load(SCRATCH / "outputs/behav_metric/behav_pure_encoder.pt", map_location="cpu", weights_only=False)
    enc = BehavioralContentEncoder(d_hid=ck["d_hid"], d_out=ck["d_out"])
    enc.load_state_dict(ck["pure_state"], strict=False)
    enc.eval()

    # Load 8192 semantic clusters
    cl_pt = torch.load(NN / "clusters.pt", map_location="cpu", weights_only=False)
    c1_cent = cl_pt["c1"].numpy().astype(np.float32)
    c2_cent = cl_pt["c2"].numpy().astype(np.float32)

    # 1. Fit strictly out-of-292k tables
    tables = fit_out_of_292k_tables(feeds_292k, c1_cent)

    # 2. Collect ALL unique history item_ids needed across train_292k, val, test for out-of-292k f4/f5 lookup
    h_all = np.load(NN / "train/h.npy").astype(np.int64)
    hco_all = np.r_[0, np.cumsum(h_all)]
    hrows_292 = np.concatenate([np.arange(hco_all[f], hco_all[f + 1], dtype=np.int64) for f in feeds_292k])
    hiid_292 = np.asarray(np.load(NN / "train/history__item_id.npy", mmap_mode="r")[hrows_292], dtype=np.int64)
    del hrows_292
    need_hist = np.unique(np.concatenate([
        hiid_292,
        np.load(NN / "val/history__item_id.npy").astype(np.int64),
        np.load(NN / "test/history__item_id.npy").astype(np.int64),
    ]))
    del hiid_292
    has_f45, m4_lut, m5_lut = build_item_f45_lookup(need_hist, feeds_292k)
    item_lut = (need_hist, has_f45, m4_lut, m5_lut)

    # 3. Causal past same-(uid>0, item_id) ad-fatigue
    ad_fats = build_causal_ad_fatigue(feeds_292k)

    # 4. Un-memorized L6+M6 priors
    s_tr = load_l6m6_prior_292k(feeds_292k)
    s_v = load_l6m6_prior_vt("val")
    s_t = load_l6m6_prior_vt("test")

    # 5. Extract all 3 splits identically + verify parity!
    mats = {}
    for sp, sp_s, f292 in [("val", s_v, None), ("test", s_t, None), ("train_292k", s_tr, feeds_292k)]:
        X = extract_split(sp, lib, enc, c1_cent, c2_cent, tables, item_lut, ad_fats[sp], sp_s, f292, n_threads=30)
        np.save(OUT / f"{sp}_v060_40c.npy", X)
        mats[sp] = X

    (OUT / "feat_names.json").write_text(json.dumps(FEAT_NAMES, indent=2))

    # Parity check across train_292k / val / test!
    print("\n=== PARITY CHECK (mean / std across train_292k | val | test) ===", flush=True)
    for j in range(len(FEAT_NAMES)):
        t_v = mats["train_292k"][::10, j].astype(np.float32)
        v_v = mats["val"][:, j].astype(np.float32)
        te_v = mats["test"][:, j].astype(np.float32)
        print(
            f"  {j:2d} {FEAT_NAMES[j]:24s} | tr={t_v.mean():+.3f}({t_v.std():.3f}) "
            f"| val={v_v.mean():+.3f}({v_v.std():.3f}) | test={te_v.mean():+.3f}({te_v.std():.3f})",
            flush=True,
        )
    print(f"\n[ALL DONE] {time.time()-t0:.1f}s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
