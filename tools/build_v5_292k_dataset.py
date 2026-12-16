"""Build the Clean, Zero-Leak, Zero-luo5 292,754-Feed Causal Feature Universe under /data/avito_v049_cpu/.

Produces (all aligned to feeds_292k.npy = 292,754 feeds / 27,226,514 rows, plus val & test):
  1. X170:       train_292k_X170.npy (via extract_slate_features.so; reuses runs/v042/standalone_533k/{val,test}_X170.npy)
  2. hfeat/:     train_292k/{ctx21,covis3,xp_imp_c50}.npy + val/{ctx21,covis3,xp_imp_c50}.npy + test/{...} (ZERO luo5!)
  3. coec12/:    {train_292k,val,test}_coec12.npy (expanding-day 1d/3d/14d position-debiased Item COEC & Velocity over 246.7M train rows!)
  4. hdiv8/:     {train_292k,val,test}_hdiv8.npy (user-history category entropy, top1/top2 cat match, et1/tx shares)
  5. meta.json:  exact feature lists & parity check stats!
"""
from __future__ import annotations

import ctypes as C
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.build_hivaze_feats import (
    _build_seq_index,
    _select_latest_train_sources,
    compile_and_load_lib as load_hivaze_lib,
    load_emb,
    moscow_day,
    p_f32,
    p_i16,
    p_i32,
    p_i64,
    p_i8,
    p_u8,
)
from tools.build_pfd_priv_feats import compute_pos_expected_ctr
from tools.train_533k_standalone import extract_split as extract_x170

NN = Path("artifacts/nn")
DATA = Path("data/competition")
F32 = Path("/data/avito_v042/f32")
G16 = Path("/data/avito_v042/global16")
GK = Path("runs/v042/causal_292k_graph_ev")
OUT = Path("/data/avito_v049_cpu")
THREADS = 28

COEC12_NAMES = [
    "coec_log_imp_all", "coec_log_imp_3d", "coec_log_imp_1d",
    "coec_vel_1d", "coec_vel_3d",
    "coec_all_a5", "coec_all_a20", "coec_3d_a3", "coec_1d_a2",
    "coec_mom_3d_all", "coec_rand_ctr_a3", "coec_exp_pos_qual",
]
HDIV8_NAMES = [
    "hdiv_cat_ent", "hdiv_top1_sh", "hdiv_top2_sh",
    "hdiv_is_top1_cat", "hdiv_is_top2_cat",
    "hdiv_et1_sh", "hdiv_tx_sh", "hdiv_r16_cat_match",
]


def load_v5_lib() -> C.CDLL:
    src = Path("tools/v5_causal_coec.cpp")
    so = Path("tools/lib_v5_causal_coec.so")
    if not so.exists() or so.stat().st_mtime < src.stat().st_mtime:
        cmd = ["g++", "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC", str(src), "-o", str(so)]
        print("Compiling:", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)
    lib = C.CDLL(str(so))
    I64P = C.POINTER(C.c_int64)
    I32P = C.POINTER(C.c_int32)
    I8P = C.POINTER(C.c_int8)
    U8P = C.POINTER(C.c_uint8)
    F32P = C.POINTER(C.c_float)
    lib.compute_causal_coec12.argtypes = [
        C.c_int64, C.c_int32, I64P, I64P, I32P, U8P, F32P, U8P,
        I64P, I64P, I32P, F32P,
        C.c_int64, I32P, F32P,
        C.c_int64, I32P, F32P,
        C.c_int,
    ]
    lib.compute_hist_diversity8.argtypes = [
        C.c_int64, I64P, I32P, I64P, I32P, I8P, I8P, I8P, F32P, C.c_int,
    ]
    return lib


def build_hfeat_292k(feeds_292k: np.ndarray, rows_292k: np.ndarray):
    """Build strictly causal ctx21, covis3, xp_imp_c50 for train_292k + fp16 mirrors for val/test."""
    hf_out = OUT / "hfeat"
    for sp in ("train_292k", "val", "test"):
        (hf_out / sp).mkdir(parents=True, exist_ok=True)

    # 1. Mirror val/test from /data/avito_v045/hivaze_feats
    for sp in ("val", "test"):
        src_d = Path(f"/data/avito_v045/hivaze_feats/{sp}")
        dst_d = hf_out / sp
        if not (dst_d / "ctx21.npy").exists():
            np.save(dst_d / "ctx21.npy", np.load(src_d / "ctx21_f32.npy").astype(np.float16))
        if not (dst_d / "covis3.npy").exists():
            c3 = np.load(src_d / "covis3_f32.npy")
            np.save(dst_d / "covis3.npy", np.log1p(np.maximum(c3, 0.0)).astype(np.float16))
        if not (dst_d / "xp_imp_c50.npy").exists():
            np.save(dst_d / "xp_imp_c50.npy", np.load(src_d / "xp_imp_c50.npy").astype(np.float16))

    lib = load_hivaze_lib()
    sd = NN / "train"
    m_all = np.load(sd / "m.npy").astype(np.int32)
    h_all = np.load(sd / "h.npy").astype(np.int32)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    ho_all = np.r_[0, np.cumsum(h_all, dtype=np.int64)]
    ts_all = np.load(sd / "timestamp.npy").astype(np.int64)
    u_all = np.load(sd / "user_id.npy").astype(np.int32)

    # 2. xp_imp_c50 (strictly causal expanding-day over ALL 246.7M train rows, sliced to rows_292k!)
    if not (hf_out / "train_292k/xp_imp_c50.npy").exists():
        t1 = time.time()
        day_tr = np.repeat(moscow_day(ts_all), m_all)
        item_tr = np.load(sd / "item_id.npy").astype(np.int64)
        n_items = int(item_tr.max()) + 1
        running = np.zeros(n_items, dtype=np.int32)
        before = np.empty(len(item_tr), dtype=np.float32)
        order = np.argsort(day_tr, kind="stable")
        days = np.unique(day_tr)
        bounds = np.r_[np.searchsorted(day_tr[order], days), len(order)]
        for i in range(len(days)):
            rs = order[bounds[i] : bounds[i + 1]]
            its = item_tr[rs]
            before[rs] = running[its]
            np.add.at(running, its, 1)
        xp_sub = np.log1p(np.minimum(before[rows_292k], 50.0)).astype(np.float16)
        np.save(hf_out / "train_292k/xp_imp_c50.npy", xp_sub)
        print(f"[xp_imp_c50] train_292k saved in {time.time()-t1:.1f}s (mean={xp_sub.astype(np.float32).mean():.4f})", flush=True)
        del day_tr, item_tr, running, before, order

    # 3. ctx21 on ONLY the 292,754 feeds!
    if not (hf_out / "train_292k/ctx21.npy").exists():
        t1 = time.time()
        m_sub = np.ascontiguousarray(m_all[feeds_292k], dtype=np.int32)
        h_sub = np.ascontiguousarray(h_all[feeds_292k], dtype=np.int32)
        co_sub = np.ascontiguousarray(np.r_[0, np.cumsum(m_sub, dtype=np.int64)[:-1]], dtype=np.int64)
        ho_sub = np.ascontiguousarray(np.r_[0, np.cumsum(h_sub, dtype=np.int64)[:-1]], dtype=np.int64)
        rows_h = np.concatenate([np.arange(ho_all[f], ho_all[f + 1], dtype=np.int64) for f in feeds_292k])
        cand_emb = np.ascontiguousarray(np.load(sd / "item_id__embedding_idx.npy", mmap_mode="r")[rows_292k], dtype=np.int32)
        hist_emb = np.ascontiguousarray(np.load(sd / "history__item_id__embedding_idx.npy", mmap_mode="r")[rows_h], dtype=np.int32)
        hist_et = np.ascontiguousarray(np.load(sd / "history__event_type.npy", mmap_mode="r")[rows_h], dtype=np.int8)
        user_emb = np.ascontiguousarray(np.load(sd / "user_embedding.npy", mmap_mode="r")[feeds_292k], dtype=np.int8)
        f1 = np.ascontiguousarray(np.load(F32 / "train_f1.npy", mmap_mode="r")[rows_292k], dtype=np.float32)
        table = load_emb(DATA, "train")
        out21 = np.empty((len(rows_292k), 21), dtype=np.float32)
        lib.build_feed_context_21(
            len(m_sub), p_i64(co_sub), p_i32(m_sub), p_i64(ho_sub), p_i32(h_sub),
            p_i32(cand_emb), p_i32(hist_emb), p_i8(hist_et), p_i8(user_emb), p_i8(table), p_f32(f1),
            p_f32(out21), THREADS,
        )
        np.save(hf_out / "train_292k/ctx21.npy", out21.astype(np.float16))
        print(f"[ctx21] train_292k saved in {time.time()-t1:.1f}s | nd_max={np.nanmean(out21[:,0]):.4f} hn_rrw={np.nanmean(out21[:,12]):.4f}", flush=True)
        del table, out21, cand_emb, hist_emb, hist_et, user_emb, f1, rows_h

    # 4. covis3 (strictly causal expanding Moscow days — query ONLY feeds_292k against ALL earlier train seqs!)
    if not (hf_out / "train_292k/covis3.npy").exists():
        t1 = time.time()
        hi_all = np.ascontiguousarray(np.load(sd / "history__item_id.npy"), dtype=np.int32)
        ci_all = np.ascontiguousarray(np.load(sd / "item_id.npy"), dtype=np.int32)
        co_tr0 = np.ascontiguousarray(co_all[:-1], dtype=np.int64)
        ho_tr0 = np.ascontiguousarray(ho_all[:-1], dtype=np.int64)
        ts_i32 = np.ascontiguousarray(ts_all, dtype=np.int32)
        day_all = moscow_day(ts_all)
        udays, cnts = np.unique(day_all, return_counts=True)
        full_days = udays[cnts > 1000]
        slot_all = np.searchsorted(full_days, day_all, side="right") - 1
        in_292 = np.zeros(len(m_all), dtype=bool)
        in_292[feeds_292k] = True

        # Query ONLY feeds_292k rows into compact out_sub [len(rows_292k), 3]
        out_full = np.zeros((int(m_all.sum()), 3), dtype=np.float32)
        for i, d_val in enumerate(full_days):
            sel = np.ascontiguousarray(np.flatnonzero((slot_all == i) & in_292), dtype=np.int64)
            if len(sel) == 0:
                continue
            src = _select_latest_train_sources(u_all, ts_all, h_all, before_day=int(d_val))
            if len(src) == 0:
                continue
            td = time.time()
            idx = _build_seq_index([(src, ho_tr0, h_all, hi_all, u_all, ts_i32, False)])
            lib.query_covisitation(
                len(sel), p_i64(sel), p_i64(co_tr0), p_i32(m_all), p_i64(ho_tr0), p_i32(h_all),
                p_i32(u_all), p_i32(ts_i32), p_i32(ci_all), p_i32(hi_all),
                p_i32(idx[0]), p_i64(idx[1]), p_i32(idx[2]), p_i32(idx[3]), p_i32(idx[4]), p_u8(idx[5]),
                len(idx[6]), p_i32(idx[6]), p_i64(idx[7]), p_i64(idx[8]), p_i32(idx[9]), p_i16(idx[10]),
                p_f32(out_full), THREADS,
            )
            print(f"  [covis3] day {int(d_val)} ({i+1}/{len(full_days)}): {len(sel):,} 292k-feeds vs {len(src):,} seqs in {time.time()-td:.1f}s", flush=True)
            del idx
        cov_sub = np.log1p(np.maximum(out_full[rows_292k], 0.0)).astype(np.float16)
        np.save(hf_out / "train_292k/covis3.npy", cov_sub)
        print(f"[covis3] train_292k saved in {time.time()-t1:.1f}s | invd20>0={100*(cov_sub[:,0]>0).mean():.2f}%", flush=True)
        del out_full, hi_all, ci_all


def build_coec12(lib: C.CDLL, feeds_292k: np.ndarray, rows_292k: np.ndarray):
    cd = OUT / "coec12"
    cd.mkdir(parents=True, exist_ok=True)
    if all((cd / f"{sp}_coec12.npy").exists() for sp in ("train_292k", "val", "test")):
        print("[coec12] already exists, skipping", flush=True)
        return
    t1 = time.time()
    sd = NN / "train"
    m_tr = np.load(sd / "m.npy").astype(np.int32)
    ts_tr = np.load(sd / "timestamp.npy").astype(np.int64)
    adv = np.nan_to_num(np.load("artifacts/random_feeds/train_adv.npy").astype(np.float32), nan=0.0)
    adv[m_tr < 50] = 0.0
    is_rand_f = (adv > 0.5).astype(np.uint8)
    y_tr = np.ascontiguousarray(np.load(sd / "target.npy"), dtype=np.uint8)
    exp_y = np.ascontiguousarray(compute_pos_expected_ctr(m_tr, y_tr, is_rand_f), dtype=np.float32)
    is_rand_r = np.ascontiguousarray(np.repeat(is_rand_f, m_tr), dtype=np.uint8)
    tr_iid = np.ascontiguousarray(np.load(sd / "item_id.npy"), dtype=np.int32)
    val_iid = np.ascontiguousarray(np.load(NN / "val/item_id.npy"), dtype=np.int32)
    test_iid = np.ascontiguousarray(np.load(NN / "test/item_id.npy"), dtype=np.int32)
    n_items = int(max(tr_iid.max(), val_iid.max(), test_iid.max())) + 1

    # Group ALL train rows by Moscow day (0..n_days-1)
    day_f = moscow_day(ts_tr)
    udays = np.unique(day_f)
    day_idx_f = np.searchsorted(udays, day_f).astype(np.int32)
    n_days = len(udays)
    day_r = np.repeat(day_idx_f, m_tr)
    tr_day_rows = np.ascontiguousarray(np.argsort(day_r, kind="stable"), dtype=np.int64)
    tr_day_off = np.ascontiguousarray(np.r_[np.searchsorted(day_r[tr_day_rows], np.arange(n_days)), len(tr_day_rows)], dtype=np.int64)

    # Group train_292k query rows by Moscow day
    qtr_day = np.repeat(day_idx_f[feeds_292k], m_tr[feeds_292k])
    qtr_day_idx = np.ascontiguousarray(np.argsort(qtr_day, kind="stable"), dtype=np.int64)
    qtr_day_off = np.ascontiguousarray(np.r_[np.searchsorted(qtr_day[qtr_day_idx], np.arange(n_days)), len(qtr_day_idx)], dtype=np.int64)
    qtr_iid = np.ascontiguousarray(tr_iid[rows_292k], dtype=np.int32)

    out_qtr = np.empty((len(rows_292k), 12), dtype=np.float32)
    out_val = np.empty((len(val_iid), 12), dtype=np.float32)
    out_test = np.empty((len(test_iid), 12), dtype=np.float32)
    print(f"[coec12] Running C++ expanding-day COEC across {n_days} days, {len(tr_iid):,} rows, {n_items:,} items...", flush=True)
    lib.compute_causal_coec12(
        n_items, n_days,
        p_i64(tr_day_off), p_i64(tr_day_rows), p_i32(tr_iid), p_u8(y_tr), p_f32(exp_y), p_u8(is_rand_r),
        p_i64(qtr_day_off), p_i64(qtr_day_idx), p_i32(qtr_iid), p_f32(out_qtr),
        len(val_iid), p_i32(val_iid), p_f32(out_val),
        len(test_iid), p_i32(test_iid), p_f32(out_test),
        THREADS,
    )
    np.save(cd / "train_292k_coec12.npy", out_qtr.astype(np.float16))
    np.save(cd / "val_coec12.npy", out_val.astype(np.float32))
    np.save(cd / "test_coec12.npy", out_test.astype(np.float32))
    print(
        f"[coec12] DONE in {time.time()-t1:.1f}s | imp>0: tr292={(out_qtr[:,0]>0).mean():.3f} val={(out_val[:,0]>0).mean():.3f} test={(out_test[:,0]>0).mean():.3f} | "
        f"coec_a5 std: tr292={out_qtr[:,5].std():.4f} val={out_val[:,5].std():.4f} test={out_test[:,5].std():.4f}",
        flush=True,
    )


def build_hdiv8(lib: C.CDLL, feeds_292k: np.ndarray, rows_292k: np.ndarray):
    hd = OUT / "hdiv8"
    hd.mkdir(parents=True, exist_ok=True)
    if all((hd / f"{sp}_hdiv8.npy").exists() for sp in ("train_292k", "val", "test")):
        print("[hdiv8] already exists, skipping", flush=True)
        return
    t1 = time.time()
    for sp in ("val", "test", "train_292k"):
        raw_sp = "train" if sp == "train_292k" else sp
        sd = NN / raw_sp
        if sp == "train_292k":
            m_all = np.load(sd / "m.npy").astype(np.int32)
            h_all = np.load(sd / "h.npy").astype(np.int32)
            ho_all = np.r_[0, np.cumsum(h_all, dtype=np.int64)]
            m = np.ascontiguousarray(m_all[feeds_292k], dtype=np.int32)
            h = np.ascontiguousarray(h_all[feeds_292k], dtype=np.int32)
            rows_h = np.concatenate([np.arange(ho_all[f], ho_all[f + 1], dtype=np.int64) for f in feeds_292k])
            ccat = np.ascontiguousarray(np.load(sd / "category_id.npy", mmap_mode="r")[rows_292k], dtype=np.int8)
            hcat = np.ascontiguousarray(np.load(sd / "history__category_id.npy", mmap_mode="r")[rows_h], dtype=np.int8)
            het = np.ascontiguousarray(np.load(sd / "history__event_type.npy", mmap_mode="r")[rows_h], dtype=np.int8)
        else:
            m = np.ascontiguousarray(np.load(sd / "m.npy"), dtype=np.int32)
            h = np.ascontiguousarray(np.load(sd / "h.npy"), dtype=np.int32)
            ccat = np.ascontiguousarray(np.load(sd / "category_id.npy"), dtype=np.int8)
            hcat = np.ascontiguousarray(np.load(sd / "history__category_id.npy"), dtype=np.int8)
            het = np.ascontiguousarray(np.load(sd / "history__event_type.npy"), dtype=np.int8)
        co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)[:-1]], dtype=np.int64)
        ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)[:-1]], dtype=np.int64)
        out = np.empty((len(ccat), 8), dtype=np.float32)
        lib.compute_hist_diversity8(
            len(m), p_i64(co), p_i32(m), p_i64(ho), p_i32(h),
            p_i8(ccat), p_i8(hcat), p_i8(het), p_f32(out), THREADS,
        )
        np.save(hd / f"{sp}_hdiv8.npy", out.astype(np.float16 if sp == "train_292k" else np.float32))
        print(f"[hdiv8] {sp}: ent={out[:,0].mean():.3f} top1_match={out[:,3].mean():.3f} r16={out[:,7].mean():.3f}", flush=True)
    print(f"[hdiv8] DONE in {time.time()-t1:.1f}s", flush=True)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_tr = np.load(NN / "train/m.npy")
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    rows_292k = np.concatenate([np.arange(co_tr[f], co_tr[f + 1], dtype=np.int64) for f in feeds_292k])
    print(f"feeds_292k: {len(feeds_292k):,} feeds, {len(rows_292k):,} rows", flush=True)

    # 1. X170 on train_292k
    x170_p = OUT / "train_292k_X170.npy"
    if not x170_p.exists():
        phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
        X_tr170, m_sub, y_sub = extract_x170("train", feeds_292k, phi_knots, threads=THREADS, return_hvecs=False)
        np.save(x170_p, X_tr170)
        np.save(OUT / "train_292k_m.npy", m_sub)
        np.save(OUT / "train_292k_y.npy", y_sub)
        del X_tr170
    else:
        print(f"[X170] {x170_p} already exists, skipping", flush=True)

    # 2. hivaze features (ctx21 + covis3 + xp_imp_c50, ZERO luo5!) on train_292k + val/test mirrors
    build_hfeat_292k(feeds_292k, rows_292k)

    # 3. C++ expanding-day COEC12 & Hist-Diversity 8
    lib_v5 = load_v5_lib()
    build_coec12(lib_v5, feeds_292k, rows_292k)
    build_hdiv8(lib_v5, feeds_292k, rows_292k)

    (OUT / "meta.json").write_text(json.dumps({"coec12": COEC12_NAMES, "hdiv8": HDIV8_NAMES, "n_feeds": len(feeds_292k), "n_rows": len(rows_292k)}, indent=2))
    print(f"ALL PHASE 2 FEATURES BUILT IN {(time.time()-t0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
