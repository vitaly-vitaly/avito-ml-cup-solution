#!/usr/bin/env python3
"""Extract compact SPARSE TransGraph-Net v1 sequence tensors + 48-col Granular LiveGraph-v3 summaries!
Runs on <=8 local CPU threads, low RAM (<12 GB), in ~90 seconds total!

Produces under scratch/v070_assets/transgraph_v1/:
  - {val,test}_lgv3_48.npy       [N, 48] float32 (exact parity across splits!)
  - {val,test}_seq_active.npz    sparse (active_rows, seq_f[Na,20,16] fp16, seq_c[Na,20,3] int8)
  - train_292k_lgv3_48.npy       [27.2M, 48] float32 (aligned 1:1 with /data/avito_v049_cpu/train_292k_*!)
  - train_292k_seq_active.npz    sparse (active_rows, seq_f[Na,20,16] fp16, seq_c[Na,20,3] int8)
  - train_292k_win_shard.npy     [292754] int32 (exact outage-clean window x 6-shard ID -> shard 0 = held-out exact-test-density clone!)
  - train_292k_l6m6_prior.npy    [27.2M] float32 (100% un-memorized calibrated L6+M6 prior!)
  - {val,test}_sharp_prior.npy   [N] float32 (sharp Gen10_S2 NO-CP calibrated prior!)
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import ctypes as C
import gc
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
BASE49 = Path("/data/avito_v049_cpu")
SCRATCH_OLD = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
OUT = ASSETS / "transgraph_v1"
OUT.mkdir(parents=True, exist_ok=True)

from avito.seqrank import feed_hash_fold
from tools.make_sub_v043 import fc
from tools.train_r292_v6_orth_cpu import load_l6m6_prior_292k

MOSCOW_OFFSET = 10800


def assign_outage_clean_windows(ts_f: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Assign random train feeds to 4 contiguous 3-day outage-clean Moscow windows (win 0..3)."""
    days = (ts_f.astype(np.int64) + MOSCOW_OFFSET) // 86400
    win = np.full(len(days), -1, dtype=np.int32)
    win[(days >= 20702) & (days <= 20704)] = 0
    win[(days >= 20705) & (days <= 20707)] = 1
    win[(days >= 20708) & (days <= 20710)] = 2
    win[(days >= 20713) & (days <= 20715)] = 3
    rem_h = np.zeros(len(days), dtype=np.float32)
    for w in range(4):
        mk = win == w
        if mk.any():
            w_end = int(ts_f[mk].max())
            rem_h[mk] = ((w_end - ts_f[mk]) / 3600.0).astype(np.float32)
    return win, rem_h


def load_tg_lib() -> C.CDLL:
    lib = C.CDLL(str((ASSETS / "lib_transgraph_v1.so").resolve()))
    I64P = C.POINTER(C.c_int64)
    I32P = C.POINTER(C.c_int32)
    I8P = C.POINTER(C.c_int8)
    F32P = C.POINTER(C.c_float)
    lib.extract_transgraph_v1.argtypes = [
        C.c_int32, I64P, I64P, I32P, I32P, F32P,
        I32P, F32P, F32P, F32P,
        I32P, I8P, I8P, F32P,
        F32P, I8P, F32P, C.c_int,
    ]
    return lib


def unit_u(u_i8: np.ndarray) -> np.ndarray:
    u = u_i8.astype(np.float32)
    n = np.linalg.norm(u, axis=1, keepdims=True)
    return np.ascontiguousarray(np.where(n > 1e-3, u / np.maximum(n, 1e-3), 0.0), dtype=np.float32)


def run_window(lib, co, ho, fu, fts, uu, ci, cf5, cf4, cp, hi, het, hes, phi_knots, threads=8):
    F = len(fu)
    N = int(co[-1])
    seq_f = np.empty((N, 20, 16), dtype=np.float32)
    seq_c = np.empty((N, 20, 3), dtype=np.int8)
    lgv3 = np.empty((N, 48), dtype=np.float32)
    I64P, I32P, I8P, F32P = C.POINTER(C.c_int64), C.POINTER(C.c_int32), C.POINTER(C.c_int8), C.POINTER(C.c_float)
    lib.extract_transgraph_v1(
        int(F),
        np.ascontiguousarray(co, np.int64).ctypes.data_as(I64P),
        np.ascontiguousarray(ho, np.int64).ctypes.data_as(I64P),
        np.ascontiguousarray(fu, np.int32).ctypes.data_as(I32P),
        np.ascontiguousarray(fts, np.int32).ctypes.data_as(I32P),
        np.ascontiguousarray(uu, np.float32).ctypes.data_as(F32P),
        np.ascontiguousarray(ci, np.int32).ctypes.data_as(I32P),
        np.ascontiguousarray(cf5, np.float32).ctypes.data_as(F32P),
        np.ascontiguousarray(cf4, np.float32).ctypes.data_as(F32P),
        np.ascontiguousarray(cp, np.float32).ctypes.data_as(F32P),
        np.ascontiguousarray(hi, np.int32).ctypes.data_as(I32P),
        np.ascontiguousarray(het, np.int8).ctypes.data_as(I8P),
        np.ascontiguousarray(hes, np.int8).ctypes.data_as(I8P),
        np.ascontiguousarray(phi_knots, np.float32).ctypes.data_as(F32P),
        seq_f.ctypes.data_as(F32P),
        seq_c.ctypes.data_as(I8P),
        lgv3.ctypes.data_as(F32P),
        int(threads),
    )
    active = np.flatnonzero(seq_c[:, :, 0].any(axis=1)).astype(np.int64)
    return lgv3, active, seq_f[active].astype(np.float16), seq_c[active]


def calibrate_prior(score: np.ndarray, m: np.ndarray, y: np.ndarray | None = None, w_cal: np.ndarray | None = None):
    logm = np.log(np.repeat(m, m).astype(np.float64))
    X = np.column_stack([score.astype(np.float64), logm, np.ones(len(score))])
    if w_cal is None:
        assert y is not None
        # Subsample if huge (>3M) for instant exact BFGS
        if len(y) > 3_000_000:
            step = len(y) // 2_000_000
            Xs, ys = X[::step], y[::step].astype(np.float64)
        else:
            Xs, ys = X, y.astype(np.float64)
        w_cal = minimize(lambda w: np.mean(np.logaddexp(0.0, Xs @ w) - ys * (Xs @ w)), [1.0, -0.5, -3.5], method="BFGS").x
    p = expit(np.clip(X @ w_cal, -20.0, 20.0)).astype(np.float32)
    return p, w_cal


def main():
    t0 = time.time()
    nth = 8
    lib = load_tg_lib()
    phi_knots = np.load(ROOT / "runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)

    # 1. VAL & TEST (with sharp Gen10_S2 NO-CP calibrated prior!)
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    tm = np.load(NN / "test/m.npy").astype(np.int32)
    s2_v = np.load(SCRATCH_OLD / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    s2_t = np.load(SCRATCH_OLD / "clean_anchors/test_gen10_final_solo.npy").astype(np.float64)
    wcp_v = np.load(SCRATCH_OLD / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    panel_t = np.load(SCRATCH_OLD / "clean_anchors/test_gen10_final_panel.npy", mmap_mode="r")
    panel_v = np.load(SCRATCH_OLD / "clean_anchors/val_gen10_final_panel.npy", mmap_mode="r")
    # Build exact NO-CP prior on val & test by subtracting the exact CP term from Gen10_S2!
    has_v = np.abs(panel_v[:, 19]) > 1e-8
    sc_v13 = float(panel_v[has_v, 19].std()) / max(float(panel_v[has_v, 20].std()), 1e-8)
    raw_cp_v = 0.65 * np.asarray(panel_v[:, 19], np.float64) + 0.35 * (np.asarray(panel_v[:, 20], np.float64) * sc_v13)
    alpha_cp = float(np.dot(wcp_v, raw_cp_v) / max(float(np.dot(raw_cp_v, raw_cp_v)), 1e-12))
    raw_cp_t = 0.65 * np.asarray(panel_t[:, 19], np.float64) + 0.35 * (np.asarray(panel_t[:, 20], np.float64) * sc_v13)
    wcp_t_est = alpha_cp * raw_cp_t
    cp_corr = float(np.corrcoef(wcp_v[has_v], (alpha_cp * raw_cp_v)[has_v])[0, 1])
    print(f"[val/test CP subtraction] alpha_cp={alpha_cp:.5f} corr(wcp_v, est)={cp_corr:.6f}", flush=True)
    prior_v = fc(s2_v - wcp_v, vm)
    prior_t = fc(s2_t - wcp_t_est, tm)
    p_v, w_vt = calibrate_prior(prior_v, vm, vy)
    p_t, _ = calibrate_prior(prior_t, tm, None, w_vt)
    np.save(OUT / "val_sharp_prior.npy", prior_v.astype(np.float32))
    np.save(OUT / "test_sharp_prior.npy", prior_t.astype(np.float32))
    print(f"[val/test prior cal] w={np.round(w_vt, 4)} | p_v={p_v.mean():.5f} p_t={p_t.mean():.5f}", flush=True)

    for sp, m, p_cav in [("val", vm, p_v), ("test", tm, p_t)]:
        ts0 = time.time()
        sd = NN / sp
        h = np.load(sd / "h.npy").astype(np.int32)
        co = np.r_[0, np.cumsum(m, dtype=np.int64)]
        ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
        fu = np.load(sd / "user_id.npy").astype(np.int32)
        fts = np.load(sd / "timestamp.npy").astype(np.int32)
        uu = unit_u(np.load(sd / "user_embedding.npy"))
        ci = np.load(sd / "item_id.npy").astype(np.int32)
        cf5 = np.load(F32 / f"{sp}_f5.npy").astype(np.float32)
        cf4 = np.load(F32 / f"{sp}_f4.npy").astype(np.float32)
        hi = np.load(sd / "history__item_id.npy").astype(np.int32)
        het = np.load(sd / "history__event_type.npy").astype(np.int8)
        hes = np.load(sd / "history__event_source.npy").astype(np.int8)

        lgv3, act, sf16, sc8 = run_window(lib, co, ho, fu, fts, uu, ci, cf5, cf4, p_cav, hi, het, hes, phi_knots, threads=nth)
        np.save(OUT / f"{sp}_lgv3_48.npy", lgv3)
        np.savez(OUT / f"{sp}_seq_active.npz", active_rows=act, seq_f=sf16, seq_c=sc8)
        print(
            f"  [TG:{sp:4s}] rows={len(ci):,} active={len(act):,} ({100*len(act)/len(ci):.2f}%) | "
            f"fut_feed={100*lgv3[:,44].mean():.2f}% fut_hist={100*lgv3[:,45].mean():.2f}% "
            f"fav_fut={100*(lgv3[:,1]>0).mean():.2f}% cov={100*(lgv3[:,23]>0).mean():.2f}% ({time.time()-ts0:.1f}s)",
            flush=True,
        )

    # 2. TRAIN_292K (EXACT 292,754 randomized feeds -> 4 outage-clean windows x 6 user-grouped shards = ~7,150 feeds/day!)
    print("\n=== EXTRACTING TRAIN_292K EXACT-TEST-DENSITY SHARDS (24 WINDOWS x ~7,150/DAY) ===", flush=True)
    # Locate exact feeds_292k indices in train!
    # Check how train_292k feeds are stored in /data/avito_v049_cpu/
    feeds_292k = np.load(ROOT / "runs/v042/causal_292k_graph_ev/feeds_292k.npy").astype(np.int64)
    m_292 = np.load(BASE49 / "train_292k_m.npy").astype(np.int32)
    y_292 = np.load(BASE49 / "train_292k_y.npy").astype(np.int8)
    s_l6m6 = fc(load_l6m6_prior_292k(feeds_292k), m_292)
    p_292, w_tr = calibrate_prior(s_l6m6, m_292, y_292)
    np.save(OUT / "train_292k_l6m6_prior.npy", s_l6m6.astype(np.float32))
    print(f"  [292k prior L6+M6] feeds={len(feeds_292k):,} rows={len(y_292):,} w={np.round(w_tr,4)} p_mean={p_292.mean():.5f}", flush=True)

    sd_tr = NN / "train"
    tr_m_all = np.load(sd_tr / "m.npy").astype(np.int64)
    tr_h_all = np.load(sd_tr / "h.npy").astype(np.int64)
    tr_co_all = np.r_[0, np.cumsum(tr_m_all)]
    tr_ho_all = np.r_[0, np.cumsum(tr_h_all)]
    fu_292 = np.load(sd_tr / "user_id.npy")[feeds_292k].astype(np.int32)
    fts_292 = np.load(sd_tr / "timestamp.npy")[feeds_292k].astype(np.int64)
    fid_292 = np.load(sd_tr / "feed_id.npy")[feeds_292k].astype(np.int64)
    win_f, _ = assign_outage_clean_windows(fts_292)  # 0..3 (3-day outage-clean Moscow windows), -1 stray
    ukeys = np.where(fu_292 > 0, fu_292.astype(np.int64), -1 - fid_292).astype(np.uint64)
    sh_f = feed_hash_fold(ukeys, 6, seed=2026).astype(np.int32)  # 6 user-grouped shards -> ~7,200 feeds/day!
    win_shard = np.where(win_f >= 0, win_f * 6 + sh_f, -1).astype(np.int32)
    np.save(OUT / "train_292k_win_shard.npy", win_shard)

    # Memmaps for train
    uemb_mm = np.load(sd_tr / "user_embedding.npy", mmap_mode="r")
    ci_mm = np.load(sd_tr / "item_id.npy", mmap_mode="r")
    cf5_mm = np.load(F32 / "train_f5.npy", mmap_mode="r")
    cf4_mm = np.load(F32 / "train_f4.npy", mmap_mode="r")
    hi_mm = np.load(sd_tr / "history__item_id.npy", mmap_mode="r")
    het_mm = np.load(sd_tr / "history__event_type.npy", mmap_mode="r")
    hes_mm = np.load(sd_tr / "history__event_source.npy", mmap_mode="r")

    co_292 = np.r_[0, np.cumsum(m_292, dtype=np.int64)]
    lgv3_292 = np.zeros((len(y_292), 48), dtype=np.float32)
    act_list, sf_list, sc_list = [], [], []

    for ws in range(24):
        tw = time.time()
        loc_f = np.flatnonzero(win_shard == ws)
        if len(loc_f) < 100:
            continue
        glob_f = feeds_292k[loc_f]
        m_w = m_292[loc_f]
        h_w = tr_h_all[glob_f].astype(np.int32)
        co_w = np.r_[0, np.cumsum(m_w, dtype=np.int64)]
        ho_w = np.r_[0, np.cumsum(h_w, dtype=np.int64)]
        Nw = int(co_w[-1]); Nhw = int(ho_w[-1])

        ci_w = np.empty(Nw, dtype=np.int32)
        cf5_w = np.empty(Nw, dtype=np.float32)
        cf4_w = np.empty(Nw, dtype=np.float32)
        cp_w = np.empty(Nw, dtype=np.float32)
        row_map = np.empty(Nw, dtype=np.int64)
        hi_w = np.empty(Nhw, dtype=np.int32)
        het_w = np.empty(Nhw, dtype=np.int8)
        hes_w = np.empty(Nhw, dtype=np.int8)

        for idx_i, (lf, gf) in enumerate(zip(loc_f, glob_f)):
            ca, cb = int(tr_co_all[gf]), int(tr_co_all[gf + 1])
            da, db = int(co_w[idx_i]), int(co_w[idx_i + 1])
            la, lb = int(co_292[lf]), int(co_292[lf + 1])
            ci_w[da:db] = ci_mm[ca:cb]
            cf5_w[da:db] = cf5_mm[ca:cb]
            cf4_w[da:db] = cf4_mm[ca:cb]
            cp_w[da:db] = p_292[la:lb]
            row_map[da:db] = np.arange(la, lb, dtype=np.int64)

            ha, hb = int(tr_ho_all[gf]), int(tr_ho_all[gf + 1])
            dha, dhb = int(ho_w[idx_i]), int(ho_w[idx_i + 1])
            hi_w[dha:dhb] = hi_mm[ha:hb]
            het_w[dha:dhb] = het_mm[ha:hb]
            hes_w[dha:dhb] = hes_mm[ha:hb]

        uu_w = unit_u(np.asarray(uemb_mm[glob_f]))
        lg_w, act_w, sf_w, sc_w = run_window(
            lib, co_w, ho_w, fu_292[loc_f], fts_292[loc_f].astype(np.int32), uu_w,
            ci_w, cf5_w, cf4_w, cp_w, hi_w, het_w, hes_w, phi_knots, threads=nth,
        )
        lgv3_292[row_map] = lg_w
        act_list.append(row_map[act_w])
        sf_list.append(sf_w)
        sc_list.append(sc_w)
        if ws % 6 == 0 or ws == 23:
            print(f"  [ws={ws:2d}/24] F={len(loc_f):5d} N={Nw:7d} act={100*len(act_w)/Nw:5.2f}% fut_f={100*lg_w[:,44].mean():5.2f}% fut_h={100*lg_w[:,45].mean():5.2f}% ({time.time()-tw:.1f}s)", flush=True)
        del ci_w, cf5_w, cf4_w, cp_w, hi_w, het_w, hes_w, uu_w, lg_w

    act_all = np.concatenate(act_list)
    sf_all = np.concatenate(sf_list, axis=0)
    sc_all = np.concatenate(sc_list, axis=0)
    # Sort by active row for fast binary/index lookup during GPU training!
    ord_a = np.argsort(act_all)
    act_all = act_all[ord_a]
    sf_all = sf_all[ord_a]
    sc_all = sc_all[ord_a]
    np.save(OUT / "train_292k_lgv3_48.npy", lgv3_292)
    np.savez(OUT / "train_292k_seq_active.npz", active_rows=act_all, seq_f=sf_all, seq_c=sc_all)
    np.save(OUT / "train_292k_m.npy", m_292.astype(np.int32))
    np.save(OUT / "train_292k_y.npy", y_292.astype(np.int8))
    del lgv3_292, act_all, sf_all, sc_all, act_list, sf_list, sc_list
    gc.collect()

    # 3. Export compact self-contained train_292k context + compact unique embeddings (~10x smaller than 9.8 GB!)
    t3 = time.time()
    print("\n=== EXPORTING SELF-CONTAINED TRAIN_292K CONTEXT & COMPACT EMBEDDINGS ===", flush=True)
    N292 = len(y_292)
    f1_mm = np.load(F32 / "train_f1.npy", mmap_mode="r")
    f2_mm = np.load(F32 / "train_f2.npy", mmap_mode="r")
    f3_mm = np.load(F32 / "train_f3.npy", mmap_mode="r")
    cat_mm = np.load(sd_tr / "category_id.npy", mmap_mode="r")
    stic_mm = np.load(sd_tr / "st_ic.npy", mmap_mode="r")
    eidx_mm = np.load(sd_tr / "item_id__embedding_idx.npy", mmap_mode="r")

    # Save each array sequentially to keep peak RAM < 4 GB!
    for name, mm, dt in [
        ("f1", f1_mm, np.float32), ("f2", f2_mm, np.float32), ("f3", f3_mm, np.float32),
        ("f4", cf4_mm, np.float32), ("f5", cf5_mm, np.float32),
        ("cat", cat_mm, np.int16), ("stic", stic_mm, np.int32), ("item_id", ci_mm, np.int32),
    ]:
        arr = np.empty(N292, dtype=dt)
        for lf, gf in enumerate(feeds_292k):
            ca, cb = int(tr_co_all[gf]), int(tr_co_all[gf + 1])
            la, lb = int(co_292[lf]), int(co_292[lf + 1])
            arr[la:lb] = mm[ca:cb]
        np.save(OUT / f"train_292k_{name}.npy", arr)
        del arr

    eidx_292 = np.empty(N292, dtype=np.int32)
    for lf, gf in enumerate(feeds_292k):
        ca, cb = int(tr_co_all[gf]), int(tr_co_all[gf + 1])
        la, lb = int(co_292[lf]), int(co_292[lf + 1])
        eidx_292[la:lb] = eidx_mm[ca:cb]
    # Compact unique eidx >= 0 -> dense 0..U-1 so Colab only uploads unique 292k embeddings!
    import json
    meta = json.loads((ROOT / "data/competition/train/item_embeddings/data.meta").read_text())
    tr_emb_mm = np.memmap(ROOT / "data/competition/train/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
    pos_mask = eidx_292 >= 0
    uniq_e = np.unique(eidx_292[pos_mask])
    eidx_compact = np.full(N292, -1, dtype=np.int32)
    eidx_compact[pos_mask] = np.searchsorted(uniq_e, eidx_292[pos_mask]).astype(np.int32)
    emb_compact = np.empty((len(uniq_e), 128), dtype=np.int8)
    # Chunked copy for low memory footprint
    chunk = 200_000
    for s in range(0, len(uniq_e), chunk):
        emb_compact[s:s + chunk] = tr_emb_mm[uniq_e[s:s + chunk]]
    np.save(OUT / "train_292k_eidx_compact.npy", eidx_compact)
    np.save(OUT / "train_292k_emb_compact.npy", emb_compact)
    print(
        f"  [292k compact emb] unique_eidx={len(uniq_e):,} / {meta['shape'][0]:,} "
        f"| emb_compact={emb_compact.nbytes/1e6:.1f} MB (vs 9800 MB full!) ({time.time()-t3:.1f}s)",
        flush=True,
    )
    print(f"\n[DONE TRANSGRAPH V1 DATASET ALL COMPLETE in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    main()
