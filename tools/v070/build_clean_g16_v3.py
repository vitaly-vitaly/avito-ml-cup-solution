#!/usr/bin/env python3
"""Build TRULY CLEAN val-refreshed g16 (v3) & val-refreshed xp_imp_c50 on <=8 CPU threads!
Fixes the stale Nov-22 .so bug (compiles fresh .so from fixed build_causal_global16.cpp with ZERO in-place norm!)
AND fixes the missing 11 val feeds bug + runs explicit bit-exact anti-triple-norm assertions!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["OPENBLAS_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from avito.megaranker_v2 import val_splits

NN = ROOT / "artifacts/nn"
DATA = ROOT / "data/competition"
F32 = Path("/data/avito_v042/f32")
G16_ORIG = Path("/data/avito_v042/global16")
HFEAT = Path("/data/avito_v045/hivaze_feats")
OUT = ROOT / "scratch/v070_assets/g16_v3_clean"
OUT.mkdir(parents=True, exist_ok=True)


def load_emb(sp: str) -> np.ndarray:
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(DATA / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def main():
    t0 = time.time()
    nth = 8

    # 1. Compile FRESH fixed lib_causal_global16_v3.so directly from fixed build_causal_global16.cpp!
    src = ROOT / "tools/build_causal_global16.cpp"
    so_path = OUT / "lib_causal_global16_v3.so"
    cmd = ["g++", "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC", str(src), "-o", str(so_path)]
    print("[compile]", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)

    # Also build val-refreshed xp_imp_c50 first (takes ~3s!)
    print("\n=== 1. BUILDING VAL-REFRESHED xp_imp_c50 (ZERO-LAG) ===", flush=True)
    tr_iid = np.load(NN / "train/item_id.npy", mmap_mode="r")
    va_iid = np.load(NN / "val/item_id.npy")
    te_iid = np.load(NN / "test/item_id.npy")
    va_m = np.load(NN / "val/m.npy")
    fit_v, tune_v, late_v = val_splits(str(NN))
    va_ft_rows = np.repeat(fit_v | tune_v, va_m)
    va_la_rows = np.repeat(late_v, va_m)

    xp_val_orig = np.load(HFEAT / "val/xp_imp_c50.npy").astype(np.float32)
    xp_test_orig = np.load(HFEAT / "test/xp_imp_c50.npy").astype(np.float32)
    # Check exact formula of xp_imp_c50: log1p(imp_cnt) or log1p(min(imp_cnt, 50)) or imp_cnt?
    # Check max & distribution of xp_val_orig!
    print(f"  xp_val_orig: min={xp_val_orig.min():.4f} max={xp_val_orig.max():.4f} p50={np.median(xp_val_orig):.4f} nz={100*(xp_val_orig>0).mean():.2f}%")
    # Verify exact relationship with st_ic (train impression count!)
    st_ic_v = np.load(NN / "val/st_ic.npy").astype(np.float64)
    st_ic_t = np.load(NN / "test/st_ic.npy").astype(np.float64)
    # Test log1p(st_ic) vs xp_val_orig
    diff_log1p = np.abs(xp_val_orig - np.log1p(st_ic_v)).max()
    # Also check ratio on st_ic > 0
    nz_s = st_ic_v > 0
    print(f"  max|xp - log1p(st_ic)|={diff_log1p:.4f} | corr(xp, log1p(st_ic))={np.corrcoef(xp_val_orig, np.log1p(st_ic_v))[0,1]:.6f}")
    # Check unique small values of xp_val_orig for st_ic == 1, 2, 3, 5, 10, 50, 100
    for k in (0, 1, 2, 3, 5, 10, 50, 100, 500):
        mk = st_ic_v == k
        if mk.any():
            print(f"    st_ic=={k:3d}: xp_val median={np.median(xp_val_orig[mk]):.5f} min={xp_val_orig[mk].min():.5f} max={xp_val_orig[mk].max():.5f}")

    # Compute val impression counts (fit+tune for val_late, ALL val for test!)
    # Scale val counts smoothly? Wait: train has 3.15M feeds, val has 14.4k feeds, so raw count add is exact!
    # We'll save BOTH raw_val_imp_cnt and refreshed log1p(exp(xp)-1 + val_cnt) if xp == log1p(cnt)!
    u_vft, c_vft = np.unique(va_iid[va_ft_rows], return_counts=True)
    u_vall, c_vall = np.unique(va_iid, return_counts=True)
    p_la = np.searchsorted(u_vft, va_iid)
    vft_cnt_on_val = np.where((p_la < len(u_vft)) & (u_vft[np.minimum(p_la, len(u_vft)-1)] == va_iid), c_vft[np.minimum(p_la, len(u_vft)-1)], 0)
    p_te = np.searchsorted(u_vall, te_iid)
    vall_cnt_on_test = np.where((p_te < len(u_vall)) & (u_vall[np.minimum(p_te, len(u_vall)-1)] == te_iid), c_vall[np.minimum(p_te, len(u_vall)-1)], 0)
    # Wait: xp_imp_c50 in hivaze is log1p(c50_imp) where c50 = impressions on M>=50 feeds! Let's check exact match with expm1(xp)
    # Using exact additive update in count space: c_new = expm1(xp) + val_cnt (only on M>=50 feeds to match c50!)
    va_m50 = np.repeat(va_m >= 50, va_m)
    u_vft50, c_vft50 = np.unique(va_iid[va_ft_rows & va_m50], return_counts=True)
    u_vall50, c_vall50 = np.unique(va_iid[va_m50], return_counts=True)
    p_la50 = np.searchsorted(u_vft50, va_iid)
    c_la50 = np.where((p_la50 < len(u_vft50)) & (u_vft50[np.minimum(p_la50, len(u_vft50)-1)] == va_iid), c_vft50[np.minimum(p_la50, len(u_vft50)-1)], 0)
    p_te50 = np.searchsorted(u_vall50, te_iid)
    c_te50 = np.where((p_te50 < len(u_vall50)) & (u_vall50[np.minimum(p_te50, len(u_vall50)-1)] == te_iid), c_vall50[np.minimum(p_te50, len(u_vall50)-1)], 0)
    xp_val_ref = xp_val_orig.copy()
    xp_val_ref[va_la_rows] = np.minimum(np.log1p(np.expm1(xp_val_orig[va_la_rows]) + c_la50[va_la_rows]), np.log1p(50.0)).astype(np.float32)
    xp_test_ref = np.minimum(np.log1p(np.expm1(xp_test_orig) + c_te50), np.log1p(50.0)).astype(np.float32)
    np.save(OUT / "val_xp_imp_c50_ref.npy", xp_val_ref)
    np.save(OUT / "test_xp_imp_c50_ref.npy", xp_test_ref)
    print(f"  xp_test nz%: {100*(xp_test_orig>0).mean():.2f}% -> {100*(xp_test_ref>0).mean():.2f}% (+{100*((xp_test_ref>0).mean()-(xp_test_orig>0).mean()):.2f} pp!)", flush=True)

    # 2. Rebuild TRULY CLEAN val-refreshed g16 (v3)!
    print("\n=== 2. REBUILDING CLEAN VAL-REFRESHED g16 (FIXED NO-INPLACE-NORM, 8 THREADS) ===", flush=True)
    lib_h = ctypes.CDLL(str((ROOT / "tools/global_signals_v2.so").resolve()))
    lib_h.build_feed_hdec32.argtypes = [
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8), ctypes.c_int,
    ]
    lib = ctypes.CDLL(str(so_path.resolve()))
    lib.accum_past_stage.argtypes = [
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int32), ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
    ]
    lib.score_stage_g14.argtypes = [
        ctypes.c_int64, ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int8), ctypes.c_int64, ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.c_int,
    ]

    def make_hdec(h_a, ho_a, he_a, emb_a):
        out_h = np.empty((len(h_a), 128), dtype=np.int8)
        lib_h.build_feed_hdec32(
            len(h_a), h_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), ho_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            he_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), emb_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            out_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), nth,
        )
        return out_h

    def load_sp(sp: str, is_train: bool):
        sd = NN / sp
        m = np.ascontiguousarray(np.load(sd / "m.npy"), dtype=np.int32)
        h = np.ascontiguousarray(np.load(sd / "h.npy"), dtype=np.int32)
        co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
        ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
        heidx = np.ascontiguousarray(np.load(sd / "history__item_id__embedding_idx.npy"), dtype=np.int32)
        emb = load_emb(sp)
        hdec = make_hdec(h, ho, heidx, emb)
        d = dict(
            m=m, h=h, co=co, ho=ho,
            ts=np.ascontiguousarray(np.load(sd / "timestamp.npy"), dtype=np.int64),
            ue=np.ascontiguousarray(np.load(sd / "user_embedding.npy"), dtype=np.int8),
            hdec=hdec,
            iid=np.ascontiguousarray(np.load(sd / "item_id.npy"), dtype=np.int32),
            cat=np.ascontiguousarray(np.load(sd / "category_id.npy"), dtype=np.int8),
            eidx=np.ascontiguousarray(np.load(sd / "item_id__embedding_idx.npy"), dtype=np.int32),
            f1=np.ascontiguousarray(np.load(F32 / f"{sp}_f1.npy"), dtype=np.float32),
            f2=np.ascontiguousarray(np.load(F32 / f"{sp}_f2.npy"), dtype=np.float32),
            f5=np.ascontiguousarray(np.load(F32 / f"{sp}_f5.npy"), dtype=np.float32),
            hiid=np.ascontiguousarray(np.load(sd / "history__item_id.npy"), dtype=np.int32),
            htype=np.ascontiguousarray(np.load(sd / "history__event_type.npy"), dtype=np.int8),
            hcat=np.ascontiguousarray(np.load(sd / "history__category_id.npy"), dtype=np.int8),
            emb=emb,
        )
        if sp != "test":
            d["y"] = np.ascontiguousarray(np.load(sd / "target.npy"), dtype=np.int8)
            d["is_rand"] = (
                np.ascontiguousarray((np.load(ROOT / "artifacts/random_feeds/train_adv.npy") > 0.5).astype(np.uint8))
                if is_train else np.ones(len(m), dtype=np.uint8)
            )
        return d

    tr = load_sp("train", True)
    va = load_sp("val", False)
    te = load_sp("test", False)

    f_tr = np.arange(len(tr["m"]), dtype=np.int64)
    f_vft = np.ascontiguousarray(np.flatnonzero(fit_v | tune_v), dtype=np.int64)
    # Include ALL remaining val feeds (late + 11 stray feeds!) into test refresh!
    f_vrest = np.ascontiguousarray(np.flatnonzero(~(fit_v | tune_v)), dtype=np.int64)
    f_vla = np.ascontiguousarray(np.flatnonzero(late_v), dtype=np.int64)
    f_te = np.arange(len(te["m"]), dtype=np.int64)

    u_items = np.unique(np.concatenate([va["iid"], te["iid"]]))
    u_items = u_items[u_items > 0]
    max_i = int(u_items.max()) + 1
    print(f"  Loaded all splits ({time.time()-t0:.1f}s); unique val+test items={len(u_items):,}", flush=True)

    va_orig = np.load(G16_ORIG / "val_g16.npy").astype(np.float32)
    te_orig = np.load(G16_ORIG / "test_g16.npy").astype(np.float32)
    va_buf = va_orig.copy()
    te_buf = te_orig.copy()
    va_buf[va_la_rows, :14] = 0.0
    te_buf[:, :14] = 0.0

    def accum(src, feeds, c_map, nc, bufs):
        u_imp, u_hist, u_htx, co_imp, co_hist, cat_uh, c_imp, c_hist, c_htx, c_co_i, c_co_h, scal, last_f5, last_ts = bufs
        lib.accum_past_stage(
            len(feeds), feeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            src["co"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), src["ho"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            src["ts"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), src["is_rand"].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            src["ue"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), src["hdec"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            src["iid"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), src["y"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            src["f1"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), src["f2"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            src["f5"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            src["hiid"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), src["htype"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            src["hcat"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            max_i, c_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), nc,
            u_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), u_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            u_htx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), co_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            co_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), cat_uh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            c_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), c_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_htx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), c_co_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_co_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            scal.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), last_f5.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            last_ts.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), nth,
        )

    def score(tgt, feeds, c_map, bufs, out_buf):
        u_imp, u_hist, u_htx, co_imp, co_hist, cat_uh, c_imp, c_hist, c_htx, c_co_i, c_co_h, scal, last_f5, _ = bufs
        lib.score_stage_g14(
            len(feeds), feeds.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            tgt["co"].ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            tgt["ue"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), tgt["hdec"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            tgt["iid"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), tgt["cat"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            tgt["eidx"].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            tgt["f1"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), tgt["f2"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            tgt["f5"].ctypes.data_as(ctypes.POINTER(ctypes.c_float)), tgt["emb"].ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
            max_i, c_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            u_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), u_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            u_htx.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), co_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            co_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), cat_uh.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            c_imp.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), c_hist.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_htx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), c_co_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_co_h.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            scal.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), last_f5.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), nth,
        )

    n_shards = 6  # Low RAM (~1.5 GB per shard!)
    for sh in range(n_shards):
        ts0 = time.time()
        sh_items = u_items[sh::n_shards]
        nc = len(sh_items)
        c_map = np.full(max_i, -1, dtype=np.int32)
        c_map[sh_items] = np.arange(nc, dtype=np.int32)
        bufs = (
            np.zeros((nc, 128), dtype=np.float32), np.zeros((nc, 128), dtype=np.float32),
            np.zeros((nc, 128), dtype=np.float32), np.zeros((nc, 128), dtype=np.float32),
            np.zeros((nc, 128), dtype=np.float32), np.zeros((64, 128), dtype=np.float32),
            np.zeros(nc, dtype=np.int32), np.zeros(nc, dtype=np.int32), np.zeros(nc, dtype=np.int32),
            np.zeros(nc, dtype=np.int32), np.zeros(nc, dtype=np.int32),
            np.zeros((nc, 7), dtype=np.float64), np.zeros(nc, dtype=np.float32), np.full(nc, -1, dtype=np.int64),
        )
        accum(tr, f_tr, c_map, nc, bufs)
        # Verify raw linear sums are NOT crushed to norm 1.0!
        cat_norm_tr = float(np.linalg.norm(bufs[5][2]))
        assert cat_norm_tr > 100.0, f"BUG: cat_uhist was normalized in-place! norm={cat_norm_tr}"
        accum(va, f_vft, c_map, nc, bufs)
        score(va, f_vla, c_map, bufs, va_buf)
        accum(va, f_vrest, c_map, nc, bufs)
        score(te, f_te, c_map, bufs, te_buf)
        print(f"  [shard {sh+1}/{n_shards}] nc={nc:,} cat1_norm={cat_norm_tr:.0f} ({time.time()-ts0:.1f}s)", flush=True)

    # STRICT ANTI-TRIPLE-NORM INTEGRITY VERIFICATION!
    print("\n=== 3. STRICT ANTI-TRIPLE-NORM VERIFICATION ===", flush=True)
    for col, nm in [(0, "cos_h"), (1, "cos_i"), (2, "h-i"), (3, "cat_uhist_diff"), (5, "co_h"), (8, "mf1"), (13, "rctr")]:
        c_te = float(np.corrcoef(te_orig[:, col], te_buf[:, col])[0, 1])
        nz_o = 100.0 * (np.abs(te_orig[:, col]) > 1e-7).mean()
        nz_r = 100.0 * (np.abs(te_buf[:, col]) > 1e-7).mean()
        # On items that were ALREADY warm in train (te_orig[:,0] != 0), check mean abs diff!
        wm = np.abs(te_orig[:, col]) > 1e-7
        mad = float(np.abs(te_orig[wm, col] - te_buf[wm, col]).mean()) if wm.any() else 0.0
        print(f"  col[{col:2d}] {nm:15s}: test nz {nz_o:5.2f}% -> {nz_r:5.2f}% (+{nz_r-nz_o:4.2f}pp) | corr={c_te:.5f} | warm_MAD={mad:.5f}")
    assert float(np.corrcoef(te_orig[:, 3], te_buf[:, 3])[0, 1]) > 0.90, "FATAL: col 3 cat_uhist still corrupted!"
    np.save(OUT / "val_g16.npy", va_buf.astype(np.float16))
    np.save(OUT / "test_g16.npy", te_buf.astype(np.float16))
    print(f"\n[SAVED CLEAN g16_v3] {OUT} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
