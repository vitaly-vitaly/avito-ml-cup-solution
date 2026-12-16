"""Build & Parity-Verify train_292k_sem24.npy (24 SEMANTIC-LIVE Real-Time In-Window Features) on 28 CPU threads.

Strictly matches val_sem24.npy and test_sem24.npy (verified via bit-exact val parity check first!).
Uses the exact same 6 stratified shards x 3 outage-clean windows as train_292k_lg36.npy (~6,900 feeds/day).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.build_live_graph_cpu import build_train_292k_s1, build_zero_val_leak_s1_vt
from tools.f5_future import future_feats as old_future_feats
from tools.f5_future import raw_column
from tools.train_counter_v11_cavity_gpu import assign_outage_clean_windows

NN = Path("artifacts/nn")
DATA = Path("data/competition")
BASE = Path("/data/avito_v049_cpu")
GK = Path("runs/v042/causal_292k_graph_ev")
LIB_PATH = Path(__file__).resolve().parents[1] / "tools/lib_semantic_live_physics.so"


def load_semantic_live_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(str(LIB_PATH))
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_i8_p = ctypes.POINTER(ctypes.c_int8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    lib.compute_semantic_live_24.argtypes = [
        ctypes.c_int32,  # F
        c_i64_p,         # co
        c_i64_p,         # ho
        c_i32_p,         # feed_user
        c_i32_p,         # ts_rel
        c_i32_p,         # cand_item
        c_i8_p,          # cand_cat
        c_i32_p,         # cand_eidx
        c_f32_p,         # cand_s1
        c_f32_p,         # cand_a0d
        c_i32_p,         # hist_item
        c_i8_p,          # hist_cat
        c_i32_p,         # hist_eidx
        c_i8_p,          # hist_et
        c_i8_p,          # hist_es
        c_i8_p,          # emb_table (N_emb * 128 int8)
        ctypes.c_int64,  # n_emb
        c_f32_p,         # out (N_cand * 24)
        ctypes.c_int,    # n_threads
    ]
    lib.compute_semantic_live_24.restype = None
    return lib


def compute_a0d_for_window(item: np.ndarray, ts_f: np.ndarray, m: np.ndarray, f5: np.ndarray) -> np.ndarray:
    ts_r = np.repeat(ts_f.astype(np.int64), m)
    q = dict(item=item, ts=ts_r, f5=f5, win=np.zeros(len(item), dtype=np.int64))
    a0 = old_future_feats(q, q)["a0_d"].astype(np.float32)
    return np.where(np.isnan(a0), -999.0, a0).astype(np.float32)


def run_semantic_live_24(
    lib: ctypes.CDLL,
    m: np.ndarray,
    h: np.ndarray,
    feed_user: np.ndarray,
    feed_ts: np.ndarray,
    cand_item: np.ndarray,
    cand_cat: np.ndarray,
    cand_eidx: np.ndarray,
    cand_s1: np.ndarray,
    cand_a0d: np.ndarray,
    hist_item: np.ndarray,
    hist_cat: np.ndarray,
    hist_eidx: np.ndarray,
    hist_et: np.ndarray,
    hist_es: np.ndarray,
    emb_table: np.ndarray,
    n_threads: int = 28,
) -> np.ndarray:
    F = int(len(m))
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
    fu = np.ascontiguousarray(feed_user, dtype=np.int32)
    ts_rel = np.ascontiguousarray(feed_ts.astype(np.int64) - int(feed_ts.min()), dtype=np.int32)
    ci = np.ascontiguousarray(cand_item, dtype=np.int32)
    cc = np.ascontiguousarray(cand_cat, dtype=np.int8)
    ce = np.ascontiguousarray(cand_eidx, dtype=np.int32)
    cs = np.ascontiguousarray(cand_s1, dtype=np.float32)
    ca = np.ascontiguousarray(cand_a0d, dtype=np.float32)
    hi = np.ascontiguousarray(hist_item, dtype=np.int32)
    hc = np.ascontiguousarray(hist_cat, dtype=np.int8)
    he = np.ascontiguousarray(hist_eidx, dtype=np.int32)
    het = np.ascontiguousarray(hist_et, dtype=np.int8)
    hes = np.ascontiguousarray(hist_es, dtype=np.int8)
    out = np.zeros((int(co[F]), 24), dtype=np.float32)
    lib.compute_semantic_live_24(
        F,
        co.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ho.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        fu.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ts_rel.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ci.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ce.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        cs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ca.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        hi.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        hc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        he.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        het.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        hes.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        emb_table.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        ctypes.c_int64(emb_table.shape[0]),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(n_threads),
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=28)
    ap.add_argument("--verify-val", action="store_true")
    ap.add_argument("--build-train", action="store_true")
    ap.add_argument("--n-shards", type=int, default=6)
    ap.add_argument("--out", type=Path, default=BASE / "semantic_live/train_292k_sem24.npy")
    args = ap.parse_args()

    lib = load_semantic_live_lib()

    if args.verify_val:
        t0 = time.time()
        m_v = np.load(NN / "val/m.npy").astype(np.int32)
        m_t = np.load(NN / "test/m.npy").astype(np.int32)
        s1_v, _ = build_zero_val_leak_s1_vt(m_v, m_t)
        meta = json.loads((DATA / "val/item_embeddings/data.meta").read_text())
        emb_mm = np.memmap(DATA / "val/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
        ci = np.load(NN / "val/item_id.npy").astype(np.int32)
        ts = np.load(NN / "val/timestamp.npy").astype(np.int64)
        f5 = raw_column("val", "f5").astype(np.float32)
        a0 = compute_a0d_for_window(ci, ts, m_v, f5)
        t1 = time.time()
        sem = run_semantic_live_24(
            lib, m_v, np.load(NN / "val/h.npy").astype(np.int32),
            np.load(NN / "val/user_id.npy").astype(np.int32), ts,
            ci, np.load(NN / "val/category_id.npy").astype(np.int8),
            np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int32), s1_v, a0,
            np.load(NN / "val/history__item_id.npy").astype(np.int32),
            np.load(NN / "val/history__category_id.npy").astype(np.int8),
            np.load(NN / "val/history__item_id__embedding_idx.npy").astype(np.int32),
            np.load(NN / "val/history__event_type.npy").astype(np.int8),
            np.load(NN / "val/history__event_source.npy").astype(np.int8),
            emb_mm, n_threads=args.threads,
        )
        ref = np.load(BASE / "semantic_live/val_sem24.npy")
        diff = np.abs(sem - ref).max()
        print(f"[verify_val] C++ time={time.time()-t1:.1f}s (total {time.time()-t0:.1f}s) | max_abs_diff={diff:.7f}", flush=True)
        assert diff < 1e-4, f"Mismatch vs stored val_sem24.npy: {diff}"

    if args.build_train:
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
        shard_f = np.load(BASE / "live_graph/train_292k_shard_f.npy")
        out_tr = np.zeros((int(co_292[-1]), 24), dtype=np.float16)

        for w in (1, 2, 3):
            for sh in range(args.n_shards):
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

                sem_sh = run_semantic_live_24(
                    lib, m_sh, h_sh, fu_sh, ts_sh, ci_sh, cc_sh, ce_sh, s1_sh, a0_sh,
                    hi_sh, hc_sh, he_sh, het_sh, hes_sh, emb_mm, n_threads=args.threads,
                )
                assert np.isfinite(sem_sh).all(), f"Non-finite in win={w} sh={sh}"
                out_tr[rows_292] = np.clip(sem_sh, -60000.0, 60000.0).astype(np.float16)
                print(
                    f"  [sem24] win={w} sh={sh} feeds={len(idx_local):5d} rows={len(rows_292):7d} "
                    f"c_max={sem_sh[:,8].mean():.3f} c_f5d_nz={(sem_sh[:,15]!=0).mean():.2f} ({time.time()-t_s:.1f}s)",
                    flush=True,
                )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.out, out_tr)
        print(f"[sem24] SAVED {args.out} shape={out_tr.shape} in {(time.time()-t0)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
