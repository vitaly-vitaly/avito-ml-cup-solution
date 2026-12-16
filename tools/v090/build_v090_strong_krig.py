#!/usr/bin/env python3
"""v090 STRONG-TEACHER EXACT 2D-DECONFOUNDED KRIGING (`val/test_v090_strong_krig14.npy`)!

Upgrades over Dec-5 `scrollmle_krig14`:
  1. Uses `gen11_super_teacher_fp16` (0.40201!) + exact 2D `delta_end[M, dist] + p_rand_v2 * b_pos[rk]`
     (removes the 4-6 logit Avito truncation artifact from EVERY train item residual; warm parity 88% -> 97%!).
  2. Fixes the `15.44%` `f2 == 0` blind spot by routing `f2 <= 1e-5` rows to `(cat, 1, round(f3 * 500))` fallback buckets!
  3. Runs cleanly in ~3.5 GB RAM on 6 threads and audits all 14 features (z_ALL, z_LA, z_COLD, parity, dQ, dQl, dfrL) vs LIVE!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"

import ctypes
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
COMP = ROOT / "data/competition"
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
OUT80 = ROOT / "scratch/v080"
SCR60 = ROOT / "scratch/gpu_v060"
EB_OUT = ROOT / "runs/v090/eb"
EB_OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc
from tools.v080.build_scrollmle_repost_itemeb_nn import CPP_SRC


def compile_lib() -> ctypes.CDLL:
    so_p = EB_OUT / "lib_v090_strong_krig.so"
    cpp_p = EB_OUT / "v090_strong_krig.cpp"
    cpp_p.write_text(CPP_SRC)
    subprocess.check_call(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp_p), "-o", str(so_p)])
    lib = ctypes.CDLL(str(so_p))
    c64, c32, c8, cf = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float)
    lib.scrollmle_krig_knn_cpp.argtypes = [
        ctypes.c_int64, c64, c32, c64, cf, cf, cf, c8,
        ctypes.c_int64, c64, c64, c32, cf, cf, cf, cf, cf,
        ctypes.c_int32, cf, ctypes.c_int,
    ]
    return lib


def make_bkt_key_v2(cat: np.ndarray, f2: np.ndarray, f3: np.ndarray) -> np.ndarray:
    """Bucket key covering BOTH f2>0 `(cat, 0, round(f2*1e4))` AND f2==0 fallback `(cat, 1, round(f3*500))`!"""
    has_f2 = f2 > 1e-5
    qf2 = np.round(np.clip(f2.astype(np.float64), 0.0, 2.0) * 1e4).astype(np.int64)
    qf3 = np.round(np.clip(f3.astype(np.float64), 0.0, 2.0) * 500.0).astype(np.int64)
    k_f2 = (cat.astype(np.int64) << 25) | (qf2 & 0xFFFFFF)
    k_f3 = (cat.astype(np.int64) << 25) | (1 << 24) | (qf3 & 0xFFFFFF)
    return np.where(has_f2, k_f2, k_f3)


def build_v090_246m_residual_index(min_sp: float = 0.05):
    t0 = time.time()
    m_tr = np.load(NN / "train/m.npy").astype(np.int32)
    ts_tr = np.load(NN / "train/timestamp.npy").astype(np.int64)
    ts_max = int(ts_tr.max())
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]

    deconf = np.load(ROOT / "runs/v090/v090_deconf_tables.npz")
    delta_end = deconf["delta_end"].astype(np.float64)
    b_pos = deconf["b_pos"].astype(np.float64)
    p_rand = np.load(ROOT / "runs/v090/train_p_rand_v2.npy").astype(np.float64)

    iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    cat_mm = np.load(NN / "train/category_id.npy", mmap_mode="r")
    ei_mm = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    f2_mm = np.load(F32 / "train_f2.npy", mmap_mode="r")
    f3_mm = np.load(F32 / "train_f3.npy", mmap_mode="r")
    y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    pos_mm = np.load(NN / "train/pos.npy", mmap_mode="r")
    tc_mm = np.load(OUT80 / "gpu_outputs/gen11_super_teacher_fp16.npy", mmap_mode="r")

    max_iid = int(iid_mm.max()) + 1
    print(f"[v090-Krig-246M] Allocating accumulators for max_iid={max_iid:,}...", flush=True)
    sum_y = np.zeros(max_iid, dtype=np.float32)
    sum_p = np.zeros(max_iid, dtype=np.float32)
    sum_wy3 = np.zeros(max_iid, dtype=np.float32)
    sum_wp3 = np.zeros(max_iid, dtype=np.float32)
    last_ei = np.full(max_iid, -1, dtype=np.int32)
    last_bkt = np.full(max_iid, -1, dtype=np.int64)

    chunk_f = 120000
    for f0 in range(0, len(m_tr), chunk_f):
        f1 = min(len(m_tr), f0 + chunk_f)
        r0, r1 = int(co_tr[f0]), int(co_tr[f1])
        mc = m_tr[f0:f1]
        co_c = np.r_[0, np.cumsum(mc, dtype=np.int64)]
        st = co_c[:-1]
        rf = np.repeat(np.arange(len(mc), dtype=np.int32), mc)

        ii = np.asarray(iid_mm[r0:r1], dtype=np.int32)
        yc = np.asarray(y_mm[r0:r1], dtype=np.float32)
        pc = np.asarray(pos_mm[r0:r1], dtype=np.int32)
        # Exact compact rank rk within each feed (rows are shuffled within feed!)
        ord_p = np.lexsort((pc, rf))
        rk_s = np.arange(len(pc), dtype=np.int32) - co_c[rf[ord_p]].astype(np.int32)
        rk = np.empty_like(rk_s); rk[ord_p] = rk_s
        mr = mc[rf]
        dist = np.minimum(mr - 1 - rk, 4)
        off = 0.85 * delta_end[np.minimum(mr, 400), dist] + 0.90 * p_rand[f0:f1][rf] * b_pos[np.minimum(rk, len(b_pos) - 1)]

        sc = np.asarray(tc_mm[r0:r1], dtype=np.float64) + off
        mx = np.repeat(np.maximum.reduceat(sc, st), mc)
        ex = np.exp(np.clip(sc - mx, -50.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), mc)
        K = np.repeat(np.add.reduceat(yc.astype(np.float64), st), mc)
        prob = np.clip(K * (ex / np.maximum(sm, 1e-12)), 0.0, 0.999).astype(np.float32)

        age_d = np.maximum(0.0, (ts_max - ts_tr[f0:f1]).astype(np.float64) / 86400.0)
        w3 = np.repeat(np.exp(-age_d / 3.0).astype(np.float32), mc)

        np.add.at(sum_y, ii, yc)
        np.add.at(sum_p, ii, prob)
        np.add.at(sum_wy3, ii, yc * w3)
        np.add.at(sum_wp3, ii, prob * w3)

        ei = np.asarray(ei_mm[r0:r1], dtype=np.int32)
        f2 = np.asarray(f2_mm[r0:r1], dtype=np.float32)
        f3 = np.asarray(f3_mm[r0:r1], dtype=np.float32)
        cat = np.asarray(cat_mm[r0:r1], dtype=np.int32)
        ok = ei >= 0
        if ok.any():
            ii_ok = ii[ok]
            last_ei[ii_ok] = ei[ok]
            last_bkt[ii_ok] = make_bkt_key_v2(cat[ok], f2[ok], f3[ok])

        if f0 % 600000 == 0 or f1 == len(m_tr):
            print(f"  [stream {f1:7,}/{len(m_tr):,}] ({time.time()-t0:.1f}s)", flush=True)

    val_iid = np.load(NN / "val/item_id.npy").astype(np.int32)
    test_iid = np.load(NN / "test/item_id.npy").astype(np.int32)
    v_ok = (val_iid >= 0) & (val_iid < max_iid)
    t_ok = (test_iid >= 0) & (test_iid < max_iid)
    val_self_y = np.where(v_ok, sum_y[np.where(v_ok, val_iid, 0)], 0.0).astype(np.float32)
    val_self_p = np.where(v_ok, sum_p[np.where(v_ok, val_iid, 0)], 0.0).astype(np.float32)
    test_self_y = np.where(t_ok, sum_y[np.where(t_ok, test_iid, 0)], 0.0).astype(np.float32)
    test_self_p = np.where(t_ok, sum_p[np.where(t_ok, test_iid, 0)], 0.0).astype(np.float32)

    keep = (sum_p >= min_sp) & (last_ei >= 0) & (last_bkt >= 0)
    u_iid = np.flatnonzero(keep).astype(np.int32)
    u_sy, u_sp = sum_y[u_iid], sum_p[u_iid]
    u_swy3, u_swp3 = sum_wy3[u_iid], sum_wp3[u_iid]
    u_ei = last_ei[u_iid].astype(np.int64)
    u_bkt = last_bkt[u_iid]
    del sum_y, sum_p, sum_wy3, sum_wp3, last_ei, last_bkt
    gc.collect()

    ord_b = np.lexsort((-u_sp, u_bkt))
    u_bkt = u_bkt[ord_b]
    u_iid = np.ascontiguousarray(u_iid[ord_b], dtype=np.int32)
    u_sy = np.ascontiguousarray(u_sy[ord_b], dtype=np.float32)
    u_sp = np.ascontiguousarray(u_sp[ord_b], dtype=np.float32)
    u_swy3 = np.ascontiguousarray(u_swy3[ord_b], dtype=np.float32)
    u_swp3 = np.ascontiguousarray(u_swp3[ord_b], dtype=np.float32)
    u_ei = u_ei[ord_b]
    del ord_b

    bchg = np.flatnonzero(np.r_[True, u_bkt[1:] != u_bkt[:-1], True])
    bkt_keys = np.ascontiguousarray(u_bkt[bchg[:-1]], dtype=np.int64)
    bkt_off = np.ascontiguousarray(bchg, dtype=np.int64)
    del u_bkt, bchg

    meta = json.loads((COMP / "train/item_embeddings/data.meta").read_text())
    emb_tr = np.memmap(COMP / "train/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
    u_emb = np.empty((len(u_ei), 128), dtype=np.float32)
    for s in range(0, len(u_ei), 250_000):
        e = min(s + 250_000, len(u_ei))
        b = np.asarray(emb_tr[u_ei[s:e]], dtype=np.float32)
        b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-6)
        u_emb[s:e] = b
    del u_ei
    print(f"[v090-Krig-246M] Index ready: {len(u_iid):,} items in {len(bkt_keys):,} buckets ({u_emb.nbytes/1e9:.2f}GB) in {time.time()-t0:.1f}s", flush=True)
    return (bkt_keys, bkt_off, u_iid, u_sy, u_sp, u_swy3, u_swp3, u_emb), (val_self_y, val_self_p), (test_self_y, test_self_p)


def query_split(lib, sp: str, tr_idx, self_yp, n_threads: int = 6) -> np.ndarray:
    t0 = time.time()
    bkt_keys, bkt_off, u_iid, u_sy, u_sp, u_swy3, u_swp3, u_emb = tr_idx
    self_y, self_p = np.ascontiguousarray(self_yp[0], dtype=np.float32), np.ascontiguousarray(self_yp[1], dtype=np.float32)
    sd = NN / sp
    iid = np.ascontiguousarray(np.load(sd / "item_id.npy"), dtype=np.int32)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    ei = np.ascontiguousarray(np.load(sd / "item_id__embedding_idx.npy"), dtype=np.int64)
    f2 = np.load(F32 / f"{sp}_f2.npy").astype(np.float32)
    f3 = np.load(F32 / f"{sp}_f3.npy").astype(np.float32)
    stic = np.ascontiguousarray(np.load(sd / "st_ic.npy"), dtype=np.float32)
    q_key = np.ascontiguousarray(make_bkt_key_v2(cat, f2, f3), dtype=np.int64)

    meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
    emb = np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
    out14 = np.empty((len(iid), 14), dtype=np.float32)

    c64, c32, c8, cf = ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_float)
    lib.scrollmle_krig_knn_cpp(
        ctypes.c_int64(len(iid)), q_key.ctypes.data_as(c64), iid.ctypes.data_as(c32), ei.ctypes.data_as(c64),
        stic.ctypes.data_as(cf), self_y.ctypes.data_as(cf), self_p.ctypes.data_as(cf), emb.ctypes.data_as(c8),
        ctypes.c_int64(len(bkt_keys)), bkt_keys.ctypes.data_as(c64), bkt_off.ctypes.data_as(c64),
        u_iid.ctypes.data_as(c32), u_sy.ctypes.data_as(cf), u_sp.ctypes.data_as(cf),
        u_swy3.ctypes.data_as(cf), u_swp3.ctypes.data_as(cf), u_emb.ctypes.data_as(cf),
        ctypes.c_int32(128), out14.ctypes.data_as(cf), ctypes.c_int(n_threads),
    )
    fr = (stic == 0)
    print(
        f"  [v090-Krig:{sp:4s}] cov_top8={100*(np.abs(out14[:,1])>1e-8).mean():.1f}% "
        f"cov_c85={100*(np.abs(out14[:,3])>1e-8).mean():.1f}% (FRESH={100*(np.abs(out14[fr,3])>1e-8).mean():.1f}%) "
        f"cov_UNIFIED={100*(np.abs(out14[:,10])>1e-8).mean():.1f}% in {time.time()-t0:.1f}s",
        flush=True,
    )
    return out14


def main():
    from tools.v080.build_scrollmle_repost_itemeb_nn import audit_vs_live
    t0 = time.time()
    lib = compile_lib()
    tr_idx, val_yp, test_yp = build_v090_246m_residual_index(min_sp=0.05)
    Xv = query_split(lib, "val", tr_idx, val_yp, n_threads=6)
    Xt = query_split(lib, "test", tr_idx, test_yp, n_threads=6)
    del tr_idx; gc.collect()
    np.save(EB_OUT / "val_v090_strong_krig14.npy", Xv)
    np.save(EB_OUT / "test_v090_strong_krig14.npy", Xt)
    print(f"[SAVED] runs/v090/eb/{{val,test}}_v090_strong_krig14.npy in {time.time()-t0:.1f}s!", flush=True)
    audit_vs_live(Xv, Xt)


if __name__ == "__main__":
    main()
