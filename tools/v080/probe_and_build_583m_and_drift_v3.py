#!/usr/bin/env python3
"""v080 Breakthrough Probe & Builder #3 (4 threads, ~75s, <6 GB RAM!):

1. VIRGIN 583.6 MILLION `train` History Events -> Per-Item Channel & Conversion Profiles (`ih583_18`):
   - `ih_feed_share` (es==1), `ih_search_share` (es==2), `ih_sim_share` (es==4), `ih_es7_share`
   - `ih_fav_rate` (et==4), `ih_cnt_rate` (et==2,3), `ih_ord_rate` (et==5,6,8,9), `ih_et10_rate`
   - `ih_rec3d_share` (trending momentum!), `ih_slot_mean` (average history slot 0..255!)
   - `ih_in_hist_only` (seen in 583M hist despite st_ic==0!), `ih_feed_per_imp`, user-item channel match!
   - Uses strictly `train` (days 1-20) for `val`, and `train + val_history` (ZERO val labels!) for `test`!
2. User Embedding Drift (`u_cur - u_prev`) + Candidate Drift vs User Embedding (`dot(u_cur, c_cur - c_prev)`)
   + Per-Category Embedding Clickability/CTR/Freshness Direction Drift (`w_cat · (c_cur - c_prev)`) (`edrift_v3_10`)!
3. Evaluates EVERY single column directly ABOVE `v060_FINAL` (`0.40357 LB`) on `ALL`, `LATE`, `~FUT`, `COLD` + exact `test/val` parity!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import ctypes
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
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"
OUT = ROOT / "scratch/v080/freshpack"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import val_splits

CPP_SCAN = r"""
#include <cstdint>
#include <algorithm>
#include <omp.h>

// Fast parallel scan over 583.6M history events, accumulating 12 stats ONLY for items in sorted `need`!
// Stats per item (12 uint32/float slots -> use 12 int64 accumulators for exact atomic-free thread-local or atomic add):
//  0: tot, 1: es1 (feed), 2: es2 (search), 3: es4 (sim), 4: es7,
//  5: et1 (clk), 6: et23 (cnt), 7: et4 (fav), 8: et5689 (ord), 9: et10,
// 10: rec3d (ts >= ts_cut), 11: slot_sum (0..255)
extern "C" void scan_hist_583m_cpp(
    int64_t n_feeds,
    const int64_t* co_h,
    const int32_t* feed_ts,
    int32_t ts_cut,
    const int32_t* h_iid,
    const int8_t* h_et,
    const int8_t* h_es,
    int64_t n_need,
    const int32_t* need,
    int64_t* stats12,
    int n_threads
) {
    #pragma omp parallel for schedule(dynamic, 2048) num_threads(n_threads)
    for (int64_t f = 0; f < n_feeds; ++f) {
        int64_t hs = co_h[f], he = co_h[f + 1];
        int is_rec = (feed_ts[f] >= ts_cut) ? 1 : 0;
        for (int64_t k = hs; k < he; ++k) {
            int32_t id = h_iid[k];
            // Binary search in sorted need[0..n_need)
            int64_t lo = 0, hi = n_need;
            while (lo < hi) {
                int64_t mid = (lo + hi) >> 1;
                if (need[mid] < id) lo = mid + 1;
                else hi = mid;
            }
            if (lo >= n_need || need[lo] != id) continue;
            int64_t base = lo * 12;
            int8_t et = h_et[k];
            int8_t es = h_es[k];
            int64_t slot = k - hs;
            if (slot > 255) slot = 255;

            __atomic_fetch_add(&stats12[base + 0], 1, __ATOMIC_RELAXED);
            if (es == 1) __atomic_fetch_add(&stats12[base + 1], 1, __ATOMIC_RELAXED);
            else if (es == 2) __atomic_fetch_add(&stats12[base + 2], 1, __ATOMIC_RELAXED);
            else if (es == 4) __atomic_fetch_add(&stats12[base + 3], 1, __ATOMIC_RELAXED);
            else if (es == 7) __atomic_fetch_add(&stats12[base + 4], 1, __ATOMIC_RELAXED);

            if (et == 1) __atomic_fetch_add(&stats12[base + 5], 1, __ATOMIC_RELAXED);
            else if (et == 2 || et == 3) __atomic_fetch_add(&stats12[base + 6], 1, __ATOMIC_RELAXED);
            else if (et == 4) __atomic_fetch_add(&stats12[base + 7], 1, __ATOMIC_RELAXED);
            else if (et == 5 || et == 6 || et == 8 || et == 9) __atomic_fetch_add(&stats12[base + 8], 1, __ATOMIC_RELAXED);
            else if (et == 10) __atomic_fetch_add(&stats12[base + 9], 1, __ATOMIC_RELAXED);

            if (is_rec) __atomic_fetch_add(&stats12[base + 10], 1, __ATOMIC_RELAXED);
            __atomic_fetch_add(&stats12[base + 11], slot, __ATOMIC_RELAXED);
        }
    }
}
"""


def compile_scan_lib() -> ctypes.CDLL:
    so_p = OUT / "lib_scan583m_v080.so"
    cpp_p = OUT / "scan583m_v080.cpp"
    cpp_p.write_text(CPP_SCAN)
    subprocess.check_call(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp_p), "-o", str(so_p)])
    lib = ctypes.CDLL(str(so_p))
    c64 = ctypes.POINTER(ctypes.c_int64)
    c32 = ctypes.POINTER(ctypes.c_int32)
    c8 = ctypes.POINTER(ctypes.c_int8)
    lib.scan_hist_583m_cpp.argtypes = [
        ctypes.c_int64, c64, c32, ctypes.c_int32, c32, c8, c8,
        ctypes.c_int64, c32, c64, ctypes.c_int,
    ]
    return lib


def scan_split_hist(lib, sp: str, need_i32: np.ndarray, stats12: np.ndarray, ts_cut: int):
    t0 = time.time()
    sd = NN / sp
    h = np.load(sd / "h.npy").astype(np.int64)
    co_h = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
    ts = np.ascontiguousarray(np.load(sd / "timestamp.npy"), dtype=np.int32)
    h_iid = np.load(sd / "history__item_id.npy", mmap_mode="r")
    h_et = np.load(sd / "history__event_type.npy", mmap_mode="r")
    h_es = np.load(sd / "history__event_source.npy", mmap_mode="r")
    assert h_iid.dtype == np.int32 and h_et.dtype == np.int8 and h_es.dtype == np.int8
    c64 = ctypes.POINTER(ctypes.c_int64)
    c32 = ctypes.POINTER(ctypes.c_int32)
    c8 = ctypes.POINTER(ctypes.c_int8)
    lib.scan_hist_583m_cpp(
        ctypes.c_int64(len(h)), co_h.ctypes.data_as(c64), ts.ctypes.data_as(c32), ctypes.c_int32(ts_cut),
        h_iid.ctypes.data_as(c32), h_et.ctypes.data_as(c8), h_es.ctypes.data_as(c8),
        ctypes.c_int64(len(need_i32)), need_i32.ctypes.data_as(c32),
        stats12.ctypes.data_as(c64), ctypes.c_int(4),
    )
    print(f"  [scan583m:{sp:5s}] {int(co_h[-1]):,} events scanned in {time.time()-t0:.1f}s (matched_items={(stats12[:,0]>0).sum():,}/{len(need_i32):,})", flush=True)


def build_ih_features(sp: str, need_i32: np.ndarray, stats12: np.ndarray) -> np.ndarray:
    sd = NN / sp
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    c_iid = np.load(sd / "item_id.npy").astype(np.int32)
    st_ic = np.load(sd / "st_ic.npy").astype(np.float32)

    pos = np.searchsorted(need_i32, c_iid)
    ok = (pos < len(need_i32))
    pos_c = np.minimum(pos, len(need_i32) - 1)
    hit = ok & (need_i32[pos_c] == c_iid)
    st_rows = np.zeros((len(c_iid), 12), dtype=np.float64)
    st_rows[hit] = stats12[pos_c[hit]].astype(np.float64)

    tot = st_rows[:, 0]
    es1, es2, es4, es7 = st_rows[:, 1], st_rows[:, 2], st_rows[:, 3], st_rows[:, 4]
    et1, et23, et4, et5689, et10 = st_rows[:, 5], st_rows[:, 6], st_rows[:, 7], st_rows[:, 8], st_rows[:, 9]
    rec3d, slot_s = st_rows[:, 10], st_rows[:, 11]

    # Compute user-level es1/es2/et4 share for channel affinity
    h_et = np.load(sd / "history__event_type.npy")
    h_es = np.load(sd / "history__event_source.npy")
    co_h = np.r_[0, np.cumsum(h.astype(np.int64))]
    u_es1 = np.zeros(len(m), dtype=np.float32)
    u_es2 = np.zeros(len(m), dtype=np.float32)
    u_et4 = np.zeros(len(m), dtype=np.float32)
    has_h = h > 0
    if has_h.any():
        st_h = co_h[:-1][has_h]
        # Fast reduceat on non-empty histories
        nh = h[has_h].astype(np.float32)
        u_es1[has_h] = np.add.reduceat((h_es == 1).astype(np.float32), st_h) / nh
        u_es2[has_h] = np.add.reduceat((h_es == 2).astype(np.float32), st_h) / nh
        u_et4[has_h] = np.add.reduceat((h_et == 4).astype(np.float32), st_h) / nh
    u_es1_r = np.repeat(u_es1, m)
    u_es2_r = np.repeat(u_es2, m)
    u_et4_r = np.repeat(u_et4, m)

    # Bayesian-smoothed channel & conversion rates!
    ih_feed_sh = (es1 + 1.5) / (tot + 5.0)
    ih_srch_sh = (es2 + 1.5) / (tot + 5.0)
    ih_sim_sh = (es4 + 0.5) / (tot + 5.0)
    ih_es7_sh = (es7 + 0.2) / (tot + 5.0)
    ih_fav_rt = (et4 + 0.3) / (tot + 5.0)
    ih_cnt_rt = (et23 + 0.3) / (tot + 5.0)
    ih_ord_rt = (et5689 + 0.1) / (tot + 5.0)
    ih_et10_rt = (et10 + 0.1) / (tot + 5.0)
    ih_clk_rt = (et1 + 2.0) / (tot + 5.0)
    ih_slot_mu = np.where(tot > 0, slot_s / np.maximum(tot, 1.0), 60.0) / 256.0
    ih_rec_sh = (rec3d + 0.3) / (tot + 3.0)

    out = np.column_stack([
        np.log1p(tot),
        ((tot > 0) & (st_ic == 0)).astype(np.float32),
        ih_feed_sh,
        ih_srch_sh,
        ih_sim_sh,
        ih_es7_sh,
        ih_fav_rt,
        ih_cnt_rt,
        ih_ord_rt,
        ih_et10_rt,
        ih_clk_rt,
        ih_slot_mu,
        ih_rec_sh,
        np.log1p(rec3d),
        np.log1p(es1) - np.log1p(np.maximum(st_ic, 0.0)),
        np.log1p(tot) - np.log1p(np.maximum(st_ic, 0.0)),
        u_es1_r * ih_feed_sh + u_es2_r * ih_srch_sh,
        u_et4_r * ih_fav_rt,
    ]).astype(np.float32)
    return out


def fit_cat_emb_probes() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-category 128-d Ridge probes on train_292k (shards 1..5, ZERO val labels!) predicting:
      1. w_clk[56, 128]: click residual `y - p_l6m6` from unit item embedding `u(e)`
      2. w_f5[56, 128]:  CTR `f5` from `u(e)`
      3. w_f4[56, 128]:  freshness `f4` from `u(e)`
    """
    t0 = time.time()
    TG = SCR70 / "transgraph_v1"
    emb_c = np.load(TG / "train_292k_emb_compact.npy")
    ei = np.load(TG / "train_292k_eidx_compact.npy")
    cat = np.load(TG / "train_292k_cat.npy")
    y = np.load(TG / "train_292k_y.npy").astype(np.float32)
    f4 = np.load(TG / "train_292k_f4.npy").astype(np.float32)
    f5 = np.load(TG / "train_292k_f5.npy").astype(np.float32)
    pr = np.load(TG / "train_292k_l6m6_prior.npy").astype(np.float32)
    m = np.load(TG / "train_292k_m.npy").astype(np.int32)
    ws = np.load(TG / "train_292k_win_shard.npy")
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    # Compute p_l6m6 per row on shards 1..5
    mx = np.repeat(np.maximum.reduceat(pr, st), m)
    ex = np.exp(np.clip(pr - mx, -30.0, 0.0))
    p = ex / np.maximum(np.repeat(np.add.reduceat(ex, st), m), 1e-8)
    K = np.repeat(np.add.reduceat(y, st), m)
    resid = (y - K * p).astype(np.float32)

    # Subsample 2.5M rows from shards 1..5 for 4-second exact Ridge solve!
    is_tr_r = np.repeat((ws >= 0) & ((ws % 6) != 0), m)
    idx = np.flatnonzero(is_tr_r & (ei >= 0))[::8]
    u = emb_c[ei[idx]].astype(np.float32)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-6)
    c_sub = cat[idx]
    r_sub, f5_sub, f4_sub = resid[idx], f5[idx], f4[idx]

    # Global ridge first (fallback for rare cats)
    G = (u.T @ u).astype(np.float64) + 500.0 * np.eye(128)
    w_clk_g = np.linalg.solve(G, (u.T @ r_sub).astype(np.float64)).astype(np.float32)
    w_f5_g = np.linalg.solve(G, (u.T @ (f5_sub - f5_sub.mean())).astype(np.float64)).astype(np.float32)
    w_f4_g = np.linalg.solve(G, (u.T @ (f4_sub - f4_sub.mean())).astype(np.float64)).astype(np.float32)

    w_clk = np.tile(w_clk_g, (56, 1))
    w_f5 = np.tile(w_f5_g, (56, 1))
    w_f4 = np.tile(w_f4_g, (56, 1))
    for cc in range(56):
        mk = c_sub == cc
        if mk.sum() >= 2000:
            uc = u[mk]
            Gc = (uc.T @ uc).astype(np.float64) + 300.0 * np.eye(128)
            w_clk[cc] = np.linalg.solve(Gc, (uc.T @ r_sub[mk]).astype(np.float64) + 300.0 * w_clk_g).astype(np.float32)
            w_f5[cc] = np.linalg.solve(Gc, (uc.T @ (f5_sub[mk] - f5_sub[mk].mean())).astype(np.float64) + 300.0 * w_f5_g).astype(np.float32)
            w_f4[cc] = np.linalg.solve(Gc, (uc.T @ (f4_sub[mk] - f4_sub[mk].mean())).astype(np.float64) + 300.0 * w_f4_g).astype(np.float32)
    print(f"  [cat emb probes] fitted 56x128 click/f5/f4 Ridge probes on {len(idx):,} tr rows in {time.time()-t0:.1f}s", flush=True)
    return w_clk, w_f5, w_f4


def build_drift_v3(sp: str, tr_uid_sorted: np.ndarray, tr_uemb_matched: np.ndarray,
                   need_items: np.ndarray, tr_eidx: np.ndarray, emb_tr: np.ndarray,
                   w_clk: np.ndarray, w_f5: np.ndarray, w_f4: np.ndarray) -> np.ndarray:
    t0 = time.time()
    sd = NN / sp
    m = np.load(sd / "m.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    N = int(co[-1])
    uid = np.load(sd / "user_id.npy").astype(np.int64)
    uemb_cur_i8 = np.load(sd / "user_embedding.npy")
    u_cur_raw = uemb_cur_i8.astype(np.float32)
    u_cur_nm = np.linalg.norm(u_cur_raw, axis=1)
    u_cur = u_cur_raw / np.maximum(u_cur_nm[:, None], 1e-6)

    # Match val/test user_id -> last train user_embedding!
    pos_u = np.searchsorted(tr_uid_sorted, uid)
    ok_u = (pos_u < len(tr_uid_sorted)) & (uid > 0)
    pos_uc = np.minimum(pos_u, len(tr_uid_sorted) - 1)
    hit_u = ok_u & (tr_uid_sorted[pos_uc] == uid)
    u_du = np.zeros_like(u_cur)
    u_nm_diff = np.zeros(len(m), dtype=np.float32)
    u_drift_l2 = np.zeros(len(m), dtype=np.float32)
    if hit_u.any():
        up_raw = tr_uemb_matched[pos_uc[hit_u]].astype(np.float32)
        up_nm = np.linalg.norm(up_raw, axis=1)
        up = up_raw / np.maximum(up_nm[:, None], 1e-6)
        du = u_cur[hit_u] - up
        u_du[hit_u] = du
        u_nm_diff[hit_u] = u_cur_nm[hit_u] - up_nm
        u_drift_l2[hit_u] = np.linalg.norm(du, axis=1)
    print(f"  [user emb drift:{sp}] matched={100*hit_u.mean():.1f}% drifted(>1e-3)={100*(u_drift_l2>1e-3).mean():.1f}%", flush=True)

    # Candidate embeddings cur & prev
    c_iid = np.load(sd / "item_id.npy").astype(np.int32)
    c_cat = np.load(sd / "category_id.npy").astype(np.int32).clip(0, 55)
    c_ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
    emb_cur = np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))

    pos_i = np.searchsorted(need_items, c_iid)
    pos_ic = np.minimum(pos_i, len(need_items) - 1)
    hit_i = (pos_i < len(need_items)) & (need_items[pos_ic] == c_iid)
    c_eip = np.full(N, -1, dtype=np.int64)
    c_eip[hit_i] = tr_eidx[pos_ic[hit_i]]

    out10 = np.zeros((N, 10), dtype=np.float32)
    # Chunked computation over feeds
    u_cur_r = np.repeat(u_cur, m, axis=0)
    u_du_r = np.repeat(u_du, m, axis=0)
    out10[:, 1] = np.repeat(u_drift_l2, m)
    out10[:, 8] = np.repeat(u_cur_nm, m)
    out10[:, 9] = np.repeat(u_nm_diff, m)

    chunk = 200_000
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        ei_b = c_ei[s:e]
        ok_b = ei_b >= 0
        ec = np.asarray(emb_cur[np.maximum(ei_b, 0)], dtype=np.float32)
        ec /= np.maximum(np.linalg.norm(ec, axis=1, keepdims=True), 1e-6)
        ec *= ok_b[:, None].astype(np.float32)
        cc_b = c_cat[s:e]

        out10[s:e, 0] = (ec * u_du_r[s:e]).sum(axis=1)
        out10[s:e, 4] = (ec * w_clk[cc_b]).sum(axis=1)

        eip_b = c_eip[s:e]
        hp_b = (eip_b >= 0) & ok_b
        if hp_b.any():
            ep = np.asarray(emb_tr[eip_b[hp_b]], dtype=np.float32)
            ep /= np.maximum(np.linalg.norm(ep, axis=1, keepdims=True), 1e-6)
            de = ec[hp_b] - ep
            idx_hp = np.flatnonzero(hp_b)
            out10[s + idx_hp, 2] = (de * u_cur_r[s + idx_hp]).sum(axis=1)
            out10[s + idx_hp, 5] = (de * w_clk[cc_b[hp_b]]).sum(axis=1)
            out10[s + idx_hp, 6] = (de * w_f5[cc_b[hp_b]]).sum(axis=1)
            out10[s + idx_hp, 7] = (de * w_f4[cc_b[hp_b]]).sum(axis=1)

    # Col 3: dot(c_cur - c_prev, mean_same_cat_feed_peers) — fast per-feed loop
    for f in range(len(m)):
        ms, me = int(co[f]), int(co[f + 1])
        eip_f = c_eip[ms:me]
        ei_f = c_ei[ms:me]
        if not ((eip_f >= 0) & (ei_f >= 0)).any():
            continue
        ec = np.asarray(emb_cur[np.maximum(ei_f, 0)], dtype=np.float32)
        ec /= np.maximum(np.linalg.norm(ec, axis=1, keepdims=True), 1e-6)
        ec *= (ei_f >= 0)[:, None].astype(np.float32)
        cc_f = c_cat[ms:me]
        hp = (eip_f >= 0) & (ei_f >= 0)
        ep = np.asarray(emb_tr[eip_f[hp]], dtype=np.float32)
        ep /= np.maximum(np.linalg.norm(ep, axis=1, keepdims=True), 1e-6)
        de = ec[hp] - ep
        hp_idx = np.flatnonzero(hp)
        # Same-cat peer centroid
        for k_i, idx_loc in enumerate(hp_idx):
            peers = (cc_f == cc_f[idx_loc]) & (ei_f >= 0)
            peers[idx_loc] = False
            if peers.any():
                mu_p = ec[peers].mean(axis=0)
                mu_p /= max(float(np.linalg.norm(mu_p)), 1e-6)
                out10[ms + idx_loc, 3] = float(de[k_i] @ mu_p)
    print(f"  [edrift_v3:{sp:4s}] shape={out10.shape} in {time.time()-t0:.1f}s", flush=True)
    return out10


def main():
    t0 = time.time()
    lib = compile_scan_lib()

    # 1. Collect unique val+test candidate item_ids (int32)
    need_i32 = np.ascontiguousarray(np.unique(np.concatenate([
        np.load(NN / "val/item_id.npy").astype(np.int32),
        np.load(NN / "test/item_id.npy").astype(np.int32),
    ])), dtype=np.int32)
    print(f"=== v080 Probe & Build #3: 583.6M Train History Profiles + User/Cat-Probe Drift | unique_cands={len(need_i32):,} ===", flush=True)

    # Scan train 583.6M history events!
    tr_ts = np.load(NN / "train/timestamp.npy")
    ts_cut_val = int(tr_ts.max()) - 3 * 86400
    stats_tr = np.zeros((len(need_i32), 12), dtype=np.int64)
    scan_split_hist(lib, "train", need_i32, stats_tr, ts_cut_val)

    ih_v = build_ih_features("val", need_i32, stats_tr)
    ih_t_tronly = build_ih_features("test", need_i32, stats_tr)

    # Now add ZERO-LABEL val histories for test refresh (`train + val_history` -> strictly zero val labels!)
    val_ts = np.load(NN / "val/timestamp.npy")
    ts_cut_test = int(val_ts.max()) - 3 * 86400
    stats_tr_ref = stats_tr.copy()
    # Recompute rec3d for test as val history events (days 21-23)!
    stats_tr_ref[:, 10] = 0
    scan_split_hist(lib, "val", need_i32, stats_tr_ref, ts_cut_test)
    ih_t_ref = build_ih_features("test", need_i32, stats_tr_ref)

    # 2. User embedding lookup (latest train user_embedding per user_id in val+test!)
    need_u = np.unique(np.concatenate([
        np.load(NN / "val/user_id.npy").astype(np.int64),
        np.load(NN / "test/user_id.npy").astype(np.int64),
    ]))
    need_u = need_u[need_u > 0]
    tr_uid = np.load(NN / "train/user_id.npy", mmap_mode="r")
    tr_uemb = np.load(NN / "train/user_embedding.npy", mmap_mode="r")
    # Find latest occurrence in train (train feeds are chronological!)
    pos_u = np.searchsorted(need_u, tr_uid)
    ok_u = pos_u < len(need_u)
    pos_uc = np.minimum(pos_u, len(need_u) - 1)
    hit_u = ok_u & (need_u[pos_uc] == tr_uid)
    hit_fids = np.flatnonzero(hit_u)
    hit_slots = pos_uc[hit_fids]
    # Last occurrence wins (overwrite in forward order)
    last_fid = np.full(len(need_u), -1, dtype=np.int64)
    last_fid[hit_slots] = hit_fids
    has_tu = last_fid >= 0
    tr_uid_s = need_u[has_tu]
    tr_uemb_s = np.asarray(tr_uemb[last_fid[has_tu]], dtype=np.int8)
    print(f"  [train user lookup] matched {len(tr_uid_s):,}/{len(need_u):,} ({100*len(tr_uid_s)/len(need_u):.1f}%) unique val+test users", flush=True)

    # Candidate train embedding idx lookup
    tr_eidx = np.full(len(need_i32), -1, dtype=np.int64)
    for fn_id, fn_ei in [("item_id.npy", "item_id__embedding_idx.npy"),
                         ("history__item_id.npy", "history__item_id__embedding_idx.npy")]:
        ids = np.load(NN / "train" / fn_id, mmap_mode="r")
        eis = np.load(NN / "train" / fn_ei, mmap_mode="r")
        for s in range(0, len(ids), 25_000_000):
            e = min(s + 25_000_000, len(ids))
            b_id = np.asarray(ids[s:e], dtype=np.int32)
            p = np.searchsorted(need_i32, b_id)
            ok = p < len(need_i32)
            po = p[ok]
            ht = need_i32[po] == b_id[ok]
            if ht.any():
                ph = po[ht]
                bei = np.asarray(eis[s:e], dtype=np.int64)[ok][ht]
                vld = (bei >= 0) & (tr_eidx[ph] < 0)
                tr_eidx[ph[vld]] = bei[vld]

    meta_tr = json.loads((COMP / "train/item_embeddings/data.meta").read_text())
    emb_tr = np.memmap(COMP / "train/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta_tr["shape"]))
    w_clk, w_f5, w_f4 = fit_cat_emb_probes()

    ed_v = build_drift_v3("val", tr_uid_s, tr_uemb_s, need_i32, tr_eidx, emb_tr, w_clk, w_f5, w_f4)
    ed_t = build_drift_v3("test", tr_uid_s, tr_uemb_s, need_i32, tr_eidx, emb_tr, w_clk, w_f5, w_f4)

    # Audit ALL 28 new signals directly ABOVE v060_FINAL (0.40357 LB)!
    Xv = np.hstack([ih_v, ed_v])
    Xt_ref = np.hstack([ih_t_ref, ed_t])
    Xt_tr = np.hstack([ih_t_tronly, ed_t])
    names = [
        "ih_tot_log", "ih_in_hist_only", "ih_feed_share", "ih_srch_share", "ih_sim_share", "ih_es7_share",
        "ih_fav_rate", "ih_cnt_rate", "ih_ord_rate", "ih_et10_rate", "ih_clk_rate", "ih_slot_mean",
        "ih_rec3d_share", "ih_rec3d_log", "ih_feed_per_imp", "ih_tot_per_imp", "ih_user_chan_match", "ih_user_fav_match",
        "udrift_dot_cand", "udrift_L2", "cdrift_dot_uemb", "cdrift_dot_feedcat",
        "click_dir_cur", "click_dir_drift", "f5_dir_drift", "f4_dir_drift", "raw_uemb_norm", "raw_uemb_norm_diff",
    ]

    v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    vy = np.load(NN / "val/target.npy").astype(np.float64)
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vstic = np.load(NN / "val/st_ic.npy")
    _, _, late = val_splits(str(NN))
    late_r = np.repeat(late, vm)
    nofut_r = np.abs(wcp) < 1e-8
    cold_r = (vstic == 0)
    co = np.r_[0, np.cumsum(vm)]; st = co[:-1]
    mx = np.repeat(np.maximum.reduceat(v60, st), vm)
    ex = np.exp(v60 - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st), vm)
    K = np.repeat(np.add.reduceat(vy, st), vm)
    resid = vy - K * p
    var = K * p * (1.0 - p)

    print("\n=== v080 PROBE #3: 583.6M HISTORY PROFILES + USER/CAT-PROBE DRIFT ABOVE v060_FINAL ===")
    print(f"  {'#':>2s} {'Feature':20s} | {'val_sd':>7s} {'tr_par%':>7s} {'ref_par':>7s} | {'z_ALL':>6s} {'z_LA':>6s} {'z_~FUT':>6s} {'z_COLD':>6s}")
    print("  " + "-" * 86)
    for j, nm in enumerate(names):
        av = Xv[:, j].astype(np.float64)
        vsd = float(av.std())
        p_tr = 100.0 * float(Xt_tr[:, j].std()) / max(vsd, 1e-9)
        p_rf = 100.0 * float(Xt_ref[:, j].std()) / max(vsd, 1e-9)
        mu = np.repeat(np.add.reduceat(av, st) / vm, vm)
        sd = np.repeat(np.sqrt(np.add.reduceat((av - mu) ** 2, st) / vm) + 1e-6, vm)
        fz = (av - mu) / sd
        def _z(mk):
            return float((fz[mk] * resid[mk]).sum() / np.sqrt(((fz[mk] ** 2) * var[mk]).sum() + 1e-9))
        za, zl, znf, zco = _z(slice(None)), _z(late_r), _z(nofut_r), _z(cold_r)
        flag = " <-- HIT!" if (abs(za) >= 2.0 or abs(zl) >= 2.0 or abs(zco) >= 2.0) else ""
        print(f"  {j:2d} {nm:20s} | {vsd:7.4f} {p_tr:6.1f}% {p_rf:6.1f}% | {za:+6.2f} {zl:+6.2f} {znf:+6.2f} {zco:+6.2f}{flag}", flush=True)

    np.save(OUT / "val_ih583_18.npy", ih_v)
    np.save(OUT / "test_ih583_18_tronly.npy", ih_t_tronly)
    np.save(OUT / "test_ih583_18_ref.npy", ih_t_ref)
    np.save(OUT / "val_edrift_v3_10.npy", ed_v)
    np.save(OUT / "test_edrift_v3_10.npy", ed_t)
    print(f"\n[SAVED ih583_18 & edrift_v3_10 to {OUT} in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
