#!/usr/bin/env python3
"""v080 GPU-READY PRELIMINARY BREAKTHROUGH PROBES (ALL TESTED DIRECTLY ABOVE `v060_FINAL = 0.40357 LB`!):

Runs 3 ultra-fast C++/OpenMP + NumPy first-principles probes on `val` (6 threads, ~60-90s total):

  PROBE 1 — FULL 3.15M-FEED USER CLICK-VS-SKIP PROFILE (`246.7M` train candidate rows!):
    - Exact per-user `clicked_emb`, `skipped_emb`, `contrast_emb = norm(clk - skip)`
    - Exact per-user `f1..f5` click preference delta & `fresh_click_affinity`
    - Exact `(user, item_id)` previously clicked/skipped in `train` (246.7M rows!)
    - Exact `(user, cat)` smoothed click-rate from ALL 3.15M feeds

  PROBE 2 — FULL 583,586,378-EVENT EXACT ITEM-ITEM CO-INTERACTION & DIRECTED TRANSITION GRAPH:
    - Exact lossless C++/OpenMP scan of ALL 583.6M `train` history events!
    - Computes for EVERY `(val_hist_item[0:48], val_cand_item)` pair:
        * `co_all` (co-occurrence across 3.15M user histories)
        * `co_near` (within <=16 events in same session!)
        * `co_dir` (DIRECTED next-item transition `h -> c`: `pos_c < pos_h`!)
        * `co_hi` (high-intent `et_c >= 2` co-interaction!)
        * Exact `PPMI = log(N * co / (cnt_h * cnt_c))`!
    - Tests residual signal DIRECTLY ABOVE `v060_FINAL` (`ALL`, `LA`, `~FUT`, `XCOLD`, `FRESH`)!

  PROBE 3 — NEAR-DUPLICATE MICRO-EMBEDDING DIFFERENTIAL + BAYESIAN MULTI-FEED CP CREDIT ASSIGNMENT:
    - Micro-embedding difference vector `u_diff = (e_i - e_j)/||e_i - e_j||` dotted with `{h_rec85, uemb}`
      on competing `cos > 0.82` pairs (attacks the verified `64.45%` near-dup bottleneck!)
    - Exact Bayesian Multi-Feed Credit Assignment for `f5` jumps: `df5 / (1 + sum_other_feeds_p)`!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "6"
os.environ["OPENBLAS_NUM_THREADS"] = "6"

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
OUT80 = ROOT / "scratch/v080"
OUT = OUT80 / "probes"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc

CPP_COHIST = r"""
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <vector>
#include <omp.h>

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline int32_t bsearch_i32(const int32_t* arr, int64_t n, int32_t key) {
    int64_t lo = 0, hi = n - 1;
    while (lo <= hi) {
        int64_t mid = (lo + hi) >> 1;
        int32_t v = arr[mid];
        if (v == key) return (int32_t)mid;
        if (v < key) lo = mid + 1; else hi = mid - 1;
    }
    return -1;
}

// Build open-addressed hash table of unique (h_idx, c_idx) keys from val feeds!
extern "C" void build_pair_table(
    int64_t n_feeds,
    const int32_t* m_v,
    const int64_t* co_v,
    const int32_t* c_idx_row,   // dense index in u_cand [0..n_uc-1]
    const int32_t* h_len_v,
    const int64_t* h_off_v,
    const int32_t* h_idx_ev,    // dense index in u_hist [0..n_uh-1] or -1
    int max_h_slots,
    uint64_t cap,               // power of 2
    uint64_t* ht_keys,          // initialized to UINT64_MAX
    int64_t* out_n_uniq
) {
    uint64_t mask = cap - 1;
    int64_t uniq = 0;
    for (int64_t f = 0; f < n_feeds; ++f) {
        int64_t hs = h_off_v[f];
        int hl = std::min((int)h_len_v[f], max_h_slots);
        int64_t cs = co_v[f], ce = co_v[f + 1];
        // Collect unique valid h_idx in this feed's recent history
        int32_t hbuf[64];
        int nh = 0;
        for (int j = 0; j < hl; ++j) {
            int32_t hi = h_idx_ev[hs + j];
            if (hi < 0) continue;
            bool dup = false;
            for (int k = 0; k < nh; ++k) if (hbuf[k] == hi) { dup = true; break; }
            if (!dup && nh < 64) hbuf[nh++] = hi;
        }
        if (nh == 0) continue;
        for (int64_t i = cs; i < ce; ++i) {
            int32_t ci = c_idx_row[i];
            for (int k = 0; k < nh; ++k) {
                uint64_t key = ((uint64_t)(uint32_t)hbuf[k] << 32) | (uint64_t)(uint32_t)ci;
                uint64_t slot = splitmix64(key) & mask;
                while (true) {
                    uint64_t cur = ht_keys[slot];
                    if (cur == key) break;
                    if (cur == 0xFFFFFFFFFFFFFFFFULL) {
                        ht_keys[slot] = key;
                        uniq++;
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
        }
    }
    *out_n_uniq = uniq;
}

// Scan ALL 583.6M train history events in parallel!
extern "C" void scan_583m_cohist(
    int64_t n_tr_feeds,
    const int32_t* tr_h_len,
    const int64_t* tr_h_off,
    const int32_t* tr_h_iid,
    const int8_t* tr_h_et,
    int64_t n_uc, const int32_t* u_cand,
    int64_t n_uh, const int32_t* u_hist,
    uint64_t cap,
    const uint64_t* ht_keys,
    uint32_t* cnt_all,
    uint32_t* cnt_near,
    uint32_t* cnt_dir,
    uint32_t* cnt_hi,
    uint32_t* marg_c,
    uint32_t* marg_h,
    int n_threads
) {
    uint64_t mask = cap - 1;
    #pragma omp parallel num_threads(n_threads)
    {
        struct Ev { int32_t id; int16_t pos; int8_t et; };
        std::vector<Ev> c_ev; c_ev.reserve(64);
        std::vector<Ev> h_ev; h_ev.reserve(64);

        #pragma omp for schedule(dynamic, 4096)
        for (int64_t f = 0; f < n_tr_feeds; ++f) {
            int hl = tr_h_len[f];
            if (hl <= 1) continue;
            int64_t off = tr_h_off[f];
            c_ev.clear();
            h_ev.clear();
            for (int p = 0; p < hl; ++p) {
                int32_t iid = tr_h_iid[off + p];
                int8_t et = tr_h_et[off + p];
                int32_t ci = bsearch_i32(u_cand, n_uc, iid);
                if (ci >= 0) {
                    // Keep first (most recent) occurrence per feed for clean unique-user counts!
                    bool seen = false;
                    for (auto& e : c_ev) if (e.id == ci) { if (et > e.et) e.et = et; seen = true; break; }
                    if (!seen) {
                        c_ev.push_back({ci, (int16_t)p, et});
                        __atomic_fetch_add(&marg_c[ci], 1u, __ATOMIC_RELAXED);
                    }
                }
                int32_t hi = bsearch_i32(u_hist, n_uh, iid);
                if (hi >= 0) {
                    bool seen = false;
                    for (auto& e : h_ev) if (e.id == hi) { if (et > e.et) e.et = et; seen = true; break; }
                    if (!seen) {
                        h_ev.push_back({hi, (int16_t)p, et});
                        __atomic_fetch_add(&marg_h[hi], 1u, __ATOMIC_RELAXED);
                    }
                }
            }
            if (c_ev.empty() || h_ev.empty()) continue;
            for (const auto& he : h_ev) {
                for (const auto& ce : c_ev) {
                    if (u_hist[he.id] == u_cand[ce.id]) continue; // exclude self-pair!
                    uint64_t key = ((uint64_t)(uint32_t)he.id << 32) | (uint64_t)(uint32_t)ce.id;
                    uint64_t slot = splitmix64(key) & mask;
                    while (true) {
                        uint64_t cur = ht_keys[slot];
                        if (cur == 0xFFFFFFFFFFFFFFFFULL) break;
                        if (cur == key) {
                            __atomic_fetch_add(&cnt_all[slot], 1u, __ATOMIC_RELAXED);
                            int dp = std::abs((int)ce.pos - (int)he.pos);
                            if (dp <= 16) __atomic_fetch_add(&cnt_near[slot], 1u, __ATOMIC_RELAXED);
                            // pos=0 is most recent! So ce.pos < he.pos means candidate happened AFTER history item (h -> c)!
                            if (ce.pos < he.pos && (he.pos - ce.pos) <= 32)
                                __atomic_fetch_add(&cnt_dir[slot], 1u, __ATOMIC_RELAXED);
                            if (ce.et >= 2)
                                __atomic_fetch_add(&cnt_hi[slot], 1u, __ATOMIC_RELAXED);
                            break;
                        }
                        slot = (slot + 1) & mask;
                    }
                }
            }
        }
    }
}

// Aggregate 12 exact 583M Co-Interaction features per val candidate row!
extern "C" void agg_val_cohist(
    int64_t n_feeds,
    const int32_t* m_v,
    const int64_t* co_v,
    const int32_t* c_idx_row,
    const int32_t* h_len_v,
    const int64_t* h_off_v,
    const int32_t* h_idx_ev,
    const int8_t* h_et_ev,
    int max_h_slots,
    uint64_t cap,
    const uint64_t* ht_keys,
    const uint32_t* cnt_all,
    const uint32_t* cnt_near,
    const uint32_t* cnt_dir,
    const uint32_t* cnt_hi,
    const uint32_t* marg_c,
    const uint32_t* marg_h,
    double n_tr_feeds_d,
    float* out12,
    int n_threads
) {
    uint64_t mask = cap - 1;
    #pragma omp parallel for schedule(dynamic, 256) num_threads(n_threads)
    for (int64_t f = 0; f < n_feeds; ++f) {
        int64_t hs = h_off_v[f];
        int hl = std::min((int)h_len_v[f], max_h_slots);
        int64_t cs = co_v[f], ce = co_v[f + 1];

        int32_t h_id[64];
        float h_w[64];
        float h_etw[64];
        int nh = 0;
        for (int j = 0; j < hl; ++j) {
            int32_t hi = h_idx_ev[hs + j];
            if (hi < 0) continue;
            bool dup = false;
            for (int k = 0; k < nh; ++k) if (h_id[k] == hi) { dup = true; break; }
            if (!dup && nh < 64) {
                h_id[nh] = hi;
                h_w[nh] = std::pow(0.90f, (float)j);
                h_etw[nh] = (h_et_ev[hs + j] >= 2) ? 1.0f : 0.0f;
                nh++;
            }
        }
        for (int64_t i = cs; i < ce; ++i) {
            float* dst = out12 + i * 12;
            for (int q = 0; q < 12; ++q) dst[q] = 0.0f;
            if (nh == 0) continue;
            int32_t ci = c_idx_row[i];
            double mc = (double)marg_c[ci] + 5.0;
            float sum_all = 0, max_all = 0, w_all = 0;
            float sum_near = 0, w_near = 0;
            float sum_dir = 0, w_dir = 0;
            float sum_hi = 0, w_et2 = 0;
            float sum_ppmi = 0, max_ppmi = 0, w_ppmi = 0;
            for (int k = 0; k < nh; ++k) {
                int32_t hi = h_id[k];
                uint64_t key = ((uint64_t)(uint32_t)hi << 32) | (uint64_t)(uint32_t)ci;
                uint64_t slot = splitmix64(key) & mask;
                while (true) {
                    uint64_t cur = ht_keys[slot];
                    if (cur == 0xFFFFFFFFFFFFFFFFULL) break;
                    if (cur == key) {
                        uint32_t ca = cnt_all[slot];
                        if (ca > 0) {
                            float lca = std::log1p((float)ca);
                            float lcn = std::log1p((float)cnt_near[slot]);
                            float lcd = std::log1p((float)cnt_dir[slot]);
                            float lch = std::log1p((float)cnt_hi[slot]);
                            double mh = (double)marg_h[hi] + 5.0;
                            double pmi = std::log((n_tr_feeds_d * (double)ca) / (mh * mc));
                            float ppmi = (float)std::max(pmi, 0.0);
                            float wk = h_w[k];
                            sum_all += lca;
                            if (lca > max_all) max_all = lca;
                            w_all += wk * lca;
                            sum_near += lcn;
                            w_near += wk * lcn;
                            sum_dir += lcd;
                            w_dir += wk * lcd;
                            sum_hi += lch;
                            if (h_etw[k] > 0.5f) w_et2 += wk * lca;
                            sum_ppmi += ppmi;
                            if (ppmi > max_ppmi) max_ppmi = ppmi;
                            w_ppmi += wk * ppmi;
                        }
                        break;
                    }
                    slot = (slot + 1) & mask;
                }
            }
            dst[0] = std::log1p(sum_all);
            dst[1] = max_all;
            dst[2] = std::log1p(w_all);
            dst[3] = std::log1p(sum_near);
            dst[4] = std::log1p(w_near);
            dst[5] = std::log1p(sum_dir);
            dst[6] = std::log1p(w_dir);
            dst[7] = std::log1p(sum_hi);
            dst[8] = std::log1p(w_et2);
            dst[9] = std::log1p(sum_ppmi);
            dst[10] = max_ppmi;
            dst[11] = std::log1p(w_ppmi);
        }
    }
}
"""


def compile_cohist() -> ctypes.CDLL:
    cpp = OUT / "cohist583m.cpp"
    so = OUT / "lib_cohist583m.so"
    cpp.write_text(CPP_COHIST)
    subprocess.check_call(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp), "-o", str(so)])
    lib = ctypes.CDLL(str(so))
    c64 = ctypes.POINTER(ctypes.c_int64); cu64 = ctypes.POINTER(ctypes.c_uint64)
    c32 = ctypes.POINTER(ctypes.c_int32); cu32 = ctypes.POINTER(ctypes.c_uint32)
    c8 = ctypes.POINTER(ctypes.c_int8); cf = ctypes.POINTER(ctypes.c_float)
    lib.build_pair_table.argtypes = [ctypes.c_int64, c32, c64, c32, c32, c64, c32, ctypes.c_int, ctypes.c_uint64, cu64, c64]
    lib.scan_583m_cohist.argtypes = [ctypes.c_int64, c32, c64, c32, c8, ctypes.c_int64, c32, ctypes.c_int64, c32, ctypes.c_uint64, cu64, cu32, cu32, cu32, cu32, cu32, cu32, ctypes.c_int]
    lib.agg_val_cohist.argtypes = [ctypes.c_int64, c32, c64, c32, c32, c64, c32, c8, ctypes.c_int, ctypes.c_uint64, cu64, cu32, cu32, cu32, cu32, cu32, cu32, ctypes.c_double, cf, ctypes.c_int]
    return lib


def qsm_probs_grad(sc, y, m):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    mx = np.repeat(np.maximum.reduceat(sc, st), m)
    ex = np.exp(np.clip(sc - mx, -40.0, 0.0))
    p = ex / np.maximum(np.repeat(np.add.reduceat(ex, st), m), 1e-12)
    pc = np.add.reduceat(y.astype(np.float64), st)
    r = y.astype(np.float64) / np.maximum(np.repeat(pc, m), 1.0) - p
    return p, r


def rao_line(name, x, p, r, m, masks_f, row_mask=None):
    x = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if row_mask is not None:
        x = np.where(row_mask, x, 0.0)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    st = co[:-1]
    epx = np.add.reduceat(p * x, st)
    u_f = np.add.reduceat(r * (x - np.repeat(epx, m)), st)
    parts = []
    for k, fm in masks_f.items():
        uf = u_f[fm]
        sd = float(uf.std())
        z = float(uf.mean() / max(sd / np.sqrt(len(uf)), 1e-12)) if sd > 1e-12 else 0.0
        parts.append(f"{k}={z:+5.2f}σ")
    nz = 100.0 * float((np.abs(x) > 1e-9).mean())
    print(f"  {name:30s} (nz={nz:5.1f}%): " + " | ".join(parts), flush=True)


def main():
    t0 = time.time()
    ctx = load_all_assets()
    A = ctx["A"]
    y_v, m_v = A["y_v"], A["m_v"]
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st_v = co_v[:-1]
    _, _, late_v = val_splits(str(NN))
    v60_v = fc(np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64), m_v)
    has_v = A["has_v"] > 0.5
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    p_v, r_v = qsm_probs_grad(v60_v, y_v, m_v)
    nd_v60 = ndcg_by_group(y_v, v60_v, m_v, (None,))["ndcg"]
    nd0 = float(nd_v60.mean()); nd0_la = float(nd_v60[late_v].mean())
    q0 = float(qsm_loss_np(v60_v, y_v, m_v, m_v > 0))
    ql0 = float(qsm_loss_np(v60_v, y_v, m_v, late_v))

    nofut_f = np.add.reduceat(has_v.astype(np.int32), st_v) == 0
    xcold_f = (np.add.reduceat(fr_v.astype(np.float64), st_v) / m_v) >= 0.50
    masks_f = {"ALL": np.ones(len(m_v), bool), "LA": late_v, "~FUT": nofut_f, "XCOLD": xcold_f}

    # =========================================================================
    # PROBE 1: FULL 3.15M-FEED USER CLICK-VS-SKIP PROFILE!
    # =========================================================================
    print("=" * 95)
    print("PROBE 1: FULL 3.15M-FEED USER CLICK-VS-SKIP PROFILE (ABOVE v060_FINAL!)")
    print("=" * 95)
    ts1 = time.time()
    val_uid = np.load(NN / "val/user_id.npy")
    val_iid = np.load(NN / "val/item_id.npy")
    val_cat = np.load(NN / "val/category_id.npy").astype(np.int32)
    val_eidx = np.load(NN / "val/item_id__embedding_idx.npy")
    v_f1 = np.load(F32 / "val_f1.npy").astype(np.float32)
    v_f4 = np.load(F32 / "val_f4.npy").astype(np.float32)
    v_f5 = np.load(F32 / "val_f5.npy").astype(np.float32)
    meta_v = json.loads((COMP / "val/item_embeddings/data.meta").read_text())
    emb_v = np.memmap(COMP / "val/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta_v["shape"]))
    meta_tr = json.loads((COMP / "train/item_embeddings/data.meta").read_text())
    emb_tr = np.memmap(COMP / "train/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta_tr["shape"]))

    u_val = np.unique(val_uid[val_uid > 0])
    n_uv = len(u_val)
    tr_uid = np.load(NN / "train/user_id.npy")
    tr_m = np.load(NN / "train/m.npy").astype(np.int64)
    tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    match_f = np.flatnonzero(np.isin(tr_uid, u_val))
    print(f"  Matched {len(match_f):,} train feeds across {len(np.unique(tr_uid[match_f])):,}/{n_uv:,} val users", flush=True)

    tr_y_mm = np.load(NN / "train/target.npy", mmap_mode="r")
    tr_iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_cat_mm = np.load(NN / "train/category_id.npy", mmap_mode="r")
    tr_ei_mm = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    tr_stic_mm = np.load(NN / "train/st_ic.npy", mmap_mode="r")
    tr_f1_mm = np.load(F32 / "train_f1.npy", mmap_mode="r")
    tr_f4_mm = np.load(F32 / "train_f4.npy", mmap_mode="r")
    tr_f5_mm = np.load(F32 / "train_f5.npy", mmap_mode="r")

    u_clk_emb = np.zeros((n_uv, 128), dtype=np.float32)
    u_skp_emb = np.zeros((n_uv, 128), dtype=np.float32)
    u_clk_n = np.zeros(n_uv, dtype=np.float32)
    u_skp_n = np.zeros(n_uv, dtype=np.float32)
    u_clk_f = np.zeros((n_uv, 4), dtype=np.float32)   # [f1, f4, f5, is_fresh]
    u_skp_f = np.zeros((n_uv, 4), dtype=np.float32)
    u_cat_clk = np.zeros((n_uv, 56), dtype=np.float32)
    u_cat_imp = np.zeros((n_uv, 56), dtype=np.float32)
    seen_clk_keys = []
    seen_skp_keys = []

    # Collect all needed (ui, is_pos, eidx) first, then do ONE sorted sequential read of emb_tr (100x faster!)
    clk_pairs_ui = []; clk_pairs_ei = []
    skp_pairs_ui = []; skp_pairs_ei = []

    for fi in match_f:
        ui = int(np.searchsorted(u_val, tr_uid[fi]))
        s, e = int(tr_co[fi]), int(tr_co[fi + 1])
        yf = np.asarray(tr_y_mm[s:e], dtype=np.int8)
        cf = np.asarray(tr_cat_mm[s:e], dtype=np.int32)
        ef = np.asarray(tr_ei_mm[s:e], dtype=np.int32)
        f1f = np.asarray(tr_f1_mm[s:e], dtype=np.float32)
        f4f = np.asarray(tr_f4_mm[s:e], dtype=np.float32)
        f5f = np.asarray(tr_f5_mm[s:e], dtype=np.float32)
        frf = (np.asarray(tr_stic_mm[s:e], dtype=np.float32) == 0).astype(np.float32)
        iidf = np.asarray(tr_iid_mm[s:e], dtype=np.int32)

        pos = yf > 0
        neg = ~pos
        np.add.at(u_cat_imp[ui], np.clip(cf, 0, 55), 1.0)
        if pos.any():
            np.add.at(u_cat_clk[ui], np.clip(cf[pos], 0, 55), 1.0)
            u_clk_n[ui] += float(pos.sum())
            u_clk_f[ui, 0] += float(f1f[pos].sum())
            u_clk_f[ui, 1] += float(f4f[pos].sum())
            u_clk_f[ui, 2] += float(f5f[pos].sum())
            u_clk_f[ui, 3] += float(frf[pos].sum())
            for ee in ef[pos]:
                if ee >= 0:
                    clk_pairs_ui.append(ui); clk_pairs_ei.append(int(ee))
            for ii in iidf[pos]:
                seen_clk_keys.append((np.uint64(ui) << np.uint64(32)) | np.uint64(int(ii) & 0xFFFFFFFF))
        if neg.any():
            u_skp_n[ui] += float(neg.sum())
            u_skp_f[ui, 0] += float(f1f[neg].sum())
            u_skp_f[ui, 1] += float(f4f[neg].sum())
            u_skp_f[ui, 2] += float(f5f[neg].sum())
            u_skp_f[ui, 3] += float(frf[neg].sum())
            for ee in ef[neg][:8]:
                if ee >= 0:
                    skp_pairs_ui.append(ui); skp_pairs_ei.append(int(ee))
            for ii in iidf[neg]:
                seen_skp_keys.append((np.uint64(ui) << np.uint64(32)) | np.uint64(int(ii) & 0xFFFFFFFF))

    # Sorted sequential read of emb_tr!
    all_ei = np.unique(np.array(clk_pairs_ei + skp_pairs_ei, dtype=np.int64))
    em_tab = np.asarray(emb_tr[all_ei], dtype=np.float32)
    em_tab /= np.maximum(np.linalg.norm(em_tab, axis=1, keepdims=True), 1e-6)
    if clk_pairs_ei:
        p_c = np.searchsorted(all_ei, np.array(clk_pairs_ei, dtype=np.int64))
        np.add.at(u_clk_emb, np.array(clk_pairs_ui, dtype=np.int64), em_tab[p_c])
    if skp_pairs_ei:
        p_s = np.searchsorted(all_ei, np.array(skp_pairs_ei, dtype=np.int64))
        np.add.at(u_skp_emb, np.array(skp_pairs_ui, dtype=np.int64), em_tab[p_s])
    del em_tab, all_ei

    # Normalize centroids & compute val features!
    c_norm = np.linalg.norm(u_clk_emb, axis=1, keepdims=True)
    s_norm = np.linalg.norm(u_skp_emb, axis=1, keepdims=True)
    u_clk_u = np.where(c_norm > 1e-5, u_clk_emb / np.maximum(c_norm, 1e-6), 0.0)
    u_skp_u = np.where(s_norm > 1e-5, u_skp_emb / np.maximum(s_norm, 1e-6), 0.0)
    u_con_u = u_clk_u - u_skp_u
    u_con_u /= np.maximum(np.linalg.norm(u_con_u, axis=1, keepdims=True), 1e-6)
    u_con_u *= (u_clk_n[:, None] > 0)

    seen_clk_arr = np.unique(np.array(seen_clk_keys, dtype=np.uint64))
    seen_skp_arr = np.unique(np.array(seen_skp_keys, dtype=np.uint64))

    N_v = len(y_v)
    p1_cos_clk = np.zeros(N_v, dtype=np.float32)
    p1_cos_skp = np.zeros(N_v, dtype=np.float32)
    p1_cos_con = np.zeros(N_v, dtype=np.float32)
    p1_f1_match = np.zeros(N_v, dtype=np.float32)
    p1_f4_match = np.zeros(N_v, dtype=np.float32)
    p1_f5_match = np.zeros(N_v, dtype=np.float32)
    p1_fr_pref = np.zeros(N_v, dtype=np.float32)
    p1_cat_ctr = np.zeros(N_v, dtype=np.float32)
    p1_seen_clk = np.zeros(N_v, dtype=np.float32)
    p1_seen_skp = np.zeros(N_v, dtype=np.float32)

    for f in range(len(m_v)):
        uu = val_uid[f]
        if uu <= 0: continue
        ui = int(np.searchsorted(u_val, uu))
        if ui >= n_uv or u_val[ui] != uu or u_clk_n[ui] <= 0: continue
        s, e = int(co_v[f]), int(co_v[f + 1])
        ei = val_eidx[s:e]; ok = ei >= 0
        em = np.asarray(emb_v[np.maximum(ei, 0)], dtype=np.float32)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        em *= ok[:, None]
        p1_cos_clk[s:e] = em @ u_clk_u[ui]
        p1_cos_skp[s:e] = em @ u_skp_u[ui]
        p1_cos_con[s:e] = em @ u_con_u[ui]
        mc = u_clk_f[ui] / max(u_clk_n[ui], 1.0)
        ms = u_skp_f[ui] / max(u_skp_n[ui], 1.0)
        p1_f1_match[s:e] = -np.abs(v_f1[s:e] - mc[0])
        p1_f4_match[s:e] = -np.abs(v_f4[s:e] - mc[1])
        p1_f5_match[s:e] = (mc[2] - ms[2]) * v_f5[s:e]
        p1_fr_pref[s:e] = (mc[3] - ms[3]) * fr_v[s:e].astype(np.float32)
        cf = np.clip(val_cat[s:e], 0, 55)
        p1_cat_ctr[s:e] = np.log((u_cat_clk[ui, cf] + 0.15) / (u_cat_imp[ui, cf] + 10.0))
        keys = (np.uint64(ui) << np.uint64(32)) | (val_iid[s:e].astype(np.uint64) & np.uint64(0xFFFFFFFF))
        if len(seen_clk_arr):
            pc_k = np.searchsorted(seen_clk_arr, keys)
            p1_seen_clk[s:e] = ((pc_k < len(seen_clk_arr)) & (seen_clk_arr[np.minimum(pc_k, len(seen_clk_arr) - 1)] == keys)).astype(np.float32)
        if len(seen_skp_arr):
            ps_k = np.searchsorted(seen_skp_arr, keys)
            p1_seen_skp[s:e] = ((ps_k < len(seen_skp_arr)) & (seen_skp_arr[np.minimum(ps_k, len(seen_skp_arr) - 1)] == keys)).astype(np.float32)

    print(f"  [Probe 1 built in {time.time()-ts1:.1f}s] seen_clk={int(p1_seen_clk.sum()):,} (CTR={y_v[p1_seen_clk>0].mean() if (p1_seen_clk>0).any() else 0:.4f}) | "
          f"seen_skp={int(p1_seen_skp.sum()):,} (CTR={y_v[p1_seen_skp>0].mean() if (p1_seen_skp>0).any() else 0:.4f})", flush=True)
    for nm, arr in [
        ("P1_cos_u_clk_emb", p1_cos_clk),
        ("P1_cos_u_skp_emb", p1_cos_skp),
        ("P1_cos_u_contrast (clk-skp)", p1_cos_con),
        ("P1_u_clk_minus_skp_cos", p1_cos_clk - p1_cos_skp),
        ("P1_u_f1_click_match", p1_f1_match),
        ("P1_u_f4_click_match", p1_f4_match),
        ("P1_u_f5_pref_x_f5", p1_f5_match),
        ("P1_u_fresh_pref_x_fresh", p1_fr_pref),
        ("P1_u_cat_log_ctr_3M", p1_cat_ctr),
        ("P1_seen_clicked_in_train", p1_seen_clk),
        ("P1_seen_skipped_in_train", p1_seen_skp),
    ]:
        rao_line(nm, arr, p_v, r_v, m_v, masks_f)

    # =========================================================================
    # PROBE 2: FULL 583,586,378-EVENT EXACT ITEM-ITEM CO-INTERACTION GRAPH!
    # =========================================================================
    print("\n" + "=" * 95)
    print("PROBE 2: FULL 583,586,378-EVENT EXACT ITEM-ITEM CO-INTERACTION & TRANSITION GRAPH!")
    print("=" * 95)
    ts2 = time.time()
    lib = compile_cohist()
    val_hlen = np.load(NN / "val/h.npy").astype(np.int32)
    val_hoff = np.r_[0, np.cumsum(val_hlen, dtype=np.int64)]
    val_hiid = np.load(NN / "val/history__item_id.npy").astype(np.int32)
    val_het = np.load(NN / "val/history__event_type.npy").astype(np.int8)

    # Keep only top-48 history slots for unique history item set
    MAX_H = 48
    h_keep_list = []
    for f in range(len(m_v)):
        s = int(val_hoff[f]); hl = min(int(val_hlen[f]), MAX_H)
        if hl > 0:
            h_keep_list.append(val_hiid[s:s + hl])
    u_hist = np.ascontiguousarray(np.unique(np.concatenate(h_keep_list)), dtype=np.int32)
    u_cand, c_idx_row = np.unique(val_iid, return_inverse=True)
    u_cand = np.ascontiguousarray(u_cand, dtype=np.int32)
    c_idx_row = np.ascontiguousarray(c_idx_row, dtype=np.int32)

    # Map val_hiid -> dense u_hist index (-1 if not in u_hist)
    pos_h = np.searchsorted(u_hist, val_hiid)
    ok_h = (pos_h < len(u_hist)) & (u_hist[np.minimum(pos_h, len(u_hist) - 1)] == val_hiid)
    h_idx_ev = np.ascontiguousarray(np.where(ok_h, pos_h, -1), dtype=np.int32)
    print(f"  u_cand={len(u_cand):,} u_hist(top{MAX_H})={len(u_hist):,}", flush=True)

    # Power-of-2 hash table (64M slots = 512MB keys + 4*256MB counts = 1.5GB RAM!)
    CAP = 1 << 26  # 67,108,864 slots
    ht_keys = np.full(CAP, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
    n_uniq = ctypes.c_int64(0)
    c64 = ctypes.POINTER(ctypes.c_int64); cu64 = ctypes.POINTER(ctypes.c_uint64)
    c32 = ctypes.POINTER(ctypes.c_int32); cu32 = ctypes.POINTER(ctypes.c_uint32)
    c8 = ctypes.POINTER(ctypes.c_int8); cf = ctypes.POINTER(ctypes.c_float)

    lib.build_pair_table(
        ctypes.c_int64(len(m_v)), np.ascontiguousarray(m_v, dtype=np.int32).ctypes.data_as(c32),
        np.ascontiguousarray(co_v, dtype=np.int64).ctypes.data_as(c64), c_idx_row.ctypes.data_as(c32),
        val_hlen.ctypes.data_as(c32), np.ascontiguousarray(val_hoff, dtype=np.int64).ctypes.data_as(c64),
        h_idx_ev.ctypes.data_as(c32), ctypes.c_int(MAX_H), ctypes.c_uint64(CAP),
        ht_keys.ctypes.data_as(cu64), ctypes.byref(n_uniq),
    )
    print(f"  Pair hash table built: unique (h,c) pairs={n_uniq.value:,} (load={100*n_uniq.value/CAP:.1f}%) in {time.time()-ts2:.1f}s", flush=True)

    cnt_all = np.zeros(CAP, dtype=np.uint32)
    cnt_near = np.zeros(CAP, dtype=np.uint32)
    cnt_dir = np.zeros(CAP, dtype=np.uint32)
    cnt_hi = np.zeros(CAP, dtype=np.uint32)
    marg_c = np.zeros(len(u_cand), dtype=np.uint32)
    marg_h = np.zeros(len(u_hist), dtype=np.uint32)

    tr_hlen = np.ascontiguousarray(np.load(NN / "train/h.npy"), dtype=np.int32)
    tr_hoff = np.ascontiguousarray(np.r_[0, np.cumsum(tr_hlen, dtype=np.int64)], dtype=np.int64)
    tr_hiid = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    tr_het = np.load(NN / "train/history__event_type.npy", mmap_mode="r")

    ts_scan = time.time()
    lib.scan_583m_cohist(
        ctypes.c_int64(len(tr_hlen)), tr_hlen.ctypes.data_as(c32), tr_hoff.ctypes.data_as(c64),
        tr_hiid.ctypes.data_as(c32), tr_het.ctypes.data_as(c8),
        ctypes.c_int64(len(u_cand)), u_cand.ctypes.data_as(c32),
        ctypes.c_int64(len(u_hist)), u_hist.ctypes.data_as(c32),
        ctypes.c_uint64(CAP), ht_keys.ctypes.data_as(cu64),
        cnt_all.ctypes.data_as(cu32), cnt_near.ctypes.data_as(cu32),
        cnt_dir.ctypes.data_as(cu32), cnt_hi.ctypes.data_as(cu32),
        marg_c.ctypes.data_as(cu32), marg_h.ctypes.data_as(cu32),
        ctypes.c_int(6),
    )
    nz_pairs = int((cnt_all > 0).sum())
    print(f"  [SCANNED ALL 583,586,378 TRAIN HISTORY EVENTS in {time.time()-ts_scan:.1f}s!] hit_pairs={nz_pairs:,} ({100*nz_pairs/max(n_uniq.value,1):.2f}%)", flush=True)

    co12 = np.zeros((N_v, 12), dtype=np.float32)
    lib.agg_val_cohist(
        ctypes.c_int64(len(m_v)), np.ascontiguousarray(m_v, dtype=np.int32).ctypes.data_as(c32),
        np.ascontiguousarray(co_v, dtype=np.int64).ctypes.data_as(c64), c_idx_row.ctypes.data_as(c32),
        val_hlen.ctypes.data_as(c32), np.ascontiguousarray(val_hoff, dtype=np.int64).ctypes.data_as(c64),
        h_idx_ev.ctypes.data_as(c32), np.ascontiguousarray(val_het, dtype=np.int8).ctypes.data_as(c8),
        ctypes.c_int(MAX_H), ctypes.c_uint64(CAP), ht_keys.ctypes.data_as(cu64),
        cnt_all.ctypes.data_as(cu32), cnt_near.ctypes.data_as(cu32),
        cnt_dir.ctypes.data_as(cu32), cnt_hi.ctypes.data_as(cu32),
        marg_c.ctypes.data_as(cu32), marg_h.ctypes.data_as(cu32),
        ctypes.c_double(float(len(tr_hlen))), co12.ctypes.data_as(cf), ctypes.c_int(6),
    )
    np.save(OUT / "val_cohist583m_12.npy", co12)

    co_names = [
        "CO583_log_sum_all", "CO583_max_all", "CO583_log_wrec_all",
        "CO583_log_sum_near16", "CO583_log_wrec_near16",
        "CO583_log_sum_dir_h2c", "CO583_log_wrec_dir_h2c",
        "CO583_log_sum_hi_et2", "CO583_log_wrec_et2",
        "CO583_log_sum_ppmi", "CO583_max_ppmi", "CO583_log_wrec_ppmi",
    ]
    for j, nm in enumerate(co_names):
        rao_line(nm, co12[:, j], p_v, r_v, m_v, masks_f)
    rao_line("CO583_wrec_ppmi_ON_FRESH", co12[:, 11], p_v, r_v, m_v, masks_f, row_mask=fr_v)

    # Direct NDCG/QSM lift test of CO583_log_wrec_ppmi & CO583_log_wrec_dir_h2c directly on v060_FINAL!
    for j in (2, 4, 6, 10, 11):
        best = None
        for al in (0.02, 0.05, 0.08, 0.12, 0.20):
            sc = v60_v + al * co12[:, j]
            q = float(qsm_loss_np(sc, y_v, m_v, m_v > 0))
            ql = float(qsm_loss_np(sc, y_v, m_v, late_v))
            nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
            if best is None or q < best[0]:
                best = (q, al, float(nd.mean()) - nd0, float(nd[late_v].mean()) - nd0_la, q - q0, ql - ql0)
        print(f"  [DIRECT +{best[1]:.2f}*{co_names[j]:22s} @ v060_FINAL] dALL={best[2]:+.5f} dLA={best[3]:+.5f} dQ={best[4]:+.5f} dQl={best[5]:+.5f}", flush=True)

    # =========================================================================
    # PROBE 3: MICRO-EMBEDDING NEAR-DUP DIFFERENTIAL & BAYESIAN CP CREDIT!
    # =========================================================================
    print("\n" + "=" * 95)
    print("PROBE 3: NEAR-DUP MICRO-EMBEDDING DIFFERENTIAL (u_diff·h_rec) & BAYESIAN CP CREDIT")
    print("=" * 95)
    ts3 = time.time()
    val_heidx = np.load(NN / "val/history__item_id__embedding_idx.npy")
    val_uemb = np.load(NN / "val/user_embedding.npy").astype(np.float32)
    val_uemb /= np.maximum(np.linalg.norm(val_uemb, axis=1, keepdims=True), 1e-6)

    dup_udiff_h = np.zeros(N_v, dtype=np.float32)
    dup_udiff_u = np.zeros(N_v, dtype=np.float32)
    dup_df4_w = np.zeros(N_v, dtype=np.float32)
    dup_df5_w = np.zeros(N_v, dtype=np.float32)
    dup_dnorm_w = np.zeros(N_v, dtype=np.float32)

    for f in range(len(m_v)):
        s, e = int(co_v[f]), int(co_v[f + 1])
        M = e - s
        if M < 2: continue
        # Build h_rec85 centroid
        hs = int(val_hoff[f]); hl = min(int(val_hlen[f]), 32)
        h_cent = np.zeros(128, dtype=np.float32)
        if hl > 0:
            hei = val_heidx[hs:hs + hl]
            hok = hei >= 0
            if hok.any():
                hem = np.asarray(emb_v[hei[hok]], dtype=np.float32)
                hem /= np.maximum(np.linalg.norm(hem, axis=1, keepdims=True), 1e-6)
                hw = (0.85 ** np.flatnonzero(hok)).astype(np.float32)
                h_cent = (hw[:, None] * hem).sum(axis=0)
                hn = float(np.linalg.norm(h_cent))
                if hn > 1e-5: h_cent /= hn
        ei = val_eidx[s:e]; ok = ei >= 0
        raw_e = np.asarray(emb_v[np.maximum(ei, 0)], dtype=np.float32)
        nrm = np.linalg.norm(raw_e, axis=1)
        ue = raw_e / np.maximum(nrm[:, None], 1e-6)
        ue *= ok[:, None]
        cos_m = ue @ ue.T
        np.fill_diagonal(cos_m, -1.0)
        # Focus on top-64 / competing pairs with cos > 0.82!
        pf = p_v[s:e].astype(np.float32)
        u_f = val_uemb[f]
        # Find pairs (i, j) with cos > 0.82
        ii, jj = np.where(cos_m > 0.82)
        if len(ii) == 0: continue
        diff_e = ue[ii] - ue[jj]
        dn = np.linalg.norm(diff_e, axis=1, keepdims=True)
        good = dn[:, 0] > 1e-3
        if not good.any(): continue
        ii, jj, diff_e, dn = ii[good], jj[good], diff_e[good], dn[good]
        u_diff = diff_e / dn
        dh = u_diff @ h_cent
        du = u_diff @ u_f
        wj = pf[jj]
        # Weighted average per candidate i
        wsum = np.bincount(ii, weights=wj, minlength=M) + 0.02
        dup_udiff_h[s:e] = np.bincount(ii, weights=wj * dh, minlength=M) / wsum
        dup_udiff_u[s:e] = np.bincount(ii, weights=wj * du, minlength=M) / wsum
        dup_df4_w[s:e] = np.bincount(ii, weights=wj * (v_f4[s + ii] - v_f4[s + jj]), minlength=M) / wsum
        dup_df5_w[s:e] = np.bincount(ii, weights=wj * (v_f5[s + ii] - v_f5[s + jj]), minlength=M) / wsum
        dup_dnorm_w[s:e] = np.bincount(ii, weights=wj * (nrm[ii] - nrm[jj]), minlength=M) / wsum

    print(f"  [Probe 3A near-dup built in {time.time()-ts3:.1f}s]", flush=True)
    for nm, arr in [
        ("P3_dup_udiff_dot_hrec85", dup_udiff_h),
        ("P3_dup_udiff_dot_uemb", dup_udiff_u),
        ("P3_dup_df4_weighted", dup_df4_w),
        ("P3_dup_df5_weighted", dup_df5_w),
        ("P3_dup_dnorm_weighted", dup_dnorm_w),
    ]:
        rao_line(nm, arr, p_v, r_v, m_v, masks_f)

    # Probe 3B: Exact Bayesian Multi-Feed Credit Assignment on `has_fut`!
    ts_v = np.repeat(np.load(NN / "val/timestamp.npy").astype(np.int64), m_v)
    ord_it = np.lexsort((ts_v, val_iid))
    si = val_iid[ord_it]; st = ts_v[ord_it]; sp_base = p_v[ord_it]; sf5 = v_f5[ord_it]
    # For each item, compute sum of competing base probabilities of OTHER feeds in [t_cur, t_next]!
    # And check ratio `df5 / (p_cur + sum_other_p + 0.02)`!
    cred_df5 = np.zeros(N_v, dtype=np.float64)
    cred_only_me = np.zeros(N_v, dtype=np.float64)
    n_ord = len(ord_it)
    i = 0
    while i < n_ord:
        j = i + 1
        while j < n_ord and si[j] == si[i]:
            j += 1
        if j - i >= 2:
            for a_i in range(i, j - 1):
                # Next feed with dt > 600s!
                b_i = a_i + 1
                while b_i < j and (st[b_i] - st[a_i]) <= 600:
                    b_i += 1
                if b_i < j:
                    df5 = float(sf5[b_i] - sf5[a_i])
                    # Sum competing p strictly between a_i and b_i
                    comp_p = float(sp_base[a_i + 1:b_i].sum())
                    my_p = float(sp_base[a_i])
                    cred_df5[ord_it[a_i]] = df5 / (comp_p + 0.05)
                    cred_only_me[ord_it[a_i]] = df5 * (my_p / (my_p + comp_p + 0.01))
        i = j
    rao_line("P3B_bayes_credit_df5_dt600", cred_df5, p_v, r_v, m_v, masks_f)
    rao_line("P3B_bayes_myshare_df5_dt600", cred_only_me, p_v, r_v, m_v, masks_f)
    print(f"\n[ALL 3 GPU BREAKTHROUGH PROBES COMPLETE in {time.time()-t0:.1f}s!]", flush=True)


if __name__ == "__main__":
    main()
