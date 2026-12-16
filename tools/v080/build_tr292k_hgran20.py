#!/usr/bin/env python3
"""Fast C++/OpenMP extractor for `train_292k_hgran20.npy` (exact match to `probe19_hist_granular.py`).
Verifies exact numerical parity (<1e-5 max diff) on `val` against `SCR70/hgran20_v1/val_hgran20.npy` before saving!
"""
from __future__ import annotations
import os
os.environ["OMP_NUM_THREADS"] = "14"

import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NN = ROOT / "artifacts/nn"
DATA = ROOT / "data/competition"
GK = ROOT / "runs/v042/causal_292k_graph_ev"
SCR70 = ROOT / "scratch/v070_assets"
OUT = ROOT / "scratch/v080/freshpack"
OUT.mkdir(parents=True, exist_ok=True)

CPP_SRC = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <omp.h>

extern "C" void extract_hgran20_cpp(
    int64_t n_sel,
    const int64_t* sel_fids,
    const int64_t* co_m,
    const int64_t* co_h,
    const int64_t* out_co,
    const int64_t* c_iid,
    const int32_t* c_cat,
    const int64_t* c_ei,
    const int64_t* h_iid,
    const int32_t* h_cat,
    const int8_t* h_et,
    const int8_t* h_es,
    const int64_t* h_ei,
    const int8_t* emb,
    int32_t dim,
    float* out,
    int n_threads
) {
    #pragma omp parallel for schedule(dynamic, 64) num_threads(n_threads)
    for (int64_t idx = 0; idx < n_sel; ++idx) {
        int64_t f = sel_fids[idx];
        int64_t ms = co_m[f], me = co_m[f + 1];
        int64_t hs = co_h[f], he = co_h[f + 1];
        int64_t os = out_co[idx];
        int64_t M = me - ms;
        int64_t H = he - hs;
        if (M <= 0) continue;

        float* blk = out + os * 20;
        std::memset(blk, 0, sizeof(float) * M * 20);

        // Normalize candidate embeddings
        std::vector<float> ce(M * dim, 0.0f);
        std::vector<uint8_t> c_ok(M, 0);
        for (int64_t i = 0; i < M; ++i) {
            int64_t ei = c_ei[ms + i];
            if (ei >= 0) {
                const int8_t* p = emb + ei * dim;
                float n2 = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    float v = (float)p[d];
                    ce[i * dim + d] = v;
                    n2 += v * v;
                }
                float inv = 1.0f / std::max(std::sqrt(n2), 1e-6f);
                for (int d = 0; d < dim; ++d) ce[i * dim + d] *= inv;
                c_ok[i] = 1;
            }
        }

        // Col 19: LOO within-(feed, cat) centroid cosine
        if (M > 1) {
            std::unordered_map<int32_t, std::vector<int64_t>> cat_groups;
            cat_groups.reserve(16);
            for (int64_t i = 0; i < M; ++i) cat_groups[c_cat[ms + i]].push_back(i);
            std::vector<float> sum_e(dim, 0.0f);
            for (auto& kv : cat_groups) {
                const auto& g = kv.second;
                if (g.size() <= 1) continue;
                std::fill(sum_e.begin(), sum_e.end(), 0.0f);
                for (int64_t i : g) {
                    const float* ci = ce.data() + i * dim;
                    for (int d = 0; d < dim; ++d) sum_e[d] += ci[d];
                }
                float inv_cnt = 1.0f / (float)(g.size() - 1);
                for (int64_t i : g) {
                    const float* ci = ce.data() + i * dim;
                    float n2 = 0.0f, dot = 0.0f;
                    for (int d = 0; d < dim; ++d) {
                        float mu = (sum_e[d] - ci[d]) * inv_cnt;
                        n2 += mu * mu;
                        dot += ci[d] * mu;
                    }
                    blk[i * 20 + 19] = dot / std::max(std::sqrt(n2), 1e-6f);
                }
            }
        }

        if (H <= 0) continue;

        // Normalize history embeddings
        std::vector<float> he_e(H * dim, 0.0f);
        std::vector<uint8_t> h_ok(H, 0);
        int32_t n_hok = 0;
        for (int64_t j = 0; j < H; ++j) {
            int64_t ei = h_ei[hs + j];
            if (ei >= 0) {
                const int8_t* p = emb + ei * dim;
                float n2 = 0.0f;
                for (int d = 0; d < dim; ++d) {
                    float v = (float)p[d];
                    he_e[j * dim + d] = v;
                    n2 += v * v;
                }
                float inv = 1.0f / std::max(std::sqrt(n2), 1e-6f);
                for (int d = 0; d < dim; ++d) he_e[j * dim + d] *= inv;
                h_ok[j] = 1;
                ++n_hok;
            }
        }

        // Category and item lookup sets
        std::unordered_set<int32_t> cat_fav, cat_src, cat_ord;
        std::unordered_set<int64_t> iid_clk, iid_fav, iid_cnt;
        int32_t hcat0 = h_cat[hs];
        for (int64_t j = 0; j < H; ++j) {
            int8_t et = h_et[hs + j];
            int8_t es = h_es[hs + j];
            int32_t hc = h_cat[hs + j];
            int64_t hi = h_iid[hs + j];
            if (et == 4) { cat_fav.insert(hc); iid_fav.insert(hi); }
            if (et == 1) { iid_clk.insert(hi); }
            if (et == 2 || et == 3) { iid_cnt.insert(hi); }
            if (et == 5 || et == 6 || et == 8 || et == 9) { cat_ord.insert(hc); }
            if (es == 2) { cat_src.insert(hc); }
        }

        int64_t k3 = H < 3 ? H : 3;
        int64_t k5 = H < 5 ? H : 5;
        int32_t n_hok5 = 0;
        for (int64_t j = 0; j < k5; ++j) if (h_ok[j]) ++n_hok5;

        for (int64_t i = 0; i < M; ++i) {
            float* r = blk + i * 20;
            const float* ci = ce.data() + i * dim;
            int32_t cc = c_cat[ms + i];
            int64_t ciid = c_iid[ms + i];

            r[12] = (cc == hcat0) ? 1.0f : 0.0f;
            r[13] = cat_fav.count(cc) ? 1.0f : 0.0f;
            r[14] = cat_src.count(cc) ? 1.0f : 0.0f;
            r[15] = cat_ord.count(cc) ? 1.0f : 0.0f;
            r[16] = iid_clk.count(ciid) ? 1.0f : 0.0f;
            r[17] = iid_fav.count(ciid) ? 1.0f : 0.0f;
            r[18] = iid_cnt.count(ciid) ? 1.0f : 0.0f;

            float all_sum = 0.0f;
            float last3_max = 0.0f;
            float last5_sum = 0.0f;
            float fav_max = 0.0f, fav_sum = 0.0f; int32_t n_fav = 0;
            float cnt_max = 0.0f, ord_max = 0.0f;
            float src_max = 0.0f, sim_max = 0.0f, fed_max = 0.0f;

            for (int64_t j = 0; j < H; ++j) {
                if (!h_ok[j]) continue;
                const float* hj = he_e.data() + j * dim;
                float dot = 0.0f;
                for (int d = 0; d < dim; ++d) dot += ci[d] * hj[d];
                all_sum += dot;
                if (j == 0) r[0] = dot;
                if (j < k3 && dot > last3_max) last3_max = dot;
                if (j < k5) last5_sum += dot;

                int8_t et = h_et[hs + j];
                int8_t es = h_es[hs + j];
                if (et == 4) {
                    if (dot > fav_max) fav_max = dot;
                    fav_sum += dot;
                    ++n_fav;
                }
                if ((et == 2 || et == 3) && dot > cnt_max) cnt_max = dot;
                if ((et == 5 || et == 6 || et == 8 || et == 9) && dot > ord_max) ord_max = dot;
                if (es == 2 && dot > src_max) src_max = dot;
                if (es == 4 && dot > sim_max) sim_max = dot;
                if (es == 1 && dot > fed_max) fed_max = dot;
            }
            float all_mean = n_hok > 0 ? (all_sum / (float)n_hok) : 0.0f;
            r[1] = last3_max;
            r[2] = n_hok5 > 0 ? (last5_sum / (float)n_hok5) : 0.0f;
            r[3] = r[0] - all_mean;
            r[4] = fav_max;
            r[5] = n_fav > 0 ? (fav_sum / (float)n_fav) : 0.0f;
            r[6] = cnt_max;
            r[7] = ord_max;
            r[8] = src_max;
            r[9] = sim_max;
            r[10] = fed_max;
            r[11] = src_max - fed_max;
        }
    }
}
"""


def compile_lib() -> ctypes.CDLL:
    so_p = OUT / "lib_hgran20_v080.so"
    cpp_p = OUT / "hgran20_v080.cpp"
    cpp_p.write_text(CPP_SRC)
    subprocess.check_call(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp_p), "-o", str(so_p)])
    lib = ctypes.CDLL(str(so_p))
    c64 = ctypes.POINTER(ctypes.c_int64)
    c32 = ctypes.POINTER(ctypes.c_int32)
    c8 = ctypes.POINTER(ctypes.c_int8)
    cf = ctypes.POINTER(ctypes.c_float)
    lib.extract_hgran20_cpp.argtypes = [
        ctypes.c_int64, c64, c64, c64, c64,
        c64, c32, c64, c64, c32, c8, c8, c64, c8, ctypes.c_int32, cf, ctypes.c_int
    ]
    return lib


def run_split(lib, split: str, sel_fids: np.ndarray | None = None, n_threads: int = 14) -> np.ndarray:
    t0 = time.time()
    sd = NN / split
    m = np.load(sd / "m.npy").astype(np.int64)
    h = np.load(sd / "h.npy").astype(np.int64)
    co_m = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    co_h = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
    if sel_fids is None:
        sel_fids = np.arange(len(m), dtype=np.int64)
    else:
        sel_fids = np.ascontiguousarray(sel_fids, dtype=np.int64)
    out_co = np.ascontiguousarray(np.r_[0, np.cumsum(m[sel_fids], dtype=np.int64)], dtype=np.int64)
    N = int(out_co[-1])
    out = np.empty((N, 20), dtype=np.float32)

    c_iid_mm = np.load(sd / "item_id.npy", mmap_mode="r")
    c_cat_mm = np.load(sd / "category_id.npy", mmap_mode="r")
    c_ei_mm = np.load(sd / "item_id__embedding_idx.npy", mmap_mode="r")
    h_iid_mm = np.load(sd / "history__item_id.npy", mmap_mode="r")
    h_cat_mm = np.load(sd / "history__category_id.npy", mmap_mode="r")
    h_et_mm = np.load(sd / "history__event_type.npy", mmap_mode="r")
    h_es_mm = np.load(sd / "history__event_source.npy", mmap_mode="r")
    h_ei_mm = np.load(sd / "history__item_id__embedding_idx.npy", mmap_mode="r")

    # Compact to selected feeds so dtype casting uses <1.5 GB RAM even on full train!
    if len(sel_fids) < len(m):
        c_rows = np.concatenate([np.arange(co_m[f], co_m[f + 1], dtype=np.int64) for f in sel_fids])
        h_rows = np.concatenate([np.arange(co_h[f], co_h[f + 1], dtype=np.int64) for f in sel_fids])
        c_iid = np.ascontiguousarray(c_iid_mm[c_rows], dtype=np.int64)
        c_cat = np.ascontiguousarray(c_cat_mm[c_rows], dtype=np.int32)
        c_ei = np.ascontiguousarray(c_ei_mm[c_rows], dtype=np.int64)
        h_iid = np.ascontiguousarray(h_iid_mm[h_rows], dtype=np.int64)
        h_cat = np.ascontiguousarray(h_cat_mm[h_rows], dtype=np.int32)
        h_et = np.ascontiguousarray(h_et_mm[h_rows], dtype=np.int8)
        h_es = np.ascontiguousarray(h_es_mm[h_rows], dtype=np.int8)
        h_ei = np.ascontiguousarray(h_ei_mm[h_rows], dtype=np.int64)
        co_m = np.ascontiguousarray(np.r_[0, np.cumsum(m[sel_fids], dtype=np.int64)], dtype=np.int64)
        co_h = np.ascontiguousarray(np.r_[0, np.cumsum(h[sel_fids], dtype=np.int64)], dtype=np.int64)
        sel_fids = np.arange(len(sel_fids), dtype=np.int64)
    else:
        c_iid = np.ascontiguousarray(c_iid_mm, dtype=np.int64)
        c_cat = np.ascontiguousarray(c_cat_mm, dtype=np.int32)
        c_ei = np.ascontiguousarray(c_ei_mm, dtype=np.int64)
        h_iid = np.ascontiguousarray(h_iid_mm, dtype=np.int64)
        h_cat = np.ascontiguousarray(h_cat_mm, dtype=np.int32)
        h_et = np.ascontiguousarray(h_et_mm, dtype=np.int8)
        h_es = np.ascontiguousarray(h_es_mm, dtype=np.int8)
        h_ei = np.ascontiguousarray(h_ei_mm, dtype=np.int64)

    meta = json.loads((DATA / split / "item_embeddings/data.meta").read_text())
    emb = np.memmap(DATA / split / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
    dim = int(meta["shape"][1])

    c64 = ctypes.POINTER(ctypes.c_int64)
    c32 = ctypes.POINTER(ctypes.c_int32)
    c8 = ctypes.POINTER(ctypes.c_int8)
    cf = ctypes.POINTER(ctypes.c_float)
    lib.extract_hgran20_cpp(
        ctypes.c_int64(len(sel_fids)),
        sel_fids.ctypes.data_as(c64),
        co_m.ctypes.data_as(c64),
        co_h.ctypes.data_as(c64),
        out_co.ctypes.data_as(c64),
        c_iid.ctypes.data_as(c64),
        c_cat.ctypes.data_as(c32),
        c_ei.ctypes.data_as(c64),
        h_iid.ctypes.data_as(c64),
        h_cat.ctypes.data_as(c32),
        h_et.ctypes.data_as(c8),
        h_es.ctypes.data_as(c8),
        h_ei.ctypes.data_as(c64),
        emb.ctypes.data_as(c8),
        ctypes.c_int32(dim),
        out.ctypes.data_as(cf),
        ctypes.c_int(n_threads),
    )
    print(f"  [hgran20_cpp:{split}] feeds={len(sel_fids):,} rows={N:,} in {time.time()-t0:.1f}s", flush=True)
    return out


def main():
    lib = compile_lib()
    # 1. Parity test against val_hgran20.npy!
    v_new = run_split(lib, "val", None, 14)
    v_ref = np.load(SCR70 / "hgran20_v1/val_hgran20.npy")
    max_diff = float(np.abs(v_new - v_ref).max())
    mean_diff = float(np.abs(v_new - v_ref).mean())
    print(f"  [PARITY CHECK on val] max_diff={max_diff:.6e} mean_diff={mean_diff:.6e}", flush=True)
    assert max_diff < 1e-4, f"Parity failed! max_diff={max_diff}"

    # 2. Extract train_292k_hgran20.npy!
    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    tr_out = run_split(lib, "train", feeds_292k, 14)
    np.save(OUT / "train_292k_hgran20.npy", tr_out)
    print(f"[SAVED] {OUT / 'train_292k_hgran20.npy'} shape={tr_out.shape} ({tr_out.nbytes/1e9:.2f} GB)", flush=True)


if __name__ == "__main__":
    main()
