#!/usr/bin/env python3
"""v080 Phase A: Build `v080_FreshPack` — Brand-New Zero-Leak Discovered Signal Packs!

Outputs to `scratch/v080/freshpack/`:
  1. `emb_drift14` (`val_emb_drift14.npy`, `test_emb_drift14.npy`, `test_emb_drift14_freshest.npy`):
       - Scans ALL train candidates + train histories (81.5M train emb table!) for maximum prior coverage.
       - Computes 14 rich drift features incl. `dot(hrec, de)`, `max_h32 cos(h_k, e_cur) - max_h32 cos(h_k, e_prev)`,
         `samecat_h_dcos`, `drift_L2`, `dnorm`, and within-feed z-scores.
       - Audits exact Rao QSM z-score ABOVE `v060_FINAL` + `val` vs `test` parity!
  2. `hist_taste16` (`train_292k_hist_taste16.npy`, `val_hist_taste16.npy`, `test_hist_taste16.npy`):
       - Strictly disjoint lookup from 2.8M PRODUCTION train feeds (`prand < 0.30` -> 0 overlap w/ `train_292k`, `val`, `test`!):
         item `t_post`, `mean_f5`, Avito prod-ranker `neg_log_relpos`, `top10_rate`, `min_pos_inv`.
       - Computes 16 features identically across `train_292k`, `val`, and `test`: user-history `f5`/`age` taste alignment
         (all, rec16, same-cat), exact `t_post` session recency bound, Avito prod-ranker quality, and granular `(et, es)` cat matches.
  3. Also inventories ALL saved `teacher*.npy` files across `/data/avito_v045` and `gpu_v060` for Phase B KD!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "24"
os.environ["OPENBLAS_NUM_THREADS"] = "24"
os.environ["MKL_NUM_THREADS"] = "24"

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
D42 = Path("/data/avito_v042")
D45 = Path("/data/avito_v045")
D49 = Path("/data/avito_v049_cpu")
SCR60 = ROOT / "scratch/gpu_v060"
SCR70 = ROOT / "scratch/v070_assets"
OUT = ROOT / "scratch/v080/freshpack"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import val_splits


def qsm_grad(score: np.ndarray, y: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    s = score.astype(np.float64)
    mx = np.repeat(np.maximum.reduceat(s, st), m)
    ex = np.exp(s - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st), m)
    pos_f = np.repeat(np.add.reduceat(y.astype(np.float64), st), m)
    return (y.astype(np.float64) / np.maximum(pos_f, 1.0)) - p


def rao_z(feat: np.ndarray, r: np.ndarray, m: np.ndarray, fmask: np.ndarray) -> float:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    f = np.nan_to_num(feat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    g = np.add.reduceat(r * f, st)[fmask]
    sd = float(g.std())
    return float(g.mean() / (sd / np.sqrt(len(g)))) if sd > 1e-12 else 0.0


def fz_np(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    st = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    x64 = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    mu = np.repeat(np.add.reduceat(x64, st) / m, m)
    xc = x64 - mu
    sd = np.repeat(np.sqrt(np.add.reduceat(xc * xc, st) / m) + 1e-6, m)
    return np.clip(xc / sd, -5.0, 5.0).astype(np.float32)


def open_emb(sp: str) -> np.ndarray:
    meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))


CPP_TASTE_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>

extern "C" {

static inline int32_t bsearch_i32(const int32_t* arr, int32_t n, int32_t key) {
    int32_t lo = 0, hi = n - 1;
    while (lo <= hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t v = arr[mid];
        if (v == key) return mid;
        if (v < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

void compute_hist_taste16(
    int32_t F,
    const int64_t* co,          // [F+1]
    const int64_t* ho,          // [F+1]
    const int64_t* feed_ts,     // [F]
    const int32_t* cand_iid,    // [Nc]
    const int8_t* cand_cat,     // [Nc]
    const float* cand_f5,       // [Nc]
    const float* cand_logage,   // [Nc]
    const int32_t* hist_iid,    // [Nh]
    const int8_t* hist_cat,     // [Nh]
    const int8_t* hist_et,      // [Nh]
    const int8_t* hist_es,      // [Nh]
    int32_t U,                  // lookup table size
    const int32_t* u_iid,       // [U] sorted
    const float* u_tpost,       // [U] (NaN if missing)
    const float* u_f5,          // [U] (NaN if missing)
    const float* u_neg_lpos,    // [U]
    const float* u_top10,       // [U]
    const float* u_min_inv,     // [U]
    float* out16,               // [Nc, 16]
    int n_threads
) {
    omp_set_num_threads(n_threads);
    const int64_t Nc = co[F];
    std::memset(out16, 0, static_cast<size_t>(Nc) * 16 * sizeof(float));

    #pragma omp parallel for schedule(dynamic, 256)
    for (int32_t f = 0; f < F; ++f) {
        int64_t ca = co[f], cb = co[f + 1];
        int64_t ha = ho[f], hb = ho[f + 1];
        double fts = static_cast<double>(feed_ts[f]);

        double sum_f5 = 0.0, sum_age = 0.0;
        int cnt_all = 0;
        double sum_f5_r = 0.0, sum_age_r = 0.0;
        int cnt_r = 0;
        double max_tp_r = -1e18;
        int has_tp_r = 0;

        double cat_f5[56] = {0}, cat_age[56] = {0};
        int cat_cnt[56] = {0};
        int et3_c[56] = {0}, et56_c[56] = {0}, et10_c[56] = {0}, es7_c[56] = {0};

        int64_t hlen = hb - ha;
        for (int64_t k = 0; k < hlen; ++k) {
            int64_t j = ha + k;
            int c = static_cast<int>(hist_cat[j]);
            int et = static_cast<int>(hist_et[j]);
            int es = static_cast<int>(hist_es[j]);
            if (c >= 0 && c < 56) {
                if (et == 3) et3_c[c]++;
                if (et == 5 || et == 6) et56_c[c]++;
                if (et == 10) et10_c[c]++;
                if (es == 7) es7_c[c]++;
            }
            int32_t it = hist_iid[j];
            if (it <= 0) continue;
            int32_t idx = bsearch_i32(u_iid, U, it);
            if (idx < 0) continue;
            float f5v = u_f5[idx];
            float tpv = u_tpost[idx];
            if (std::isfinite(f5v) && std::isfinite(tpv)) {
                double age_h = std::max(0.0, (fts - static_cast<double>(tpv)) / 3600.0);
                double lage = std::log1p(age_h);
                sum_f5 += f5v;
                sum_age += lage;
                cnt_all++;
                if (k < 16) {
                    sum_f5_r += f5v;
                    sum_age_r += lage;
                    cnt_r++;
                    if (static_cast<double>(tpv) > max_tp_r) {
                        max_tp_r = static_cast<double>(tpv);
                        has_tp_r = 1;
                    }
                }
                if (c >= 0 && c < 56) {
                    cat_f5[c] += f5v;
                    cat_age[c] += lage;
                    cat_cnt[c]++;
                }
            }
        }

        float mf5 = (cnt_all > 0) ? static_cast<float>(sum_f5 / cnt_all) : -1.0f;
        float mage = (cnt_all > 0) ? static_cast<float>(sum_age / cnt_all) : -1.0f;
        float mf5_r = (cnt_r > 0) ? static_cast<float>(sum_f5_r / cnt_r) : mf5;
        float mage_r = (cnt_r > 0) ? static_cast<float>(sum_age_r / cnt_r) : mage;
        float sess_rec = has_tp_r ? static_cast<float>(std::log1p(std::max(0.0, (fts - max_tp_r) / 3600.0))) : 0.0f;

        for (int64_t r = ca; r < cb; ++r) {
            float* o = out16 + r * 16;
            float cf5 = cand_f5[r];
            float cage = cand_logage[r];
            int cc = static_cast<int>(cand_cat[r]);
            if (cnt_all > 0) {
                o[0] = -std::fabs(cf5 - mf5);
                o[1] = -std::fabs(cf5 - mf5_r);
                o[3] = cf5 - mf5;
                o[4] = -std::fabs(cage - mage);
                o[5] = -std::fabs(cage - mage_r);
                o[7] = cage - mage;
            }
            if (cc >= 0 && cc < 56 && cat_cnt[cc] > 0) {
                float cmf5 = static_cast<float>(cat_f5[cc] / cat_cnt[cc]);
                float cmage = static_cast<float>(cat_age[cc] / cat_cnt[cc]);
                o[2] = -std::fabs(cf5 - cmf5);
                o[6] = -std::fabs(cage - cmage);
            } else if (cnt_all > 0) {
                o[2] = o[0];
                o[6] = o[4];
            }
            o[8] = sess_rec;
            int32_t cidx = bsearch_i32(u_iid, U, cand_iid[r]);
            if (cidx >= 0) {
                o[9] = u_neg_lpos[cidx];
                o[10] = u_top10[cidx];
                o[11] = u_min_inv[cidx];
            }
            if (cc >= 0 && cc < 56) {
                o[12] = std::log1p(static_cast<float>(et3_c[cc]));
                o[13] = std::log1p(static_cast<float>(et56_c[cc]));
                o[14] = std::log1p(static_cast<float>(et10_c[cc]));
                o[15] = std::log1p(static_cast<float>(es7_c[cc]));
            }
        }
    }
}

void compute_hist_drift_dcos(
    int32_t F,
    const int64_t* co,
    const int64_t* ho,
    const int8_t* cand_cat,
    const int32_t* cand_eidx,       // [Nc]
    const int32_t* cand_prev_pos,   // [Nc] idx into prev_u_emb, -1 if none
    const float* cur_u_emb,         // [N_cur_emb, 128] float32 unit (or direct int8!)
    const int8_t* cur_emb_i8,       // [N_cur_tbl, 128]
    const float* prev_u_emb,        // [U_prev, 128] float32 unit
    const int32_t* hist_eidx,       // [Nh]
    const int8_t* hist_cat,         // [Nh]
    float* out3,                    // [Nc, 3]: max_h32_dcos, mean_h32_dcos, samecat_h_dcos
    int n_threads
) {
    omp_set_num_threads(n_threads);
    const int64_t Nc = co[F];
    std::memset(out3, 0, static_cast<size_t>(Nc) * 3 * sizeof(float));

    #pragma omp parallel for schedule(dynamic, 128)
    for (int32_t f = 0; f < F; ++f) {
        int64_t ca = co[f], cb = co[f + 1];
        int64_t ha = ho[f], hb = ho[f + 1];
        if (ha == hb) continue;

        // Check if any candidate in this feed has a drifted prev emb
        bool any_d = false;
        for (int64_t r = ca; r < cb; ++r) {
            if (cand_prev_pos[r] >= 0 && cand_eidx[r] >= 0) { any_d = true; break; }
        }
        if (!any_d) continue;

        // Pre-normalize up to 64 recent valid history embeddings for this feed
        float hvecs[64 * 128];
        int8_t hcats[64];
        int nh = 0;
        int64_t hlim = std::min(hb, ha + 96);
        for (int64_t j = ha; j < hlim && nh < 64; ++j) {
            int32_t ei = hist_eidx[j];
            if (ei < 0) continue;
            const int8_t* src = cur_emb_i8 + static_cast<int64_t>(ei) * 128;
            float n2 = 0.0f;
            float* dst = hvecs + nh * 128;
            for (int d = 0; d < 128; ++d) { float v = static_cast<float>(src[d]); dst[d] = v; n2 += v * v; }
            if (n2 < 1e-4f) continue;
            float inv = 1.0f / std::sqrt(n2);
            for (int d = 0; d < 128; ++d) dst[d] *= inv;
            hcats[nh] = hist_cat[j];
            nh++;
        }
        if (nh == 0) continue;

        for (int64_t r = ca; r < cb; ++r) {
            int32_t pp = cand_prev_pos[r];
            int32_t ce = cand_eidx[r];
            if (pp < 0 || ce < 0) continue;
            const int8_t* csrc = cur_emb_i8 + static_cast<int64_t>(ce) * 128;
            float cvec[128];
            float n2 = 0.0f;
            for (int d = 0; d < 128; ++d) { float v = static_cast<float>(csrc[d]); cvec[d] = v; n2 += v * v; }
            if (n2 < 1e-4f) continue;
            float inv = 1.0f / std::sqrt(n2);
            for (int d = 0; d < 128; ++d) cvec[d] *= inv;
            const float* pvec = prev_u_emb + static_cast<int64_t>(pp) * 128;

            float max_c = -2.0f, max_p = -2.0f;
            float sum_dc = 0.0f;
            int cnt32 = 0;
            float sc_max_c = -2.0f, sc_max_p = -2.0f;
            int sc_cnt = 0;
            int8_t cc = cand_cat[r];

            for (int k = 0; k < nh; ++k) {
                const float* hv = hvecs + k * 128;
                float dc = 0.0f, dp = 0.0f;
                for (int d = 0; d < 128; ++d) { dc += hv[d] * cvec[d]; dp += hv[d] * pvec[d]; }
                if (k < 32) {
                    if (dc > max_c) max_c = dc;
                    if (dp > max_p) max_p = dp;
                    sum_dc += (dc - dp);
                    cnt32++;
                }
                if (hcats[k] == cc) {
                    if (dc > sc_max_c) sc_max_c = dc;
                    if (dp > sc_max_p) sc_max_p = dp;
                    sc_cnt++;
                }
            }
            float* o = out3 + r * 3;
            if (cnt32 > 0) {
                o[0] = max_c - max_p;
                o[1] = sum_dc / static_cast<float>(cnt32);
            }
            if (sc_cnt > 0) {
                o[2] = sc_max_c - sc_max_p;
            }
        }
    }
}

}
"""


def compile_cpp() -> ctypes.CDLL:
    src_p = OUT / "v080_freshpack.cpp"
    so_p = OUT / "lib_v080_freshpack.so"
    src_p.write_text(CPP_TASTE_SRC)
    subprocess.check_call(["g++", "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC", str(src_p), "-o", str(so_p)])
    lib = ctypes.CDLL(str(so_p))
    c_i64p = ctypes.POINTER(ctypes.c_int64)
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i8p = ctypes.POINTER(ctypes.c_int8)
    c_fp = ctypes.POINTER(ctypes.c_float)
    lib.compute_hist_taste16.argtypes = [
        ctypes.c_int32, c_i64p, c_i64p, c_i64p,
        c_i32p, c_i8p, c_fp, c_fp,
        c_i32p, c_i8p, c_i8p, c_i8p,
        ctypes.c_int32, c_i32p, c_fp, c_fp, c_fp, c_fp, c_fp,
        c_fp, ctypes.c_int,
    ]
    lib.compute_hist_drift_dcos.argtypes = [
        ctypes.c_int32, c_i64p, c_i64p, c_i8p,
        c_i32p, c_i32p, c_fp, c_i8p, c_fp,
        c_i32p, c_i8p, c_fp, ctypes.c_int,
    ]
    return lib


def build_emb_drift14_for_split(
    lib: ctypes.CDLL, sp: str, prev_map_i: np.ndarray, prev_u_emb: np.ndarray,
    prev_norm: np.ndarray, tag: str, threads: int = 24
) -> np.ndarray:
    """prev_map_i: sorted unique item_ids that have a prev embedding.
       prev_u_emb: [U, 128] float32 unit embeddings, prev_norm: [U] float32 norms.
    """
    t0 = time.time()
    sd = NN / sp
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    co = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    ho = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
    iid = np.load(sd / "item_id.npy").astype(np.int32)
    cat = np.ascontiguousarray(np.load(sd / "category_id.npy").astype(np.int8))
    eidx = np.ascontiguousarray(np.load(sd / "item_id__embedding_idx.npy").astype(np.int32))
    heidx = np.ascontiguousarray(np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int32))
    hcat = np.ascontiguousarray(np.load(sd / "history__category_id.npy").astype(np.int8))
    uemb = np.load(sd / "user_embedding.npy").astype(np.float32)
    unorm = np.linalg.norm(uemb, axis=1, keepdims=True)
    uunit = np.where(unorm > 1e-3, uemb / np.maximum(unorm, 1e-3), 0.0).astype(np.float32)
    hrec = np.load(D49 / f"emb_292k/{sp}_hrec_emb.npy").astype(np.float32)
    hrec_u = np.where(np.linalg.norm(hrec, axis=1, keepdims=True) > 1e-6, hrec / np.maximum(np.linalg.norm(hrec, axis=1, keepdims=True), 1e-6), 0.0).astype(np.float32)
    hlast = np.load(D49 / f"emb_292k/{sp}_hlast3_emb.npy").astype(np.float32)
    hlast_u = np.where(np.linalg.norm(hlast, axis=1, keepdims=True) > 1e-6, hlast / np.maximum(np.linalg.norm(hlast, axis=1, keepdims=True), 1e-6), 0.0).astype(np.float32)
    cur_emb_i8 = np.ascontiguousarray(open_emb(sp))  # Load ~300-600MB into RAM for blazing-fast OpenMP!

    N = len(iid)
    fidx = np.repeat(np.arange(len(m), dtype=np.int32), m)
    pos = np.searchsorted(prev_map_i, iid)
    ok = (pos < len(prev_map_i)) & (eidx >= 0)
    ok_i = np.flatnonzero(ok)
    p_ok = pos[ok_i]
    hit = prev_map_i[p_ok] == iid[ok_i]
    row_hit = ok_i[hit]
    prev_pos = np.full(N, -1, dtype=np.int32)
    prev_pos[row_hit] = p_ok[hit].astype(np.int32)

    out = np.zeros((N, 14), dtype=np.float32)
    out[row_hit, 0] = 1.0  # has_prev_emb

    # Compute current unit emb & drift vectors for hit rows in chunks to keep RAM tiny
    drifted_pos = np.full(N, -1, dtype=np.int32)
    for s in range(0, len(row_hit), 500_000):
        rh = row_hit[s:s + 500_000]
        pp = prev_pos[rh]
        ce = cur_emb_i8[eidx[rh]].astype(np.float32)
        cn = np.linalg.norm(ce, axis=1)
        cu = ce / np.maximum(cn[:, None], 1e-6)
        pu = prev_u_emb[pp]
        cos_v = np.clip((cu * pu).sum(axis=1), -1.0, 1.0)
        de = cu - pu
        l2 = np.sqrt(np.maximum(2.0 - 2.0 * cos_v, 0.0))
        dr = cos_v < 0.9999
        out[rh, 1] = dr.astype(np.float32)
        out[rh, 2] = l2.astype(np.float32)
        out[rh, 3] = (1.0 - cos_v).astype(np.float32)
        out[rh, 4] = (cn - prev_norm[pp]).astype(np.float32)
        if dr.any():
            rhd = rh[dr]; ded = de[dr]; fhd = fidx[rhd]
            out[rhd, 5] = (uunit[fhd] * ded).sum(axis=1)
            out[rhd, 6] = (hrec_u[fhd] * ded).sum(axis=1)
            out[rhd, 7] = (hlast_u[fhd] * ded).sum(axis=1)
            drifted_pos[rhd] = prev_pos[rhd]

    # C++ OpenMP max_h32_dcos, mean_h32_dcos, samecat_h_dcos ONLY for drifted rows (super fast < 1s!)
    out3 = np.zeros((N, 3), dtype=np.float32)
    c_i64p = ctypes.POINTER(ctypes.c_int64); c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i8p = ctypes.POINTER(ctypes.c_int8); c_fp = ctypes.POINTER(ctypes.c_float)
    dummy_f = np.zeros(1, dtype=np.float32)
    prev_u_c = np.ascontiguousarray(prev_u_emb, dtype=np.float32)
    lib.compute_hist_drift_dcos(
        ctypes.c_int32(len(m)), co.ctypes.data_as(c_i64p), ho.ctypes.data_as(c_i64p),
        cat.ctypes.data_as(c_i8p), eidx.ctypes.data_as(c_i32p), drifted_pos.ctypes.data_as(c_i32p),
        dummy_f.ctypes.data_as(c_fp), cur_emb_i8.ctypes.data_as(c_i8p), prev_u_c.ctypes.data_as(c_fp),
        heidx.ctypes.data_as(c_i32p), hcat.ctypes.data_as(c_i8p), out3.ctypes.data_as(c_fp),
        ctypes.c_int(threads),
    )
    out[:, 8:11] = out3
    out[:, 11] = fz_np(out[:, 2], m)   # fz(drift_L2)
    out[:, 12] = fz_np(out[:, 6], m)   # fz(dot(hrec, de))
    out[:, 13] = fz_np(out[:, 8], m)   # fz(max_h32_dcos)
    print(f"  [emb_drift14:{tag:16s}] cov={100*out[:,0].mean():.2f}% drifted={100*out[:,1].mean():.2f}% mean_L2={out[:,2].mean():.4f} ({time.time()-t0:.1f}s)", flush=True)
    del cur_emb_i8
    return out


def main():
    t0 = time.time()
    lib = compile_cpp()

    # 0. Inventory all saved teacher*.npy files on disk!
    print("=== 0. SAVED TEACHER ARRAYS ON DISK ===", flush=True)
    for base in (D45, D42, D49, SCR60, SCR70):
        if not base.exists():
            continue
        for p in sorted(base.rglob("*teacher*.npy")):
            print(f"  {p.stat().st_size/1e6:7.1f} MB | {p}", flush=True)

    # =========================================================================
    # 1. BUILD EMB_DRIFT14 FOR VAL & TEST (SCANNING ALL TRAIN CANDS + HISTORIES!)
    # =========================================================================
    print(f"\n=== 1. BUILDING EMB_DRIFT14 (VAL & TEST, FULL TRAIN CAND+HIST EMB SCAN, {time.time()-t0:.1f}s) ===", flush=True)
    viid = np.load(NN / "val/item_id.npy").astype(np.int32)
    tiid = np.load(NN / "test/item_id.npy").astype(np.int32)
    need_vt = np.unique(np.concatenate([viid, tiid]))
    need_vt.sort()
    tr_e_map = np.full(len(need_vt), -1, dtype=np.int32)

    for arr_name, i_path, e_path in [
        ("train_cand", NN / "train/item_id.npy", NN / "train/item_id__embedding_idx.npy"),
        ("train_hist", NN / "train/history__item_id.npy", NN / "train/history__item_id__embedding_idx.npy"),
    ]:
        imm = np.load(i_path, mmap_mode="r")
        emm = np.load(e_path, mmap_mode="r")
        step = 40_000_000
        for s in range(0, len(imm), step):
            ci = np.asarray(imm[s:s + step])
            ce = np.asarray(emm[s:s + step])
            pos = np.searchsorted(need_vt, ci)
            ok = (pos < len(need_vt)) & (ce >= 0)
            oi = np.flatnonzero(ok); po = pos[oi]
            hit = need_vt[po] == ci[oi]
            tr_e_map[po[hit]] = ce[oi[hit]]
        print(f"  after {arr_name}: matched {int((tr_e_map>=0).sum()):,}/{len(need_vt):,} unique val+test items ({time.time()-t0:.1f}s)", flush=True)

    # Extract train unit embeddings & norms sequentially (sorted by train_eidx for 10x faster mmap!)
    hit_u = np.flatnonzero(tr_e_map >= 0)
    ord_e = np.argsort(tr_e_map[hit_u])
    hit_s = hit_u[ord_e]
    tr_emb_mm = open_emb("train")
    tr_u_emb = np.empty((len(hit_u), 128), dtype=np.float32)
    tr_u_norm = np.empty(len(hit_u), dtype=np.float32)
    # Chunked sequential gather from 10GB mmap
    raw_sorted = np.empty((len(hit_s), 128), dtype=np.int8)
    for s in range(0, len(hit_s), 300_000):
        e = min(s + 300_000, len(hit_s))
        raw_sorted[s:e] = tr_emb_mm[tr_e_map[hit_s[s:e]]]
    # Scatter back into hit_u order (which stays sorted by item_id!)
    inv_ord = np.empty_like(ord_e); inv_ord[ord_e] = np.arange(len(ord_e))
    for s in range(0, len(hit_u), 300_000):
        e = min(s + 300_000, len(hit_u))
        sub_f = raw_sorted[inv_ord[s:e]].astype(np.float32)
        nrm = np.linalg.norm(sub_f, axis=1)
        tr_u_norm[s:e] = nrm
        tr_u_emb[s:e] = sub_f / np.maximum(nrm[:, None], 1e-6)
    del raw_sorted, inv_ord, ord_e, hit_s, tr_emb_mm
    gc.collect()
    tr_map_items = need_vt[hit_u]
    print(f"  Extracted {len(tr_map_items):,} train prior embeddings ({time.time()-t0:.1f}s)", flush=True)

    val_drift = build_emb_drift14_for_split(lib, "val", tr_map_items, tr_u_emb, tr_u_norm, "val_vs_train")
    test_drift_tr = build_emb_drift14_for_split(lib, "test", tr_map_items, tr_u_emb, tr_u_norm, "test_vs_train")
    np.save(OUT / "val_emb_drift14.npy", val_drift)
    np.save(OUT / "test_emb_drift14.npy", test_drift_tr)

    # Also build ultra-fresh `test_vs_val_or_train` (preferring val_emb when available!)
    u_ti = np.unique(tiid)
    v_e_for_t = np.full(len(u_ti), -1, dtype=np.int32)
    for ai, ae in [(viid, np.load(NN / "val/item_id__embedding_idx.npy")),
                   (np.load(NN / "val/history__item_id.npy"), np.load(NN / "val/history__item_id__embedding_idx.npy"))]:
        pos = np.searchsorted(u_ti, ai)
        ok = (pos < len(u_ti)) & (ae >= 0)
        oi = np.flatnonzero(ok); po = pos[oi]
        hit = u_ti[po] == ai[oi]
        v_e_for_t[po[hit]] = ae[oi[hit]]
    vhit = np.flatnonzero(v_e_for_t >= 0)
    val_emb_mm = open_emb("val")
    vf_emb = val_emb_mm[v_e_for_t[vhit]].astype(np.float32)
    vf_nrm = np.linalg.norm(vf_emb, axis=1)
    vf_u = vf_emb / np.maximum(vf_nrm[:, None], 1e-6)
    test_drift_val = build_emb_drift14_for_split(lib, "test", u_ti[vhit], vf_u, vf_nrm, "test_vs_val")
    np.save(OUT / "test_emb_drift14_vs_val.npy", test_drift_val)
    del tr_u_emb, tr_u_norm, vf_emb, vf_u, vf_nrm, val_emb_mm
    gc.collect()

    # Audit emb_drift14 Rao z-score ABOVE v060_FINAL!
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    _, _, late_v = val_splits(str(NN))
    all_v = vm > 0
    fin_v = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp_v = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    nofut_f = (np.add.reduceat((np.abs(wcp_v) > 1e-8).astype(np.int32), voff[:-1]) == 0)
    r_fin = qsm_grad(fin_v, vy, vm)
    dnames = ["has_prev", "drifted_flg", "drift_L2", "drift_cosg", "dnorm", "dot_u_de", "dot_hrec_de",
              "dot_hl3_de", "max_h32_dcos", "mean_h32_dcos", "samecat_dcos", "fz_L2", "fz_hrec_de", "fz_max_h32"]
    print("  [Rao z ABOVE v060_FINAL for emb_drift14]:", flush=True)
    for k, nm in enumerate(dnames):
        za = rao_z(val_drift[:, k], r_fin, vm, all_v)
        zl = rao_z(val_drift[:, k], r_fin, vm, late_v)
        zn = rao_z(val_drift[:, k], r_fin, vm, nofut_f)
        print(f"    [{k:2d}] {nm:15s} | val_sd={val_drift[:,k].std():.4f} test_sd={test_drift_tr[:,k].std():.4f} | z_ALL={za:+6.2f} z_LA={zl:+6.2f} z_~FUT={zn:+6.2f}", flush=True)

    # =========================================================================
    # 2. BUILD HIST_TASTE16 IDENTICALLY ACROSS TRAIN_292K, VAL, AND TEST!
    # =========================================================================
    print(f"\n=== 2. BUILDING HIST_TASTE16 (DISJOINT 2.8M PROD TRAIN LOOKUP, {time.time()-t0:.1f}s) ===", flush=True)
    # Fit exact f4 -> age_s spline on val
    vts_f = np.load(NN / "val/timestamp.npy").astype(np.int64)
    vf4 = np.load(F32 / "val_f4.npy").astype(np.float32)
    vts = np.repeat(vts_f, vm)
    ord_v = np.lexsort((vts, viid))
    svi = viid[ord_v]; svt = vts[ord_v]; sv4 = vf4[ord_v]
    sm = (svi[1:] == svi[:-1]) & (svt[1:] > svt[:-1]) & (sv4[1:] > sv4[:-1] + 1e-7)
    df4 = sv4[1:][sm] - sv4[:-1][sm]; ddt = (svt[1:][sm] - svt[:-1][sm]).astype(np.float64)
    mid_f4 = 0.5 * (sv4[1:][sm] + sv4[:-1][sm])
    edges = np.linspace(0.0, 1.0, 65)
    dt_per_df4 = np.zeros(64, dtype=np.float64)
    for b in range(64):
        bm = (mid_f4 >= edges[b]) & (mid_f4 < edges[b + 1]) & (ddt < 86400)
        dt_per_df4[b] = np.median(ddt[bm] / df4[bm]) if bm.sum() > 20 else (dt_per_df4[b - 1] if b > 0 else 0.0)
    age_knots = np.r_[0.0, np.cumsum(dt_per_df4 * (1.0 / 64.0))]

    # Collect ALL unique item_ids needed across train_292k (cands + hist), val (cands + hist), test (cands + hist)!
    tg = SCR70 / "transgraph_v1"
    feeds_292k = np.load(ROOT / "runs/v042/causal_292k_graph_ev/feeds_292k.npy").astype(np.int64)
    tr_h_all = np.load(NN / "train/h.npy").astype(np.int32)
    tr_ho_all = np.r_[0, np.cumsum(tr_h_all, dtype=np.int64)]
    h292 = tr_h_all[feeds_292k]
    h292_rows = np.concatenate([np.arange(tr_ho_all[f], tr_ho_all[f + 1], dtype=np.int64) for f in feeds_292k])
    hi_292 = np.load(NN / "train/history__item_id.npy", mmap_mode="r")[h292_rows].astype(np.int32)
    hc_292 = np.load(NN / "train/history__category_id.npy", mmap_mode="r")[h292_rows].astype(np.int8)
    het_292 = np.load(NN / "train/history__event_type.npy", mmap_mode="r")[h292_rows].astype(np.int8)
    hes_292 = np.load(NN / "train/history__event_source.npy", mmap_mode="r")[h292_rows].astype(np.int8)
    ci_292 = np.load(tg / "train_292k_item_id.npy").astype(np.int32)

    v_hi = np.load(NN / "val/history__item_id.npy").astype(np.int32)
    t_hi = np.load(NN / "test/history__item_id.npy").astype(np.int32)
    need_all = np.unique(np.concatenate([ci_292, hi_292[hi_292 > 0], viid, v_hi[v_hi > 0], tiid, t_hi[t_hi > 0]]))
    need_all.sort()
    U = len(need_all)
    print(f"  Total unique items across 292k+val+test (cand+hist): {U:,} ({time.time()-t0:.1f}s)", flush=True)

    # Scan strictly 2.8M PRODUCTION train feeds (prand < 0.30, 100% DISJOINT from train_292k, val, test!)
    u_tp_sum = np.zeros(U, dtype=np.float64)
    u_f5_sum = np.zeros(U, dtype=np.float64)
    u_lp_sum = np.zeros(U, dtype=np.float64)
    u_cnt = np.zeros(U, dtype=np.int32)
    u_top10 = np.zeros(U, dtype=np.int32)
    u_minp = np.full(U, 9999.0, dtype=np.float32)

    tr_m = np.load(NN / "train/m.npy").astype(np.int32)
    tr_ts_f = np.load(NN / "train/timestamp.npy").astype(np.int64)
    tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    prand = np.load(ROOT / "artifacts/random_feeds/train_adv.npy")
    tr_iid_mm = np.load(NN / "train/item_id.npy", mmap_mode="r")
    tr_f4_mm = np.load(F32 / "train_f4.npy", mmap_mode="r")
    tr_f5_mm = np.load(F32 / "train_f5.npy", mmap_mode="r")
    tr_pos_mm = np.load(NN / "train/pos.npy", mmap_mode="r")

    f_cur = 0
    while f_cur < len(tr_m):
        f_end = min(f_cur + 350_000, len(tr_m))
        ra, rb = int(tr_co[f_cur]), int(tr_co[f_end])
        is_prod = np.repeat(prand[f_cur:f_end] < 0.30, tr_m[f_cur:f_end])
        ci = np.asarray(tr_iid_mm[ra:rb])
        pi = np.flatnonzero(is_prod)
        if len(pi) > 0:
            ci_p = ci[pi]
            pos = np.searchsorted(need_all, ci_p)
            ok = pos < U
            oi = np.flatnonzero(ok); po = pos[oi]
            hit = need_all[po] == ci_p[oi]
            loc_r = pi[oi[hit]]
            ph = po[hit]
            if len(ph) > 0:
                ts_c = np.repeat(tr_ts_f[f_cur:f_end], tr_m[f_cur:f_end])[loc_r]
                rm_c = np.repeat(tr_m[f_cur:f_end], tr_m[f_cur:f_end])[loc_r].astype(np.float64)
                f4_c = np.asarray(tr_f4_mm[ra:rb])[loc_r].astype(np.float64)
                f5_c = np.asarray(tr_f5_mm[ra:rb])[loc_r].astype(np.float64)
                rp_c = np.asarray(tr_pos_mm[ra:rb])[loc_r].astype(np.float64)
                tp_c = ts_c - np.interp(f4_c, edges, age_knots)
                lrel = np.log((rp_c + 1.0) / (rm_c + 1.0))
                np.add.at(u_tp_sum, ph, tp_c)
                np.add.at(u_f5_sum, ph, f5_c)
                np.add.at(u_lp_sum, ph, lrel)
                np.add.at(u_cnt, ph, 1)
                np.add.at(u_top10, ph, (rp_c < 10).astype(np.int32))
                np.minimum.at(u_minp, ph, rp_c.astype(np.float32))
        f_cur = f_end

    has_u = u_cnt > 0
    u_tpost = np.where(has_u, u_tp_sum / np.maximum(u_cnt, 1), np.nan).astype(np.float32)
    u_f5 = np.where(has_u, u_f5_sum / np.maximum(u_cnt, 1), np.nan).astype(np.float32)
    u_neg_lpos = np.where(has_u, -((u_lp_sum - 0.7 * 3.0) / (u_cnt + 3.0)), 0.7).astype(np.float32)
    u_top10_r = np.where(has_u, (u_top10 + 0.3) / (u_cnt + 3.0), 0.1).astype(np.float32)
    u_min_inv = np.where(has_u, 1.0 / (u_minp + 5.0), 0.0).astype(np.float32)
    del u_tp_sum, u_f5_sum, u_lp_sum, u_top10, u_minp
    gc.collect()
    print(f"  Mapped {int(has_u.sum()):,}/{U:,} items ({100*has_u.mean():.1f}%) from 2.8M prod train feeds ({time.time()-t0:.1f}s)", flush=True)

    c_i64p = ctypes.POINTER(ctypes.c_int64); c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_i8p = ctypes.POINTER(ctypes.c_int8); c_fp = ctypes.POINTER(ctypes.c_float)
    need_c = np.ascontiguousarray(need_all, dtype=np.int32)

    def run_taste(sp_name, m_a, h_a, ts_f, ci_a, cc_a, f4_a, f5_a, hi_a, hc_a, het_a, hes_a):
        co = np.ascontiguousarray(np.r_[0, np.cumsum(m_a, dtype=np.int64)], dtype=np.int64)
        ho = np.ascontiguousarray(np.r_[0, np.cumsum(h_a, dtype=np.int64)], dtype=np.int64)
        lage = np.ascontiguousarray(np.log1p(np.maximum(np.interp(f4_a, edges, age_knots), 0.0) / 3600.0), dtype=np.float32)
        out = np.empty((len(ci_a), 16), dtype=np.float32)
        lib.compute_hist_taste16(
            ctypes.c_int32(len(m_a)), co.ctypes.data_as(c_i64p), ho.ctypes.data_as(c_i64p),
            np.ascontiguousarray(ts_f, dtype=np.int64).ctypes.data_as(c_i64p),
            np.ascontiguousarray(ci_a, dtype=np.int32).ctypes.data_as(c_i32p),
            np.ascontiguousarray(cc_a, dtype=np.int8).ctypes.data_as(c_i8p),
            np.ascontiguousarray(f5_a, dtype=np.float32).ctypes.data_as(c_fp),
            lage.ctypes.data_as(c_fp),
            np.ascontiguousarray(hi_a, dtype=np.int32).ctypes.data_as(c_i32p),
            np.ascontiguousarray(hc_a, dtype=np.int8).ctypes.data_as(c_i8p),
            np.ascontiguousarray(het_a, dtype=np.int8).ctypes.data_as(c_i8p),
            np.ascontiguousarray(hes_a, dtype=np.int8).ctypes.data_as(c_i8p),
            ctypes.c_int32(U), need_c.ctypes.data_as(c_i32p),
            u_tpost.ctypes.data_as(c_fp), u_f5.ctypes.data_as(c_fp),
            u_neg_lpos.ctypes.data_as(c_fp), u_top10_r.ctypes.data_as(c_fp), u_min_inv.ctypes.data_as(c_fp),
            out.ctypes.data_as(c_fp), ctypes.c_int(24),
        )
        np.save(OUT / f"{sp_name}_hist_taste16.npy", out)
        print(f"  [hist_taste16:{sp_name:10s}] shape={out.shape} ({time.time()-t0:.1f}s)", flush=True)
        return out

    val_t16 = run_taste(
        "val", vm, np.load(NN / "val/h.npy").astype(np.int32), vts_f,
        viid, np.load(NN / "val/category_id.npy").astype(np.int8),
        vf4, np.load(F32 / "val_f5.npy").astype(np.float32),
        v_hi, np.load(NN / "val/history__category_id.npy").astype(np.int8),
        np.load(NN / "val/history__event_type.npy").astype(np.int8),
        np.load(NN / "val/history__event_source.npy").astype(np.int8),
    )
    test_t16 = run_taste(
        "test", np.load(NN / "test/m.npy").astype(np.int32), np.load(NN / "test/h.npy").astype(np.int32),
        np.load(NN / "test/timestamp.npy").astype(np.int64),
        tiid, np.load(NN / "test/category_id.npy").astype(np.int8),
        np.load(F32 / "test_f4.npy").astype(np.float32), np.load(F32 / "test_f5.npy").astype(np.float32),
        t_hi, np.load(NN / "test/history__category_id.npy").astype(np.int8),
        np.load(NN / "test/history__event_type.npy").astype(np.int8),
        np.load(NN / "test/history__event_source.npy").astype(np.int8),
    )
    run_taste(
        "train_292k", np.load(tg / "train_292k_m.npy").astype(np.int32), h292,
        tr_ts_f[feeds_292k], ci_292, np.load(tg / "train_292k_cat.npy").astype(np.int8),
        np.load(tg / "train_292k_f4.npy").astype(np.float32), np.load(tg / "train_292k_f5.npy").astype(np.float32),
        hi_292, hc_292, het_292, hes_292,
    )

    tnames = ["neg_af5_all", "neg_af5_r16", "neg_af5_cat", "df5_all", "neg_aage_all", "neg_aage_r16", "neg_aage_cat",
              "dage_all", "sess_rec_h", "prod_nlpos", "prod_top10", "prod_min_inv", "et3_cat", "et56_cat", "et10_cat", "es7_cat"]
    print("  [Rao z ABOVE v060_FINAL for hist_taste16]:", flush=True)
    for k, nm in enumerate(tnames):
        za = rao_z(val_t16[:, k], r_fin, vm, all_v)
        zl = rao_z(val_t16[:, k], r_fin, vm, late_v)
        zn = rao_z(val_t16[:, k], r_fin, vm, nofut_f)
        print(f"    [{k:2d}] {nm:15s} | val_sd={val_t16[:,k].std():.4f} test_sd={test_t16[:,k].std():.4f} | z_ALL={za:+6.2f} z_LA={zl:+6.2f} z_~FUT={zn:+6.2f}", flush=True)

    print(f"\nPhase A FreshPack complete in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
