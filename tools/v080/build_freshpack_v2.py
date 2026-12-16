#!/usr/bin/env python3
"""v080 FreshPack v2: Deep Raw-Data Breakthrough Expansion (4 threads, ~50s, <6 GB RAM)!

Tests & builds FOUR fundamentally new raw-data signal families (NEVER used before!):
  1. `hist_drift12`: HISTORY-ITEM Embedding Drift (`e_cur(h) - e_train(h)`) projected onto candidate!
     - Works on 100% BRAND-NEW COLD (`st_ic == 0`) candidates that NEVER existed in train!!
     - Also adds decayed full-history (`h<128`), same-cat, fav/contact, search candidate drift + joint drift!
  2. `emb_geom_norm8`: Raw `int8` embedding L2 norm (`||e_cur||_2`, `||e_cur|| - ||e_prev||`) +
     Near-Duplicate Differential Geometry (subtracting `cos>0.80` peer mean vector before projecting onto user history,
     plus `f3/f4/f5` exact deltas vs near-duplicate `cos>0.85` peers — directly attacking the 64.45% dup error rate!).
  3. Physical Forensics of Embedding Drift: WHY do embeddings drift? (click rate, f4, f5, st_ic, norm shift!)
  4. Strict `val` Rao QSM z-scores above `v060_FINAL` (`ALL`, `LATE`, `~FUT`, AND `COLD st_ic==0`!) + exact `test/val` parity!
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
OUT = ROOT / "scratch/v080/freshpack"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import val_splits

CPP_SRC = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>
#include <omp.h>

extern "C" void extract_freshpack_v2_cpp(
    int64_t n_feeds,
    const int64_t* co_m,
    const int64_t* co_h,
    const int64_t* c_ei_cur,
    const int64_t* c_ei_prev,
    const int32_t* c_cat,
    const float* c_f3,
    const float* c_f4,
    const float* c_f5,
    const int64_t* h_ei_cur,
    const int64_t* h_ei_prev,
    const int32_t* h_cat,
    const int8_t* h_et,
    const int8_t* h_es,
    const int8_t* emb_cur,
    const int8_t* emb_prev,
    int32_t dim,
    float* out20,
    int n_threads
) {
    #pragma omp parallel for schedule(dynamic, 32) num_threads(n_threads)
    for (int64_t f = 0; f < n_feeds; ++f) {
        int64_t ms = co_m[f], me = co_m[f + 1];
        int64_t hs = co_h[f], he = co_h[f + 1];
        int64_t M = me - ms;
        int64_t H = he - hs;
        if (M <= 0) continue;

        float* blk = out20 + ms * 20;
        std::memset(blk, 0, sizeof(float) * M * 20);

        // 1. Load candidate cur & prev unit embeddings + raw L2 norms
        std::vector<float> cu(M * dim, 0.0f), cp(M * dim, 0.0f), cde(M * dim, 0.0f);
        std::vector<uint8_t> c_ok(M, 0), c_hasp(M, 0);
        std::vector<float> c_norm(M, 0.0f), c_pnorm(M, 0.0f);
        for (int64_t i = 0; i < M; ++i) {
            int64_t ei = c_ei_cur[ms + i];
            if (ei >= 0) {
                const int8_t* p = emb_cur + ei * dim;
                float n2 = 0.0f;
                for (int d = 0; d < dim; ++d) { float v = (float)p[d]; cu[i * dim + d] = v; n2 += v * v; }
                float nm = std::sqrt(n2);
                c_norm[i] = nm;
                float inv = 1.0f / std::max(nm, 1e-6f);
                for (int d = 0; d < dim; ++d) cu[i * dim + d] *= inv;
                c_ok[i] = 1;
            }
            int64_t ep = c_ei_prev[ms + i];
            if (ep >= 0 && c_ok[i]) {
                const int8_t* p = emb_prev + ep * dim;
                float n2 = 0.0f;
                for (int d = 0; d < dim; ++d) { float v = (float)p[d]; cp[i * dim + d] = v; n2 += v * v; }
                float nm = std::sqrt(n2);
                c_pnorm[i] = nm;
                float inv = 1.0f / std::max(nm, 1e-6f);
                for (int d = 0; d < dim; ++d) {
                    float pv = cp[i * dim + d] * inv;
                    cp[i * dim + d] = pv;
                    cde[i * dim + d] = cu[i * dim + d] - pv;
                }
                c_hasp[i] = 1;
            }
        }

        // Feed raw_norm mean/sd for col 14
        float nm_sum = 0.0f;
        for (int64_t i = 0; i < M; ++i) nm_sum += c_norm[i];
        float nm_mu = nm_sum / (float)M;
        float nm_v = 0.0f;
        for (int64_t i = 0; i < M; ++i) { float d = c_norm[i] - nm_mu; nm_v += d * d; }
        float nm_sd = std::sqrt(nm_v / (float)M) + 1e-3f;

        // 2. Load history cur & prev unit embeddings (up to H128 = min(H, 128))
        int64_t Huse = H < 128 ? H : 128;
        int64_t H64 = H < 64 ? H : 64;
        std::vector<float> hu(Huse * dim, 0.0f), hp(Huse * dim, 0.0f), hde(Huse * dim, 0.0f);
        std::vector<uint8_t> h_ok(Huse, 0), h_hasp(Huse, 0);
        std::vector<float> h_rec16(dim, 0.0f);
        int32_t n_hrec16 = 0;

        for (int64_t k = 0; k < Huse; ++k) {
            int64_t ei = h_ei_cur[hs + k];
            if (ei >= 0) {
                const int8_t* p = emb_cur + ei * dim;
                float n2 = 0.0f;
                for (int d = 0; d < dim; ++d) { float v = (float)p[d]; hu[k * dim + d] = v; n2 += v * v; }
                float inv = 1.0f / std::max(std::sqrt(n2), 1e-6f);
                for (int d = 0; d < dim; ++d) hu[k * dim + d] *= inv;
                h_ok[k] = 1;
                if (k < 16) {
                    for (int d = 0; d < dim; ++d) h_rec16[d] += hu[k * dim + d];
                    ++n_hrec16;
                }
            }
            int64_t ep = h_ei_prev[hs + k];
            if (ep >= 0 && h_ok[k]) {
                const int8_t* p = emb_prev + ep * dim;
                float n2 = 0.0f;
                for (int d = 0; d < dim; ++d) { float v = (float)p[d]; hp[k * dim + d] = v; n2 += v * v; }
                float inv = 1.0f / std::max(std::sqrt(n2), 1e-6f);
                for (int d = 0; d < dim; ++d) {
                    float pv = hp[k * dim + d] * inv;
                    hp[k * dim + d] = pv;
                    hde[k * dim + d] = hu[k * dim + d] - pv;
                }
                h_hasp[k] = 1;
            }
        }
        if (n_hrec16 > 0) {
            float n2 = 0.0f;
            for (int d = 0; d < dim; ++d) n2 += h_rec16[d] * h_rec16[d];
            float inv = 1.0f / std::max(std::sqrt(n2), 1e-6f);
            for (int d = 0; d < dim; ++d) h_rec16[d] *= inv;
        }

        // Precompute decayed weights exp(-k/16)
        std::vector<float> w_dec(Huse);
        for (int64_t k = 0; k < Huse; ++k) w_dec[k] = std::exp(-(float)k / 16.0f);

        // 3. Per-candidate History-Drift (0..7), Candidate-Drift v2 (8..11), Norm (12..14), Near-Dup Diff Geometry (15..19)!
        std::vector<float> peer_mu(dim, 0.0f);
        for (int64_t i = 0; i < M; ++i) {
            float* r = blk + i * 20;
            r[12] = c_norm[i];
            r[13] = c_hasp[i] ? (c_norm[i] - c_pnorm[i]) : 0.0f;
            r[14] = (c_norm[i] - nm_mu) / nm_sd;

            if (!c_ok[i]) continue;
            const float* ci = cu.data() + i * dim;
            const float* cip = cp.data() + i * dim;
            const float* cdi = cde.data() + i * dim;
            int32_t ccat = c_cat[ms + i];

            // --- A. History-item drift projected onto candidate (WORKS ON 100% COLD st_ic==0 ITEMS!) ---
            if (Huse > 0) {
                float hd_sum = 0.0f, hd_dec_s = 0.0f, hd_dec_w = 0.0f;
                float hd_max = -1e9f; int32_t hd_cnt = 0;
                float hd_cat_s = 0.0f; int32_t hd_cat_n = 0;
                float hd_fav_s = 0.0f; int32_t hd_fav_n = 0;
                float hd_src_s = 0.0f; int32_t hd_src_n = 0;
                float hd_l3_s = 0.0f; int32_t hd_l3_n = 0;
                float max_cur = -1e9f, max_prev = -1e9f;

                // Candidate drift v2 (expanded decay, same-cat, fav/cnt, joint drift)
                float cd_dec_s = 0.0f, cd_dec_w = 0.0f;
                float cd_cat_s = 0.0f; int32_t cd_cat_n = 0;
                float cd_fav_s = 0.0f; int32_t cd_fav_n = 0;
                float jt_sum = 0.0f; int32_t jt_cnt = 0;

                for (int64_t k = 0; k < Huse; ++k) {
                    if (!h_ok[k]) continue;
                    const float* hk = hu.data() + k * dim;
                    int32_t hc = h_cat[hs + k];
                    int8_t et = h_et[hs + k];
                    int8_t es = h_es[hs + k];
                    bool is_fav = (et == 4 || et == 2 || et == 3);
                    bool is_src = (es == 2);

                    if (k < H64 && h_hasp[k]) {
                        const float* hdk = hde.data() + k * dim;
                        const float* hpk = hp.data() + k * dim;
                        float dcos_h = 0.0f, c_cur_dot = 0.0f, c_prv_dot = 0.0f;
                        for (int d = 0; d < dim; ++d) {
                            dcos_h += ci[d] * hdk[d];
                            c_cur_dot += ci[d] * hk[d];
                            c_prv_dot += ci[d] * hpk[d];
                        }
                        hd_sum += dcos_h; ++hd_cnt;
                        hd_dec_s += w_dec[k] * dcos_h; hd_dec_w += w_dec[k];
                        if (dcos_h > hd_max) hd_max = dcos_h;
                        if (hc == ccat) { hd_cat_s += dcos_h; ++hd_cat_n; }
                        if (is_fav) { hd_fav_s += dcos_h; ++hd_fav_n; }
                        if (is_src) { hd_src_s += dcos_h; ++hd_src_n; }
                        if (k < 3) { hd_l3_s += dcos_h; ++hd_l3_n; }
                        if (c_cur_dot > max_cur) max_cur = c_cur_dot;
                        if (c_prv_dot > max_prev) max_prev = c_prv_dot;

                        if (c_hasp[i]) {
                            float pp_dot = 0.0f;
                            for (int d = 0; d < dim; ++d) pp_dot += cip[d] * hpk[d];
                            jt_sum += (c_cur_dot - pp_dot);
                            ++jt_cnt;
                        }
                    }
                    if (c_hasp[i]) {
                        float dcos_c = 0.0f;
                        for (int d = 0; d < dim; ++d) dcos_c += cdi[d] * hk[d];
                        cd_dec_s += w_dec[k] * dcos_c; cd_dec_w += w_dec[k];
                        if (hc == ccat) { cd_cat_s += dcos_c; ++cd_cat_n; }
                        if (is_fav) { cd_fav_s += dcos_c; ++cd_fav_n; }
                    }
                }
                if (hd_cnt > 0) {
                    r[0] = hd_sum / (float)hd_cnt;
                    r[1] = hd_dec_w > 0 ? (hd_dec_s / hd_dec_w) : 0.0f;
                    r[2] = hd_max;
                    r[7] = max_cur - max_prev;
                }
                if (hd_cat_n > 0) r[3] = hd_cat_s / (float)hd_cat_n;
                if (hd_fav_n > 0) r[4] = hd_fav_s / (float)hd_fav_n;
                if (hd_src_n > 0) r[5] = hd_src_s / (float)hd_src_n;
                if (hd_l3_n > 0) r[6] = hd_l3_s / (float)hd_l3_n;
                if (cd_dec_w > 0) r[8] = cd_dec_s / cd_dec_w;
                if (cd_cat_n > 0) r[9] = cd_cat_s / (float)cd_cat_n;
                if (cd_fav_n > 0) r[10] = cd_fav_s / (float)cd_fav_n;
                if (jt_cnt > 0) r[11] = jt_sum / (float)jt_cnt;
            }

            // --- B. Near-Duplicate Differential Geometry (peers with cos > 0.85 in same feed!) ---
            std::fill(peer_mu.begin(), peer_mu.end(), 0.0f);
            float f3_s = 0.0f, f4_s = 0.0f, f5_s = 0.0f;
            int32_t dup_n = 0, dup88_n = 0;
            for (int64_t j = 0; j < M; ++j) {
                if (j == i || !c_ok[j]) continue;
                const float* cj = cu.data() + j * dim;
                float dot = 0.0f;
                for (int d = 0; d < dim; ++d) dot += ci[d] * cj[d];
                if (dot > 0.85f) {
                    for (int d = 0; d < dim; ++d) peer_mu[d] += cj[d];
                    f3_s += c_f3[ms + j];
                    f4_s += c_f4[ms + j];
                    f5_s += c_f5[ms + j];
                    ++dup_n;
                    if (dot > 0.88f) ++dup88_n;
                }
            }
            if (dup_n > 0) {
                float inv_n = 1.0f / (float)dup_n;
                if (n_hrec16 > 0) {
                    float d2 = 0.0f, dot_h = 0.0f;
                    for (int d = 0; d < dim; ++d) {
                        float diff = ci[d] - peer_mu[d] * inv_n;
                        d2 += diff * diff;
                        dot_h += diff * h_rec16[d];
                    }
                    r[15] = d2 > 1e-8f ? (dot_h / std::sqrt(d2)) : 0.0f;
                }
                r[16] = c_f4[ms + i] - f4_s * inv_n;
                r[17] = c_f5[ms + i] - f5_s * inv_n;
                r[18] = c_f3[ms + i] - f3_s * inv_n;
                r[19] = std::log1p((float)dup88_n);
            }
        }
    }
}
"""

FEAT_NAMES = [
    "hdrift_mean_dcos", "hdrift_dec16_dcos", "hdrift_max_dcos", "hdrift_cat_dcos",
    "hdrift_fav_dcos", "hdrift_src_dcos", "hdrift_last3_dcos", "hdrift_maxcur_m_prv",
    "cdrift_dec16_dcos", "cdrift_cat_dcos", "cdrift_fav_dcos", "joint_drift_dcos",
    "raw_norm_cur", "raw_norm_diff", "raw_norm_fz",
    "dup_resid_cos_h16", "dup_f4_gap", "dup_f5_gap", "dup_f3_gap", "dup88_cnt_log",
]


def compile_lib() -> ctypes.CDLL:
    so_p = OUT / "lib_freshpack_v2.so"
    cpp_p = OUT / "freshpack_v2.cpp"
    cpp_p.write_text(CPP_SRC)
    subprocess.check_call(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpp_p), "-o", str(so_p)])
    lib = ctypes.CDLL(str(so_p))
    c64 = ctypes.POINTER(ctypes.c_int64)
    c32 = ctypes.POINTER(ctypes.c_int32)
    c8 = ctypes.POINTER(ctypes.c_int8)
    cf = ctypes.POINTER(ctypes.c_float)
    lib.extract_freshpack_v2_cpp.argtypes = [
        ctypes.c_int64, c64, c64, c64, c64, c32, cf, cf, cf,
        c64, c64, c32, c8, c8, c8, c8, ctypes.c_int32, cf, ctypes.c_int
    ]
    return lib


def build_train_item_to_eidx(need_items: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scan train cand+hist item_id -> train embedding_idx ONLY for items in sorted `need_items`!"""
    t0 = time.time()
    need = np.unique(need_items)
    n_need = len(need)
    out_eidx = np.full(n_need, -1, dtype=np.int64)

    for fn_id, fn_ei in [("item_id.npy", "item_id__embedding_idx.npy"),
                         ("history__item_id.npy", "history__item_id__embedding_idx.npy")]:
        ids = np.load(NN / "train" / fn_id, mmap_mode="r")
        eis = np.load(NN / "train" / fn_ei, mmap_mode="r")
        N = len(ids)
        chunk = 25_000_000
        for s in range(0, N, chunk):
            e = min(s + chunk, N)
            b_id = np.asarray(ids[s:e], dtype=np.int64)
            pos = np.searchsorted(need, b_id)
            ok = (pos < n_need)
            pos_ok = pos[ok]
            hit = need[pos_ok] == b_id[ok]
            if hit.any():
                p_h = pos_ok[hit]
                b_ei = np.asarray(eis[s:e], dtype=np.int64)[ok][hit]
                valid = (b_ei >= 0) & (out_eidx[p_h] < 0)
                out_eidx[p_h[valid]] = b_ei[valid]
    found = int((out_eidx >= 0).sum())
    print(f"  [train emb lookup] matched {found:,}/{n_need:,} ({100*found/n_need:.2f}%) unique val+test items in {time.time()-t0:.1f}s", flush=True)
    return need, out_eidx


def map_eidx(ids: np.ndarray, need: np.ndarray, tr_eidx: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(need, ids)
    ok = pos < len(need)
    out = np.full(len(ids), -1, dtype=np.int64)
    pos_ok = pos[ok]
    hit = need[pos_ok] == ids[ok]
    idx_ok = np.flatnonzero(ok)[hit]
    out[idx_ok] = tr_eidx[pos_ok[hit]]
    return out


def open_emb(sp: str) -> tuple[np.ndarray, int]:
    meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
    mm = np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))
    return mm, int(meta["shape"][1])


def extract_split(lib, sp: str, need: np.ndarray, tr_eidx: np.ndarray, emb_tr: np.ndarray, dim: int) -> tuple[np.ndarray, float, float]:
    t0 = time.time()
    sd = NN / sp
    m = np.load(sd / "m.npy").astype(np.int64)
    h = np.load(sd / "h.npy").astype(np.int64)
    co_m = np.ascontiguousarray(np.r_[0, np.cumsum(m, dtype=np.int64)], dtype=np.int64)
    co_h = np.ascontiguousarray(np.r_[0, np.cumsum(h, dtype=np.int64)], dtype=np.int64)
    N = int(co_m[-1])

    c_iid = np.load(sd / "item_id.npy")
    h_iid = np.load(sd / "history__item_id.npy")
    c_ei_cur = np.ascontiguousarray(np.load(sd / "item_id__embedding_idx.npy"), dtype=np.int64)
    h_ei_cur = np.ascontiguousarray(np.load(sd / "history__item_id__embedding_idx.npy"), dtype=np.int64)
    c_ei_prev = np.ascontiguousarray(map_eidx(c_iid, need, tr_eidx), dtype=np.int64)
    h_ei_prev = np.ascontiguousarray(map_eidx(h_iid, need, tr_eidx), dtype=np.int64)

    c_cat = np.ascontiguousarray(np.load(sd / "category_id.npy"), dtype=np.int32)
    h_cat = np.ascontiguousarray(np.load(sd / "history__category_id.npy"), dtype=np.int32)
    h_et = np.ascontiguousarray(np.load(sd / "history__event_type.npy"), dtype=np.int8)
    h_es = np.ascontiguousarray(np.load(sd / "history__event_source.npy"), dtype=np.int8)
    c_f3 = np.ascontiguousarray(np.load(F32 / f"{sp}_f3.npy"), dtype=np.float32)
    c_f4 = np.ascontiguousarray(np.load(F32 / f"{sp}_f4.npy"), dtype=np.float32)
    c_f5 = np.ascontiguousarray(np.load(F32 / f"{sp}_f5.npy"), dtype=np.float32)

    emb_cur, dim_c = open_emb(sp)
    assert dim_c == dim
    out20 = np.empty((N, 20), dtype=np.float32)

    c64 = ctypes.POINTER(ctypes.c_int64)
    c32 = ctypes.POINTER(ctypes.c_int32)
    c8 = ctypes.POINTER(ctypes.c_int8)
    cf = ctypes.POINTER(ctypes.c_float)
    lib.extract_freshpack_v2_cpp(
        ctypes.c_int64(len(m)), co_m.ctypes.data_as(c64), co_h.ctypes.data_as(c64),
        c_ei_cur.ctypes.data_as(c64), c_ei_prev.ctypes.data_as(c64), c_cat.ctypes.data_as(c32),
        c_f3.ctypes.data_as(cf), c_f4.ctypes.data_as(cf), c_f5.ctypes.data_as(cf),
        h_ei_cur.ctypes.data_as(c64), h_ei_prev.ctypes.data_as(c64), h_cat.ctypes.data_as(c32),
        h_et.ctypes.data_as(c8), h_es.ctypes.data_as(c8),
        emb_cur.ctypes.data_as(c8), emb_tr.ctypes.data_as(c8),
        ctypes.c_int32(dim), out20.ctypes.data_as(cf), ctypes.c_int(4),
    )
    c_cov = float((c_ei_prev >= 0).mean())
    h_cov = float((h_ei_prev >= 0).mean())
    print(f"  [freshpack_v2:{sp:4s}] shape={out20.shape} cand_match={100*c_cov:.1f}% hist_match={100*h_cov:.1f}% in {time.time()-t0:.1f}s", flush=True)
    return out20, c_cov, h_cov


def main():
    t0 = time.time()
    lib = compile_lib()

    # Collect ALL unique cand+hist item_ids across val and test!
    all_ids = np.concatenate([
        np.load(NN / "val/item_id.npy"),
        np.load(NN / "val/history__item_id.npy"),
        np.load(NN / "test/item_id.npy"),
        np.load(NN / "test/history__item_id.npy"),
    ])
    need, tr_eidx = build_train_item_to_eidx(all_ids)
    del all_ids
    emb_tr, dim = open_emb("train")

    Xv, _, _ = extract_split(lib, "val", need, tr_eidx, emb_tr, dim)
    Xt, _, _ = extract_split(lib, "test", need, tr_eidx, emb_tr, dim)

    # Rao QSM residual audit directly ABOVE v060_FINAL (ALL, LATE, ~FUT, AND COLD st_ic==0!)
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

    print("\n=== v080 FRESHPACK V2: RAO QSM Z-SCORES DIRECTLY ABOVE v060_FINAL (0.40357 LB!) ===")
    print(f"  {'#':>2s} {'Feature':22s} | {'val_sd':>7s} {'tst_sd':>7s} {'par%':>5s} | {'z_ALL':>6s} {'z_LA':>6s} {'z_~FUT':>6s} {'z_COLD':>6s}")
    print("  " + "-" * 84)
    for j, nm in enumerate(FEAT_NAMES):
        av = Xv[:, j].astype(np.float64)
        at = Xt[:, j].astype(np.float64)
        vsd = float(av.std()); tsd = float(at.std())
        par = 100.0 * tsd / max(vsd, 1e-9)
        mu = np.repeat(np.add.reduceat(av, st) / vm, vm)
        sd = np.repeat(np.sqrt(np.add.reduceat((av - mu) ** 2, st) / vm) + 1e-6, vm)
        fz = (av - mu) / sd
        def _z(mask):
            return float((fz[mask] * resid[mask]).sum() / np.sqrt(((fz[mask] ** 2) * var[mask]).sum() + 1e-9))
        za = _z(slice(None))
        zl = _z(late_r)
        znf = _z(nofut_r)
        zco = _z(cold_r)
        flag = "  <-- HIT!" if (abs(za) >= 2.0 or abs(zl) >= 2.0 or abs(zco) >= 2.0) else ""
        print(f"  {j:2d} {nm:22s} | {vsd:7.4f} {tsd:7.4f} {par:5.1f} | {za:+6.2f} {zl:+6.2f} {znf:+6.2f} {zco:+6.2f}{flag}", flush=True)

    # Physical forensics on embedding drift!
    ed14 = np.load(OUT / "val_emb_drift14.npy")
    f4v = np.load(F32 / "val_f4.npy"); f5v = np.load(F32 / "val_f5.npy")
    matched = ed14[:, 0] > 0.5
    drifted = ed14[:, 1] > 0.5
    print("\n=== PHYSICAL FORENSICS OF EMBEDDING DRIFT ON VAL ===")
    for name, msk in [("Unmatched (new)", ~matched), ("Matched, drift=0", matched & (~drifted)), ("Matched, drifted>0", drifted)]:
        print(f"  {name:20s}: frac={100*msk.mean():5.1f}% | mean_y={vy[msk].mean():.5f} | mean_p={p[msk].mean():.5f} | mean_f4={f4v[msk].mean():.4f} | mean_f5={f5v[msk].mean():.4f} | raw_norm={Xv[msk,12].mean():.2f} | norm_diff={Xv[msk,13].mean():+.3f}", flush=True)

    np.save(OUT / "val_freshpack_v2_20.npy", Xv)
    np.save(OUT / "test_freshpack_v2_20.npy", Xt)
    print(f"\n[SAVED freshpack_v2_20 to {OUT} in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
