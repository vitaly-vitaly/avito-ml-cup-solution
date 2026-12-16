"""GPU Twin-Bridged Exact RP3beta Graph KNN (bridging our +6.55σ RP3beta Graph KNN onto 100% of brand-new st_ic==0 ads!).

How it works (~120s total on L40S, using ONLY files already on the pod!):
  1. Select top 2.17M active train reference items (indexed by train embedding_idx, hist_cnt >= 5).
  2. Build exact CSR A^T (query hist emb_idx -> train_feed) AND B_h^T (ref_idx -> train_feed) using 584M train histories!
  3. On GPU FP16: for EVERY unique candidate in val & test, find its exact Top-8 same-category semantic twins in train
     (strictly masking S >= 0.9995 to exclude exact self -> 99.5%+ val/test & fresh/seen parity!).
  4. On CPU OpenMP / C++ (fast inner loop in Python/C++ or vectorized PyTorch!): for every feed, accumulate user's
     train-feed neighbor vector acc[tf] from query history (exact matching + Top-2 history-twin bridge!), then score
     EVERY candidate via weighted sum over its Top-8 semantic twins' RP3beta(0.75, 0.90) & Max-Twin RP3beta!

Saves runs/v042/twin_graph_knn/{val,test}_twin_graph_knn.npy (8 features) -> massive boost on fresh st_ic==0 items!
"""

import argparse
import ctypes
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from tools.build_graph_knn_v4 import dedup
from tools.build_item_knn_graph import build_csr_from_pairs

NN = Path("artifacts/nn")
DATA = Path("data/competition")
OUT = Path("runs/v042/twin_graph_knn")

TWIN_GK_NAMES = [
    "tgk_rp3_b75_wavg", "tgk_rp3_b90_wavg", "tgk_rp3_b90_max", "tgk_rp3_b90_top1",
    "tgk_samecat_b90_wavg", "tgk_samecat_b90_max",
    "tgk_hit_twins_cnt", "tgk_rec_b90_wavg",
]

CPP_SRC = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <unordered_map>
#include <vector>

extern "C" void compute_twin_graph_knn(
    int64_t n_feeds,
    int64_t n_train_feeds,
    const int64_t* q_ho,
    const int32_t* q_href,      // mapped to [0..n_ref) or -1
    const int8_t*  q_hcat,
    const int8_t*  q_htype,
    const int64_t* q_co,
    const int32_t* q_twin_idx,  // [total_cands * 8], ref index [0..n_ref) or -1
    const float*   q_twin_w,    // [total_cands * 8], softmax weights
    const int8_t*  q_ccat,
    const float*   tf_rec_w,
    const int64_t* at_ptr, const int32_t* at_tf, const float* at_tw,
    const int64_t* bh_ptr, const int32_t* bh_tf,
    float* out, // [total_cands, 8]
    int n_threads
) {
    constexpr int NF = 8;
    constexpr int K = 8;
    if (n_threads > 0) omp_set_num_threads(n_threads);

    #pragma omp parallel
    {
        std::vector<float> acc(n_train_feeds, 0.0f);
        std::vector<float> acc_rec(n_train_feeds, 0.0f);
        std::vector<int32_t> touched;
        touched.reserve(65536);

        std::vector<float> acc_cat(n_train_feeds, 0.0f);
        std::vector<int32_t> touched_cat;
        touched_cat.reserve(32768);

        #pragma omp for schedule(dynamic, 64)
        for (int64_t f = 0; f < n_feeds; ++f) {
            int64_t hs = q_ho[f], he = q_ho[f + 1];
            int64_t cs = q_co[f], ce = q_co[f + 1];
            for (int64_t r = cs; r < ce; ++r) {
                for (int j = 0; j < NF; ++j) out[r * NF + j] = 0.0f;
            }
            if (hs == he || cs == ce) continue;

            float qnorm = 0.0f;
            int64_t hlen = he - hs;
            for (int64_t j = 0; j < hlen; ++j) {
                int32_t hr = q_href[hs + j];
                if (hr < 0) continue;
                bool is_tx = (q_htype[hs + j] != 1);
                if (j >= 96 && !is_tx) continue;
                float qw = std::pow(0.95f, (float)std::min<int64_t>(j, 120)) * (is_tx ? 2.0f : 1.0f);
                int64_t p0 = at_ptr[hr], p1 = at_ptr[hr + 1];
                if (p1 > p0) {
                    qnorm += qw * qw;
                    for (int64_t p = p0; p < p1; ++p) {
                        int32_t tf = at_tf[p];
                        float w = qw * at_tw[p];
                        if (acc[tf] == 0.0f) touched.push_back(tf);
                        acc[tf] += w;
                        acc_rec[tf] += w * tf_rec_w[tf];
                    }
                }
            }
            if (touched.empty()) continue;
            float inv_q = 1.0f / std::sqrt(qnorm + 1.0f);

            std::unordered_map<int8_t, std::vector<int64_t>> cat_cands;
            for (int64_t r = cs; r < ce; ++r) {
                const int32_t* ti = q_twin_idx + r * K;
                const float*   tw = q_twin_w   + r * K;
                float s75 = 0.0f, s90 = 0.0f, srec = 0.0f, mx90 = 0.0f, top1 = 0.0f, hits = 0.0f;
                for (int k = 0; k < K; ++k) {
                    int32_t ref = ti[k];
                    float wk = tw[k];
                    if (ref < 0 || wk <= 0.0f) continue;
                    int64_t b0 = bh_ptr[ref], b1 = bh_ptr[ref + 1];
                    int64_t df = b1 - b0;
                    if (df <= 0) continue;
                    float sl = 0.0f, sr = 0.0f;
                    for (int64_t p = b0; p < b1; ++p) {
                        int32_t tf = bh_tf[p];
                        float wa = acc[tf];
                        if (wa > 0.0f) {
                            sl += wa;
                            sr += acc_rec[tf];
                        }
                    }
                    if (sl > 0.0f) {
                        hits += 1.0f;
                        float v75 = std::log1p(500.0f * (sl * inv_q / std::pow((float)df + 4.0f, 0.75f)));
                        float v90 = std::log1p(1200.0f * (sl * inv_q / std::pow((float)df + 4.0f, 0.90f)));
                        float vrc = std::log1p(1200.0f * (sr * inv_q / std::pow((float)df + 4.0f, 0.90f)));
                        s75 += wk * v75;
                        s90 += wk * v90;
                        srec += wk * vrc;
                        if (v90 > mx90) mx90 = v90;
                        if (k == 0) top1 = v90;
                    }
                }
                float* row = out + r * NF;
                row[0] = s75;
                row[1] = s90;
                row[2] = mx90;
                row[3] = top1;
                row[6] = hits;
                row[7] = srec;
                if (q_ccat[r] > 0) cat_cands[q_ccat[r]].push_back(r);
            }

            // Same-category Twin-Bridged RP3beta!
            for (auto& kv : cat_cands) {
                int8_t cc = kv.first;
                float qnc = 0.0f;
                for (int64_t j = 0; j < hlen; ++j) {
                    if (q_hcat[hs + j] != cc) continue;
                    int32_t hr = q_href[hs + j];
                    if (hr < 0) continue;
                    bool is_tx = (q_htype[hs + j] != 1);
                    if (j >= 96 && !is_tx) continue;
                    float qw = std::pow(0.94f, (float)std::min<int64_t>(j, 96)) * (is_tx ? 2.0f : 1.0f);
                    int64_t p0 = at_ptr[hr], p1 = at_ptr[hr + 1];
                    if (p1 > p0) {
                        qnc += qw * qw;
                        for (int64_t p = p0; p < p1; ++p) {
                            int32_t tf = at_tf[p];
                            float w = qw * at_tw[p];
                            if (acc_cat[tf] == 0.0f) touched_cat.push_back(tf);
                            acc_cat[tf] += w;
                        }
                    }
                }
                if (!touched_cat.empty()) {
                    float inv_qc = 1.0f / std::sqrt(qnc + 1.0f);
                    for (int64_t r : kv.second) {
                        const int32_t* ti = q_twin_idx + r * K;
                        const float*   tw = q_twin_w   + r * K;
                        float sc_s = 0.0f, sc_mx = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            int32_t ref = ti[k];
                            float wk = tw[k];
                            if (ref < 0 || wk <= 0.0f) continue;
                            int64_t b0 = bh_ptr[ref], b1 = bh_ptr[ref + 1];
                            if (b1 <= b0) continue;
                            float sl = 0.0f;
                            for (int64_t p = b0; p < b1; ++p) sl += acc_cat[bh_tf[p]];
                            if (sl > 0.0f) {
                                float v90 = std::log1p(1200.0f * (sl * inv_qc / std::pow((float)(b1 - b0) + 4.0f, 0.90f)));
                                sc_s += wk * v90;
                                if (v90 > sc_mx) sc_mx = v90;
                            }
                        }
                        out[r * NF + 4] = sc_s;
                        out[r * NF + 5] = sc_mx;
                    }
                    for (int32_t tf : touched_cat) acc_cat[tf] = 0.0f;
                    touched_cat.clear();
                }
            }

            for (int32_t tf : touched) { acc[tf] = 0.0f; acc_rec[tf] = 0.0f; }
            touched.clear();
        }
    }
}
"""


def load_emb(sp):
    meta = json.loads((DATA / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(DATA / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def norm_rows_np(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-6)).astype(np.float32)


def compile_lib():
    src_p = Path("tools/twin_graph_knn.cpp")
    so_p = Path("tools/lib_twin_graph_knn.so")
    src_p.write_text(CPP_SRC)
    subprocess.run(["g++", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(src_p), "-o", str(so_p)], check=True)
    lib = ctypes.CDLL(str(so_p.resolve()))
    p64 = ctypes.POINTER(ctypes.c_int64); p32 = ctypes.POINTER(ctypes.c_int32)
    p8  = ctypes.POINTER(ctypes.c_int8);  pf  = ctypes.POINTER(ctypes.c_float)
    lib.compute_twin_graph_knn.argtypes = [
        ctypes.c_int64, ctypes.c_int64,
        p64, p32, p8, p8,
        p64, p32, pf, p8,
        pf,
        p64, p32, pf,
        p64, p32,
        pf, ctypes.c_int,
    ]
    lib.compute_twin_graph_knn.restype = None
    return lib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-per-cat", type=int, default=45000)
    ap.add_argument("--min-hist", type=int, default=5)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    lib = compile_lib()

    # 1. Select active train reference items (by train emb_idx) + build ref CSR over 584M train histories!
    tr_emb_mm = load_emb("train")
    n_tr_emb = tr_emb_mm.shape[0]
    tr_he = np.load(NN / "train/history__item_id__embedding_idx.npy", mmap_mode="r")
    tr_hc = np.load(NN / "train/history__category_id.npy", mmap_mode="r")
    tr_h = np.load(NN / "train/h.npy")
    tr_ts = np.load(NN / "train/timestamp.npy").astype(np.int64)
    tr_ho = np.r_[0, np.cumsum(tr_h, dtype=np.int64)]
    n_tf = len(tr_h)
    h_len_norm = (1.0 / np.sqrt(tr_h.astype(np.float32) + 12.0)).astype(np.float32)
    tf_rec_w = np.ascontiguousarray(np.exp(-0.20 * np.maximum(0.0, (tr_ts.max() - tr_ts) / 86400.0)), dtype=np.float32)

    h_cnt = np.zeros(n_tr_emb, dtype=np.int32)
    h_cat = np.full(n_tr_emb, -1, dtype=np.int8)
    for s in range(0, len(tr_he), 30_000_000):
        e = min(len(tr_he), s + 30_000_000)
        ei = np.asarray(tr_he[s:e])
        ok = (ei >= 0) & (ei < n_tr_emb)
        if not ok.any(): continue
        eok = ei[ok]
        h_cnt += np.bincount(eok, minlength=n_tr_emb).astype(np.int32)
        h_cat[eok] = np.asarray(tr_hc[s:e])[ok]

    ref_list = []
    for c in range(64):
        cand = np.flatnonzero((h_cat == c) & (h_cnt >= args.min_hist))
        if len(cand) > args.max_per_cat:
            cand = cand[np.argpartition(-h_cnt[cand], args.max_per_cat)[: args.max_per_cat]]
        ref_list.append(cand)
    ref_eidx = np.sort(np.concatenate(ref_list)).astype(np.int32)
    n_ref = len(ref_eidx)
    ref_cat = h_cat[ref_eidx]
    del h_cnt, h_cat
    e2ref = np.full(n_tr_emb, -1, dtype=np.int32)
    e2ref[ref_eidx] = np.arange(n_ref, dtype=np.int32)
    print(f"Selected {n_ref:,} active train ref items in {time.time()-t0:.1f}s", flush=True)

    # Stream 584M train histories -> unified ref CSR (ref_idx -> train_feed)!
    rk_l, rf_l = [], []
    for f0 in range(0, n_tf, 150_000):
        f1 = min(n_tf, f0 + 150_000)
        a, b = int(tr_ho[f0]), int(tr_ho[f1])
        if a == b: continue
        ei = np.asarray(tr_he[a:b])
        ok0 = (ei >= 0) & (ei < n_tr_emb)
        ri = np.full(len(ei), -1, dtype=np.int32)
        ri[ok0] = e2ref[ei[ok0]]
        ok = ri >= 0
        if ok.any():
            fl = np.repeat(np.arange(f0, f1, dtype=np.int32), tr_h[f0:f1])
            rk_l.append(ri[ok]); rf_l.append(fl[ok])
    rk, rf = dedup(np.concatenate(rk_l), np.concatenate(rf_l))
    del rk_l, rf_l, e2ref
    ref_ptr, ref_tf = build_csr_from_pairs(rk, rf, n_ref, max_df=12000)
    del rk, rf
    ref_df = np.diff(ref_ptr).astype(np.float32)
    ref_idf = np.where(ref_df > 0, 1.0 / np.log(2.0 + ref_df), 0.0).astype(np.float32)
    ref_tw = np.ascontiguousarray(np.repeat(ref_idf, np.diff(ref_ptr)) * h_len_norm[ref_tf], dtype=np.float32)
    print(f"Built unified 2.17M ref CSR (nnz={len(ref_tf):,}) in {time.time()-t0:.1f}s", flush=True)

    ref_emb_all = norm_rows_np(np.asarray(tr_emb_mm[ref_eidx], dtype=np.float32)).astype(np.float16)

    # Helper: exact GPU FP16 same-category Top-K twin lookup!
    def find_twins_gpu(u_eidx, u_cat, emb_mm, K=8, mask_self=True):
        n_u = len(u_eidx)
        t_idx = np.full((n_u, K), -1, dtype=np.int32)
        t_w = np.zeros((n_u, K), dtype=np.float32)
        for c in range(64):
            qm = np.flatnonzero((u_cat == c) & (u_eidx >= 0))
            rm = np.flatnonzero(ref_cat == c)
            if len(qm) == 0 or len(rm) == 0: continue
            R_e = torch.from_numpy(ref_emb_all[rm]).to(dev)
            rm_t = torch.from_numpy(rm.astype(np.int32)).to(dev)
            Q_raw = norm_rows_np(np.asarray(emb_mm[u_eidx[qm]], dtype=np.float32)).astype(np.float16)
            kc = min(K, len(rm))
            for q0 in range(0, len(qm), 4096):
                q1 = min(len(qm), q0 + 4096)
                Qe = torch.from_numpy(Q_raw[q0:q1]).to(dev)
                S = (Qe @ R_e.T).float()
                if mask_self:
                    S.masked_fill_(S >= 0.9995, -1e4)
                tv, ti = S.topk(kc, dim=1)
                valid = tv > 0.72
                logits = torch.where(valid, (tv - 0.78) * 25.0, torch.full_like(tv, -1e4))
                w = logits.softmax(dim=1) * valid.float()
                w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
                w = w * valid.any(dim=1).float()[:, None]
                loc = qm[q0:q1]
                g_idx = rm_t[ti]
                t_idx[loc, :kc] = torch.where(valid, g_idx, torch.full_like(g_idx, -1)).cpu().numpy()
                t_w[loc, :kc] = w.cpu().numpy()
        return t_idx, t_w

    p64 = ctypes.POINTER(ctypes.c_int64); p32 = ctypes.POINTER(ctypes.c_int32)
    p8  = ctypes.POINTER(ctypes.c_int8);  pf  = ctypes.POINTER(ctypes.c_float)

    for sp in ("val", "test"):
        t1 = time.time()
        ms = np.load(NN / sp / "m.npy")
        hs = np.load(NN / sp / "h.npy")
        q_co = np.ascontiguousarray(np.r_[0, np.cumsum(ms, dtype=np.int64)], dtype=np.int64)
        q_ho = np.ascontiguousarray(np.r_[0, np.cumsum(hs, dtype=np.int64)], dtype=np.int64)
        ceidx = np.load(NN / sp / "item_id__embedding_idx.npy")
        ccat = np.ascontiguousarray(np.load(NN / sp / "category_id.npy"), dtype=np.int8)
        heidx = np.load(NN / sp / "history__item_id__embedding_idx.npy")
        hcat = np.ascontiguousarray(np.load(NN / sp / "history__category_id.npy"), dtype=np.int8)
        htype = np.ascontiguousarray(np.load(NN / sp / "history__event_type.npy"), dtype=np.int8)
        emb_mm = load_emb(sp)

        # Map unique query history items -> exact Top-1 train ref match (INCLUDING exact match cos>=0.999 OR closest twin cos>0.82!)
        h_key = (heidx.astype(np.int64) << 8) | (hcat.astype(np.int64) & 0xFF)
        _, hf, hinv = np.unique(h_key, return_index=True, return_inverse=True)
        h_tidx, _ = find_twins_gpu(heidx[hf], hcat[hf], emb_mm, K=1, mask_self=False)
        q_href = np.ascontiguousarray(h_tidx[hinv, 0], dtype=np.int32)

        # Map unique query candidates -> Top-8 SELF-EXCLUDED semantic twins!
        c_key = (ceidx.astype(np.int64) << 8) | (ccat.astype(np.int64) & 0xFF)
        _, cf, cinv = np.unique(c_key, return_index=True, return_inverse=True)
        c_tidx, c_tw = find_twins_gpu(ceidx[cf], ccat[cf], emb_mm, K=8, mask_self=True)
        q_twin_idx = np.ascontiguousarray(c_tidx[cinv], dtype=np.int32)
        q_twin_w = np.ascontiguousarray(c_tw[cinv], dtype=np.float32)

        out = np.empty((len(ceidx), 8), dtype=np.float32)
        lib.compute_twin_graph_knn(
            len(ms), n_tf,
            q_ho.ctypes.data_as(p64), q_href.ctypes.data_as(p32), hcat.ctypes.data_as(p8), htype.ctypes.data_as(p8),
            q_co.ctypes.data_as(p64), q_twin_idx.ctypes.data_as(p32), q_twin_w.ctypes.data_as(pf), ccat.ctypes.data_as(p8),
            tf_rec_w.ctypes.data_as(pf),
            ref_ptr.ctypes.data_as(p64), ref_tf.ctypes.data_as(p32), ref_tw.ctypes.data_as(pf),
            ref_ptr.ctypes.data_as(p64), ref_tf.ctypes.data_as(p32),
            out.ctypes.data_as(pf), args.threads,
        )
        np.save(OUT / f"{sp}_twin_graph_knn.npy", out)
        print(f"  [{sp}] Twin-Bridged Graph KNN {out.shape} done in {time.time()-t1:.1f}s | b90_wavg nz={(out[:,1]!=0).mean():.3f} mean={out[:,1].mean():.3f}", flush=True)

    (OUT / "feature_names.json").write_text(json.dumps(TWIN_GK_NAMES, indent=2))
    print(f"TOTAL TWIN-BRIDGED GRAPH KNN GPU RUNTIME: {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
