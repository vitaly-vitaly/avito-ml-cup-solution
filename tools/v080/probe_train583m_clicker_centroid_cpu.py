#!/usr/bin/env python3
"""Low-RAM (< 4 GiB) Breakthrough Research Probe:
`583M Train-History` Clicker-Centroid User-Embedding Similarity + Multi-Event-Type Intent Centroids!

Why this is a genuinely NEW collaborative-filtering signal (100% train-only, ZERO val/test leaks!):
  - In our same-split probe (only 14k val users), `clicker_centroid_uemb_cos` ALREADY hit `+2.77σ` above
    LIVE 0.40386 on just `3.8%` coverage!
  - In `train` (`3,151,208` feeds = 220x more users, `583M` history events!), each candidate item `i` that
    appeared in `train` user histories has a rich set of users `U(i)` who clicked/contacted it!
  - By streaming `train` in 500k-feed chunks (< 3 GiB RAM!) and accumulating ONLY for the ~1.5M unique
    candidate items appearing in `val` or `test`:
      1. `u_centroid_all(i)`: mean `user_embedding` of all train users who interacted with item `i`
      2. `u_centroid_rec(i)`: recency-weighted (`pos_in_h < 20`) mean `user_embedding`
      3. `u_centroid_hi(i)`: high-intent (`event_type >= 2`: fav/contact/call/msg) mean `user_embedding`
      4. `u_centroid_click(i)`: actual `train` feed `target == 1` clickers' mean `user_embedding`!
  - At query time on `val`/`test`, compute exact `cos(user_embedding(u), u_centroid_*(i))` + `log1p(count)`
    + `centroid_coherence` (norm / count = how tightly-clustered item `i`'s audience is!)
  - Measure orthogonal z-score strictly ABOVE `LIVE 0.40386` (ALL, LATE, FRESH, ~CP) + exact val/test parity!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "8")
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
OUT80 = ROOT / "scratch/v080"
FRESH = OUT80 / "freshpack"

from avito.megaranker_v2 import val_splits
from tools.audit_and_build_v053 import load_all_assets
from tools.make_sub_v043 import fc


def ortho_z(feat: np.ndarray, live_s: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray, fr_row: np.ndarray, row_sub: np.ndarray | None = None):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    fz = np.zeros(len(feat), dtype=np.float64)
    f64 = np.nan_to_num(feat.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    for f in np.flatnonzero(mask_f):
        s, e = int(co[f]), int(co[f + 1])
        bf = f64[s:e]; fr = fr_row[s:e]
        for grp in (fr, ~fr):
            if grp.sum() >= 2:
                v = bf[grp]
                sd = v.std()
                if sd > 1e-6:
                    fz[s:e][grp] = np.clip((v - v.mean()) / sd, -5.0, 5.0)
    if row_sub is not None:
        fz = np.where(row_sub, fz, 0.0)
    g_feed = []
    for f in np.flatnonzero(mask_f):
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        K = yf.sum()
        if K <= 0:
            continue
        sf = live_s[s:e]
        ex = np.exp(sf - sf.max())
        p = ex / ex.sum()
        g_feed.append(float(np.dot(fz[s:e], yf / K - p)))
    g = np.array(g_feed)
    return float(g.mean() / max(g.std() / np.sqrt(len(g)), 1e-12))


def main():
    t0 = time.time()
    ci_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    ci_t = np.load(NN / "test/item_id.npy").astype(np.int64)
    vocab = np.unique(np.concatenate([ci_v, ci_t]))
    n_v = len(vocab)
    print(f"[VOCAB] unique val+test candidate items = {n_v:,} (centroid buffer = {n_v*128*4/1e6:.1f} MB each)", flush=True)

    # Accumulators: (1) train 583M history all-events, (2) train 583M recent(<20), (3) train 583M high-intent(et>=2), (4) train feed target==1 clickers!
    sum_all = np.zeros((n_v, 128), dtype=np.float32); cnt_all = np.zeros(n_v, dtype=np.float32)
    sum_rec = np.zeros((n_v, 128), dtype=np.float32); cnt_rec = np.zeros(n_v, dtype=np.float32)
    sum_hi  = np.zeros((n_v, 128), dtype=np.float32); cnt_hi  = np.zeros(n_v, dtype=np.float32)
    sum_clk = np.zeros((n_v, 128), dtype=np.float32); cnt_clk = np.zeros(n_v, dtype=np.float32)

    sd = NN / "train"
    m_tr = np.load(sd / "m.npy").astype(np.int32)
    h_tr = np.load(sd / "h.npy").astype(np.int32)
    u_tr = np.load(sd / "user_id.npy").astype(np.int64)
    ts_tr = np.load(sd / "timestamp.npy").astype(np.int64)
    co_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    ho_tr = np.r_[0, np.cumsum(h_tr, dtype=np.int64)]
    uemb_mm = np.load(sd / "user_embedding.npy", mmap_mode="r")
    hi_mm = np.load(sd / "history__item_id.npy", mmap_mode="r")
    het_mm = np.load(sd / "history__event_type.npy", mmap_mode="r")
    ci_mm = np.load(sd / "item_id.npy", mmap_mode="r")
    y_mm = np.load(sd / "target.npy", mmap_mode="r")

    # Keep latest feed per known user for history accumulation (deduplicates user history!)
    keep_f = np.ones(len(m_tr), dtype=bool)
    kn = np.flatnonzero(u_tr > 0)
    ord_u = np.lexsort((kn, ts_tr[kn], u_tr[kn]))
    ks = kn[ord_u]; us = u_tr[ks]
    is_last = np.r_[us[:-1] != us[1:], True]
    keep_f[ks[~is_last]] = False
    print(f"[TRAIN] {len(m_tr):,} feeds ({keep_f.sum():,} latest-per-user history sources). Streaming in 400k chunks...", flush=True)

    chunk_f = 400_000
    for f0 in range(0, len(m_tr), chunk_f):
        f1 = min(len(m_tr), f0 + chunk_f)
        # Unit-normalize chunk user embeddings
        ue = np.asarray(uemb_mm[f0:f1], dtype=np.float32)
        un = np.linalg.norm(ue, axis=1, keepdims=True)
        uok = (un[:, 0] > 1e-6)
        uu = np.where(un > 1e-6, ue / np.maximum(un, 1e-6), 0.0)

        # (A) Train feed target==1 clickers
        r0, r1 = int(co_tr[f0]), int(co_tr[f1])
        yc = np.asarray(y_mm[r0:r1], dtype=np.int8)
        pos_rel = np.flatnonzero(yc > 0)
        if len(pos_rel) > 0:
            mc = m_tr[f0:f1]
            floc_c = np.repeat(np.arange(f1 - f0, dtype=np.int32), mc)[pos_rel]
            ok_p = uok[floc_c]
            if ok_p.any():
                c_ids = np.asarray(ci_mm[r0:r1], dtype=np.int64)[pos_rel[ok_p]]
                p_idx = np.searchsorted(vocab, c_ids)
                hit = (p_idx < n_v) & (vocab[np.minimum(p_idx, n_v - 1)] == c_ids)
                if hit.any():
                    vi = p_idx[hit]; fl = floc_c[ok_p][hit]
                    np.add.at(sum_clk, vi, uu[fl])
                    np.add.at(cnt_clk, vi, 1.0)

        # (B) Train 583M history events (deduplicated latest feed per user)
        h0, h1 = int(ho_tr[f0]), int(ho_tr[f1])
        hc = h_tr[f0:f1]
        kf = keep_f[f0:f1] & uok & (hc > 0)
        if kf.any():
            floc_h = np.repeat(np.arange(f1 - f0, dtype=np.int32), hc)
            h_keep = kf[floc_h]
            hi_c = np.asarray(hi_mm[h0:h1], dtype=np.int64)
            # Match to vocab FIRST to shrink array ~20x before indexing!
            p_idx = np.searchsorted(vocab, hi_c)
            hit = h_keep & (p_idx < n_v) & (vocab[np.minimum(p_idx, n_v - 1)] == hi_c)
            if hit.any():
                vi = p_idx[hit]
                fl = floc_h[hit]
                # Compute pos_in_h for hit rows
                h_starts = np.r_[0, np.cumsum(hc, dtype=np.int64)[:-1]]
                pos_h = np.flatnonzero(hit) - h_starts[fl]
                et_h = np.asarray(het_mm[h0:h1], dtype=np.int8)[hit]
                vecs = uu[fl]
                np.add.at(sum_all, vi, vecs); np.add.at(cnt_all, vi, 1.0)
                rm = pos_h < 20
                if rm.any():
                    np.add.at(sum_rec, vi[rm], vecs[rm]); np.add.at(cnt_rec, vi[rm], 1.0)
                hm = et_h >= 2
                if hm.any():
                    np.add.at(sum_hi, vi[hm], vecs[hm]); np.add.at(cnt_hi, vi[hm], 1.0)
        print(f"  [chunk {f1:,}/{len(m_tr):,}] {time.time()-t0:.1f}s | cov_all={(cnt_all>0).mean()*100:.1f}% cov_clk={(cnt_clk>0).mean()*100:.1f}%", flush=True)

    # Normalize centroids + compute audience coherence (||sum|| / cnt)!
    def finalize_centroid(s_mat, c_vec):
        nrm = np.linalg.norm(s_mat, axis=1)
        coh = np.where(c_vec >= 2.0, nrm / np.maximum(c_vec, 1.0), 0.0).astype(np.float32)
        unit = np.where((nrm > 1e-6)[:, None], s_mat / np.maximum(nrm[:, None], 1e-6), 0.0).astype(np.float32)
        return unit, coh

    u_all, coh_all = finalize_centroid(sum_all, cnt_all); del sum_all
    u_rec, coh_rec = finalize_centroid(sum_rec, cnt_rec); del sum_rec
    u_hi,  coh_hi  = finalize_centroid(sum_hi,  cnt_hi);  del sum_hi
    u_clk, coh_clk = finalize_centroid(sum_clk, cnt_clk); del sum_clk

    def score_split(sp: str):
        sd_s = NN / sp
        ms = np.load(sd_s / "m.npy").astype(np.int32)
        cis = np.load(sd_s / "item_id.npy").astype(np.int64)
        idx = np.searchsorted(vocab, cis)
        ue = np.load(sd_s / "user_embedding.npy").astype(np.float32)
        un = np.linalg.norm(ue, axis=1, keepdims=True)
        uu = np.where(un > 1e-6, ue / np.maximum(un, 1e-6), 0.0)
        uok = np.repeat(un[:, 0] > 1e-6, ms)
        cf = np.repeat(np.arange(len(ms), dtype=np.int32), ms)

        def dot_c(umat, cvec):
            out = np.zeros(len(cis), dtype=np.float32)
            # Chunked dot to stay < 1 GB RAM
            for s0 in range(0, len(cis), 500_000):
                e0 = min(s0 + 500_000, len(cis))
                out[s0:e0] = np.einsum("ij,ij->i", uu[cf[s0:e0]], umat[idx[s0:e0]])
            return np.where((cvec[idx] > 0) & uok, out, 0.0)

        c_all_cos = dot_c(u_all, cnt_all)
        c_rec_cos = dot_c(u_rec, cnt_rec)
        c_hi_cos  = dot_c(u_hi,  cnt_hi)
        c_clk_cos = dot_c(u_clk, cnt_clk)
        # Bayesian smoothed cosine (shrinks 1-count noisy centroids toward 0!)
        c_all_sm = c_all_cos * (cnt_all[idx] / (cnt_all[idx] + 3.0))
        c_clk_sm = c_clk_cos * (cnt_clk[idx] / (cnt_clk[idx] + 2.0))
        c_hi_sm  = c_hi_cos  * (cnt_hi[idx]  / (cnt_hi[idx]  + 2.0))
        c_rec_sm = c_rec_cos * (cnt_rec[idx] / (cnt_rec[idx] + 2.0))
        feats = np.column_stack([
            c_all_cos, c_all_sm, coh_all[idx],
            c_rec_cos, c_rec_sm,
            c_hi_cos,  c_hi_sm,
            c_clk_cos, c_clk_sm, coh_clk[idx],
        ]).astype(np.float32)
        return feats

    fv = score_split("val")
    ft = score_split("test")
    names = ["tr_uall_cos", "tr_uall_sm", "tr_uall_coh", "tr_urec_cos", "tr_urec_sm",
             "tr_uhi_cos", "tr_uhi_sm", "tr_uclk_cos", "tr_uclk_sm", "tr_uclk_coh"]

    ctx = load_all_assets()
    A = ctx["A"]
    y_v, m_v = A["y_v"], A["m_v"]
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    fr_t = (np.load(NN / "test/st_ic.npy") == 0)
    has_v = A["has_v"] > 0.5
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0
    live_v = fc(np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64), m_v)

    print(f"\n=== 583M TRAIN-ONLY CLICKER-CENTROID USER-SIMILARITY AUDIT (ABOVE LIVE 0.40386!) ===", flush=True)
    for j, nm in enumerate(names):
        av, at = fv[:, j], ft[:, j]
        z_all = ortho_z(av, live_v, y_v, m_v, all_v, fr_v)
        z_la  = ortho_z(av, live_v, y_v, m_v, late_v, fr_v)
        z_fr  = ortho_z(av, live_v, y_v, m_v, all_v, fr_v, row_sub=fr_v)
        z_ncp = ortho_z(av, live_v, y_v, m_v, all_v, fr_v, row_sub=~has_v)
        print(f"  {nm:14s} | z_ALL={z_all:+6.2f}σ z_LA={z_la:+6.2f}σ z_FR={z_fr:+6.2f}σ z_~CP={z_ncp:+6.2f}σ | "
              f"cov v={100*(av!=0).mean():4.1f}% t={100*(at!=0).mean():4.1f}% | fr_cov v={100*(av[fr_v]!=0).mean():4.1f}% t={100*(at[fr_t]!=0).mean():4.1f}%", flush=True)

    np.save(FRESH / "val_tr583m_clicker_uemb10.npy", fv)
    np.save(FRESH / "test_tr583m_clicker_uemb10.npy", ft)
    print(f"\n[SAVED] {FRESH}/{{val,test}}_tr583m_clicker_uemb10.npy in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
