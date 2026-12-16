#!/usr/bin/env python3
"""Probe #19: Granular User-History Event-Type (`fav`/`contact`/`order`/`search`/`sim`/`last1`/`last3`)
+ Re-Impression-by-ET + Within-Category Embedding Centroid Geometry!

Measures exact residual z-stat over `v060_FINAL` (`ALL` and `LATE`) in ~15s (<3 GB RAM, 4 threads),
and exports `val_hgran20.npy` & `test_hgran20.npy` for Stage-2 + Tree Sniper v5!
"""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
DATA = ROOT / "data/competition"
SCRATCH = ROOT / "scratch/gpu_v060"
ASSETS = ROOT / "scratch/v070_assets"
OUT = ASSETS / "hgran20_v1"
OUT.mkdir(parents=True, exist_ok=True)

from avito.megaranker_v2 import val_splits


FEAT_NAMES = [
    "cos_last1", "cos_last3_max", "cos_last5_mean", "cos_last1_minus_all",
    "cos_et4_fav_max", "cos_et4_fav_mean", "cos_et23_cnt_max", "cos_et5689_ord_max",
    "cos_es2_search_max", "cos_es4_sim_max", "cos_es1_feed_max", "cos_search_minus_feed",
    "same_cat_last1", "same_cat_et4_fav", "same_cat_es2_search", "same_cat_et5689_ord",
    "reimp_et1_clk", "reimp_et4_fav", "reimp_et23_cnt", "cos_cat_centroid",
]


def extract_hgran20(split: str) -> np.ndarray:
    t0 = time.time()
    sd = NN / split
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    c_iid = np.load(sd / "item_id.npy")
    c_cat = np.load(sd / "category_id.npy")
    c_ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)

    h_iid = np.load(sd / "history__item_id.npy")
    h_cat = np.load(sd / "history__category_id.npy")
    h_et = np.load(sd / "history__event_type.npy")
    h_es = np.load(sd / "history__event_source.npy")
    h_ei = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)

    meta = json.loads((DATA / split / "item_embeddings/data.meta").read_text())
    emb = np.memmap(DATA / split / "item_embeddings/data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))

    co_m = np.r_[0, np.cumsum(m, dtype=np.int64)]
    co_h = np.r_[0, np.cumsum(h, dtype=np.int64)]
    N = int(co_m[-1])
    out = np.zeros((N, 20), dtype=np.float32)

    for f in range(len(m)):
        ms, me = int(co_m[f]), int(co_m[f + 1])
        hs, he = int(co_h[f]), int(co_h[f + 1])
        M = me - ms
        H = he - hs

        cei = c_ei[ms:me]
        c_ok = cei >= 0
        ce = np.asarray(emb[np.maximum(cei, 0)], dtype=np.float32)
        ce /= np.maximum(np.linalg.norm(ce, axis=1, keepdims=True), 1e-6)
        ce *= c_ok[:, None].astype(np.float32)
        ccat = c_cat[ms:me]
        ciid = c_iid[ms:me]

        # Col 19: within-(feed, category) centroid cosine (leave-one-out!)
        if M > 1:
            uc, inv, cnt = np.unique(ccat, return_inverse=True, return_counts=True)
            for ui in range(len(uc)):
                if cnt[ui] > 1:
                    idx = np.flatnonzero(inv == ui)
                    sum_e = ce[idx].sum(axis=0, keepdims=True)
                    loo_mu = (sum_e - ce[idx]) / max(len(idx) - 1, 1)
                    loo_mu /= np.maximum(np.linalg.norm(loo_mu, axis=1, keepdims=True), 1e-6)
                    out[ms + idx, 19] = (ce[idx] * loo_mu).sum(axis=1)

        if H == 0:
            continue

        # Note: history is stored newest-first (index 0 = most recent event!)
        hei = h_ei[hs:he]
        h_ok = hei >= 0
        he_emb = np.asarray(emb[np.maximum(hei, 0)], dtype=np.float32)
        he_emb /= np.maximum(np.linalg.norm(he_emb, axis=1, keepdims=True), 1e-6)
        he_emb *= h_ok[:, None].astype(np.float32)

        het = h_et[hs:he]
        hes = h_es[hs:he]
        hcat = h_cat[hs:he]
        hiid = h_iid[hs:he]

        cos = ce @ he_emb.T  # [M, H]
        cos_v = np.where(h_ok[None, :], cos, -2.0)
        all_mean = np.where(h_ok.any(), np.where(h_ok[None, :], cos, 0.0).sum(1) / max(int(h_ok.sum()), 1), 0.0)

        blk = out[ms:me]
        # Recency (index 0 is newest!)
        if h_ok[0]:
            blk[:, 0] = cos[:, 0]
        k3 = min(3, H)
        if h_ok[:k3].any():
            blk[:, 1] = np.maximum(cos_v[:, :k3].max(axis=1), 0.0)
        k5 = min(5, H)
        if h_ok[:k5].any():
            blk[:, 2] = np.where(h_ok[None, :k5], cos[:, :k5], 0.0).sum(1) / max(int(h_ok[:k5].sum()), 1)
        blk[:, 3] = blk[:, 0] - all_mean

        # Event-type masks
        m_fav = (het == 4) & h_ok
        m_cnt = ((het == 2) | (het == 3)) & h_ok
        m_ord = ((het == 5) | (het == 6) | (het == 8) | (het == 9)) & h_ok
        m_src = (hes == 2) & h_ok
        m_sim = (hes == 4) & h_ok
        m_fed = (hes == 1) & h_ok

        if m_fav.any():
            blk[:, 4] = np.maximum(cos[:, m_fav].max(axis=1), 0.0)
            blk[:, 5] = cos[:, m_fav].mean(axis=1)
        if m_cnt.any():
            blk[:, 6] = np.maximum(cos[:, m_cnt].max(axis=1), 0.0)
        if m_ord.any():
            blk[:, 7] = np.maximum(cos[:, m_ord].max(axis=1), 0.0)
        if m_src.any():
            blk[:, 8] = np.maximum(cos[:, m_src].max(axis=1), 0.0)
        if m_sim.any():
            blk[:, 9] = np.maximum(cos[:, m_sim].max(axis=1), 0.0)
        if m_fed.any():
            blk[:, 10] = np.maximum(cos[:, m_fed].max(axis=1), 0.0)
        blk[:, 11] = blk[:, 8] - blk[:, 10]

        # Category matches by granular intent
        blk[:, 12] = (ccat == hcat[0]).astype(np.float32)
        if (het == 4).any():
            blk[:, 13] = np.isin(ccat, hcat[het == 4]).astype(np.float32)
        if (hes == 2).any():
            blk[:, 14] = np.isin(ccat, hcat[hes == 2]).astype(np.float32)
        if ((het == 5) | (het == 6) | (het == 8) | (het == 9)).any():
            blk[:, 15] = np.isin(ccat, hcat[(het == 5) | (het == 6) | (het == 8) | (het == 9)]).astype(np.float32)

        # Exact re-impression separated by event type!
        if (het == 1).any():
            blk[:, 16] = np.isin(ciid, hiid[het == 1]).astype(np.float32)
        if (het == 4).any():
            blk[:, 17] = np.isin(ciid, hiid[het == 4]).astype(np.float32)
        if ((het == 2) | (het == 3)).any():
            blk[:, 18] = np.isin(ciid, hiid[(het == 2) | (het == 3)]).astype(np.float32)

    print(f"  [hgran20:{split:4s}] shape={out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


def main():
    Xv = extract_hgran20("val")
    v60 = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    y = np.load(NN / "val/target.npy").astype(np.float64)
    m = np.load(NN / "val/m.npy").astype(np.int32)
    _, _, late = val_splits(str(NN))
    late_r = np.repeat(late, m)
    co = np.r_[0, np.cumsum(m)]; st = co[:-1]
    mx = np.repeat(np.maximum.reduceat(v60, st), m)
    ex = np.exp(v60 - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st), m)
    K = np.repeat(np.add.reduceat(y, st), m)
    resid = y - K * p
    var = K * p * (1.0 - p)

    print("\n=== PROBE #19 RESIDUAL Z-STATS OVER v060_FINAL (ALL & LATE) ===")
    strong = 0
    for j, nm in enumerate(FEAT_NAMES):
        a = Xv[:, j].astype(np.float64)
        mu = np.repeat(np.add.reduceat(a, st) / m, m)
        sd = np.repeat(np.sqrt(np.add.reduceat((a - mu) ** 2, st) / m) + 1e-6, m)
        fz = (a - mu) / sd
        za = (fz * resid).sum() / np.sqrt(((fz ** 2) * var).sum() + 1e-9)
        zl = (fz[late_r] * resid[late_r]).sum() / np.sqrt(((fz[late_r] ** 2) * var[late_r]).sum() + 1e-9)
        nz = 100.0 * (np.abs(a) > 1e-6).mean()
        flag = "  <-- STRONG!" if (abs(za) >= 2.0 or abs(zl) >= 2.0) else ""
        if flag:
            strong += 1
        print(f"  [{j:2d}] {nm:22s}: nz={nz:5.1f}% | z_ALL={za:+6.2f} | z_LATE={zl:+6.2f}{flag}", flush=True)

    np.save(OUT / "val_hgran20.npy", Xv)
    if strong > 0:
        Xt = extract_hgran20("test")
        np.save(OUT / "test_hgran20.npy", Xt)
        print(f"[SAVED hgran20 ({strong} strong cols!) to {OUT}]", flush=True)


if __name__ == "__main__":
    main()
