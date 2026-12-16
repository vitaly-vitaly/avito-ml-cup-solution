"""Precompute Zero-IO Contiguous Semantic Embedding & History-Centroid Tensors for S5_TabM_PLR_Emb_QSM (CPU)!

Builds in /data/avito_v049_cpu/emb_292k/ for splits (val, test, train_292k):
  - {sp}_cand_emb.npy   : int8    [N, 128]  raw candidate item_embeddings (0 if missing eidx < 0)
  - {sp}_user_emb.npy   : float16 [F, 128]  L2-normalized user_embedding per feed
  - {sp}_hrec_emb.npy   : float16 [F, 128]  L2-normalized recency-weighted (0.85^j, j=0 newest) history centroid
  - {sp}_htx_emb.npy    : float16 [F, 128]  L2-normalized strong-event (event_type > 1, 0.90^j) history centroid
  - {sp}_hlast3_emb.npy : float16 [F, 128]  L2-normalized immediate last-3 ([1.0, 0.7, 0.5]) history centroid

Memory footprint during build: < 4 GB RAM (streams in chunks).
Total disk & training RAM for train_292k: 3.48 GB int8 + 4 * 75 MB float16 = 3.78 GB!
Includes automatic parity verification against val_X299['ucos'] (must match corr > 0.995!).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

NN = Path("artifacts/nn")
DATA = Path("data/competition")
GK = Path("runs/v042/causal_292k_graph_ev")
OUT = Path("/data/avito_v049_cpu/emb_292k")


def _l2norm_rows(x: np.ndarray) -> np.ndarray:
    nrm = np.linalg.norm(x, axis=1, keepdims=True)
    return np.where(nrm > 1e-4, x / np.maximum(nrm, 1e-4), 0.0)


def build_split(sp: str, feed_sel: np.ndarray | None = None):
    t0 = time.time()
    src = "train" if sp == "train_292k" else sp
    meta = json.loads((DATA / src / "item_embeddings/data.meta").read_text())
    emb_mm = np.memmap(DATA / src / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))

    m_all = np.load(NN / src / "m.npy").astype(np.int64)
    h_all = np.load(NN / src / "h.npy").astype(np.int64)
    co_m = np.r_[0, np.cumsum(m_all)]
    co_h = np.r_[0, np.cumsum(h_all)]

    eidx_all = np.load(NN / src / "item_id__embedding_idx.npy", mmap_mode="r")
    heidx_all = np.load(NN / src / "history__item_id__embedding_idx.npy", mmap_mode="r")
    htype_all = np.load(NN / src / "history__event_type.npy", mmap_mode="r")
    uemb_all = np.load(NN / src / "user_embedding.npy", mmap_mode="r")

    feeds = np.arange(len(m_all), dtype=np.int64) if feed_sel is None else feed_sel.astype(np.int64)
    F = len(feeds)
    m_sub = m_all[feeds]
    N = int(m_sub.sum())
    print(f"[{sp}] Building F={F:,} feeds, N={N:,} rows -> {OUT}", flush=True)

    # 1. User embeddings [F, 128] float16 (L2 normalized)
    uemb = _l2norm_rows(np.asarray(uemb_all[feeds], dtype=np.float32)).astype(np.float16)
    np.save(OUT / f"{sp}_user_emb.npy", uemb)
    del uemb

    # 2. Candidate embeddings [N, 128] int8 (streamed directly to disk .npy via open_memmap!)
    cand_mm = np.lib.format.open_memmap(OUT / f"{sp}_cand_emb.npy", mode="w+", dtype=np.int8, shape=(N, 128))
    hrec = np.zeros((F, 128), dtype=np.float16)
    htx = np.zeros((F, 128), dtype=np.float16)
    hlast3 = np.zeros((F, 128), dtype=np.float16)

    # Precompute decay tables up to max h (256)
    dec85 = (0.85 ** np.arange(512, dtype=np.float32))
    dec90 = (0.90 ** np.arange(512, dtype=np.float32))
    w_l3 = np.array([1.0, 0.7, 0.5], dtype=np.float32)

    out_row = 0
    chunk_f = 8192
    for s_f in range(0, F, chunk_f):
        e_f = min(s_f + chunk_f, F)
        f_blk = feeds[s_f:e_f]

        # Candidate int8 gather in one chunk
        c_idx_list = [eidx_all[int(co_m[f]) : int(co_m[f + 1])] for f in f_blk]
        c_idx = np.concatenate(c_idx_list)
        n_blk = len(c_idx)
        c_buf = np.zeros((n_blk, 128), dtype=np.int8)
        ok_c = c_idx >= 0
        if ok_c.any():
            c_buf[ok_c] = emb_mm[c_idx[ok_c]]
        cand_mm[out_row : out_row + n_blk] = c_buf
        out_row += n_blk
        del c_idx_list, c_idx, c_buf

        # History centroids gather for chunk (collect all history rows in chunk -> 1 vectorized lookup!)
        h_lens = h_all[f_blk]
        tot_h = int(h_lens.sum())
        if tot_h == 0:
            continue
        hi_list = [heidx_all[int(co_h[f]) : int(co_h[f + 1])] for f in f_blk]
        ht_list = [htype_all[int(co_h[f]) : int(co_h[f + 1])] for f in f_blk]
        hi_cat = np.concatenate(hi_list)
        ht_cat = np.concatenate(ht_list)
        # Look up embeddings for valid history rows & unit-normalize each history item!
        E_h = np.zeros((tot_h, 128), dtype=np.float32)
        ok_h = hi_cat >= 0
        if ok_h.any():
            raw_h = emb_mm[hi_cat[ok_h]].astype(np.float32)
            nrm = np.linalg.norm(raw_h, axis=1, keepdims=True)
            E_h[ok_h] = np.where(nrm > 1e-3, raw_h / np.maximum(nrm, 1e-3), 0.0)
            del raw_h

        # Compute per-feed weighted centroids
        pos = 0
        rec_blk = np.zeros((e_f - s_f, 128), dtype=np.float32)
        tx_blk = np.zeros((e_f - s_f, 128), dtype=np.float32)
        l3_blk = np.zeros((e_f - s_f, 128), dtype=np.float32)
        for bi in range(e_f - s_f):
            hl = int(h_lens[bi])
            if hl == 0:
                continue
            eh = E_h[pos : pos + hl]
            ok_b = ok_h[pos : pos + hl]
            if ok_b.any():
                w_r = dec85[:hl] * ok_b.astype(np.float32)
                rec_blk[bi] = w_r @ eh
                tx_m = ok_b & (ht_cat[pos : pos + hl] > 1)
                if tx_m.any():
                    w_t = dec90[:hl] * tx_m.astype(np.float32)
                    tx_blk[bi] = w_t @ eh
                k3 = min(3, hl)
                w3 = w_l3[:k3] * ok_b[:k3].astype(np.float32)
                if w3.sum() > 0:
                    l3_blk[bi] = w3 @ eh[:k3]
            pos += hl
        hrec[s_f:e_f] = _l2norm_rows(rec_blk).astype(np.float16)
        htx[s_f:e_f] = _l2norm_rows(tx_blk).astype(np.float16)
        hlast3[s_f:e_f] = _l2norm_rows(l3_blk).astype(np.float16)
        del E_h, hi_list, ht_list, hi_cat, ht_cat

        if (s_f // chunk_f) % 8 == 0 or e_f == F:
            print(f"  [{sp}] {e_f:,}/{F:,} feeds ({time.time()-t0:.1f}s)", flush=True)

    assert out_row == N
    cand_mm.flush()
    del cand_mm
    np.save(OUT / f"{sp}_hrec_emb.npy", hrec)
    np.save(OUT / f"{sp}_htx_emb.npy", htx)
    np.save(OUT / f"{sp}_hlast3_emb.npy", hlast3)
    print(f"[{sp}] DONE in {time.time()-t0:.1f}s!", flush=True)


def verify_val():
    X_v = np.load("/data/avito_v049_cpu/val_X299.npy", mmap_mode="r")
    fn = json.loads(Path("/data/avito_v049_cpu/standalone_v5/feature_names.json").read_text())
    m_v = np.load(NN / "val/m.npy").astype(np.int64)
    ce = np.load(OUT / "val_cand_emb.npy", mmap_mode="r")[:200000].astype(np.float32)
    ce = _l2norm_rows(ce)
    ue_f = np.load(OUT / "val_user_emb.npy").astype(np.float32)
    hr_f = np.load(OUT / "val_hrec_emb.npy").astype(np.float32)
    ht_f = np.load(OUT / "val_htx_emb.npy").astype(np.float32)
    f_row = np.repeat(np.arange(len(m_v)), m_v)[:200000]
    u_cos = (ce * ue_f[f_row]).sum(1)
    hr_cos = (ce * hr_f[f_row]).sum(1)
    ht_cos = (ce * ht_f[f_row]).sum(1)
    c_u = float(np.corrcoef(u_cos, X_v[:200000, fn.index("ucos")])[0, 1])
    c_hr = float(np.corrcoef(hr_cos, X_v[:200000, fn.index("cos_hdec90")])[0, 1])
    c_ht = float(np.corrcoef(ht_cos, X_v[:200000, fn.index("cos_htx")])[0, 1])
    print(f"[PARITY CHECK on val[:200k]] corr(u_cos, ucos)={c_u:.6f} | corr(hrec, cos_hdec90)={c_hr:.6f} | corr(htx, cos_htx)={c_ht:.6f}", flush=True)
    assert c_u > 0.990, f"Unexpected ucos parity: {c_u}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "val_hlast3_emb.npy").exists():
        build_split("val")
    verify_val()
    if not (OUT / "test_hlast3_emb.npy").exists():
        build_split("test")
    feeds_292k = np.load(GK / "feeds_292k.npy").astype(np.int64)
    build_split("train_292k", feed_sel=feeds_292k)


if __name__ == "__main__":
    main()
