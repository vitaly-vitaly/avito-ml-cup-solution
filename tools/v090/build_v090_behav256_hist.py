#!/usr/bin/env python3
"""v090 BehavMetric-256 History & Slate Geometry Feature Builder + Live-Residual Audit.

Computes 18 strictly zero-val-leak, zero-lag, cold-item-compatible behavioral features using
the upgraded v080/v090 256-d BehavioralContentEncoder (`behav_pure_encoder.pt`, raw emb + cat ONLY!):
  - History order in `artifacts/nn`: 0 = NEWEST -> K-1 = OLDEST!
  - Works on 100% cold/fresh Sep-29 items (`st_ic==0`) with zero item_id lookup!
  - Targets `H==256` power users (full 256-slot recency + event-type + top-K behavioral match)
    AND `M<50` / `M>160` slates (within-slate behavioral centroid, rival density, within-cat diff)!

Outputs:
  - `runs/v090/eb/val_v090_behav256_hist18.npy`  [N_val, 18] float16
  - `runs/v090/eb/test_v090_behav256_hist18.npy` [N_test, 18] float16
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "24")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")

import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
DATA = ROOT / "data/competition"
OUT80 = ROOT / "scratch/v080"
BEHAV_CKPT = OUT80 / "gpu_outputs/behav_metric_256/behav_pure_encoder.pt"
OUT_DIR = ROOT / "runs/v090/eb"

from avito.megaranker_v2 import val_splits
from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder, open_int8_memmap

FEAT_NAMES = [
    "b256_newest",         # 0: cos to newest valid history event (idx 0)
    "b256_decay2",         # 1: fast session-intent exp(-rec/2) mean
    "b256_decay8",         # 2: medium recency exp(-rec/8) mean
    "b256_decay32",        # 3: long-horizon exp(-rec/32) mean (H==256 power users!)
    "b256_all_mean",       # 4: uniform mean across all H events
    "b256_es1_mean",       # 5: event_source==1 weighted mean
    "b256_et1_mean",       # 6: event_type==1 weighted mean
    "b256_et_hi_mean",     # 7: event_type>=2 (deeper funnel events) weighted mean
    "b256_et_hi_max",      # 8: max cos to event_type>=2 history events
    "b256_all_max",        # 9: max cos across all H history events
    "b256_top3_mean",      # 10: mean of top-3 cosines across all H
    "b256_top8_mean",      # 11: mean of top-8 cosines across all H (H==256 power users!)
    "b256_samecat_max",    # 12: max cos to same-category history events
    "b256_cnt_gt72",       # 13: log1p(# history events with cos > 0.72)
    "b256_slate_mean",     # 14: mean cos to other items in same feed (core slate intent)
    "b256_slate_top3",     # 15: mean of top-3 cos to other items in same feed (local cluster)
    "b256_top3_z_feed",    # 16: feed z-score of b256_top3_mean
    "b256_top3_cat_diff",  # 17: within-category explaining-away (b256_top3_mean - cat_mean)
]


def load_behav256() -> BehavioralContentEncoder:
    bck = torch.load(BEHAV_CKPT, map_location="cpu", weights_only=False)
    d_out = int(bck.get("d_out", 256))
    d_hid = int(bck.get("d_hid", 512))
    enc = BehavioralContentEncoder(d_hid=d_hid, d_out=d_out, use_id=False)
    enc.load_state_dict(bck.get("pure_state", bck.get("state", bck)), strict=False)
    enc.eval()
    return enc


@torch.no_grad()
def encode_unique_pairs(
    enc: BehavioralContentEncoder, emb, eidx_a: np.ndarray, cat_a: np.ndarray,
    eidx_b: np.ndarray, cat_b: np.ndarray, bs: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    """Deduplicate (eidx, cat) across candidates & history -> encode once -> gather back!"""
    n_a = len(eidx_a)
    ea = np.asarray(eidx_a, dtype=np.int64)
    ca = np.asarray(cat_a, dtype=np.int64)
    eb = np.asarray(eidx_b, dtype=np.int64)
    cb = np.asarray(cat_b, dtype=np.int64)
    e_all = np.concatenate([ea, eb])
    c_all = np.concatenate([ca, cb])
    valid = e_all >= 0
    # Pack (eidx, cat) into int64 key (cat < 256)
    keys = np.where(valid, (e_all << 10) | (c_all & 1023), -1)
    u_keys, inv = np.unique(keys, return_inverse=True)
    d_out = enc.d_out
    u_vec = np.zeros((len(u_keys), d_out), dtype=np.float16)
    ok_u = np.flatnonzero(u_keys >= 0)
    u_e = u_keys[ok_u] >> 10
    u_c = u_keys[ok_u] & 1023
    print(f"    encoding {len(ok_u):,} unique (eidx, cat) pairs (from {len(keys):,} total)...", flush=True)
    for s in range(0, len(ok_u), bs):
        e = min(len(ok_u), s + bs)
        em_np = np.asarray(emb[u_e[s:e]], dtype=np.float32) * (1.0 / 127.0)
        z = enc.encode_pure(torch.from_numpy(em_np), torch.from_numpy(u_c[s:e].astype(np.int64)))
        u_vec[ok_u[s:e]] = z.numpy().astype(np.float16)
    z_a = u_vec[inv[:n_a]]
    z_b = u_vec[inv[n_a:]]
    return z_a, z_b


def build_split(split: str, enc: BehavioralContentEncoder) -> np.ndarray:
    t0 = time.time()
    sd = NN / split
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    n_feeds = len(m)
    n_cand = int(co[-1])

    ceidx = np.load(sd / "item_id__embedding_idx.npy")
    ccat = np.load(sd / "category_id.npy")
    heidx = np.load(sd / "history__item_id__embedding_idx.npy")
    hcat = np.load(sd / "history__category_id.npy")
    het = np.load(sd / "history__event_type.npy")
    hes = np.load(sd / "history__event_source.npy")
    emb = open_int8_memmap(DATA / split / "item_embeddings")

    c_z, h_z = encode_unique_pairs(enc, emb, ceidx, ccat, heidx, hcat)
    print(f"  [{split}] encoded in {time.time()-t0:.1f}s -> extracting 18 features for {n_feeds:,} feeds...", flush=True)

    out = np.zeros((n_cand, len(FEAT_NAMES)), dtype=np.float32)
    for f in range(n_feeds):
        cs, ce = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])
        M = ce - cs
        if M <= 0:
            continue
        cf = c_z[cs:ce].astype(np.float32)  # [M, 256]
        c_ok = (ceidx[cs:ce] >= 0)
        cc = ccat[cs:ce]

        # Within-slate behavioral geometry (works even when H==0!)
        if M >= 2:
            B = cf @ cf.T  # [M, M]
            np.fill_diagonal(B, -2.0)
            valid_pair = c_ok[:, None] & c_ok[None, :]
            np.fill_diagonal(valid_pair, False)
            cnt_o = valid_pair.sum(axis=1)
            B_z = np.where(valid_pair, B, 0.0)
            out[cs:ce, 14] = np.where(cnt_o > 0, B_z.sum(axis=1) / np.maximum(cnt_o, 1), 0.0)
            k3 = min(3, M - 1)
            B_m = np.where(valid_pair, B, -2.0)
            if M - 1 >= k3 and k3 > 0:
                t3 = np.partition(B_m, M - k3, axis=1)[:, -k3:]
                t3_ok = t3 > -1.5
                out[cs:ce, 15] = np.where(t3_ok.any(axis=1), np.where(t3_ok, t3, 0.0).sum(axis=1) / np.maximum(t3_ok.sum(axis=1), 1), 0.0)

        K = he - hs
        if K <= 0:
            continue
        has_h = (heidx[hs:he] >= 0)
        n_ok = int(has_h.sum())
        if n_ok == 0:
            continue
        hf = h_z[hs:he].astype(np.float32)  # [K, 256]
        S = cf @ hf.T  # [M, K]
        hh = has_h.astype(np.float32)
        rec = np.arange(K, dtype=np.float32)  # 0 = NEWEST, K-1 = OLDEST!

        w2 = np.exp(-rec / 2.0) * hh; w2 /= max(1e-6, float(w2.sum()))
        w8 = np.exp(-rec / 8.0) * hh; w8 /= max(1e-6, float(w8.sum()))
        w32 = np.exp(-rec / 32.0) * hh; w32 /= max(1e-6, float(w32.sum()))
        wall = hh / max(1e-6, float(hh.sum()))

        first_ok = int(np.argmax(has_h))
        f0 = S[:, first_ok]
        f1 = S @ w2
        f2 = S @ w8
        f3 = S @ w32
        f4 = S @ wall

        es1 = ((hes[hs:he] == 1) & has_h).astype(np.float32)
        f5 = (S @ (es1 / es1.sum())) if es1.sum() > 0 else f4
        et1 = ((het[hs:he] == 1) & has_h).astype(np.float32)
        f6 = (S @ (et1 / et1.sum())) if et1.sum() > 0 else f4
        ethi = ((het[hs:he] >= 2) & has_h).astype(np.float32)
        if ethi.sum() > 0:
            f7 = S @ (ethi / ethi.sum())
            S_hi = np.where((het[hs:he] >= 2)[None, :] & has_h[None, :], S, -2.0)
            f8 = np.where(c_ok, S_hi.max(axis=1), 0.0)
        else:
            f7 = f4
            f8 = f4

        S_v = np.where(has_h[None, :], S, -2.0)
        f9 = np.where(c_ok, S_v.max(axis=1), 0.0)
        if n_ok >= 3:
            f10 = np.where(c_ok, np.partition(S_v, K - 3, axis=1)[:, -3:].mean(axis=1), 0.0)
        else:
            f10 = f4
        if n_ok >= 8:
            f11 = np.where(c_ok, np.partition(S_v, K - 8, axis=1)[:, -8:].mean(axis=1), 0.0)
        else:
            f11 = f10

        same_c = (cc[:, None] == hcat[None, hs:he]) & has_h[None, :]
        if same_c.any():
            S_sc = np.where(same_c, S, -2.0)
            f12 = np.where(same_c.any(axis=1) & c_ok, S_sc.max(axis=1), f2)
        else:
            f12 = f2

        f13 = np.where(c_ok, np.log1p((S_v > 0.72).sum(axis=1).astype(np.float32)), 0.0)

        # Feed-z and within-category explaining-away of f10 (top3_mean)
        mu10 = float(f10.mean())
        sd10 = max(float(f10.std()), 1e-4)
        f16 = np.clip((f10 - mu10) / sd10, -5.0, 5.0)
        f17 = np.zeros(M, dtype=np.float32)
        for c_val in np.unique(cc):
            cm = (cc == c_val)
            if cm.sum() >= 2:
                f17[cm] = f10[cm] - float(f10[cm].mean())

        out[cs:ce, 0] = np.where(c_ok, f0, 0.0)
        out[cs:ce, 1] = np.where(c_ok, f1, 0.0)
        out[cs:ce, 2] = np.where(c_ok, f2, 0.0)
        out[cs:ce, 3] = np.where(c_ok, f3, 0.0)
        out[cs:ce, 4] = np.where(c_ok, f4, 0.0)
        out[cs:ce, 5] = np.where(c_ok, f5, 0.0)
        out[cs:ce, 6] = np.where(c_ok, f6, 0.0)
        out[cs:ce, 7] = np.where(c_ok, f7, 0.0)
        out[cs:ce, 8] = np.where(c_ok, f8, 0.0)
        out[cs:ce, 9] = np.where(c_ok, f9, 0.0)
        out[cs:ce, 10] = np.where(c_ok, f10, 0.0)
        out[cs:ce, 11] = np.where(c_ok, f11, 0.0)
        out[cs:ce, 12] = np.where(c_ok, f12, 0.0)
        out[cs:ce, 13] = f13
        out[cs:ce, 16] = f16
        out[cs:ce, 17] = f17

    print(f"  [{split}] DONE in {time.time()-t0:.1f}s | shape={out.shape}", flush=True)
    return out


def audit_residual_vs_live(Xv: np.ndarray, Xt: np.ndarray) -> None:
    """Exact QSM-gradient residual Z-test above FULL 3-stage LIVE (0.40819) across key slices!"""
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    _, _, late_v = val_splits(str(NN))
    live_v = np.load(OUT80 / "val_v080_gen11_gpu_fullval.npy").astype(np.float64)

    co = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    st = co[:-1]
    K = np.add.reduceat(y_v, st)
    ok = K > 0
    mx = np.repeat(np.maximum.reduceat(live_v, st), m_v)
    ex = np.exp(np.clip(live_v - mx, -50.0, 0.0))
    p = ex / np.maximum(np.repeat(np.add.reduceat(ex, st), m_v), 1e-12)
    # Exact per-row QSM negative gradient r = y/K - p (positive means LIVE under-scored clicked item!)
    r = np.where(np.repeat(ok, m_v), y_v / np.maximum(np.repeat(K, m_v), 1.0) - p, 0.0)

    def feed_z_t(col, mask_f):
        g = np.add.reduceat(r * col, st)
        v = g[mask_f & ok]
        return float(v.mean() / (v.std() / np.sqrt(len(v)) + 1e-12))

    def row_z(col, rmask):
        # feed-level sum over masked rows
        g = np.add.reduceat(r * col * rmask, st)
        has_r = (np.add.reduceat(rmask.astype(np.int32), st) > 0) & ok
        v = g[has_r]
        return float(v.mean() / (v.std() / np.sqrt(len(v)) + 1e-12))

    h256 = (h_v == 256)
    short = (m_v < 50)
    longf = (m_v > 160)
    print("\n=== RESIDUAL AUDIT ABOVE FULL 3-STAGE LIVE (0.40819) ===", flush=True)
    print(f"{'Feature':20s} | {'par%':>6s} | {'Z_ALL':>7s} | {'Z_LA':>7s} | {'Z_H256':>7s} | {'Z_M<50':>7s} | {'Z_M>160':>7s} | {'Z_FR':>7s}", flush=True)
    for j, nm in enumerate(FEAT_NAMES):
        xv = Xv[:, j].astype(np.float64)
        xt = Xt[:, j].astype(np.float64)
        par = 100.0 * xt.std() / max(xv.std(), 1e-8)
        z_all = feed_z_t(xv, m_v > 0)
        z_la = feed_z_t(xv, late_v)
        z_h = feed_z_t(xv, h256)
        z_s = feed_z_t(xv, short)
        z_l = feed_z_t(xv, longf)
        z_fr = row_z(xv, fr_v)
        print(f"{nm:20s} | {par:5.1f}% | {z_all:+7.2f} | {z_la:+7.2f} | {z_h:+7.2f} | {z_s:+7.2f} | {z_l:+7.2f} | {z_fr:+7.2f}", flush=True)


def main():
    torch.set_num_threads(24)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    enc = load_behav256()
    Xv = build_split("val", enc)
    Xt = build_split("test", enc)
    np.save(OUT_DIR / "val_v090_behav256_hist18.npy", Xv.astype(np.float16))
    np.save(OUT_DIR / "test_v090_behav256_hist18.npy", Xt.astype(np.float16))
    print(f"[SAVED] {OUT_DIR}/{{val,test}}_v090_behav256_hist18.npy", flush=True)
    audit_residual_vs_live(Xv, Xt)


if __name__ == "__main__":
    main()
