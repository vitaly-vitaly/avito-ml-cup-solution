#!/usr/bin/env python3
"""Signal Engine #11: 100% Inductive BehavMetric-128 Multi-Interest Exemplars & Behavioral Slate Cannibalization!

Uses `behav_pure_encoder.pt` (779 KB SwiGLU encoder trained via Global + Intra-Category Hard InfoNCE
on 584M unlabeled transitions — ZERO item_id, ZERO click labels, 100% Private Day 25-29 safe!):
  1. Pure Inductive Multi-Interest Exemplars (remember raw behav_max hit +2.70σ ALL / +2.38σ LATE!):
       - `bp_max`, `bp_top3`, `bp_lse10`, `bp_sharp (max - mean)`
       - `bp_rec_max` (recency-decayed max), `bp_et2p_max` (strong intent et>=2), `bp_es4p_max` (high-lift es>=4)
       - `bp_samecat_max`, `bp_samecat_sharp`
  2. TRUE Behavioral Slate Cannibalization (100% zero-val-label using tr_S1 ordering!):
       - `bp_cos_top1`, `bp_cos_top1_x_gap` (behavioral substitute of feed's #1 item!)
       - `bp_max_hi_cos` (max behavioral cosine to ANY higher-ranked item in tr_S1!)
       - `bp_cnt_hi85` (count of higher-ranked behavioral duplicates!)
       - `bp_slate_centrality` (mean behavioral cosine to all peers in slate!)
       - `bp_delta_vs_content` (`bp_max - raw_content_max` -> pure learned behavioral residual!)
  3. Exact unbiased yp-Rao + val/test parity audit on exact v053d -> saves kept cols to `v060_feats_fp16/`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRATCH = ROOT / "scratch/gpu_v060"
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRATCH))
from avito.megaranker_v2 import val_splits
from train_collab_item2vec_gpu import BehavioralContentEncoder

OUT = SCRATCH / "behav_ind_slate"


def open_emb(split: str) -> np.ndarray:
    d = ROOT / "data/competition" / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


@torch.no_grad()
def encode_pure(enc: BehavioralContentEncoder, emb_mm: np.ndarray, eidx: np.ndarray, cat: np.ndarray, batch: int = 131072) -> np.ndarray:
    N = len(eidx)
    out = np.zeros((N, enc.d_out), dtype=np.float32)
    for s in range(0, N, batch):
        e = min(N, s + batch)
        ei = eidx[s:e]
        ok = (ei >= 0)
        em = np.asarray(emb_mm[np.maximum(ei, 0)], dtype=np.float32) * (1.0 / 127.0)
        em /= np.maximum(np.linalg.norm(em, axis=1, keepdims=True), 1e-6)
        z = enc.encode_pure(torch.from_numpy(em), torch.from_numpy(cat[s:e].astype(np.int64))).numpy()
        z *= ok[:, None].astype(np.float32)
        out[s:e] = z
    return out


def extract_split(split: str, enc: BehavioralContentEncoder) -> tuple[np.ndarray, list[str]]:
    t0 = time.time()
    sd = ROOT / "artifacts/nn" / split
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    hcat = np.load(sd / "history__category_id.npy").astype(np.int32)
    hei = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)
    het = np.load(sd / "history__event_type.npy").astype(np.int32)
    hes = np.load(sd / "history__event_source.npy").astype(np.int32)
    emb = open_emb(split)

    # Zero-val-label tr_S1 mean for behavioral slate-ordering cannibalization!
    meta = json.loads((SCRATCH / "s1_panel/panel_names.json").read_text())
    s1_cols = [c for c in meta["stat"] if not (c.startswith("r6_") or c in ("rv0", "wcp0", "v12_bp", "v12_minus_wcp0", "fj12_zb"))]
    s1_tr = np.load(SCRATCH / f"v060_feats_fp16/{split}_s1_panel_s1only.npy")[:, s1_cols.index("s1_tr_mean")].astype(np.float32)

    Zc = encode_pure(enc, emb, ei, cat)
    Zh = encode_pure(enc, emb, hei, hcat)
    has_c = (ei >= 0)
    has_h = (hei >= 0)

    # Also raw content unit vectors for delta_vs_content
    Rc = np.asarray(emb[np.maximum(ei, 0)], dtype=np.float32)
    Rc /= np.maximum(np.linalg.norm(Rc, axis=1, keepdims=True), 1e-6)
    Rc *= has_c[:, None].astype(np.float32)
    Rh = np.asarray(emb[np.maximum(hei, 0)], dtype=np.float32)
    Rh /= np.maximum(np.linalg.norm(Rh, axis=1, keepdims=True), 1e-6)
    Rh *= has_h[:, None].astype(np.float32)

    names = [
        "bp_max", "bp_top3", "bp_lse10", "bp_sharp",
        "bp_rec_max", "bp_et2p_max", "bp_es4p_max",
        "bp_sc_max", "bp_sc_sharp", "bp_delta_vs_raw",
        "bp_cos_top1", "bp_cos_top1_xgap", "bp_max_hi_cos", "bp_cnt_hi85", "bp_slate_cent",
    ]
    N = len(cat)
    F = np.zeros((N, len(names)), dtype=np.float32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]

    for f in range(len(m)):
        cs, ce = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])
        M = ce - cs
        zc = Zc[cs:ce]
        cc = cat[cs:ce]

        # 1. Behavioral Slate Cannibalization (works even when H==0!)
        sf = s1_tr[cs:ce]
        ord_f = np.argsort(-sf, kind="mergesort")
        top1_i = int(ord_f[0])
        cos_t1 = zc @ zc[top1_i]
        cos_t1[top1_i] = 0.0
        gap_t1 = np.maximum(0.0, sf[top1_i] - sf)
        F[cs:ce, 10] = cos_t1
        F[cs:ce, 11] = cos_t1 * np.exp(-gap_t1)

        # Top-48 behavioral pairwise duplicate matrix (fast even for large feeds!)
        kk = min(48, M)
        sel = ord_f[:kk]
        zs = zc[sel]
        B_m = zs @ zs.T
        upper = np.triu(np.ones((kk, kk), dtype=bool), k=1).T
        b_hi = np.where(upper, B_m, -2.0)
        rk = np.arange(kk)
        F[cs + sel, 12] = np.where(rk > 0, np.maximum(b_hi.max(axis=1), 0.0), 0.0)
        F[cs + sel, 13] = np.log1p(np.where(upper & (B_m > 0.85), 1.0, 0.0).sum(axis=1))
        # Slate centrality in behavioral space
        z_mean = zc.mean(axis=0)
        zn = float(np.linalg.norm(z_mean))
        if zn > 1e-5:
            F[cs:ce, 14] = zc @ (z_mean / zn)

        # 2. Pure Inductive Multi-Interest Behavioral Exemplars!
        if he <= hs:
            continue
        ok_h = has_h[hs:he]
        if not ok_h.any():
            continue
        h_idx = np.flatnonzero(ok_h)[:96]  # newest 96 valid events
        zh = Zh[hs + h_idx]
        hc = hcat[hs + h_idx]
        ht = het[hs + h_idx]
        hs_a = hes[hs + h_idx]

        S = zc @ zh.T  # [M, Hv]
        Hv = S.shape[1]
        s_max = S.max(axis=1)
        s_mean = S.mean(axis=1)
        F[cs:ce, 0] = s_max
        if Hv >= 3:
            F[cs:ce, 1] = np.partition(S, Hv - 3, axis=1)[:, -3:].mean(axis=1)
        else:
            F[cs:ce, 1] = s_max
        # Smooth multi-interest logsumexp(10 * S)
        mx10 = 10.0 * s_max
        F[cs:ce, 2] = (mx10 + np.log(np.exp(10.0 * S - mx10[:, None]).mean(axis=1))) / 10.0
        F[cs:ce, 3] = s_max - s_mean

        # Recency-decayed max (index 0 = newest!)
        dec = np.exp(-h_idx.astype(np.float32) / 14.0)
        F[cs:ce, 4] = (S * dec[None, :]).max(axis=1)

        m_et2 = (ht >= 2)
        if m_et2.any():
            F[cs:ce, 5] = S[:, m_et2].max(axis=1)
        m_es4 = (hs_a >= 4)
        if m_es4.any():
            F[cs:ce, 6] = S[:, m_es4].max(axis=1)

        # Within-category behavioral exemplar max & sharpness
        for c_u in np.unique(cc):
            ih = np.flatnonzero(hc == c_u)
            if len(ih) == 0:
                continue
            ic = np.flatnonzero(cc == c_u)
            Sc = S[np.ix_(ic, ih)]
            sc_m = Sc.max(axis=1)
            F[cs + ic, 7] = sc_m
            F[cs + ic, 8] = sc_m - Sc.mean(axis=1)

        # Delta vs raw content cosine max (isolates PURE behavioral geometry gain!)
        S_raw = Rc[cs:ce] @ Rh[hs + h_idx].T
        F[cs:ce, 9] = s_max - S_raw.max(axis=1)

    print(f"[behav_ind_slate:{split}] shape={F.shape} ({time.time()-t0:.1f}s)", flush=True)
    return F, names


def main():
    t0 = time.time()
    torch.set_num_threads(8)
    OUT.mkdir(parents=True, exist_ok=True)
    ck = torch.load(SCRATCH / "outputs/behav_metric/behav_pure_encoder.pt", map_location="cpu", weights_only=False)
    enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=int(ck["d_out"]), use_id=False)
    enc.load_state_dict(ck["pure_state"], strict=False)
    enc.eval()

    Fv, names = extract_split("val", enc)
    Ft, _ = extract_split("test", enc)

    base = np.load(SCRATCH / "v053d_ref/val_v053d.npy")
    s1 = np.load(SCRATCH / "v053d_ref/val_s1.npy")
    y = np.load(ROOT / "artifacts/nn/val/target.npy").astype(np.float32)
    m = np.load(ROOT / "artifacts/nn/val/m.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    _, _, late_v = val_splits("artifacts/nn")

    def rao(x, b, mf=None):
        g_f = np.zeros(len(m)); v_f = np.zeros(len(m))
        for f in range(len(m)):
            if mf is not None and not mf[f]: continue
            s, e = int(co[f]), int(co[f+1])
            yf = y[s:e].astype(np.float64); pf = yf.sum()
            if pf <= 0: continue
            bf = b[s:e].astype(np.float64); bf -= bf.max()
            p = np.exp(bf); p /= p.sum()
            xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            xf -= (p * xf).sum()
            g_f[f] = float(((yf/pf - p) * xf).sum())
            v_f[f] = float((p * xf * xf).sum())
        act = (v_f > 1e-12) & (mf if mf is not None else True)
        num = g_f[act].sum(); se = np.sqrt((g_f[act]**2).sum())
        return float(num/max(se,1e-12)), float(-0.5*num*num/max(v_f[act].sum(),1e-12)/max(1,int(act.sum())))

    print(f"\n[UNBIASED yp-RAO + VAL/TEST SHIFT AUDIT: Signal Engine #11 (100% INDUCTIVE BehavMetric Exemplars & Slate)] ({time.time()-t0:.1f}s):", flush=True)
    keep = []
    for j, nm in enumerate(names):
        za, dqa = rao(Fv[:, j], base)
        zl, _ = rao(Fv[:, j], base, late_v)
        zs, _ = rao(Fv[:, j], s1)
        star = " ***" if abs(za) >= 2.2 else (" *" if abs(za) >= 1.6 else "")
        print(f"  [{j:2d}] {nm:18s} | ALL={za:+6.2f}σ (dQ≈{dqa:+.5f}) LATE={zl:+6.2f}σ vsS1={zs:+6.2f}σ | v={Fv[:,j].mean():+.3f}±{Fv[:,j].std():.3f} t={Ft[:,j].mean():+.3f}±{Ft[:,j].std():.3f}{star}", flush=True)
        if abs(za) >= 1.6 or abs(zl) >= 1.6:
            keep.append(j)

    np.save(OUT / "val_behav_ind15.npy", Fv)
    np.save(OUT / "test_behav_ind15.npy", Ft)
    if keep:
        np.save(SCRATCH / "v060_feats_fp16/val_behav_ind.npy", Fv[:, keep].astype(np.float16))
        np.save(SCRATCH / "v060_feats_fp16/test_behav_ind.npy", Ft[:, keep].astype(np.float16))
        (OUT / "kept_names.json").write_text(json.dumps([names[j] for j in keep], indent=2))
        print(f"\n[SAVED] {len(keep)} kept cols -> v060_feats_fp16/{{val,test}}_behav_ind.npy: {[names[j] for j in keep]}", flush=True)


if __name__ == "__main__":
    main()
