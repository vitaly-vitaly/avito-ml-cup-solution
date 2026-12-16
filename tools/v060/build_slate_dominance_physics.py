#!/usr/bin/env python3
"""100% Zero-Val-Label Slate Competition, Duplicate Cannibalization & Cross-Family Dominance Physics.

Uses strictly train-only Stage-1 ensemble score (`s1_tr_mean` from s1_panel_stat) + raw & Fisher-LDA
behavioral embeddings + f1..f5 + category_id to compute 20 zero-leak within-feed competitive features:
  - Raw & Fisher near-duplicate winner/loser gaps (dup_raw_sgap85, dup_raw_win85, dup_fish_sgap70, dup_fish_win70)
  - Continuous Softmax Crowding Potential: log(sum_{j!=i} exp(s_j) * max(0, cos_ij)^3)
  - Top-1 leader cannibalization (cos_raw_top1, cos_fish_top1, s_gap_top1 * cos_top1)
  - Intra-category rank competition (cat_rank_log, cat_s_gap, cat_share, cat_prob_share)
  - Cross-family disagreement (full_minus_pop, ni_minus_mt, s1_std, s1_range)
  - Top-5 contender f1/f5 contrast (f5_minus_top5, f1_minus_samecat_s1w)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
DATA = Path(__file__).resolve().parents[2] / "data/competition"
BASE = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
OUT = BASE / "slate_dom"


def open_emb(split: str) -> np.ndarray:
    d = DATA / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def extract_split(split: str, panel_names: list[str]) -> np.ndarray:
    t0 = time.time()
    sd = NN / split
    emb = open_emb(split)
    m = np.load(sd / "m.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    ei = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    f1 = np.load(sd / "f1.npy").astype(np.float32)
    f5 = np.load(sd / "f5.npy").astype(np.float32)

    panel = np.load(BASE / f"s1_panel/{split}_s1_panel_stat.npy").astype(np.float32)
    pidx = {nm: i for i, nm in enumerate(panel_names)}
    s_tr = panel[:, pidx["s1_tr_mean"]]
    s_std = panel[:, pidx["s1_tr_std"]]
    s_rng = panel[:, pidx["s1_tr_range"]]
    s_fmp = panel[:, pidx["s1_full_minus_pop"]]
    s_nmm = panel[:, pidx["s1_ni_minus_mt"]]

    # Pre-normalize raw item embeddings for all candidates (super fast!)
    N = int(co[-1])
    has = (ei >= 0)
    E = np.zeros((N, 128), dtype=np.float32)
    bs = 200_000
    for a in range(0, N, bs):
        b = min(N, a + bs)
        hb = has[a:b]
        if not hb.any():
            continue
        X = np.asarray(emb[np.maximum(ei[a:b], 0)], dtype=np.float32)
        X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-4)
        E[a:b] = np.where(hb[:, None], X, 0.0)

    out = np.zeros((N, 20), dtype=np.float32)
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        M = e - s
        if M <= 1:
            continue
        sf = s_tr[s:e]
        cf = cat[s:e]
        Ef = E[s:e]
        hf = has[s:e]
        # Softmax probability under strictly train-only Stage-1 prior!
        sm = sf - sf.max()
        pf = np.exp(sm); pf /= max(1e-12, float(pf.sum()))

        ord_f = np.argsort(-sf, kind="mergesort")
        top1 = int(ord_f[0])
        top5 = ord_f[:min(5, M)]

        # Pairwise cosine matrix [M, M]
        C = Ef @ Ef.T
        np.fill_diagonal(C, -2.0)

        # 0-3: Near-duplicate winner/loser gaps at 0.85 and 0.90 thresholds
        for k_idx, thr in ((0, 0.85), (2, 0.90)):
            dm = (C > thr) & hf[:, None] & hf[None, :]
            if dm.any():
                # Highest-scoring near-duplicate j != i
                s_dup = np.where(dm, sf[None, :], -1e4).max(axis=1)
                has_d = dm.any(axis=1)
                gap = np.where(has_d, np.clip(sf - s_dup, -5.0, 5.0), 0.0)
                win = np.where(has_d, np.where(sf >= s_dup, 1.0, -1.0), 0.0)
                out[s:e, k_idx] = gap
                out[s:e, k_idx + 1] = win

        # 4-5: Continuous Softmax Crowding Potential (how much probability mass sits on close substitutes!)
        Cp = np.maximum(C, 0.0)
        crowd3 = (Cp ** 3) @ pf
        crowd6 = (Cp ** 6) @ pf
        out[s:e, 4] = np.log1p(crowd3 * 20.0)
        out[s:e, 5] = np.log1p(crowd6 * 20.0)

        # 6: Crowd mass strictly from HIGHER-ranked items (j with s_j > s_i) — asymmetric cannibalization!
        higher = sf[None, :] > sf[:, None]
        crowd_hi = np.where(higher, Cp ** 4, 0.0) @ pf
        out[s:e, 6] = np.log1p(crowd_hi * 20.0)

        # 7-9: Top-1 leader similarity & cannibalization interaction
        cos_t1 = np.where(hf & hf[top1], Ef @ Ef[top1], 0.0)
        cos_t1[top1] = 0.0
        out[s:e, 7] = cos_t1
        out[s:e, 8] = cos_t1 * (sf - sf[top1])  # negative when close to top1 AND lower-scored!
        # Weighted cosine to Top-5 leaders (excluding self)
        w5 = pf[top5]
        w5_sum = max(1e-8, float(w5.sum()))
        C5 = np.maximum(C[:, top5], 0.0)
        out[s:e, 9] = (C5 @ w5) / w5_sum

        # 10-13: Intra-category rank & saturation competition!
        same_c = (cf[:, None] == cf[None, :])
        np.fill_diagonal(same_c, False)
        cat_cnt = same_c.sum(axis=1) + 1
        cat_higher = (same_c & higher).sum(axis=1)
        out[s:e, 10] = np.log1p(cat_higher.astype(np.float32))
        out[s:e, 11] = np.log(cat_cnt.astype(np.float32) / float(M))
        cat_prob = (same_c.astype(np.float32) @ pf)
        out[s:e, 12] = np.log1p(cat_prob * 10.0)  # total probability mass in OTHER items of same category!
        has_sc = same_c.any(axis=1)
        s_sc_max = np.where(same_c, sf[None, :], -1e4).max(axis=1)
        out[s:e, 13] = np.where(has_sc, np.clip(sf - s_sc_max, -5.0, 5.0), 0.0)

        # 14-15: f5 & f1 contrast vs Top-5 contenders and same-cat probability-weighted peers
        f5f = f5[s:e]; f1f = f1[s:e]
        out[s:e, 14] = f5f - float((f5f[top5] * w5).sum() / w5_sum)
        sc_w = np.where(same_c, pf[None, :], 0.0)
        sc_ws = sc_w.sum(axis=1)
        out[s:e, 15] = np.where(sc_ws > 1e-6, f1f - (sc_w @ f1f) / np.maximum(sc_ws, 1e-6), 0.0)

        # 16-19: Cross-family Stage-1 disagreement & uncertainty (100% zero-val-label!)
        out[s:e, 16] = s_std[s:e]
        out[s:e, 17] = s_rng[s:e]
        out[s:e, 18] = s_fmp[s:e]
        out[s:e, 19] = s_nmm[s:e]

    print(f"[slate_dom] Extracted {split}: {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


def rao_audit(Xv: np.ndarray, names: list[str]):
    base = np.load(BASE / "v053d_ref/val_v053d.npy")
    s1 = np.load(BASE / "v053d_ref/val_s1.npy")
    y = np.load(NN / "val/target.npy")
    m = np.load(NN / "val/m.npy").astype(np.int64)
    _, _, late = val_splits(str(NN))
    stip = np.load(NN / "val/st_ip.npy")
    co = np.r_[0, np.cumsum(m)]
    cold = np.array([(stip[co[f]:co[f+1]] <= 0).mean() >= 0.40 for f in range(len(m))])

    def rz(x, sc, mask=None):
        g = np.zeros(len(m)); v = np.zeros(len(m))
        for f in range(len(m)):
            if mask is not None and not mask[f]:
                continue
            s, e = int(co[f]), int(co[f+1])
            yf = y[s:e].astype(np.float64); pf = yf.sum()
            if pf <= 0: continue
            bf = sc[s:e].astype(np.float64); bf -= bf.max()
            p = np.exp(bf); p /= p.sum()
            xf = np.nan_to_num(x[s:e].astype(np.float64))
            xf -= (p * xf).sum()
            g[f] = float(((yf / pf - p) * xf).sum())
            v[f] = float((p * xf * xf).sum())
        act = v > 1e-12
        if mask is not None: act &= mask
        num = g[act].sum(); se = np.sqrt((g[act]**2).sum())
        return num / max(se, 1e-12), -0.5 * (num**2) / max(v[act].sum(), 1e-12) / max(1, int(act.sum()))

    print("\n=== 100% ZERO-VAL-LABEL SLATE COMPETITION & CANNIBALIZATION (20c) yp-RAO ON v053d ===", flush=True)
    for j, nm in enumerate(names):
        za, dqa = rz(Xv[:, j], base)
        zl, _ = rz(Xv[:, j], base, late)
        zc, dqc = rz(Xv[:, j], base, cold)
        zs1, _ = rz(Xv[:, j], s1)
        print(f"  {nm:18s} | vs_v053d z={za:+6.2f}σ (dQ≈{dqa:+.5f}) late={zl:+6.2f}σ cold={zc:+6.2f}σ (dQc≈{dqc:+.5f}) | vs_S1 z={zs1:+6.2f}σ", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pnames = json.loads((BASE / "s1_panel/panel_names.json").read_text())["stat"]
    Xv = extract_split("val", pnames)
    Xt = extract_split("test", pnames)
    np.save(OUT / "val_slatedom20.npy", Xv)
    np.save(OUT / "test_slatedom20.npy", Xt)
    names = [
        "dup_sgap85", "dup_win85", "dup_sgap90", "dup_win90",
        "crowd_p3", "crowd_p6", "crowd_higher4",
        "cos_top1", "cos_top1_x_gap", "cos_top5w",
        "cat_rank_log", "cat_share_log", "cat_prob_other", "cat_s_gap",
        "f5_vs_top5", "f1_vs_samecat",
        "s1_tr_std", "s1_tr_range", "s1_full_minus_pop", "s1_ni_minus_mt",
    ]
    rao_audit(Xv, names)


if __name__ == "__main__":
    main()
