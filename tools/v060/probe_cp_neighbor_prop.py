#!/usr/bin/env python3
"""Signal Engine #13 Scientific Probe: Cavity-BP Posterior Surge Propagation (`CP_NEIGHBOR_PROP`).

Hypothesis:
  `V13_CAVITY_BP2_ENS5` extracts the exact Poisson cavity-message click posterior `cp(A)` for
  every item `A` that has a future impression (`has_fut == True`) inside the same day-window
  (zero labels, zero cross-window leak!).
  Can we propagate `cp(A)` across same-category in-window neighbors `B != A` in BOTH:
    (1) Raw content embedding space (`emb128`)
    (2) Pure inductive `BehavMetric-128` behavioral co-shopping space (`behav_pure_encoder.pt`)
  so that the 75-92% of Private test rows with `has_fut == False` (and `fresh` listings!)
  inherit exact Cavity-BP surge discoveries from their live twins?

Evaluated strictly via exact `y_norm` QSM Rao z-score ABOVE `v060m1` (0.40346 LB) on:
  ALL, LATE, ~has_fut (cold Private proxy), and FRESH (`st_ic == 0`)!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SCRATCH = ROOT / "scratch/gpu_v060"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRATCH))

from avito.megaranker_v2 import val_splits
from tools.train_v5_standalone_292k_cpu import feed_z_only
from train_collab_item2vec_gpu import BehavioralContentEncoder


def propagate_cp_space(
    Z_all: np.ndarray,
    item_id: np.ndarray,
    cat_id: np.ndarray,
    ts_row: np.ndarray,
    has_fut: np.ndarray,
    cp_val: np.ndarray,
    tag: str,
) -> tuple[np.ndarray, list[str]]:
    """Aggregate unique active items A (has_fut) per category, then compute top-K neighbor cp(A) for all B != A."""
    t0 = time.time()
    N = len(item_id)
    # 6 features: max_sim_cp (cos>0.70), wmean_75, wsum_75, pos_share_75, wmean_82, wmean_82_time
    out = np.zeros((N, 6), dtype=np.float32)
    names = [
        f"{tag}_top1_cp",
        f"{tag}_wmean75",
        f"{tag}_wsum75",
        f"{tag}_pos75",
        f"{tag}_wmean82",
        f"{tag}_wmean82_t24h",
    ]

    # Collapse active (has_fut) observations to unique item_id -> (mean cp, max cp, mean ts, embedding)
    act_idx = np.flatnonzero(has_fut & (np.linalg.norm(Z_all, axis=1) > 0.1))
    act_iid = item_id[act_idx]
    act_cat = cat_id[act_idx]
    act_cp = cp_val[act_idx].astype(np.float64)
    act_ts = ts_row[act_idx].astype(np.float64)

    # Sort by item_id to aggregate per unique active item
    ord_a = np.argsort(act_iid, kind="mergesort")
    s_iid = act_iid[ord_a]
    uniq_iid, first_pos, counts = np.unique(s_iid, return_index=True, return_counts=True)
    # Mean cp and mean ts per unique active item
    cp_sum = np.add.reduceat(act_cp[ord_a], first_pos)
    ts_sum = np.add.reduceat(act_ts[ord_a], first_pos)
    u_cp = (cp_sum / counts).astype(np.float32)
    u_ts = (ts_sum / counts).astype(np.float64)
    u_cat = act_cat[ord_a[first_pos]]
    u_Z = Z_all[act_idx[ord_a[first_pos]]]  # [U_act, 128] float32 unit
    print(f"  [{tag}] unique active items with has_fut: {len(uniq_iid):,} (from {len(act_idx):,} rows)", flush=True)

    # Process per category in clean chunked matmuls (fast & tiny RAM!)
    cats = np.unique(cat_id)
    for c in cats:
        ia = np.flatnonzero(u_cat == c)
        if len(ia) == 0:
            continue
        ib = np.flatnonzero(cat_id == c)
        if len(ib) == 0:
            continue
        Za = u_Z[ia]               # [Na, 128]
        iid_a = uniq_iid[ia]       # [Na]
        cp_a = u_cp[ia]            # [Na]
        ts_a = u_ts[ia]            # [Na]
        pos_a = (cp_a > 0.25).astype(np.float32)

        # Chunk over query rows B so peak matrix <= ~40 MB
        bs = max(256, min(4096, 10_000_000 // max(1, len(ia))))
        for s in range(0, len(ib), bs):
            loc_b = ib[s : s + bs]
            Zb = Z_all[loc_b]      # [Nb, 128]
            S = Zb @ Za.T          # [Nb, Na] float32 cosine
            # Strict B != A mask!
            same_item = (item_id[loc_b][:, None] == iid_a[None, :])
            S[same_item] = -2.0

            # 1. Top-1 closest neighbor cp (if cos > 0.70)
            best_j = np.argmax(S, axis=1)
            best_s = S[np.arange(len(loc_b)), best_j]
            out[loc_b, 0] = np.where(best_s > 0.70, cp_a[best_j] * np.maximum(best_s - 0.65, 0.0), 0.0)

            # 2. cos > 0.75 weighted stats (sharp softmax/power kernel)
            m75 = S > 0.75
            w75 = np.where(m75, np.exp(12.0 * (np.maximum(S, 0.75) - 0.75)) - 1.0, 0.0).astype(np.float32)
            ws75 = w75.sum(axis=1)
            ok75 = ws75 > 1e-6
            out[loc_b, 1] = np.where(ok75, (w75 @ cp_a) / np.maximum(ws75, 1e-6), 0.0)
            out[loc_b, 2] = np.log1p(np.abs(w75 @ cp_a)) * np.sign(w75 @ cp_a)
            out[loc_b, 3] = np.where(ok75, (w75 @ pos_a) / np.maximum(ws75, 1e-6), 0.0)

            # 3. cos > 0.82 tighter neighborhood & 24h time-decayed neighborhood
            m82 = S > 0.82
            w82 = np.where(m82, np.exp(15.0 * (np.maximum(S, 0.82) - 0.82)) - 1.0, 0.0).astype(np.float32)
            ws82 = w82.sum(axis=1)
            out[loc_b, 4] = np.where(ws82 > 1e-6, (w82 @ cp_a) / np.maximum(ws82, 1e-6), 0.0)

            dt_h = np.abs(ts_row[loc_b][:, None] - ts_a[None, :]) / 3600.0
            w82t = w82 * np.exp(-dt_h / 24.0).astype(np.float32)
            ws82t = w82t.sum(axis=1)
            out[loc_b, 5] = np.where(ws82t > 1e-6, (w82t @ cp_a) / np.maximum(ws82t, 1e-6), 0.0)

    print(f"  [{tag}] done in {time.time()-t0:.1f}s | nz75={(out[:,1]!=0).mean()*100:.1f}% nz82={(out[:,4]!=0).mean()*100:.1f}%", flush=True)
    return out, names


def main():
    t0 = time.time()
    torch.set_num_threads(2)
    NN = ROOT / "artifacts/nn/val"
    y = np.load(NN / "target.npy").astype(np.float32)
    m = np.load(NN / "m.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    _, _, late_v = val_splits(str(ROOT / "artifacts/nn"))
    item_id = np.load(NN / "item_id.npy").astype(np.int32)
    cat_id = np.load(NN / "category_id.npy").astype(np.int32)
    eidx = np.load(NN / "item_id__embedding_idx.npy").astype(np.int64)
    ts_row = np.repeat(np.load(NN / "timestamp.npy").astype(np.int64), m)
    st_ic = np.load(NN / "st_ic.npy")
    fresh = (st_ic == 0)

    # Exact has_fut (same >960s rule)
    ord_i = np.lexsort((ts_row, item_id))
    same = np.zeros(len(item_id), dtype=bool)
    same[:-1] = (item_id[ord_i[:-1]] == item_id[ord_i[1:]]) & ((ts_row[ord_i[1:]] - ts_row[ord_i[:-1]]) > 960)
    inv = np.empty_like(ord_i); inv[ord_i] = np.arange(len(ord_i))
    has_fut = same[inv]

    # Exact V13 Cavity BP2 posterior surge (zero on ~has_fut!)
    v13 = np.load(SCRATCH / "outputs/counter_v13_v060/val_V13_CAVITY_BP2_ENS5.npy").astype(np.float32)
    v13 = np.where(has_fut, v13, 0.0)
    base_m1 = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    base_53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)

    # Load raw content unit vectors & BehavMetric-128 pure unit vectors
    meta = json.loads((ROOT / "data/competition/val/item_embeddings/data.meta").read_text())
    emb_mm = np.memmap(ROOT / "data/competition/val/item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))
    ok = (eidx >= 0)
    Z_raw = np.asarray(emb_mm[np.maximum(eidx, 0)], dtype=np.float32) * (1.0 / 127.0)
    Z_raw /= np.maximum(np.linalg.norm(Z_raw, axis=1, keepdims=True), 1e-6)
    Z_raw *= ok[:, None].astype(np.float32)

    ck = torch.load(SCRATCH / "outputs/behav_metric/behav_pure_encoder.pt", map_location="cpu", weights_only=False)
    enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=int(ck["d_out"]), use_id=False)
    enc.load_state_dict(ck["pure_state"], strict=False); enc.eval()
    Z_beh = np.zeros_like(Z_raw)
    with torch.no_grad():
        for s in range(0, len(eidx), 131072):
            e = min(len(eidx), s + 131072)
            z = enc.encode_pure(torch.from_numpy(Z_raw[s:e]), torch.from_numpy(cat_id[s:e].astype(np.int64))).numpy()
            Z_beh[s:e] = z * ok[s:e, None].astype(np.float32)

    F_raw, n_raw = propagate_cp_space(Z_raw, item_id, cat_id, ts_row, has_fut, v13, "cp_raw")
    F_beh, n_beh = propagate_cp_space(Z_beh, item_id, cat_id, ts_row, has_fut, v13, "cp_beh")
    F = np.hstack([F_raw, F_beh])
    names = n_raw + n_beh

    def rao(x: np.ndarray, b: np.ndarray, fmask: np.ndarray | None = None, rmask: np.ndarray | None = None):
        g_f = np.zeros(len(m)); v_f = np.zeros(len(m))
        for f in range(len(m)):
            if fmask is not None and not fmask[f]: continue
            s, e = int(co[f]), int(co[f + 1])
            yf = y[s:e].astype(np.float64); pf = yf.sum()
            if pf <= 0: continue
            bf = b[s:e]; bf = bf - bf.max()
            p = np.exp(bf); p /= p.sum()
            xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            if rmask is not None:
                rm = rmask[s:e]
                if not rm.any(): continue
                xf = np.where(rm, xf, 0.0)
            xf = xf - (p * xf).sum()
            g_f[f] = float(((yf / pf - p) * xf).sum())
            v_f[f] = float((p * xf * xf).sum())
        act = (v_f > 1e-12) & (fmask if fmask is not None else True)
        num = g_f[act].sum(); se = np.sqrt((g_f[act] ** 2).sum())
        return float(num / max(se, 1e-12))

    print(f"\n=== EXACT y_norm QSM RAO AUDIT: Signal Engine #13 (`CP_NEIGHBOR_PROP` V13 Cavity-BP -> Twins!) ({time.time()-t0:.1f}s) ===", flush=True)
    for j, nm in enumerate(names):
        xv = F[:, j]
        xvz = feed_z_only(xv, m)
        z53 = rao(xv, base_53)
        zm1 = rao(xv, base_m1)
        zm1z = rao(xvz, base_m1)
        zlt = rao(xv, base_m1, fmask=late_v)
        znf = rao(xv, base_m1, rmask=~has_fut)
        zfr = rao(xv, base_m1, rmask=fresh)
        star = " ***" if max(abs(zm1), abs(zm1z), abs(znf)) >= 2.2 else (" *" if max(abs(zm1), abs(zm1z), abs(znf)) >= 1.6 else "")
        print(f"  {nm:22s} | vs53={z53:+5.2f}σ vsM1={zm1:+5.2f}σ (fz={zm1z:+5.2f}σ) LATE={zlt:+5.2f}σ ~FUT={znf:+5.2f}σ FRESH={zfr:+5.2f}σ | sd={xv.std():.4f}{star}", flush=True)


if __name__ == "__main__":
    main()
