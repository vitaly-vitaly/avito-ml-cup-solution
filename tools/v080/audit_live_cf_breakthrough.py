#!/usr/bin/env python3
"""10-second surgical dissection of the +12.19σ LIVE_CF signal!
Separates:
  BUCKET 1: Known logged-in same-user future feeds (already in hits_v / hits_t!)
  BUCKET 2: NEWLY DISCOVERED same-person stitched feeds (uid==0 anonymous OR cross-uid via history overlap / uemb match!)
  BUCKET 3: TRUE different-user LIVE-TWIN-CF (low/moderate history overlap, distinct people!)
Measures exact P(y=1), exact NDCG lift ABOVE `v060_FINAL + 1000*hits_v`, AND exact coverage on `val` & `test` (PUB vs PRV)!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.plateau_lib import ld as plateau_ld
from tools.v080.build_freshpack_v7_live_ctr import rao_audit


def analyze_split(sp: str):
    t0 = time.time()
    m = np.load(NN / f"{sp}/m.npy").astype(np.int32)
    h = np.load(NN / f"{sp}/h.npy").astype(np.int32)
    ts = np.load(NN / f"{sp}/timestamp.npy").astype(np.int64)
    uid = np.load(NN / f"{sp}/user_id.npy").astype(np.int64)
    iid = np.load(NN / f"{sp}/item_id.npy").astype(np.int64)
    hiid = np.load(NN / f"{sp}/history__item_id.npy").astype(np.int64)
    het = np.load(NN / f"{sp}/history__event_type.npy").astype(np.int8)
    hes = np.load(NN / f"{sp}/history__event_source.npy").astype(np.int8)
    uemb = np.load(NN / f"{sp}/user_embedding.npy").astype(np.float32)

    NF = len(m); N = len(iid)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    print(f"\n================ SPLIT: {sp.upper()} (NF={NF:,}, N={N:,}, uid==0: {(uid==0).sum():,} [{100*(uid==0).mean():.1f}%]) ================")

    # 1. Build sparse IDF-weighted history matrix
    u_all = np.unique(np.concatenate([iid, hiid]))
    U = len(u_all)
    c_idx = np.searchsorted(u_all, iid)
    h_idx = np.searchsorted(u_all, hiid)
    h_feed = np.repeat(np.arange(NF, dtype=np.int32), h)
    H_bin = sparse.csr_matrix((np.ones(len(h_idx), dtype=np.float32), (h_feed, h_idx)), shape=(NF, U))
    H_bin.sum_duplicates(); H_bin.data[:] = 1.0
    df = np.asarray(H_bin.sum(axis=0)).ravel()
    idf = np.log((NF + 1.0) / (df + 1.0)).astype(np.float32)
    idf[df < 2] = 0.0
    H_w = H_bin.multiply(idf[None, :]).tocsr()
    rn = np.sqrt(np.asarray(H_w.multiply(H_w).sum(axis=1)).ravel())
    H_u = sparse.diags(np.where(rn > 1e-6, 1.0 / rn, 0.0).astype(np.float32)) @ H_w
    H_u_T = H_u.T.tocsr()
    H_csc = H_bin.tocsc()

    # Check exact uemb cosine similarity & history overlap for candidate matches!
    un = np.linalg.norm(uemb, axis=1, keepdims=True)
    u_unit = np.where(un > 1e-4, uemb / np.maximum(un, 1e-4), 0.0).astype(np.float32)

    hits_known = (plateau_ld(f"A_hits_{'v' if sp=='val' else 't'}") > 0.5)
    y = np.load(NN / "val/target.npy").astype(np.int8) if sp == "val" else None

    # For each row r where candidate appears in other feeds' history, record BEST twin neighbor f'!
    best_sim = np.zeros(N, dtype=np.float32)
    best_nbr = np.full(N, -1, dtype=np.int32)
    best_dt = np.zeros(N, dtype=np.float32)       # (ts[f'] - ts[f]) / 3600
    best_ucos = np.zeros(N, dtype=np.float32)
    best_same_uid = np.zeros(N, dtype=np.int8)    # 1 if uid[f]>0 and uid[f']==uid[f]
    best_is_subseq = np.zeros(N, dtype=np.int8)   # 1 if h[f][0] (newest item at t1) appears inside h[f']!
    # Also compute PURE DIFFERENT-PERSON CF (excluding same uid AND excluding high sim >= 0.25 AND excluding ucos >= 0.99!)
    diff_max_sim = np.zeros(N, dtype=np.float32)
    diff_mean_sim = np.zeros(N, dtype=np.float32)
    diff_past_sim = np.zeros(N, dtype=np.float32)
    diff_fut_sim = np.zeros(N, dtype=np.float32)

    # First history item of each feed for subsequence check
    h_first = np.full(NF, -1, dtype=np.int64)
    for f in range(NF):
        if h[f] > 0:
            h_first[f] = hiid[ho[f]]

    blk = 1024
    for fs in range(0, NF, blk):
        fe = min(NF, fs + blk)
        S_blk = (H_u[fs:fe] @ H_u_T).toarray()
        for loc in range(fe - fs):
            f = fs + loc
            S_blk[loc, f] = 0.0
            s_row = S_blk[loc]
            cs, ce = int(co[f]), int(co[f + 1])
            uf = int(uid[f]); tf = int(ts[f]); uv = u_unit[f]
            for r in range(cs, ce):
                ci = c_idx[r]
                p0, p1 = int(H_csc.indptr[ci]), int(H_csc.indptr[ci + 1])
                if p1 <= p0:
                    continue
                nbrs = H_csc.indices[p0:p1]
                sims = s_row[nbrs]
                if not len(sims):
                    continue
                # Best overall twin
                k_max = int(np.argmax(sims))
                nb = int(nbrs[k_max])
                sm = float(sims[k_max])
                best_sim[r] = sm
                best_nbr[r] = nb
                best_dt[r] = (int(ts[nb]) - tf) / 3600.0
                best_ucos[r] = float(uv @ u_unit[nb])
                best_same_uid[r] = 1 if (uf > 0 and int(uid[nb]) == uf) else 0
                if h_first[f] >= 0 and h[nb] > 0:
                    if (hiid[ho[nb]:ho[nb + 1]] == h_first[f]).any():
                        best_is_subseq[r] = 1

                # Strictly DIFFERENT-PERSON neighbors: not same uid, sim < 0.25, ucos < 0.98!
                ucos_all = u_unit[nbrs] @ uv
                same_u = (uf > 0) & (uid[nbrs] == uf)
                diff_m = (~same_u) & (sims < 0.25) & (ucos_all < 0.98) & (sims > 0.0)
                if diff_m.any():
                    ds = sims[diff_m]
                    dt_d = ts[nbrs[diff_m]] - tf
                    diff_max_sim[r] = float(ds.max())
                    diff_mean_sim[r] = float(ds.mean())
                    if (dt_d <= 0).any():
                        diff_past_sim[r] = float(ds[dt_d <= 0].max())
                    if (dt_d > 0).any():
                        diff_fut_sim[r] = float(ds[dt_d > 0].max())

    # Print detailed breakdown by best_sim / same_uid / subseq / ucos!
    print(f"  Known hits_{sp[0]}: {hits_known.sum():,} rows across {len(np.unique(np.repeat(np.arange(NF), m)[hits_known])):,} feeds")
    feed_of_r = np.repeat(np.arange(NF, dtype=np.int32), m)
    if sp == "test":
        ord_t = np.argsort(ts, kind="mergesort")
        pub_f = np.zeros(NF, dtype=bool); pub_f[ord_t[:int(round(0.30 * NF))]] = True
        pub_r = np.repeat(pub_f, m)

    buckets = [
        ("B1: known hits_v/t", hits_known),
        ("B2a: NEW (!known) sim>=0.30 & dt>0", (~hits_known) & (best_sim >= 0.30) & (best_dt > 0)),
        ("B2b: NEW (!known) sim>=0.20 & subseq & dt>0", (~hits_known) & (best_sim >= 0.20) & (best_is_subseq == 1) & (best_dt > 0)),
        ("B2c: NEW (!known) ucos>=0.99 & sim>0 & dt>0", (~hits_known) & (best_ucos >= 0.99) & (best_sim > 0) & (best_dt > 0)),
        ("B2d: NEW (!known) sim>=0.30 & dt<=0 (PAST)", (~hits_known) & (best_sim >= 0.30) & (best_dt <= 0)),
        ("B2e: NEW (!known) 0.15<=sim<0.30 & dt>0", (~hits_known) & (best_sim >= 0.15) & (best_sim < 0.30) & (best_dt > 0)),
        ("B2f: NEW (!known) 0.05<=sim<0.15 & dt>0", (~hits_known) & (best_sim >= 0.05) & (best_sim < 0.15) & (best_dt > 0)),
        ("B2g: NEW (!known) 0<sim<0.05 & dt>0", (~hits_known) & (best_sim > 0.0) & (best_sim < 0.05) & (best_dt > 0)),
        ("B3:  NEW (!known) diff-person sim>0 (ANY)", (~hits_known) & (diff_max_sim > 0)),
    ]
    for nm, mk in buckets:
        nf_b = len(np.unique(feed_of_r[mk])) if mk.any() else 0
        uid0_frac = 100.0 * (uid[feed_of_r[mk]] == 0).mean() if mk.any() else 0.0
        if sp == "val":
            pos = int(y[mk].sum()) if mk.any() else 0
            ctr = 100.0 * pos / max(int(mk.sum()), 1)
            print(f"  {nm:44s} | rows={int(mk.sum()):5d} feeds={nf_b:4d} | uid==0:{uid0_frac:5.1f}% | y=1: {pos:4d}/{int(mk.sum()):5d} ({ctr:5.2f}%)")
        else:
            pub_cnt = int((mk & pub_r).sum()); prv_cnt = int((mk & (~pub_r)).sum())
            print(f"  {nm:44s} | rows={int(mk.sum()):5d} feeds={nf_b:4d} (PUB={pub_cnt:4d} PRV={prv_cnt:4d}) | uid==0:{uid0_frac:5.1f}%")

    # Also check ALL pairs of feeds (f1, f2) with ts[f2] > ts[f1] and high history overlap (even if no hit) for uid==0!
    if sp == "val":
        _, _, late_v = val_splits(str(NN))
        v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
        wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
        fr_v = (np.load(NN / "val/st_ic.npy") == 0)
        nofut_f = np.add.reduceat((np.abs(wcp) > 1e-6).astype(np.int32), co[:-1]) == 0
        xcold_f = (np.add.reduceat(fr_v.astype(np.float64), co[:-1]) / np.maximum(m, 1)) >= 0.50

        # Apply exact known hits_v override FIRST so we measure STRICTLY NEW lift!
        v60_h = v60 + 1000.0 * hits_known.astype(np.float64)
        hit_feed = np.add.reduceat(hits_known.astype(np.int32), co[:-1]) > 0
        print("\n  --- RAO Z-TEST STRICTLY ABOVE `v060_FINAL + 1000*hits_v` (ZERO overlap with known overrides!) ---")
        rao_audit("NEW_STITCH: (!known) sim>=0.30 & dt>0", ((~hits_known) & (best_sim >= 0.30) & (best_dt > 0)).astype(np.float32), v60_h, y, m, late_v, nofut_f, xcold_f)
        rao_audit("NEW_STITCH: (!known) sim>=0.20 & subseq", ((~hits_known) & (best_sim >= 0.20) & (best_is_subseq == 1) & (best_dt > 0)).astype(np.float32), v60_h, y, m, late_v, nofut_f, xcold_f)
        rao_audit("DIFF_USER_CF: max_sim (sim<0.25, !same_u)", np.where(~hits_known, diff_max_sim, 0.0), v60_h, y, m, late_v, nofut_f, xcold_f)
        rao_audit("DIFF_USER_CF: mean_sim (sim<0.25,!same_u)", np.where(~hits_known, diff_mean_sim, 0.0), v60_h, y, m, late_v, nofut_f, xcold_f)
        rao_audit("DIFF_USER_CF: past_max_sim (dt<=0)", np.where(~hits_known, diff_past_sim, 0.0), v60_h, y, m, late_v, nofut_f, xcold_f)
        rao_audit("DIFF_USER_CF: fut_max_sim (dt>0)", np.where(~hits_known, diff_fut_sim, 0.0), v60_h, y, m, late_v, nofut_f, xcold_f)

    print(f"  [{sp} done in {time.time()-t0:.1f}s]", flush=True)


def main():
    analyze_split("val")
    analyze_split("test")


if __name__ == "__main__":
    main()
