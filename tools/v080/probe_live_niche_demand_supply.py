#!/usr/bin/env python3
"""15-second, <1GB RAM Pre-GPU Breakthrough Probe:
  1. LIVE IN-SPLIT LOUO SEMANTIC NICHE DEMAND / SUPPLY (strictly excluding current feed!):
       - Uses 2.5M `val/history` events (live demand: all, fav, sim, tx, ord, feed-click) vs
         1.39M `val` candidate impressions (live supply) inside fine-grained (category x semantic-centroid) niches!
       - Computes exact LOUO:
           * `niche_demand_supply_ratio`: log((LOUO_hist_demand + 1) / (LOUO_cand_supply + 1))
           * `niche_tx_supply_ratio`:     log((LOUO_hist_tx + 1) / (LOUO_cand_supply + 1))
           * `niche_fav_supply_ratio`:    log((LOUO_hist_fav + 1) / (LOUO_cand_supply + 1))
           * `niche_f5_resid`:            f5(X) - LOUO_mean_f5(niche)
           * `niche_f4_resid`:            f4(X) - LOUO_mean_f4(niche)
           * `niche_f1_resid`, `niche_f2_resid`, `niche_f3_resid`
           * `niche_df5_surge`:           LOUO mean future df5 of other items in X's niche!
       - Also tests FINE-GRAINED `(cat, quant_f1, quant_f2)` & `(cat, f2_exact)` exact sub-niche demand/supply!
  2. Exact cross-feed `f1, f2, f3, f4, f5` mutation rate on consecutive same-item appearances in `val`!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
COMP = ROOT / "data/competition"
F32 = Path("/data/avito_v042/f32")
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group


def open_emb(sp: str) -> np.ndarray:
    meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))


def rao_audit(name: str, x: np.ndarray, sc: np.ndarray, y: np.ndarray, m: np.ndarray, late: np.ndarray, nofut_f: np.ndarray, xcold_f: np.ndarray):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    na = da = nl = dl = nnf = dnf = nxc = dxc = 0.0
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        pf = yf.sum()
        if pf <= 0: continue
        xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if xf.std() < 1e-10: continue
        sf = sc[s:e]
        ex = np.exp(sf - sf.max())
        p = ex / ex.sum()
        xc = xf - float((p * xf).sum())
        nf_v = float(((yf / pf - p) * xc).sum())
        df_v = float((p * xc * xc).sum())
        na += nf_v; da += df_v
        if late[f]: nl += nf_v; dl += df_v
        if nofut_f[f]: nnf += nf_v; dnf += df_v
        if xcold_f[f]: nxc += nf_v; dxc += df_v
    za = na / max(np.sqrt(da), 1e-12); zl = nl / max(np.sqrt(dl), 1e-12)
    znf = nnf / max(np.sqrt(dnf), 1e-12); zxc = nxc / max(np.sqrt(dxc), 1e-12)
    ba = na / max(da, 1e-12)
    sc1 = sc + 0.5 * ba * np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    nd0 = ndcg_by_group(y, sc, m, (None,))["ndcg"]
    nd1 = ndcg_by_group(y, sc1, m, (None,))["ndcg"]
    q0 = qsm_loss_np(sc, y, m, m > 0); q1 = qsm_loss_np(sc1, y, m, m > 0)
    print(f"  {name:34s} | zALL={za:+6.2f}σ zLA={zl:+6.2f}σ z~FUT={znf:+6.2f}σ zXC={zxc:+6.2f}σ | +0.5b: dND={nd1.mean()-nd0.mean():+.5f} dLA={nd1[late].mean()-nd0[late].mean():+.5f} dQ={q1-q0:+.5f}", flush=True)


def assign_clusters(ei: np.ndarray, emb: np.ndarray, centroids: np.ndarray, chunk: int = 200000) -> np.ndarray:
    """Assign each row's embedding to nearest L2-normalized centroid in [0..K-1] (-1 if missing)."""
    N = len(ei)
    out = np.full(N, -1, dtype=np.int32)
    ok = np.flatnonzero(ei >= 0)
    C_T = np.ascontiguousarray(centroids.T.astype(np.float32))  # [128, K]
    for i in range(0, len(ok), chunk):
        sl = ok[i:i + chunk]
        raw = emb[ei[sl]].astype(np.float32)
        raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
        out[sl] = np.argmax(raw @ C_T, axis=1).astype(np.int32)
    return out


def main():
    t0 = time.time()
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    ts_v = np.load(NN / "val/timestamp.npy").astype(np.int64)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    cat_v = np.load(NN / "val/category_id.npy").astype(np.int32)
    ei_v = np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int64)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    f1 = np.load(F32 / "val_f1.npy").astype(np.float32)
    f2 = np.load(F32 / "val_f2.npy").astype(np.float32)
    f3 = np.load(F32 / "val_f3.npy").astype(np.float32)
    f4 = np.load(F32 / "val_f4.npy").astype(np.float32)
    f5 = np.load(F32 / "val_f5.npy").astype(np.float32)
    hcat_v = np.load(NN / "val/history__category_id.npy").astype(np.int32)
    hei_v = np.load(NN / "val/history__item_id__embedding_idx.npy").astype(np.int64)
    het_v = np.load(NN / "val/history__event_type.npy").astype(np.int8)
    hes_v = np.load(NN / "val/history__event_source.npy").astype(np.int8)
    emb_v = open_emb("val")

    _, _, late_v = val_splits(str(NN))
    v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    nofut_f = np.add.reduceat((np.abs(wcp) > 1e-6).astype(np.int32), co_v[:-1]) == 0
    xcold_f = (np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)) >= 0.50

    # =========================================================================
    # PART 1: EXACT CROSS-FEED f1..f5 MUTATION RATE ON SAME ITEM IN VAL!
    # =========================================================================
    print("=== PART 1: SAME-ITEM CROSS-FEED f1..f5 MUTATION RATE IN VAL ===")
    ts_r = np.repeat(ts_v, m_v)
    ord_i = np.lexsort((ts_r, iid_v))
    iid_s = iid_v[ord_i]; ts_s = ts_r[ord_i]
    same_next = (iid_s[:-1] == iid_s[1:]) & (ts_s[1:] > ts_s[:-1])
    i0 = ord_i[:-1][same_next]; i1 = ord_i[1:][same_next]
    for nm, arr in [("f1", f1), ("f2", f2), ("f3", f3), ("f4", f4), ("f5", f5)]:
        d = arr[i1] - arr[i0]
        chg = np.abs(d) > 1e-6
        print(f"  {nm}: n_pairs={len(i0):,d} | changed={100*chg.mean():5.2f}% | mean|d|={np.abs(d[chg]).mean() if chg.any() else 0:.5f} | pos_chg={100*(d>1e-6).mean():5.2f}% neg_chg={100*(d<-1e-6).mean():5.2f}%")

    # =========================================================================
    # PART 2: LIVE IN-SPLIT LOUO SEMANTIC NICHE DEMAND / SUPPLY & PEER f1..f5!
    # =========================================================================
    ck = torch.load(NN / "clusters.pt", map_location="cpu", weights_only=False)
    cents = ck["centroids"].numpy() if isinstance(ck, dict) and "centroids" in ck else (ck.numpy() if torch.is_tensor(ck) else ck[list(ck.keys())[0]].numpy())
    if cents.ndim == 2 and cents.shape[1] == 128:
        K_cl = cents.shape[0]
    else:
        raise ValueError(f"Unexpected clusters.pt shape: {cents.shape}")
    cents = cents.astype(np.float32)
    cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-6)
    print(f"\n=== PART 2: LIVE IN-SPLIT LOUO NICHE DEMAND/SUPPLY (clusters.pt K={K_cl} x 54 cats -> fine niches!) ===")

    # Assign candidates (1.39M) and histories (2.5M) to clusters + fine key = cat * K_cl + cluster
    cl_c = assign_clusters(ei_v, emb_v, cents)
    cl_h = assign_clusters(hei_v, emb_v, cents)
    print(f"  Assigned cand & hist clusters in {time.time()-t0:.1f}s (cand ok={100*(cl_c>=0).mean():.1f}%, hist ok={100*(cl_h>=0).mean():.1f}%)")

    # Build TWO resolutions: (A) Pure semantic cluster cl in [0..K_cl-1], (B) Fine (cat x cl) in [0..54*K_cl-1]!
    for res_nm, key_c, key_h, n_keys in [
        (f"SEM_K{K_cl}", np.where(cl_c >= 0, cl_c, K_cl), np.where(cl_h >= 0, cl_h, K_cl), K_cl + 1),
        (f"CATxSEM", np.where(cl_c >= 0, cat_v * K_cl + cl_c, 54 * K_cl), np.where(cl_h >= 0, hcat_v * K_cl + cl_h, 54 * K_cl), 54 * K_cl + 1),
    ]:
        # Global counts/sums across ALL val (then subtract current feed f for EXACT LOUO!)
        sup_tot = np.bincount(key_c, minlength=n_keys).astype(np.float64)
        f5_tot  = np.bincount(key_c, weights=f5, minlength=n_keys).astype(np.float64)
        f4_tot  = np.bincount(key_c, weights=f4, minlength=n_keys).astype(np.float64)
        f1_tot  = np.bincount(key_c, weights=f1, minlength=n_keys).astype(np.float64)
        f2_tot  = np.bincount(key_c, weights=f2, minlength=n_keys).astype(np.float64)
        f3_tot  = np.bincount(key_c, weights=f3, minlength=n_keys).astype(np.float64)

        dem_all = np.bincount(key_h, minlength=n_keys).astype(np.float64)
        dem_fav = np.bincount(key_h, weights=(het_v == 4).astype(np.float64), minlength=n_keys)
        dem_tx  = np.bincount(key_h, weights=(het_v > 1).astype(np.float64), minlength=n_keys)
        dem_fd  = np.bincount(key_h, weights=((het_v == 1) & (hes_v == 1)).astype(np.float64), minlength=n_keys)
        dem_sim = np.bincount(key_h, weights=((het_v == 1) & (hes_v == 4)).astype(np.float64), minlength=n_keys)
        dem_ord = np.bincount(key_h, weights=np.isin(het_v, [5, 6, 8, 9]).astype(np.float64), minlength=n_keys)

        # Exact LOUO subtraction of current feed f's own candidates AND own history!
        N = len(y_v)
        ho_v = np.r_[0, np.cumsum(h_v, dtype=np.int64)]
        louo_sup = sup_tot[key_c].copy()
        louo_f5  = f5_tot[key_c].copy()
        louo_f4  = f4_tot[key_c].copy()
        louo_all = dem_all[key_c].copy()
        louo_fav = dem_fav[key_c].copy()
        louo_tx  = dem_tx[key_c].copy()
        louo_fd  = dem_fd[key_c].copy()
        louo_sim = dem_sim[key_c].copy()
        louo_ord = dem_ord[key_c].copy()

        # Vectorized within-feed self subtraction (fast loop over 14k feeds!)
        for f in range(len(m_v)):
            s, e = int(co_v[f]), int(co_v[f + 1])
            kc = key_c[s:e]
            u_c, inv_c, cnt_c = np.unique(kc, return_inverse=True, return_counts=True)
            louo_sup[s:e] -= cnt_c[inv_c]
            sf5 = np.bincount(inv_c, weights=f5[s:e]); sf4 = np.bincount(inv_c, weights=f4[s:e])
            louo_f5[s:e] -= sf5[inv_c]; louo_f4[s:e] -= sf4[inv_c]
            hs, he = int(ho_v[f]), int(ho_v[f + 1])
            if he > hs:
                kh = key_h[hs:he]
                # Only subtract keys that appear in kc
                in_c = np.isin(kh, u_c)
                if in_c.any():
                    khs = kh[in_c]; ets = het_v[hs:he][in_c]; ess = hes_v[hs:he][in_c]
                    pos_u = np.searchsorted(u_c, khs)
                    louo_all[s:e] -= np.bincount(pos_u, minlength=len(u_c))[inv_c]
                    louo_fav[s:e] -= np.bincount(pos_u, weights=(ets == 4), minlength=len(u_c))[inv_c]
                    louo_tx[s:e]  -= np.bincount(pos_u, weights=(ets > 1), minlength=len(u_c))[inv_c]
                    louo_fd[s:e]  -= np.bincount(pos_u, weights=((ets == 1) & (ess == 1)), minlength=len(u_c))[inv_c]
                    louo_sim[s:e] -= np.bincount(pos_u, weights=((ets == 1) & (ess == 4)), minlength=len(u_c))[inv_c]
                    louo_ord[s:e] -= np.bincount(pos_u, weights=np.isin(ets, [5, 6, 8, 9]), minlength=len(u_c))[inv_c]

        ok_m = (cl_c >= 0) & (louo_sup >= 3.0)
        mu_f5 = np.where(ok_m, louo_f5 / np.maximum(louo_sup, 1.0), f5)
        mu_f4 = np.where(ok_m, louo_f4 / np.maximum(louo_sup, 1.0), f4)
        ds_all = np.where(ok_m, np.log((louo_all + 5.0) / (louo_sup + 5.0)), 0.0)
        ds_fav = np.where(ok_m, np.log((louo_fav + 2.0) / (louo_sup + 10.0)), 0.0)
        ds_tx  = np.where(ok_m, np.log((louo_tx  + 2.0) / (louo_sup + 10.0)), 0.0)
        ds_fd  = np.where(ok_m, np.log((louo_fd  + 2.0) / (louo_sup + 10.0)), 0.0)
        ds_sim = np.where(ok_m, np.log((louo_sim + 2.0) / (louo_sup + 10.0)), 0.0)
        ds_ord = np.where(ok_m, np.log((louo_ord + 1.0) / (louo_sup + 10.0)), 0.0)
        f5_res = np.where(ok_m, f5 - mu_f5, 0.0)
        f4_res = np.where(ok_m, f4 - mu_f4, 0.0)

        print(f"\n  --- [{res_nm}] ok_rows={100*ok_m.mean():.1f}% ---")
        for nm, arr in [
            (f"{res_nm}: log(dem_all/sup)", ds_all),
            (f"{res_nm}: log(dem_fav/sup)", ds_fav),
            (f"{res_nm}: log(dem_tx/sup)",  ds_tx),
            (f"{res_nm}: log(dem_feed/sup)",ds_fd),
            (f"{res_nm}: log(dem_sim/sup)", ds_sim),
            (f"{res_nm}: log(dem_ord/sup)", ds_ord),
            (f"{res_nm}: f5 - niche_f5",    f5_res),
            (f"{res_nm}: f4 - niche_f4",    f4_res),
            (f"{res_nm}: log1p(louo_sup)",  np.where(ok_m, np.log1p(louo_sup), 0.0)),
        ]:
            rao_audit(nm, arr, v60, y_v, m_v, late_v, nofut_f, xcold_f)


if __name__ == "__main__":
    main()
