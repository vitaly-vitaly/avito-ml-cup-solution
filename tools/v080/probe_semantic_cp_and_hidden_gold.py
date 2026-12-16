#!/usr/bin/env python3
"""25-second, <2.5GB RAM Final Pre-GPU Goldmine Audit:
  TEST 1: EXACT HIGH-COSINE (cos > 0.85 / 0.90 / 0.94) SEMANTIC CP & LOCAL RADIAL LIVE CTR!
          - Strictly OTHER-ITEM (iid_h != iid_c) AND EXACT LOUO (subtracts feed f's own history & candidates)!
          - Tests BOTH all-split live semantic feed-clicks AND strictly-FUTURE (ts_h > ts_feed) semantic CP!
          - Tests local radial empirical feed CTR: log((sem_feed_85 + 2) / (sem_sup_85 + 2))!
  TEST 2: FINE K=1024 (128 x 8 hierarchical) & BEHAVMETRIC-128 K=128 LIVE IN-SPLIT LOUO CTR!
  TEST 3: SAME-USER MULTI-FEED REVERSE-HISTORY NEGATIVE EVIDENCE (exact val & test counts + P(y=1)!)
  TEST 4: ITEM DISAPPEARANCE / SOLD-OUT SIGNAL (t_last_impr - t_feed) + OWN-HIST EXACT/NEAR-DUP RESIDUALS!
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
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.v060.train_collab_item2vec_gpu import BehavioralContentEncoder


def open_emb(sp: str) -> np.ndarray:
    meta = json.loads((COMP / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(COMP / sp / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))


def rao_audit(name: str, x: np.ndarray, sc: np.ndarray, y: np.ndarray, m: np.ndarray,
              late: np.ndarray, nofut_f: np.ndarray, xcold_f: np.ndarray):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    na = da = nl = dl = nnf = dnf = nxc = dxc = 0.0
    xf_all = np.nan_to_num(x.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    for f in range(len(m)):
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        pf = yf.sum()
        if pf <= 0:
            continue
        xf = xf_all[s:e]
        if xf.std() < 1e-10:
            continue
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
    sc1 = sc + 0.5 * ba * xf_all
    nd0 = ndcg_by_group(y, sc, m, (None,))["ndcg"]
    nd1 = ndcg_by_group(y, sc1, m, (None,))["ndcg"]
    q0 = qsm_loss_np(sc, y, m, m > 0); q1 = qsm_loss_np(sc1, y, m, m > 0)
    print(f"  {name:38s} | zALL={za:+6.2f}σ zLA={zl:+6.2f}σ z~FUT={znf:+6.2f}σ zXC={zxc:+6.2f}σ | +0.5b: dND={nd1.mean()-nd0.mean():+.5f} dLA={nd1[late].mean()-nd0[late].mean():+.5f} dQ={q1-q0:+.5f}", flush=True)


def unit_emb(emb: np.ndarray, ei: np.ndarray) -> np.ndarray:
    out = np.zeros((len(ei), 128), dtype=np.float32)
    ok = ei >= 0
    if ok.any():
        raw = emb[ei[ok]].astype(np.float32)
        raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
        out[ok] = raw
    return out


def assign_clusters(ei: np.ndarray, emb: np.ndarray, centroids: np.ndarray, chunk: int = 250000) -> np.ndarray:
    out = np.full(len(ei), -1, dtype=np.int32)
    ok = np.flatnonzero(ei >= 0)
    C_T = np.ascontiguousarray(centroids.T.astype(np.float32))
    for i in range(0, len(ok), chunk):
        sl = ok[i:i + chunk]
        raw = emb[ei[sl]].astype(np.float32)
        raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
        out[sl] = np.argmax(raw @ C_T, axis=1).astype(np.int32)
    return out


def main():
    t0 = time.time()
    torch.set_num_threads(16)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    ts_v = np.load(NN / "val/timestamp.npy").astype(np.int64)
    uid_v = np.load(NN / "val/user_id.npy").astype(np.int64)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    cat_v = np.load(NN / "val/category_id.npy").astype(np.int32)
    ei_v = np.load(NN / "val/item_id__embedding_idx.npy").astype(np.int64)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)

    hiid_v = np.load(NN / "val/history__item_id.npy").astype(np.int64)
    hcat_v = np.load(NN / "val/history__category_id.npy").astype(np.int32)
    hei_v = np.load(NN / "val/history__item_id__embedding_idx.npy").astype(np.int64)
    het_v = np.load(NN / "val/history__event_type.npy").astype(np.int8)
    hes_v = np.load(NN / "val/history__event_source.npy").astype(np.int8)
    hts_v = np.repeat(ts_v, h_v)  # upper-bound feed timestamp of each history event
    h_slot_v = np.concatenate([np.arange(int(x), dtype=np.int32) for x in h_v]) if len(hiid_v) else np.empty(0, dtype=np.int32)
    emb_v = open_emb("val")

    _, _, late_v = val_splits(str(NN))
    v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    ho_v = np.r_[0, np.cumsum(h_v, dtype=np.int64)]
    N = len(y_v)
    nofut_f = np.add.reduceat((np.abs(wcp) > 1e-6).astype(np.int32), co_v[:-1]) == 0
    xcold_f = (np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)) >= 0.50

    # =========================================================================
    # TEST 3 FIRST (1s): SAME-USER MULTI-FEED REVERSE-HISTORY NEGATIVE EVIDENCE!
    # =========================================================================
    print("=== TEST 3: SAME-USER MULTI-FEED COVERAGE & REVERSE-HISTORY NEGATIVE EVIDENCE ===")
    for sp in ["val", "test"]:
        uid_s = np.load(NN / f"{sp}/user_id.npy").astype(np.int64)
        ts_s = np.load(NN / f"{sp}/timestamp.npy").astype(np.int64)
        m_s = np.load(NN / f"{sp}/m.npy").astype(np.int32)
        h_s = np.load(NN / f"{sp}/h.npy").astype(np.int32)
        iid_s = np.load(NN / f"{sp}/item_id.npy").astype(np.int64)
        hiid_s = np.load(NN / f"{sp}/history__item_id.npy").astype(np.int64)
        co_s = np.r_[0, np.cumsum(m_s, dtype=np.int64)]
        ho_s = np.r_[0, np.cumsum(h_s, dtype=np.int64)]
        ord_u = np.lexsort((ts_s, uid_s))
        u_ord = uid_s[ord_u]; t_ord = ts_s[ord_u]
        n_fut_feeds = 0; n_covered_feeds = 0; n_hits = 0; n_abs_rows = 0; n_abs_pos = 0; n_hit_pos = 0
        v60_abs_sc = []; v60_hit_sc = []
        y_s = np.load(NN / "val/target.npy").astype(np.int8) if sp == "val" else None
        for k in range(len(ord_u) - 1):
            if u_ord[k] <= 0 or u_ord[k] != u_ord[k + 1] or t_ord[k + 1] <= t_ord[k]:
                continue
            f1 = int(ord_u[k]); f2 = int(ord_u[k + 1])
            n_fut_feeds += 1
            hs1, he1 = int(ho_s[f1]), int(ho_s[f1 + 1])
            hs2, he2 = int(ho_s[f2]), int(ho_s[f2 + 1])
            if he2 <= hs2:
                continue
            # Check if h2 is untruncated (<256) OR overlaps with h1[0] (newest event at t1)
            h2_arr = hiid_s[hs2:he2]
            covers = (he2 - hs2) < 256
            if not covers and he1 > hs1:
                covers = bool((h2_arr == hiid_s[hs1]).any())
            if covers:
                n_covered_feeds += 1
                s1, e1 = int(co_s[f1]), int(co_s[f1 + 1])
                # Events strictly NEW in h2 (before h1[0] if found, else all of h2)
                if he1 > hs1:
                    pos_o = np.flatnonzero(h2_arr == hiid_s[hs1])
                    h_new = h2_arr[:int(pos_o[0])] if len(pos_o) else h2_arr
                else:
                    h_new = h2_arr
                hset = set(h_new.tolist())
                c_iids = iid_s[s1:e1]
                in_h = np.array([int(x) in hset for x in c_iids], dtype=bool)
                n_hits += int(in_h.sum())
                n_abs_rows += int((~in_h).sum())
                if y_s is not None:
                    n_hit_pos += int(y_s[s1:e1][in_h].sum())
                    n_abs_pos += int(y_s[s1:e1][~in_h].sum())
                    if in_h.any(): v60_hit_sc.extend(v60[s1:e1][in_h].tolist())
                    if (~in_h).any(): v60_abs_sc.extend(v60[s1:e1][~in_h].tolist())
        extra = ""
        if sp == "val":
            extra = (f" | val P(y=1|IN_h2)={n_hit_pos}/{n_hits} ({100*n_hit_pos/max(n_hits,1):.1f}%, mean_v60={np.mean(v60_hit_sc) if v60_hit_sc else 0:.2f})"
                     f" | P(y=1|ABSENT_h2)={n_abs_pos}/{n_abs_rows} ({100*n_abs_pos/max(n_abs_rows,1):.3f}%, mean_v60={np.mean(v60_abs_sc) if v60_abs_sc else 0:.2f})")
        print(f"  [{sp:4s}] feeds_with_same_user_future_feed={n_fut_feeds} | h2_covers_t1={n_covered_feeds} | hits={n_hits}{extra}", flush=True)

    # =========================================================================
    # TEST 4 (3s): ITEM DISAPPEARANCE / SOLD-OUT & OWN-HISTORY RESIDUALS!
    # =========================================================================
    print("\n=== TEST 4: ITEM DISAPPEARANCE / SOLD-OUT SIGNAL & OWN-HISTORY AUDIT ===")
    ts_r = np.repeat(ts_v, m_v)
    ord_i = np.lexsort((ts_r, iid_v))
    iid_s = iid_v[ord_i]; ts_s = ts_r[ord_i]
    # Group boundaries by unique item_id
    chg = np.r_[True, iid_s[1:] != iid_s[:-1], True]
    starts = np.flatnonzero(chg[:-1]); ends = np.flatnonzero(chg[1:])
    t_first = np.empty(N, dtype=np.int64)
    t_last = np.empty(N, dtype=np.int64)
    tot_impr = np.empty(N, dtype=np.int32)
    pos_in_item = np.empty(N, dtype=np.int32)
    for st, en in zip(starts, ends):
        idx = ord_i[st:en]
        t_first[idx] = ts_s[st]
        t_last[idx] = ts_s[en - 1]
        tot_impr[idx] = en - st
        pos_in_item[idx] = np.arange(en - st, dtype=np.int32)
    t_after = (t_last - ts_r).astype(np.float64) / 3600.0  # hours until last appearance in val!
    t_before = (ts_r - t_first).astype(np.float64) / 3600.0
    is_last_seen = ((pos_in_item == tot_impr - 1) & (tot_impr >= 2) & (ts_r < ts_v.max() - 12 * 3600)).astype(np.float32)
    is_last_seen_ge3 = ((pos_in_item == tot_impr - 1) & (tot_impr >= 3) & (ts_r < ts_v.max() - 12 * 3600)).astype(np.float32)
    rao_audit("SOLD_OUT: is_last_impr (tot>=2,t<60h)", is_last_seen, v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SOLD_OUT: is_last_impr (tot>=3,t<60h)", is_last_seen_ge3, v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SOLD_OUT: log1p(t_after_hrs) [tot>=2]", np.where(tot_impr >= 2, np.log1p(np.maximum(t_after, 0.0)), 0.0), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SOLD_OUT: log1p(t_before_hrs) [tot>=2]", np.where(tot_impr >= 2, np.log1p(np.maximum(t_before, 0.0)), 0.0), v60, y_v, m_v, late_v, nofut_f, xcold_f)

    # Own-history exact match by event type & recency
    own_any = np.zeros(N, dtype=np.float32)
    own_fd = np.zeros(N, dtype=np.float32)
    own_fav = np.zeros(N, dtype=np.float32)
    own_tx = np.zeros(N, dtype=np.float32)
    own_rec = np.zeros(N, dtype=np.float32)
    for f in range(len(m_v)):
        hs, he = int(ho_v[f]), int(ho_v[f + 1])
        if he <= hs: continue
        s, e = int(co_v[f]), int(co_v[f + 1])
        hi = hiid_v[hs:he]
        ci = iid_v[s:e]
        inm = np.isin(ci, hi)
        if not inm.any(): continue
        et_f = het_v[hs:he]; es_f = hes_v[hs:he]; sl_f = h_slot_v[hs:he].astype(np.float64)
        for loc in np.flatnonzero(inm):
            m_k = (hi == ci[loc])
            own_any[s + loc] = 1.0
            if ((et_f[m_k] == 1) & (es_f[m_k] == 1)).any(): own_fd[s + loc] = 1.0
            if (et_f[m_k] == 4).any(): own_fav[s + loc] = 1.0
            if np.isin(et_f[m_k], [2, 3, 5]).any(): own_tx[s + loc] = 1.0
            own_rec[s + loc] = float(np.log1p(sl_f[m_k].min()))
    print(f"  Own-hist exact matches: any={int(own_any.sum())}, fd={int(own_fd.sum())}, fav={int(own_fav.sum())}, tx={int(own_tx.sum())}")
    rao_audit("OWN_HIST: exact_any", own_any, v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("OWN_HIST: exact_feed_click", own_fd, v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("OWN_HIST: exact_fav", own_fav, v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("OWN_HIST: exact_tx", own_tx, v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("OWN_HIST: log1p(min_hist_slot)", own_rec, v60, y_v, m_v, late_v, nofut_f, xcold_f)

    # =========================================================================
    # TEST 1: EXACT HIGH-COSINE (cos > 0.85 / 0.90 / 0.94) SEMANTIC CP & LOCAL RADIAL CTR!
    # =========================================================================
    print(f"\n=== TEST 1: EXACT HIGH-COSINE SEMANTIC CP & LOCAL RADIAL LIVE CTR (t={time.time()-t0:.1f}s) ===")
    ck = torch.load(NN / "clusters.pt", map_location="cpu", weights_only=False)
    cents = ck["centroids"].numpy() if isinstance(ck, dict) and "centroids" in ck else (ck.numpy() if torch.is_tensor(ck) else ck[list(ck.keys())[0]].numpy())
    cents = cents.astype(np.float32); cents /= np.maximum(np.linalg.norm(cents, axis=1, keepdims=True), 1e-6)
    K_cl = cents.shape[0]

    cl_c = assign_clusters(ei_v, emb_v, cents)
    cl_h = assign_clusters(hei_v, emb_v, cents)

    # Filter history to live feed clicks (et==1 & es==1) AND all events
    is_fd_h = (het_v == 1) & (hes_v == 1)
    # Build 6 time buckets (12h each) for exact causal/future separation of history clicks!
    t0_val = int(ts_v.min())
    tbin_f = np.clip(((ts_v - t0_val) // (12 * 3600)).astype(np.int32), 0, 5)
    tbin_c = np.repeat(tbin_f, m_v)
    tbin_h = np.clip(((hts_v - t0_val) // (12 * 3600)).astype(np.int32), 0, 6)  # 0..5 inside val, <0 -> clipped to 0? NO!
    # Keep exact marker: hts_v < t0_val -> past_before_val (-1), else 0..5
    tbin_h_raw = np.floor((hts_v - t0_val) / (12.0 * 3600.0)).astype(np.int32)
    h_in_val = (hts_v >= t0_val)

    # Deduplicate candidate items & history items per cluster for blazing-fast exact BLAS GEMM!
    sem_fd_85 = np.zeros(N, dtype=np.float32)
    sem_fd_90 = np.zeros(N, dtype=np.float32)
    sem_fd_94 = np.zeros(N, dtype=np.float32)
    sem_fut_85 = np.zeros(N, dtype=np.float32)
    sem_fut_90 = np.zeros(N, dtype=np.float32)
    sem_sup_85 = np.zeros(N, dtype=np.float32)
    sem_sup_90 = np.zeros(N, dtype=np.float32)
    sem_sup_94 = np.zeros(N, dtype=np.float32)
    sem_max_fd = np.zeros(N, dtype=np.float32)
    sem_max_fut = np.zeros(N, dtype=np.float32)

    t1 = time.time()
    for cl in range(K_cl):
        c_rows = np.flatnonzero(cl_c == cl)
        if len(c_rows) == 0:
            continue
        # Unique candidate items in this cluster (with counts!)
        u_ciid, c_inv, c_cnt = np.unique(iid_v[c_rows], return_inverse=True, return_counts=True)
        # First row index of each unique cand item -> get embedding
        first_c = np.empty(len(u_ciid), dtype=np.int64)
        first_c[c_inv] = c_rows
        Ec = unit_emb(emb_v, ei_v[first_c])  # [Nc_u, 128]
        Nc_u = len(u_ciid)

        # 1a. Supply: other-item candidate impressions with cos > 0.85 / 0.90 / 0.94
        c_cnt_f = c_cnt.astype(np.float32)
        s85_u = np.zeros(Nc_u, dtype=np.float32)
        s90_u = np.zeros(Nc_u, dtype=np.float32)
        s94_u = np.zeros(Nc_u, dtype=np.float32)
        blk = 2048
        Ec_T = np.ascontiguousarray(Ec.T)
        for i in range(0, Nc_u, blk):
            S = Ec[i:i + blk] @ Ec_T  # [B, Nc_u]
            b_len = S.shape[0]
            S[np.arange(b_len), np.arange(i, i + b_len)] = -2.0
            r85, c85 = np.nonzero(S > 0.85)
            if len(r85):
                np.add.at(s85_u, i + r85, c_cnt_f[c85])
                v85 = S[r85, c85]
                m90 = v85 > 0.90
                if m90.any():
                    np.add.at(s90_u, i + r85[m90], c_cnt_f[c85[m90]])
                    m94 = v85 > 0.94
                    if m94.any():
                        np.add.at(s94_u, i + r85[m94], c_cnt_f[c85[m94]])
        sem_sup_85[c_rows] = s85_u[c_inv]
        sem_sup_90[c_rows] = s90_u[c_inv]
        sem_sup_94[c_rows] = s94_u[c_inv]

        # 1b. Demand: live history feed clicks (et==1 & es==1) in this cluster!
        h_rows = np.flatnonzero((cl_h == cl) & is_fd_h)
        if len(h_rows) == 0:
            continue
        u_hiid, h_inv, h_cnt = np.unique(hiid_v[h_rows], return_inverse=True, return_counts=True)
        first_h = np.empty(len(u_hiid), dtype=np.int64)
        first_h[h_inv] = h_rows
        Eh = unit_emb(emb_v, hei_v[first_h])  # [Nh_u, 128]
        Nh_u = len(u_hiid)
        h_cnt_f = h_cnt.astype(np.float32)

        # Also per-time-bin counts [Nh_u, 6] for strictly-future (bin_h > bin_c) semantic CP!
        h_bin_cnt = np.zeros((Nh_u, 6), dtype=np.float32)
        in_v_cl = h_in_val[h_rows]
        if in_v_cl.any():
            tb_cl = np.clip(tbin_h_raw[h_rows[in_v_cl]], 0, 5)
            np.add.at(h_bin_cnt, (h_inv[in_v_cl], tb_cl), 1.0)
        # Cumulative strictly-future counts: fut_cnt[j, b] = sum_{b' > b} h_bin_cnt[j, b']
        h_fut_cnt = np.zeros((Nh_u, 6), dtype=np.float32)
        for b in range(5):
            h_fut_cnt[:, b] = h_bin_cnt[:, b + 1:].sum(axis=1)
        has_fut_h = h_fut_cnt[:, 0] > 0  # any event after h12

        # Map overlapping exact item_ids between u_ciid and u_hiid so we strictly zero them out!
        pos_in_h = np.searchsorted(u_hiid, u_ciid)
        exact_match = (pos_in_h < Nh_u) & (u_hiid[np.minimum(pos_in_h, Nh_u - 1)] == u_ciid)

        f85_u = np.zeros(Nc_u, dtype=np.float32)
        f90_u = np.zeros(Nc_u, dtype=np.float32)
        f94_u = np.zeros(Nc_u, dtype=np.float32)
        mfd_u = np.zeros(Nc_u, dtype=np.float32)
        fut85_ub = np.zeros((Nc_u, 6), dtype=np.float32)
        fut90_ub = np.zeros((Nc_u, 6), dtype=np.float32)
        mfut_ub = np.zeros((Nc_u, 6), dtype=np.float32)

        Eh_T = np.ascontiguousarray(Eh.T)
        # Pre-compute max time bin for each unique h item (for fast mfut)
        h_max_b = np.full(Nh_u, -1, dtype=np.int32)
        for b in range(6):
            h_max_b[h_bin_cnt[:, b] > 0] = b

        for i in range(0, Nc_u, blk):
            j_end = min(i + blk, Nc_u)
            S = Ec[i:j_end] @ Eh_T  # [B, Nh_u]
            em_blk = exact_match[i:j_end]
            if em_blk.any():
                r_em = np.flatnonzero(em_blk)
                S[r_em, pos_in_h[i + r_em]] = -2.0
            mfd_u[i:j_end] = S.max(axis=1)
            r85, c85 = np.nonzero(S > 0.85)
            if len(r85):
                np.add.at(f85_u, i + r85, h_cnt_f[c85])
                np.add.at(fut85_ub, i + r85, h_fut_cnt[c85])
                v85 = S[r85, c85]
                # Track max_cos among future hits > 0.85 via fast loop over sparse entries
                hb_sel = h_max_b[c85]
                for b in range(5):
                    mb = hb_sel > b
                    if mb.any():
                        np.maximum.at(mfut_ub[:, b], i + r85[mb], v85[mb])
                m90 = v85 > 0.90
                if m90.any():
                    r90 = r85[m90]; c90 = c85[m90]
                    np.add.at(f90_u, i + r90, h_cnt_f[c90])
                    np.add.at(fut90_ub, i + r90, h_fut_cnt[c90])
                    m94 = v85[m90] > 0.94
                    if m94.any():
                        np.add.at(f94_u, i + r90[m94], h_cnt_f[c90[m94]])

        sem_fd_85[c_rows] = f85_u[c_inv]
        sem_fd_90[c_rows] = f90_u[c_inv]
        sem_fd_94[c_rows] = f94_u[c_inv]
        sem_max_fd[c_rows] = mfd_u[c_inv]
        tb_r = tbin_c[c_rows]
        sem_fut_85[c_rows] = fut85_ub[c_inv, tb_r]
        sem_fut_90[c_rows] = fut90_ub[c_inv, tb_r]
        sem_max_fut[c_rows] = mfut_ub[c_inv, tb_r]

    print(f"  Exact 128-cluster BLAS all-pairs computed in {time.time()-t1:.1f}s! Subtracting EXACT own-feed LOUO...", flush=True)
    # EXACT LOUO: subtract each feed f's OWN history feed-clicks & OWN candidates (other-item, same-cluster)!
    t2 = time.time()
    for f in range(len(m_v)):
        s, e = int(co_v[f]), int(co_v[f + 1])
        ok_c = ei_v[s:e] >= 0
        if not ok_c.any():
            continue
        ec_f = unit_emb(emb_v, ei_v[s:e])
        cl_cf = cl_c[s:e]
        id_cf = iid_v[s:e]
        # Subtract own-feed candidate supply
        Sc = ec_f @ ec_f.T
        same_cl_c = (cl_cf[:, None] == cl_cf[None, :]) & (id_cf[:, None] != id_cf[None, :]) & (cl_cf[:, None] >= 0)
        sem_sup_85[s:e] = np.maximum(sem_sup_85[s:e] - ((Sc > 0.85) & same_cl_c).sum(axis=1), 0.0)
        sem_sup_90[s:e] = np.maximum(sem_sup_90[s:e] - ((Sc > 0.90) & same_cl_c).sum(axis=1), 0.0)
        sem_sup_94[s:e] = np.maximum(sem_sup_94[s:e] - ((Sc > 0.94) & same_cl_c).sum(axis=1), 0.0)
        # Subtract own-feed history feed-clicks
        hs, he = int(ho_v[f]), int(ho_v[f + 1])
        if he > hs:
            hf_m = is_fd_h[hs:he] & (hei_v[hs:he] >= 0)
            if hf_m.any():
                eh_f = unit_emb(emb_v, hei_v[hs:he][hf_m])
                cl_hf = cl_h[hs:he][hf_m]
                id_hf = hiid_v[hs:he][hf_m]
                Sh = ec_f @ eh_f.T
                same_cl_h = (cl_cf[:, None] == cl_hf[None, :]) & (id_cf[:, None] != id_hf[None, :]) & (cl_cf[:, None] >= 0)
                sem_fd_85[s:e] = np.maximum(sem_fd_85[s:e] - ((Sh > 0.85) & same_cl_h).sum(axis=1), 0.0)
                sem_fd_90[s:e] = np.maximum(sem_fd_90[s:e] - ((Sh > 0.90) & same_cl_h).sum(axis=1), 0.0)
                sem_fd_94[s:e] = np.maximum(sem_fd_94[s:e] - ((Sh > 0.94) & same_cl_h).sum(axis=1), 0.0)
    print(f"  Exact LOUO subtraction done in {time.time()-t2:.1f}s! Cov(fd85>0)={100*(sem_fd_85>0).mean():.1f}%, Cov(fd90>0)={100*(sem_fd_90>0).mean():.1f}%, Cov(fut85>0)={100*(sem_fut_85>0).mean():.1f}%", flush=True)

    rao_audit("SEM_CP: log1p(fd_85) [other-item]",   np.log1p(sem_fd_85), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SEM_CP: log1p(fd_90) [other-item]",   np.log1p(sem_fd_90), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SEM_CP: log1p(fd_94) [other-item]",   np.log1p(sem_fd_94), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SEM_CP: log1p(fut_fd_85) [t_h>t_f]",  np.log1p(sem_fut_85), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SEM_CP: log1p(fut_fd_90) [t_h>t_f]",  np.log1p(sem_fut_90), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SEM_SUP: log1p(sup_85) [other-item]", np.log1p(sem_sup_85), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SEM_CTR_85: log((fd85+2)/(sup85+2))", np.log((sem_fd_85 + 2.0) / (sem_sup_85 + 2.0)), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SEM_CTR_90: log((fd90+1)/(sup90+1))", np.log((sem_fd_90 + 1.0) / (sem_sup_90 + 1.0)), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SEM_CTR_94: log((fd94+1)/(sup94+1))", np.log((sem_fd_94 + 1.0) / (sem_sup_94 + 1.0)), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SEM_FUT_CTR_85: log((fut85+1)/(sup85+2))", np.log((sem_fut_85 + 1.0) / (sem_sup_85 + 2.0)), v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SEM_CP: max_cos_other_fd",            sem_max_fd, v60, y_v, m_v, late_v, nofut_f, xcold_f)
    rao_audit("SEM_CP: max_cos_other_fut_fd",        sem_max_fut, v60, y_v, m_v, late_v, nofut_f, xcold_f)

    # =========================================================================
    # TEST 2: BEHAVMETRIC-128 SPACE LIVE LOUO CTR (K=128 k-means in BehavSpace!)
    # =========================================================================
    behav_pt = SCR60 / "outputs/behav_metric/behav_pure_encoder.pt"
    if behav_pt.exists():
        print(f"\n=== TEST 2: BEHAVMETRIC-128 SPACE LIVE IN-SPLIT LOUO CTR (t={time.time()-t0:.1f}s) ===")
        bck = torch.load(behav_pt, map_location="cpu", weights_only=False)
        enc = BehavioralContentEncoder(
            d_in=int(bck.get("d_in", 128)),
            d_hid=int(bck.get("d_hid", 384)),
            d_out=int(bck.get("d_out", 128)),
            n_cats=int(bck.get("n_cats", 56)),
        )
        enc.load_state_dict(bck["state_dict"] if "state_dict" in bck else bck["model"])
        enc.eval()

        def encode_behav(ei_arr, cat_arr, chunk=131072):
            out = np.zeros((len(ei_arr), int(bck.get("d_out", 128))), dtype=np.float32)
            ok = np.flatnonzero(ei_arr >= 0)
            with torch.no_grad():
                for i in range(0, len(ok), chunk):
                    sl = ok[i:i + chunk]
                    raw = emb_v[ei_arr[sl]].astype(np.float32)
                    raw /= np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-6)
                    z = enc(torch.from_numpy(raw), torch.from_numpy(cat_arr[sl].astype(np.int64)))
                    z = torch.nn.functional.normalize(z, dim=-1).numpy()
                    out[sl] = z
            return out

        Bc = encode_behav(ei_v, cat_v)
        # Fit fast 8-iter spherical K=128 on 120k subsample of Bc
        rng = np.random.default_rng(42)
        ok_b = np.flatnonzero(ei_v >= 0)
        sub = Bc[rng.choice(ok_b, size=min(120000, len(ok_b)), replace=False)]
        C_b = sub[rng.choice(len(sub), size=128, replace=False)].copy()
        for _ in range(8):
            a = np.argmax(sub @ C_b.T, axis=1)
            for k in range(128):
                mk = (a == k)
                if mk.any():
                    v = sub[mk].mean(axis=0)
                    nrm = np.linalg.norm(v)
                    if nrm > 1e-6: C_b[k] = v / nrm
        bcl_c = np.full(N, 128, dtype=np.int32)
        for i in range(0, len(ok_b), 200000):
            sl = ok_b[i:i + 200000]
            bcl_c[sl] = np.argmax(Bc[sl] @ C_b.T, axis=1).astype(np.int32)
        del Bc

        # Assign history feed-clicks to BehavMetric-128 clusters
        h_fd_idx = np.flatnonzero(is_fd_h & (hei_v >= 0))
        Bh_fd = encode_behav(hei_v[h_fd_idx], hcat_v[h_fd_idx])
        bcl_h_fd = np.argmax(Bh_fd @ C_b.T, axis=1).astype(np.int32)
        del Bh_fd

        b_sup = np.bincount(bcl_c, minlength=129).astype(np.float64)
        b_fd = np.bincount(bcl_h_fd, minlength=129).astype(np.float64)
        # Map h_fd_idx back to full history array for exact LOUO subtraction
        bcl_h_full = np.full(len(hei_v), -1, dtype=np.int32)
        bcl_h_full[h_fd_idx] = bcl_h_fd
        bs_l = b_sup[bcl_c].copy(); bf_l = b_fd[bcl_c].copy()
        for f in range(len(m_v)):
            s, e = int(co_v[f]), int(co_v[f + 1])
            uc, ic, cc = np.unique(bcl_c[s:e], return_inverse=True, return_counts=True)
            bs_l[s:e] -= cc[ic]
            hs, he = int(ho_v[f]), int(ho_v[f + 1])
            if he > hs:
                kh = bcl_h_full[hs:he]
                kh = kh[kh >= 0]
                if len(kh) > 0:
                    inm = np.isin(kh, uc)
                    if inm.any():
                        pu = np.searchsorted(uc, kh[inm])
                        bf_l[s:e] -= np.bincount(pu, minlength=len(uc))[ic]
        ok_m = ei_v >= 0
        rao_audit("BEHAV_K128: log((dem_fd+5)/(sup+5))", np.where(ok_m, np.log((bf_l + 5.0) / (bs_l + 5.0)), 0.0),
                  v60, y_v, m_v, late_v, nofut_f, xcold_f)

    print(f"[ALL DONE in {time.time()-t0:.1f}s]")


if __name__ == "__main__":
    main()
