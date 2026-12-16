#!/usr/bin/env python3
"""Signal Engine #14 (`B2` Strictly-Causal History Stitching — Evicted Events Beyond h=256!).

Recovers older history events pushed off Avito's 256-event truncation cliff by scanning
strictly earlier (`ts_prev < ts_cur`) snapshots of the SAME `user_id > 0` across
`train` (3.15M feeds) -> `val` -> `test`.

Computes 10 strictly causal, zero-label evicted-history features (exact item match,
high-intent exact match, long-term category share, and raw + BehavMetric-128 cosine match
to evicted items!), then runs an exact `y_norm` QSM Rao audit ABOVE `v060m1` (0.40346 LB)
AND verifies `val` vs `test` (Public & Private!) coverage parity!
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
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

OUT = SCRATCH / "outputs/b2_stitched_hist"


def open_emb(split: str) -> np.ndarray:
    d = ROOT / "data/competition" / split / "item_embeddings"
    meta = json.loads((d / "data.meta").read_text())
    return np.memmap(d / "data.memmap", dtype=meta["dtype"], mode="r", shape=tuple(meta["shape"]))


def extract_evicted_features(target_split: str, enc: BehavioralContentEncoder) -> tuple[np.ndarray, list[str]]:
    """For `target_split` in ('val', 'test'), strictly stitch earlier snapshots from train (+ earlier val/test)."""
    t0 = time.time()
    NN = ROOT / "artifacts/nn"
    sd = NN / target_split
    uid = np.load(sd / "user_id.npy").astype(np.int64)
    ts = np.load(sd / "timestamp.npy").astype(np.int64)
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]

    ci = np.load(sd / "item_id.npy").astype(np.int32)
    cc = np.load(sd / "category_id.npy").astype(np.int32)
    ce = np.load(sd / "item_id__embedding_idx.npy").astype(np.int64)
    hi = np.load(sd / "history__item_id.npy").astype(np.int32)
    hc = np.load(sd / "history__category_id.npy").astype(np.int32)

    # Target users that actually have user_id > 0
    target_users = set(int(u) for u in np.unique(uid[uid > 0]))
    print(f"[B2:{target_split}] feeds={len(m):,} pos_uid_feeds={(uid>0).sum():,} uniq_users={len(target_users):,} h>=200={(h>=200).sum():,}", flush=True)

    # Gather strictly earlier snapshots from: train (+ val if target_split=='test', + earlier feeds in target_split!)
    # Store per user: list of (ts_snap, split_name, feed_idx)
    user_snaps: dict[int, list[tuple[int, str, int]]] = defaultdict(list)

    # 1. Scan train (3.15M feeds -> fast vectorized isin!)
    tr_uid = np.load(NN / "train/user_id.npy", mmap_mode="r")
    tr_ts = np.load(NN / "train/timestamp.npy", mmap_mode="r")
    tr_h = np.load(NN / "train/h.npy", mmap_mode="r")
    u_arr = np.fromiter(target_users, dtype=np.int64)
    tr_match = np.flatnonzero(np.isin(tr_uid, u_arr) & (tr_h > 0))
    for f in tr_match:
        user_snaps[int(tr_uid[f])].append((int(tr_ts[f]), "train", int(f)))
    print(f"  matched {len(tr_match):,} train snapshots across {len(user_snaps):,} target users ({time.time()-t0:.1f}s)", flush=True)

    # 2. If target_split == 'test', also include val snapshots (Sep 22-24 < Sep 26-29!)
    if target_split == "test":
        v_uid = np.load(NN / "val/user_id.npy")
        v_ts = np.load(NN / "val/timestamp.npy")
        v_h = np.load(NN / "val/h.npy")
        v_match = np.flatnonzero(np.isin(v_uid, u_arr) & (v_h > 0))
        for f in v_match:
            user_snaps[int(v_uid[f])].append((int(v_ts[f]), "val", int(f)))

    # 3. Also include earlier snapshots within target_split itself!
    for f in np.flatnonzero((uid > 0) & (h > 0)):
        user_snaps[int(uid[f])].append((int(ts[f]), target_split, int(f)))

    # Sort each user's snapshots chronologically
    for u in user_snaps:
        user_snaps[u].sort(key=lambda x: x[0])

    # Load history arrays for train (only needed rows!), val, and target_split
    tr_ho = np.r_[0, np.cumsum(np.asarray(tr_h, dtype=np.int64))]
    tr_hi_mm = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    tr_hc_mm = np.load(NN / "train/history__category_id.npy", mmap_mode="r")
    tr_het_mm = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    tr_he_mm = np.load(NN / "train/history__item_id__embedding_idx.npy", mmap_mode="r")
    tr_emb_mm = open_emb("train")

    va_ho = va_hi = va_hc = va_het = va_he = va_emb_mm = None
    if target_split == "test":
        va_h = np.load(NN / "val/h.npy").astype(np.int32)
        va_ho = np.r_[0, np.cumsum(va_h, dtype=np.int64)]
        va_hi = np.load(NN / "val/history__item_id.npy").astype(np.int32)
        va_hc = np.load(NN / "val/history__category_id.npy").astype(np.int32)
        va_het = np.load(NN / "val/history__event_type.npy").astype(np.int32)
        va_he = np.load(NN / "val/history__item_id__embedding_idx.npy").astype(np.int64)
        va_emb_mm = open_emb("val")

    cur_het = np.load(sd / "history__event_type.npy").astype(np.int32)
    cur_he = np.load(sd / "history__item_id__embedding_idx.npy").astype(np.int64)
    cur_emb_mm = open_emb(target_split)

    # Precompute candidate unit embeddings & BehavMetric-128 embeddings for affected feeds only!
    names = [
        "evict_n_events",       # log1p(# recovered evicted events)
        "evict_exact_cnt",      # log1p(exact item match count in evicted history!)
        "evict_exact_et2p",     # exact item match with high intent et>=2 in evicted history!
        "evict_cat_cnt",        # log1p(same-cat count in evicted history)
        "evict_cat_share",      # same-cat share in evicted history (long-term taste!)
        "evict_cat_et2p_share", # high-intent same-cat share in evicted history
        "evict_raw_max",        # max raw emb128 cosine to evicted items
        "evict_raw_top3",       # top-3 mean raw cosine to evicted items
        "evict_beh_max",        # max BehavMetric-128 cosine to evicted items
        "evict_beh_top3",       # top-3 mean BehavMetric-128 cosine to evicted items
        "evict_beh_sc_max",     # same-cat max BehavMetric-128 cosine to evicted items
        "evict_cat_delta",      # evict_cat_share - current_cat_share (persistent vs transient!)
    ]
    N = len(ci)
    F = np.zeros((N, len(names)), dtype=np.float32)

    n_affected_feeds = 0
    n_evicted_total = 0

    for f in range(len(m)):
        u = int(uid[f])
        if u <= 0 or u not in user_snaps:
            continue
        t_cur = int(ts[f])
        # Strictly earlier snapshots!
        prev = [(tp, sp, pf) for (tp, sp, pf) in user_snaps[u] if tp < t_cur]
        if not prev:
            continue
        # Keep up to 12 most recent earlier snapshots (covers thousands of evicted events!)
        prev = prev[-12:]

        hs, he_i = int(ho[f]), int(ho[f + 1])
        cur_items = set(int(x) for x in hi[hs:he_i]) if he_i > hs else set()

        # Collect evicted events (items NOT in current snapshot's history!)
        ev_items = []
        ev_cats = []
        ev_ets = []
        ev_embs = []  # raw unit vectors [128]
        seen_ev = set()

        for tp, sp, pf in reversed(prev):
            if sp == "train":
                s0, e0 = int(tr_ho[pf]), int(tr_ho[pf + 1])
                i_a = np.asarray(tr_hi_mm[s0:e0], dtype=np.int32)
                c_a = np.asarray(tr_hc_mm[s0:e0], dtype=np.int32)
                et_a = np.asarray(tr_het_mm[s0:e0], dtype=np.int32)
                ei_a = np.asarray(tr_he_mm[s0:e0], dtype=np.int64)
                em_mm = tr_emb_mm
            elif sp == "val" and target_split != "val":
                s0, e0 = int(va_ho[pf]), int(va_ho[pf + 1])
                i_a, c_a, et_a, ei_a, em_mm = va_hi[s0:e0], va_hc[s0:e0], va_het[s0:e0], va_he[s0:e0], va_emb_mm
            else:
                s0, e0 = int(ho[pf]), int(ho[pf + 1])
                i_a, c_a, et_a, ei_a, em_mm = hi[s0:e0], hc[s0:e0], cur_het[s0:e0], cur_he[s0:e0], cur_emb_mm

            for idx in range(len(i_a)):
                it = int(i_a[idx])
                if it in cur_items:
                    continue
                ev_items.append(it)
                ev_cats.append(int(c_a[idx]))
                ev_ets.append(int(et_a[idx]))
                # Keep up to 192 unique evicted item embeddings for fast cosine!
                if it not in seen_ev and len(ev_embs) < 192 and int(ei_a[idx]) >= 0:
                    seen_ev.add(it)
                    v = np.asarray(em_mm[int(ei_a[idx])], dtype=np.float32) * (1.0 / 127.0)
                    vn = float(np.linalg.norm(v))
                    if vn > 1e-6:
                        ev_embs.append((v / vn, int(c_a[idx])))

        if not ev_items:
            continue
        n_affected_feeds += 1
        n_evicted_total += len(ev_items)

        cs, ce_i = int(co[f]), int(co[f + 1])
        M = ce_i - cs
        c_items = ci[cs:ce_i]
        c_cats = cc[cs:ce_i]
        c_eidx = ce[cs:ce_i]

        # Count exact & category stats
        ev_n = float(len(ev_items))
        F[cs:ce_i, 0] = np.log1p(ev_n)

        item_cnt = defaultdict(int)
        item_et2 = defaultdict(int)
        cat_cnt = defaultdict(int)
        cat_et2 = defaultdict(int)
        tot_et2 = 0
        for it, ca, et in zip(ev_items, ev_cats, ev_ets):
            item_cnt[it] += 1
            cat_cnt[ca] += 1
            if et >= 2:
                item_et2[it] += 1
                cat_et2[ca] += 1
                tot_et2 += 1

        cur_cat_cnt = defaultdict(int)
        cur_h_n = max(1, he_i - hs)
        for ca in hc[hs:he_i]:
            cur_cat_cnt[int(ca)] += 1

        for j in range(M):
            it = int(c_items[j])
            ca = int(c_cats[j])
            if it in item_cnt:
                F[cs + j, 1] = np.log1p(item_cnt[it])
                F[cs + j, 2] = np.log1p(item_et2[it])
            cc_n = cat_cnt.get(ca, 0)
            F[cs + j, 3] = np.log1p(cc_n)
            sh = cc_n / ev_n
            F[cs + j, 4] = sh
            F[cs + j, 5] = (cat_et2.get(ca, 0) / max(1, tot_et2)) if tot_et2 > 0 else 0.0
            F[cs + j, 11] = sh - (cur_cat_cnt.get(ca, 0) / float(cur_h_n))

        # Raw & BehavMetric-128 cosine match to evicted items!
        if ev_embs:
            EvR = np.stack([x[0] for x in ev_embs], axis=0)  # [E, 128]
            EvC = np.array([x[1] for x in ev_embs], dtype=np.int64)
            ok_c = c_eidx >= 0
            CandR = np.asarray(cur_emb_mm[np.maximum(c_eidx, 0)], dtype=np.float32) * (1.0 / 127.0)
            CandR /= np.maximum(np.linalg.norm(CandR, axis=1, keepdims=True), 1e-6)
            CandR *= ok_c[:, None].astype(np.float32)

            Sr = CandR @ EvR.T  # [M, E]
            F[cs:ce_i, 6] = Sr.max(axis=1)
            F[cs:ce_i, 7] = np.partition(Sr, Sr.shape[1] - 3, axis=1)[:, -3:].mean(axis=1) if Sr.shape[1] >= 3 else Sr.max(axis=1)

            with torch.no_grad():
                CandB = enc.encode_pure(torch.from_numpy(CandR), torch.from_numpy(c_cats.astype(np.int64))).numpy()
                CandB *= ok_c[:, None].astype(np.float32)
                EvB = enc.encode_pure(torch.from_numpy(EvR), torch.from_numpy(EvC)).numpy()
            Sb = CandB @ EvB.T
            F[cs:ce_i, 8] = Sb.max(axis=1)
            F[cs:ce_i, 9] = np.partition(Sb, Sb.shape[1] - 3, axis=1)[:, -3:].mean(axis=1) if Sb.shape[1] >= 3 else Sb.max(axis=1)
            for ca_u in np.unique(c_cats):
                ie = np.flatnonzero(EvC == ca_u)
                if len(ie) == 0:
                    continue
                ic = np.flatnonzero(c_cats == ca_u)
                F[cs + ic, 10] = Sb[np.ix_(ic, ie)].max(axis=1)

    print(
        f"[B2:{target_split}] DONE in {time.time()-t0:.1f}s | affected_feeds={n_affected_feeds:,}/{len(m):,} ({100*n_affected_feeds/len(m):.1f}%) "
        f"| avg_evicted={n_evicted_total/max(1,n_affected_feeds):.1f} | exact_nz={(F[:,1]>0).mean()*100:.3f}%",
        flush=True,
    )
    return F, names


def main():
    t0 = time.time()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    ck = torch.load(SCRATCH / "outputs/behav_metric/behav_pure_encoder.pt", map_location="cpu", weights_only=False)
    enc = BehavioralContentEncoder(d_hid=int(ck["d_hid"]), d_out=int(ck["d_out"]), use_id=False)
    enc.load_state_dict(ck["pure_state"], strict=False); enc.eval()

    Fv, names = extract_evicted_features("val", enc)
    Ft, _ = extract_evicted_features("test", enc)
    np.save(OUT / "val_b2_evict12.npy", Fv.astype(np.float16))
    np.save(OUT / "test_b2_evict12.npy", Ft.astype(np.float16))

    # Exact y_norm QSM Rao audit ABOVE v060m1 (0.40346 LB)!
    NN = ROOT / "artifacts/nn/val"
    y = np.load(NN / "target.npy").astype(np.float32)
    m = np.load(NN / "m.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    _, _, late_v = val_splits(str(ROOT / "artifacts/nn"))
    base = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    base53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    aff_f = np.array([Fv[co[f], 0] > 0 for f in range(len(m))])

    # Check Public vs Private test coverage parity!
    tm = np.load(ROOT / "artifacts/nn/test/m.npy").astype(np.int32)
    tts = np.load(ROOT / "artifacts/nn/test/timestamp.npy")
    pub_r = np.repeat(tts <= np.quantile(tts, 0.30), tm)
    print(f"\n[TEST COVERAGE PARITY] val_aff={(Fv[:,0]>0).mean()*100:.1f}% | test_PUB_aff={(Ft[pub_r,0]>0).mean()*100:.1f}% | test_PRV_aff={(Ft[~pub_r,0]>0).mean()*100:.1f}%", flush=True)

    def rao(x, b, fmask=None):
        g_f = np.zeros(len(m)); v_f = np.zeros(len(m))
        for f in range(len(m)):
            if fmask is not None and not fmask[f]: continue
            s, e = int(co[f]), int(co[f + 1])
            yf = y[s:e].astype(np.float64); pf = yf.sum()
            if pf <= 0: continue
            bf = b[s:e]; bf = bf - bf.max()
            p = np.exp(bf); p /= p.sum()
            xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            xf -= (p * xf).sum()
            g_f[f] = float(((yf / pf - p) * xf).sum())
            v_f[f] = float((p * xf * xf).sum())
        act = (v_f > 1e-12) & (fmask if fmask is not None else True)
        num = g_f[act].sum(); se = np.sqrt((g_f[act] ** 2).sum())
        return float(num / max(se, 1e-12)), float(-0.5 * num * num / max(v_f[act].sum(), 1e-12) / max(1, int(act.sum())))

    print(f"\n=== EXACT y_norm QSM RAO AUDIT: Signal Engine #14 (B2 Evicted-History Stitching) ABOVE v060m1 ({time.time()-t0:.1f}s) ===", flush=True)
    keep = []
    for j, nm in enumerate(names):
        xv = Fv[:, j]
        xvz = feed_z_only(xv, m)
        z53, _ = rao(xv, base53)
        zm1, dqm1 = rao(xv, base)
        zm1z, _ = rao(xvz, base)
        zlt, _ = rao(xv, base, late_v)
        zaf, dqaf = rao(xv, base, aff_f)
        star = " ***" if max(abs(zm1), abs(zm1z)) >= 2.2 else (" *" if max(abs(zm1), abs(zm1z)) >= 1.6 else "")
        print(
            f"  [{j:2d}] {nm:20s} | vs53={z53:+5.2f}σ vsM1={zm1:+5.2f}σ (fz={zm1z:+5.2f}σ dQ≈{dqm1:+.5f}) "
            f"LATE={zlt:+5.2f}σ AFF={zaf:+5.2f}σ | v={xv.mean():.4f} tp={Ft[pub_r,j].mean():.4f} pr={Ft[~pub_r,j].mean():.4f}{star}",
            flush=True,
        )
        if max(abs(zm1), abs(zm1z)) >= 1.8 and (zm1 * zlt >= 0 or abs(zlt) < 0.8):
            keep.append(j)
    if keep:
        np.save(SCRATCH / "v060_feats_fp16/val_b2_evict.npy", Fv[:, keep].astype(np.float16))
        np.save(SCRATCH / "v060_feats_fp16/test_b2_evict.npy", Ft[:, keep].astype(np.float16))
        print(f"\n[SAVED] {len(keep)} kept B2 cols -> v060_feats_fp16/{{val,test}}_b2_evict.npy: {[names[j] for j in keep]}", flush=True)


if __name__ == "__main__":
    main()
