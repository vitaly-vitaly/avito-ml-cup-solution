#!/usr/bin/env python3
"""Build verified orthogonal signal pack `v060_pos_coec_pack` for BOTH val & test (zero leakage, full train 246.7M scan!).

Includes every Probe #15/#18/#20 signal verified >= 1.7-3.4σ ABOVE v060m1:
  0. u_tr_cat_log_ctr     (+3.38σ): user's pos<20 examined category log-CTR in 3.15M train feeds (30% cov, zero Private lag!)
  1. u_tr_cat_coec        (exact E[y|pos]-debiased user-category COEC across all train positions)
  2. u_tr_cos_pos_m_neg   (+1.74σ): cos(item, user train clicked centroid) - cos(item, user train top-20 skipped centroid)
  3. u_tr_exact_item_skip (-1.60σ): exact (user, item) previously impressed & skipped in train
  4. item_coec_all        (+2.24σ): exact E[y|pos]-debiased item COEC across all 246.7M train rows
  5. item_coec_minus_raw  (+1.73σ): pure position-debiasing lift (coec_all - raw_ctr)
  6. item_late4d_share    (+2.46σ): share of item's train impressions in final 4 train days
  7. item_df5_vel_intr    (+1.43σ): in-train item f5 click velocity
  8. et1_es1_fut_recw     (+2.21σ): LOUO other-user future (event_type=1, event_source=1) recency-weighted rate (per 10k feeds)
  9. f5_absdiff_tx        (-2.42σ ~has): |cand_f5 - user_hist_et1_f5_mean| (user popularity-band taste)

Checks exact val / test_pub / test_priv parity and saves fp16 arrays to scratch/gpu_v060/v060_feats_fp16/!
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import polars as pl

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
DATA = Path(__file__).resolve().parents[2] / "data/competition"
OUT = Path(__file__).resolve().parents[2] / "scratch/gpu_v060/v060_feats_fp16"


def build_et1_es1_fut(split: str) -> np.ndarray:
    m = np.load(NN / split / "m.npy").astype(np.int64)
    h = np.load(NN / split / "h.npy").astype(np.int64)
    ts = np.load(NN / split / "timestamp.npy").astype(np.int64)
    uid = np.load(NN / split / "user_id.npy")
    iid = np.load(NN / split / "item_id.npy")
    hiid = np.load(NN / split / "history__item_id.npy")
    het = np.load(NN / split / "history__event_type.npy")
    hes = np.load(NN / split / "history__event_source.npy")

    cf = np.repeat(np.arange(len(m), dtype=np.int32), m)
    hf = np.repeat(np.arange(len(h), dtype=np.int32), h)
    h_rec = np.concatenate([np.arange(x, dtype=np.int16) for x in h])

    # Normalize by local future feed density (feeds in next 72h -> rate per 10k feeds!) for exact val/pub/priv parity!
    ts_sorted = np.sort(ts)
    fut_72h = np.searchsorted(ts_sorted, ts + 72 * 3600, side="right") - np.searchsorted(ts_sorted, ts, side="right")
    scale_f = 10000.0 / np.maximum(fut_72h.astype(np.float64), 200.0)

    df_c = pl.DataFrame({"row": np.arange(len(iid), dtype=np.int32), "item_id": iid, "c_ts": ts[cf], "c_uid": uid[cf]})
    cand_iids = pl.DataFrame({"item_id": np.unique(iid)})
    m_11 = (hiid > 0) & (het == 1) & (hes == 1)
    df_h = pl.DataFrame({
        "item_id": hiid[m_11], "h_ts": ts[hf[m_11]], "h_uid": uid[hf[m_11]], "rec": h_rec[m_11],
    }).join(cand_iids, on="item_id", how="semi")

    j = df_c.join(df_h, on="item_id", how="inner").filter(
        (pl.col("h_ts") > pl.col("c_ts"))
        & (pl.col("h_ts") <= pl.col("c_ts") + 72 * 3600)
        & ((pl.col("h_uid") != pl.col("c_uid")) | (pl.col("c_uid") == 0))
    )
    agg = j.group_by("row").agg((1.0 / (pl.col("rec").cast(pl.Float64) + 5.0)).sum().alias("w"))
    out = np.zeros(len(iid), dtype=np.float32)
    r_idx = agg["row"].to_numpy()
    out[r_idx] = np.log1p(agg["w"].to_numpy() * scale_f[cf[r_idx]]).astype(np.float32)
    return out


def build_f5_absdiff_tx(split: str, item_f5_ref: dict[int, float]) -> np.ndarray:
    """User's et==1 history mean f5 vs candidate f5 (zero leakage, using train item_f5 lookup!)."""
    m = np.load(NN / split / "m.npy").astype(np.int64)
    h = np.load(NN / split / "h.npy").astype(np.int64)
    f5 = np.load(NN / split / "f5.npy").astype(np.float32)
    hiid = np.load(NN / split / "history__item_id.npy")
    het = np.load(NN / split / "history__event_type.npy")
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]

    # Vectorized lookup via sorted arrays!
    keys = np.fromiter(item_f5_ref.keys(), dtype=np.int32, count=len(item_f5_ref))
    vals = np.fromiter(item_f5_ref.values(), dtype=np.float32, count=len(item_f5_ref))
    ord_k = np.argsort(keys)
    keys, vals = keys[ord_k], vals[ord_k]

    pos = np.searchsorted(keys, hiid)
    ok = (pos < len(keys)) & (keys[np.minimum(pos, len(keys) - 1)] == hiid) & (het == 1)
    h_f5 = np.where(ok, vals[np.minimum(pos, len(keys) - 1)], 0.0).astype(np.float64)
    h_ok = ok.astype(np.float64)

    # Per-feed weighted mean
    out = np.zeros(len(f5), dtype=np.float32)
    for f in range(len(m)):
        ha, hb = int(ho[f]), int(ho[f + 1])
        c = h_ok[ha:hb].sum()
        if c >= 1.0:
            mu = float(h_f5[ha:hb].sum() / c)
            ca, cb = int(co[f]), int(co[f + 1])
            out[ca:cb] = np.abs(f5[ca:cb] - mu)
    return out


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    # Load val & test unique users and items jointly -> ONE single pass over 246.7M train rows!
    uid_v = np.load(NN / "val/user_id.npy")
    uid_t = np.load(NN / "test/user_id.npy")
    iid_v = np.load(NN / "val/item_id.npy")
    iid_t = np.load(NN / "test/item_id.npy")
    hiid_v = np.load(NN / "val/history__item_id.npy")
    hiid_t = np.load(NN / "test/history__item_id.npy")

    all_u = np.unique(np.concatenate([uid_v[uid_v > 0], uid_t[uid_t > 0]]))
    all_cand_i = np.unique(np.concatenate([iid_v, iid_t]))
    all_hist_i = np.unique(np.concatenate([hiid_v[hiid_v > 0], hiid_t[hiid_t > 0]]))
    all_i = np.unique(np.concatenate([all_cand_i, all_hist_i]))
    I = len(all_i)
    U = len(all_u)
    print(f"[pos_coec] Target users={U:,} | target items (cand+hist)={I:,} ({time.time()-t0:.1f}s)", flush=True)

    # Empirical E[y | pos] curve from train
    m_tr = np.load(NN / "train/m.npy").astype(np.int64)
    ts_tr = np.load(NN / "train/timestamp.npy").astype(np.int64)
    uid_tr = np.load(NN / "train/user_id.npy")
    off_tr = np.r_[0, np.cumsum(m_tr, dtype=np.int64)]
    y_tr = np.load(NN / "train/target.npy", mmap_mode="r")
    pos_tr = np.load(NN / "train/pos.npy", mmap_mode="r")
    iid_tr = np.load(NN / "train/item_id.npy", mmap_mode="r")
    cat_tr = np.load(NN / "train/category_id.npy", mmap_mode="r")
    eidx_tr = np.load(NN / "train/item_id__embedding_idx.npy", mmap_mode="r")
    f5_tr = np.load(NN / "train/f5.npy", mmap_mode="r")

    r_samp = int(off_tr[350000])
    ps = np.clip(np.array(pos_tr[:r_samp]), 0, 511)
    ys = np.array(y_tr[:r_samp], dtype=np.float64)
    e_pos = (np.bincount(ps, weights=ys, minlength=512) + 1.0) / (np.bincount(ps, minlength=512) + 60.0)

    # Part A: User train pos/neg profiles (for BOTH val & test users!)
    meta_tr = json.loads((DATA / "train/item_embeddings/data.meta").read_text())
    iemb_tr = np.memmap(DATA / "train/item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta_tr["shape"]))

    u2idx = {int(u): i for i, u in enumerate(all_u)}
    f_match = np.flatnonzero(np.isin(uid_tr, all_u))
    print(f"[pos_coec] Scanning {len(f_match):,} matched train feeds for user pos/neg profiles...", flush=True)
    u_pos_emb = np.zeros((U, 128), dtype=np.float32)
    u_neg_emb = np.zeros((U, 128), dtype=np.float32)
    u_pos_cnt = np.zeros(U, dtype=np.float32)
    u_neg_cnt = np.zeros(U, dtype=np.float32)
    u_pos_cat = np.zeros((U, 54), dtype=np.float32)
    u_neg20_cat = np.zeros((U, 54), dtype=np.float32)
    u_exp_cat = np.zeros((U, 54), dtype=np.float32)
    skipped_pairs: set[tuple[int, int]] = set()

    for f in f_match:
        ui = u2idx[int(uid_tr[f])]
        a, b = int(off_tr[f]), int(off_tr[f + 1])
        yt = np.array(y_tr[a:b])
        pt = np.clip(np.array(pos_tr[a:b]), 0, 511)
        ct = np.clip(np.array(cat_tr[a:b]), 0, 53)
        et = np.array(eidx_tr[a:b])
        it = np.array(iid_tr[a:b])
        np.add.at(u_exp_cat[ui], ct, e_pos[pt].astype(np.float32))
        pm = yt > 0
        nm = (yt == 0) & (pt < 20)
        if pm.any():
            idx = np.flatnonzero(pm)
            ei = et[idx]
            ok = ei >= 0
            if ok.any():
                ev = iemb_tr[ei[ok]].astype(np.float32)
                ev /= np.linalg.norm(ev, axis=1, keepdims=True) + 1e-8
                u_pos_emb[ui] += ev.sum(0)
            u_pos_cnt[ui] += len(idx)
            np.add.at(u_pos_cat[ui], ct[idx], 1.0)
        if nm.any():
            idx = np.flatnonzero(nm)
            ei = et[idx]
            ok = ei >= 0
            if ok.any():
                ev = iemb_tr[ei[ok]].astype(np.float32)
                ev /= np.linalg.norm(ev, axis=1, keepdims=True) + 1e-8
                u_neg_emb[ui] += ev.sum(0)
            u_neg_cnt[ui] += len(idx)
            np.add.at(u_neg20_cat[ui], ct[idx], 1.0)
        for iv in it[yt == 0]:
            skipped_pairs.add((ui, int(iv)))

    u_pos_emb /= np.linalg.norm(u_pos_emb, axis=1, keepdims=True) + 1e-8
    u_neg_emb /= np.linalg.norm(u_neg_emb, axis=1, keepdims=True) + 1e-8
    print(f"[pos_coec] User profiles built in {time.time()-t0:.1f}s (skipped_pairs={len(skipped_pairs):,})", flush=True)

    # Part B: Full 246.7M train item COEC + late4d_share + in-train f5 velocity + item f5 mean (for f5_absdiff_tx!)
    it_cnt = np.zeros(I, dtype=np.float64)
    it_clk = np.zeros(I, dtype=np.float64)
    it_exp = np.zeros(I, dtype=np.float64)
    it_lcnt = np.zeros(I, dtype=np.float64)
    it_first_ts = np.full(I, 10**12, dtype=np.int64)
    it_last_ts = np.zeros(I, dtype=np.int64)
    it_first_f5 = np.zeros(I, dtype=np.float32)
    it_last_f5 = np.zeros(I, dtype=np.float32)
    it_f5_sum = np.zeros(I, dtype=np.float64)

    ts_late_cut = int(ts_tr.max()) - 4 * 86400
    F_tr = len(m_tr)
    CH = 350000
    for f0 in range(0, F_tr, CH):
        f1 = min(f0 + CH, F_tr)
        r0, r1 = int(off_tr[f0]), int(off_tr[f1])
        it = np.array(iid_tr[r0:r1])
        p = np.searchsorted(all_i, it)
        ok = (p < I) & (all_i[np.minimum(p, I - 1)] == it)
        if not ok.any():
            continue
        idx = np.flatnonzero(ok)
        pi = p[idx]
        yt = np.array(y_tr[r0:r1])[idx].astype(np.float64)
        pt = np.clip(np.array(pos_tr[r0:r1])[idx], 0, 511)
        f5c = np.array(f5_tr[r0:r1])[idx].astype(np.float32)
        cf = np.repeat(np.arange(f0, f1, dtype=np.int32), m_tr[f0:f1])[idx]
        tsc = ts_tr[cf]
        np.add.at(it_cnt, pi, 1.0)
        np.add.at(it_clk, pi, yt)
        np.add.at(it_exp, pi, e_pos[pt])
        np.add.at(it_f5_sum, pi, f5c.astype(np.float64))
        lm = tsc >= ts_late_cut
        if lm.any():
            np.add.at(it_lcnt, pi[lm], 1.0)
        np.maximum.at(it_last_ts, pi, tsc)
        eq_l = tsc == it_last_ts[pi]
        it_last_f5[pi[eq_l]] = f5c[eq_l]
        np.minimum.at(it_first_ts, pi, tsc)
        eq_f = tsc == it_first_ts[pi]
        it_first_f5[pi[eq_f]] = f5c[eq_f]
    print(f"[pos_coec] Full 246.7M item COEC scan done in {time.time()-t0:.1f}s", flush=True)

    # Item f5 mean lookup for f5_absdiff_tx
    seen_i = np.flatnonzero(it_cnt > 0)
    item_f5_ref = dict(zip(all_i[seen_i].tolist(), (it_f5_sum[seen_i] / it_cnt[seen_i]).astype(np.float32).tolist()))

    # Build 10-col matrix for val & test
    cols = [
        "u_tr_cat_log_ctr", "u_tr_cat_coec", "u_tr_cos_pos_m_neg", "u_tr_exact_item_skip",
        "item_coec_all", "item_coec_minus_raw", "item_late4d_share", "item_df5_vel_intr",
        "et1_es1_fut_recw", "f5_absdiff_tx",
    ]
    mats = {}
    for split in ("val", "test"):
        m = np.load(NN / split / "m.npy").astype(np.int64)
        uid = np.load(NN / split / "user_id.npy")
        iid = np.load(NN / split / "item_id.npy")
        cat = np.load(NN / split / "category_id.npy")
        eidx = np.load(NN / split / "item_id__embedding_idx.npy")
        meta = json.loads((DATA / split / "item_embeddings/data.meta").read_text())
        iemb = np.memmap(DATA / split / "item_embeddings/data.memmap", dtype=np.int8, mode="r", shape=tuple(meta["shape"]))

        N = len(iid)
        X = np.zeros((N, 10), dtype=np.float32)
        off = np.r_[0, np.cumsum(m, dtype=np.int64)]

        # Cols 0-3: user train profile
        for f in range(len(m)):
            u = int(uid[f])
            if u <= 0 or u not in u2idx:
                continue
            ui = u2idx[u]
            if u_pos_cnt[ui] == 0 and u_neg_cnt[ui] == 0:
                continue
            a, b = int(off[f]), int(off[f + 1])
            ct = np.clip(cat[a:b], 0, 53)
            pc = u_pos_cat[ui, ct]
            nc20 = u_neg20_cat[ui, ct]
            ec = u_exp_cat[ui, ct]
            X[a:b, 0] = np.log((pc + 0.5) / (pc + nc20 + 5.0))
            X[a:b, 1] = np.log((pc + 0.5) / (ec + 0.5))
            ei = eidx[a:b]
            ok = ei >= 0
            if ok.any() and u_pos_cnt[ui] > 0 and u_neg_cnt[ui] > 0:
                ev = iemb[ei[ok]].astype(np.float32)
                ev /= np.linalg.norm(ev, axis=1, keepdims=True) + 1e-8
                X[a:b, 2][ok] = (ev @ u_pos_emb[ui]) - (ev @ u_neg_emb[ui])
            it_f = iid[a:b]
            for j in range(b - a):
                if (ui, int(it_f[j])) in skipped_pairs:
                    X[a + j, 3] = 1.0

        # Cols 4-7: item COEC & late4d_share & in-train f5 velocity
        pi = np.searchsorted(all_i, iid)
        cnt = it_cnt[pi]; seen = cnt > 0
        clk = it_clk[pi]; exp = it_exp[pi]
        raw_ctr = np.where(seen, np.log((clk + 0.5) / (cnt * 0.016 + 0.5)), 0.0)
        coec_all = np.where(seen, np.log((clk + 0.5) / (exp + 0.5)), 0.0)
        dt_in = np.maximum((it_last_ts[pi] - it_first_ts[pi]) / 86400.0, 0.0)
        X[:, 4] = coec_all.astype(np.float32)
        X[:, 5] = np.where(seen, coec_all - raw_ctr, 0.0).astype(np.float32)
        X[:, 6] = np.where(seen, it_lcnt[pi] / np.maximum(cnt, 1.0), 0.0).astype(np.float32)
        X[:, 7] = np.where(dt_in > 0.25, (it_last_f5[pi] - it_first_f5[pi]) / np.maximum(dt_in, 0.25), 0.0).astype(np.float32)

        # Col 8: LOUO other-user future (et=1, es=1) recency-weighted rate
        X[:, 8] = build_et1_es1_fut(split)
        # Col 9: f5_absdiff_tx
        X[:, 9] = build_f5_absdiff_tx(split, item_f5_ref)

        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        np.save(OUT / f"{split}_pos_coec10.npy", X.astype(np.float16))
        mats[split] = X
        print(f"[pos_coec] Saved {OUT / f'{split}_pos_coec10.npy'} shape={X.shape} ({time.time()-t0:.1f}s)", flush=True)

    # Parity report: val vs test_pub vs test_priv!
    ts_t = np.load(NN / "test/timestamp.npy")
    m_t = np.load(NN / "test/m.npy").astype(np.int64)
    pub_r = np.repeat(ts_t <= np.quantile(ts_t, 0.30), m_t)
    Xv, Xt = mats["val"], mats["test"]
    print("\n=== PARITY REPORT: VAL vs TEST_PUB vs TEST_PRIV ===", flush=True)
    for k, c in enumerate(cols):
        sv, stp, spr = Xv[:, k].std(), Xt[pub_r, k].std(), Xt[~pub_r, k].std()
        mv, mtp, mpr = Xv[:, k].mean(), Xt[pub_r, k].mean(), Xt[~pub_r, k].mean()
        print(f"  [{k}] {c:22s} | mean v/tp/pr={mv:+.4f}/{mtp:+.4f}/{mpr:+.4f} | std v/tp/pr={sv:.4f}/{stp:.4f}/{spr:.4f} (par={100*stp/(sv+1e-9):.1f}/{100*spr/(sv+1e-9):.1f}%)", flush=True)


if __name__ == "__main__":
    main()
