#!/usr/bin/env python3
"""100% Zero-Leak, Inductive 2nd-Order Category Markov PMI + Event-Type Session Momentum + Diurnal Physics.

Fits strictly on TRAIN histories (584M events) and TRAIN clicks:
  1. 1st- & 2nd-Order Category Transition PMI:
       log P(c_next | c_0) - log P(c_next)
       log P(c_next | c_0, c_1) - log P(c_next)   [54 x 54 -> 54 exact smoothed Markov table!]
       log P(c_next | c_0, et_0, es_0) - log P(c_next)  [action-conditioned next-category transition!]
       log P(c_next | c_0, es_next==1) - log P(c_next)  [specifically FEED-CLICK next-category!]
  2. User Session Momentum & Category-Source Split:
       - cat_streak_len, cat_last_pos_log, cat_last_es1_pos, cat_last_tx_pos
       - cat_feed_vs_search_share (fraction of user's es==1 vs es==0 events in cand_cat!)
       - user_cat_entropy15 & entropy * cat_match
       - cand_in_hist exact recency & split by et==1 / et>=2 / es==1
  3. Moscow-Hour Diurnal Category Affinity: log P(cat | moscow_hour, click) - log P(cat | moscow_hour, imp)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits

NN = Path(__file__).resolve().parents[2] / "artifacts/nn"
BASE = Path(__file__).resolve().parents[2] / "scratch/gpu_v060"
OUT = BASE / "markov_session"
NC = 54
MOSCOW_OFF = 10800


def fit_train_markov_tables():
    t0 = time.time()
    h = np.load(NN / "train/h.npy").astype(np.int64)
    ho = np.r_[0, np.cumsum(h)]
    hcat = np.load(NN / "train/history__category_id.npy", mmap_mode="r")
    het = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    hes = np.load(NN / "train/history__event_source.npy", mmap_mode="r")

    # Sample 15M transitions strictly from TRAIN histories (newest=0 -> oldest=h-1!)
    # Transition: (c2=old, c1=prev) -> c0=next (with et1, es1 at prev, es0 at next!)
    rng = np.random.default_rng(2026)
    valid_f = np.flatnonzero(h >= 3)
    n_samp = 15_000_000
    fids = valid_f[rng.integers(0, len(valid_f), size=n_samp)]
    hl = h[fids]
    t0_pos = np.floor((hl - 2) * (rng.random(n_samp) ** 1.3)).astype(np.int64)
    p0 = ho[fids] + t0_pos
    p1 = p0 + 1
    p2 = p0 + 2

    cnt_marg = np.ones(NC, dtype=np.float64)
    cnt_1 = np.full((NC, NC), 1.0, dtype=np.float64)
    cnt_1_fd = np.full((NC, NC), 1.0, dtype=np.float64)
    cnt_2 = np.full((NC, NC, NC), 0.5, dtype=np.float64)
    # Action-conditioned: (c1, et_bucket [0=et0,1=et1,2=et>=2], es1 [0,1]) -> c0
    cnt_act = np.full((NC, 3, 2, NC), 0.5, dtype=np.float64)

    bs = 1_500_000
    for s in range(0, n_samp, bs):
        e = min(n_samp, s + bs)
        c0 = np.clip(np.asarray(hcat[p0[s:e]], dtype=np.int32), 0, NC - 1)
        c1 = np.clip(np.asarray(hcat[p1[s:e]], dtype=np.int32), 0, NC - 1)
        c2 = np.clip(np.asarray(hcat[p2[s:e]], dtype=np.int32), 0, NC - 1)
        et1 = np.clip(np.asarray(het[p1[s:e]], dtype=np.int32), 0, 2)
        es1 = np.clip(np.asarray(hes[p1[s:e]], dtype=np.int32), 0, 1)
        es0 = np.asarray(hes[p0[s:e]], dtype=np.int32) == 1

        cnt_marg += np.bincount(c0, minlength=NC)
        idx1 = c1 * NC + c0
        cnt_1 += np.bincount(idx1, minlength=NC * NC).reshape(NC, NC)
        if es0.any():
            cnt_1_fd += np.bincount(idx1[es0], minlength=NC * NC).reshape(NC, NC)
        idx2 = (c2 * NC + c1) * NC + c0
        cnt_2 += np.bincount(idx2, minlength=NC * NC * NC).reshape(NC, NC, NC)
        idxa = ((c1 * 3 + et1) * 2 + es1) * NC + c0
        cnt_act += np.bincount(idxa, minlength=NC * 3 * 2 * NC).reshape(NC, 3, 2, NC)

    p_marg = cnt_marg / cnt_marg.sum()
    log_pm = np.log(p_marg)
    pmi_1 = (np.log(cnt_1 / cnt_1.sum(axis=-1, keepdims=True)) - log_pm[None, :]).astype(np.float32)
    pmi_1_fd = (np.log(cnt_1_fd / cnt_1_fd.sum(axis=-1, keepdims=True)) - log_pm[None, :]).astype(np.float32)
    pmi_2 = (np.log(cnt_2 / cnt_2.sum(axis=-1, keepdims=True)) - log_pm[None, None, :]).astype(np.float32)
    pmi_act = (np.log(cnt_act / cnt_act.sum(axis=-1, keepdims=True)) - log_pm[None, None, None, :]).astype(np.float32)

    # Diurnal Moscow-hour x category CTR log-odds strictly on TRAIN clicks!
    tr_ts = np.load(NN / "train/timestamp.npy").astype(np.int64)
    tr_m = np.load(NN / "train/m.npy").astype(np.int32)
    tr_cat = np.load(NN / "train/category_id.npy", mmap_mode="r")
    tr_y = np.load(NN / "train/target.npy", mmap_mode="r")
    hr_f = ((tr_ts + MOSCOW_OFF) // 3600) % 24
    # Sample 400k train feeds for diurnal CTR table
    f_d = rng.choice(len(tr_m), size=min(400_000, len(tr_m)), replace=False)
    tr_co = np.r_[0, np.cumsum(tr_m, dtype=np.int64)]
    imp_hc = np.full((24, NC), 20.0, dtype=np.float64)
    clk_hc = np.full((24, NC), 0.5, dtype=np.float64)
    for f in f_d:
        s, e = int(tr_co[f]), int(tr_co[f + 1])
        hh = int(hr_f[f])
        cb = np.clip(np.asarray(tr_cat[s:e], dtype=np.int32), 0, NC - 1)
        yb = np.asarray(tr_y[s:e], dtype=np.float64)
        imp_hc[hh] += np.bincount(cb, minlength=NC)
        if yb.sum() > 0:
            clk_hc[hh] += np.bincount(cb, weights=yb, minlength=NC)
    ctr_hc = clk_hc / imp_hc
    ctr_h = clk_hc.sum(1, keepdims=True) / imp_hc.sum(1, keepdims=True)
    ctr_c = clk_hc.sum(0, keepdims=True) / imp_hc.sum(0, keepdims=True)
    ctr_g = clk_hc.sum() / imp_hc.sum()
    # Pure interaction: log(CTR(h,c) * CTR_g / (CTR(h) * CTR(c)))
    diurnal_pmi = np.log((ctr_hc * ctr_g) / np.maximum(ctr_h * ctr_c, 1e-12)).astype(np.float32)

    print(f"[markov] Fit 15M-transition 2nd-order + action-cond Markov PMI & diurnal CTR in {time.time()-t0:.1f}s", flush=True)
    return pmi_1, pmi_1_fd, pmi_2, pmi_act, diurnal_pmi


def extract_split(split: str, tables) -> np.ndarray:
    t0 = time.time()
    pmi_1, pmi_1_fd, pmi_2, pmi_act, diurnal_pmi = tables
    sd = NN / split
    m = np.load(sd / "m.npy").astype(np.int32)
    h = np.load(sd / "h.npy").astype(np.int32)
    ts = np.load(sd / "timestamp.npy").astype(np.int64)
    hr = ((ts + MOSCOW_OFF) // 3600) % 24
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    ho = np.r_[0, np.cumsum(h, dtype=np.int64)]

    ciid = np.load(sd / "item_id.npy").astype(np.int32)
    ccat = np.clip(np.load(sd / "category_id.npy").astype(np.int32), 0, NC - 1)
    hiid = np.load(sd / "history__item_id.npy").astype(np.int32)
    hcat = np.clip(np.load(sd / "history__category_id.npy").astype(np.int32), 0, NC - 1)
    het = np.load(sd / "history__event_type.npy").astype(np.int32)
    hes = np.load(sd / "history__event_source.npy").astype(np.int32)

    out = np.zeros((int(co[-1]), 22), dtype=np.float32)
    for f in range(len(m)):
        cs, ce = int(co[f]), int(co[f + 1])
        hs, he = int(ho[f]), int(ho[f + 1])
        M = ce - cs
        if M == 0:
            continue
        cf = ccat[cs:ce]
        cif = ciid[cs:ce]
        # 0: Diurnal Moscow-hour x category affinity
        out[cs:ce, 0] = diurnal_pmi[hr[f], cf]

        K = he - hs
        if K == 0:
            continue
        hc = hcat[hs:he]
        hi = hiid[hs:he]
        he_t = het[hs:he]
        he_s = hes[hs:he]

        # 1-5: 1st-order, feed-click 1st-order, 2nd-order, action-conditioned, and recency-weighted Markov PMI!
        c0 = int(hc[0])
        et0 = min(2, max(0, int(he_t[0])))
        es0 = min(1, max(0, int(he_s[0])))
        out[cs:ce, 1] = pmi_1[c0, cf]
        out[cs:ce, 2] = pmi_1_fd[c0, cf]
        out[cs:ce, 3] = pmi_act[c0, et0, es0, cf]
        if K >= 2:
            c1 = int(hc[1])
            out[cs:ce, 4] = pmi_2[c1, c0, cf]
            out[cs:ce, 5] = out[cs:ce, 4] - out[cs:ce, 1]  # pure 2nd-order lift over 1st-order!
        else:
            out[cs:ce, 4] = out[cs:ce, 1]

        # 6: Recency-weighted Markov PMI over last 8 events
        k8 = min(K, 8)
        w8 = np.exp(-np.arange(k8, dtype=np.float32) / 3.0); w8 /= w8.sum()
        # pmi_1[hc[:k8]] has shape [k8, NC]
        p_rec = w8 @ pmi_1[hc[:k8]]  # [NC]
        out[cs:ce, 6] = p_rec[cf]

        # 7-13: Category streak, recency, TX recency, feed-vs-search source preference, entropy!
        streak = 1
        while streak < K and hc[streak] == c0:
            streak += 1
        out[cs:ce, 7] = np.where(cf == c0, np.log1p(float(streak)), 0.0)

        # First position of each category in history (newest=0)
        first_pos = np.full(NC, K + 1, dtype=np.float32)
        first_es1 = np.full(NC, K + 1, dtype=np.float32)
        first_tx = np.full(NC, K + 1, dtype=np.float32)
        for pos in range(K - 1, -1, -1):
            c = int(hc[pos])
            first_pos[c] = float(pos)
            if he_s[pos] == 1:
                first_es1[c] = float(pos)
            if he_t[pos] >= 2:
                first_tx[c] = float(pos)
        out[cs:ce, 8] = np.where(first_pos[cf] <= K, -np.log1p(first_pos[cf]), -5.0)
        out[cs:ce, 9] = np.where(first_es1[cf] <= K, -np.log1p(first_es1[cf]), -5.0)
        out[cs:ce, 10] = np.where(first_tx[cf] <= K, -np.log1p(first_tx[cf]), -5.0)

        # Feed-click vs search-click category share contrast
        es1_m = (he_s == 1)
        es0_m = (he_s == 0)
        sh_es1 = np.bincount(hc[es1_m], minlength=NC).astype(np.float32) / max(1.0, float(es1_m.sum())) if es1_m.any() else np.zeros(NC, np.float32)
        sh_es0 = np.bincount(hc[es0_m], minlength=NC).astype(np.float32) / max(1.0, float(es0_m.sum())) if es0_m.any() else np.zeros(NC, np.float32)
        out[cs:ce, 11] = sh_es1[cf]
        out[cs:ce, 12] = sh_es1[cf] - sh_es0[cf]

        # User recent-15 category entropy * cand_cat match
        k15 = min(K, 15)
        cnt15 = np.bincount(hc[:k15], minlength=NC).astype(np.float32)
        p15 = cnt15 / float(k15)
        nz = p15 > 0
        ent15 = float(-(p15[nz] * np.log(p15[nz])).sum())
        out[cs:ce, 13] = p15[cf] / max(0.25, ent15)  # sharp intent concentration!
        out[cs:ce, 14] = (cf == c0).astype(np.float32) * (1.0 / max(0.25, ent15))

        # 15-21: Exact candidate revisit in user's OWN history (split by recency, et, es!)
        # Build quick dict for history items (K <= ~300 -> super fast!)
        h_cnt = {}; h_pos = {}; h_es1 = {}; h_et1 = {}; h_tx = {}
        for pos in range(K - 1, -1, -1):
            ii = int(hi[pos])
            h_cnt[ii] = h_cnt.get(ii, 0) + 1
            h_pos[ii] = pos
            if he_s[pos] == 1: h_es1[ii] = h_es1.get(ii, 0) + 1
            if he_t[pos] == 1: h_et1[ii] = h_et1.get(ii, 0) + 1
            if he_t[pos] >= 2: h_tx[ii] = h_tx.get(ii, 0) + 1
        for i in range(M):
            ii = int(cif[i])
            c_ii = h_cnt.get(ii, 0)
            if c_ii > 0:
                out[cs + i, 15] = 1.0
                out[cs + i, 16] = np.log1p(float(c_ii))
                out[cs + i, 17] = -np.log1p(float(h_pos[ii]))
                out[cs + i, 18] = float(h_es1.get(ii, 0) > 0)
                out[cs + i, 19] = float(h_et1.get(ii, 0) > 0)
                out[cs + i, 20] = float(h_tx.get(ii, 0) > 0)
                out[cs + i, 21] = np.log1p(float(h_tx.get(ii, 0)))

    print(f"[markov] Extracted {split:4s}: {out.shape} in {time.time()-t0:.1f}s", flush=True)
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

    print("\n=== ZERO-LEAK 2ND-ORDER MARKOV PMI + SESSION MOMENTUM + REVISIT (22c) ON v053d ===", flush=True)
    for j, nm in enumerate(names):
        za, dqa = rz(Xv[:, j], base)
        zl, _ = rz(Xv[:, j], base, late)
        zc, dqc = rz(Xv[:, j], base, cold)
        zs1, _ = rz(Xv[:, j], s1)
        print(f"  {nm:18s} | vs_v053d z={za:+6.2f}σ (dQ≈{dqa:+.5f}) late={zl:+6.2f}σ cold={zc:+6.2f}σ (dQc≈{dqc:+.5f}) | vs_S1 z={zs1:+6.2f}σ", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tables = fit_train_markov_tables()
    Xv = extract_split("val", tables)
    Xt = extract_split("test", tables)
    np.save(OUT / "val_markov22.npy", Xv)
    np.save(OUT / "test_markov22.npy", Xt)
    names = [
        "diurnal_pmi", "pmi_1", "pmi_1_fd", "pmi_act", "pmi_2", "pmi_2_lift", "pmi_rec8",
        "cat_streak", "cat_last_pos", "cat_es1_pos", "cat_tx_pos", "cat_sh_es1", "cat_es1_m_es0",
        "cat_conc_ent", "c0_match_ent", "rev_seen", "rev_cnt_log", "rev_recency",
        "rev_es1", "rev_et1", "rev_tx", "rev_tx_cnt",
    ]
    rao_audit(Xv, names)


if __name__ == "__main__":
    main()
