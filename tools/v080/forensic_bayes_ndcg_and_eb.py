#!/usr/bin/env python3
"""Fast (<5s, <300MB RAM) forensic test of TWO theoretical Top-1 hypotheses:
  1. Exact Bayes-Optimal NDCG Target (`y / IDCG(P_f)`) vs QSM Target (`y / P_f`):
     Does E[P_f / IDCG(P_f) | y_i = 1] vary systematically across item types inside the SAME feed
     (e.g., high-f5 vs low-f5, fresh vs warm, has_fut vs ~fut, cat_cnt, dup_cnt, score rank)?
  2. Does `flat_v049` ItemEB leave untapped cross-feed shrinkage signal on `val` & `test`
     (e.g. precision-weighted EB, score-variance-aware EB, or category-conditioned shrinkage)?
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import val_splits
from avito.metrics import ndcg_by_group
from tools.make_sub_v043 import fc


def idcg_of_k(k_arr: np.ndarray) -> np.ndarray:
    mx = int(k_arr.max()) + 1
    lut = np.ones(mx + 1, dtype=np.float64)
    acc = 0.0
    for k in range(1, mx + 1):
        acc += 1.0 / math.log2(k + 1.0)
        lut[k] = acc
    return lut[k_arr]


def main():
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    f5_v = np.load(F32 / "val_f5.npy").astype(np.float32)
    cat_v = np.load(NN / "val/category_id.npy").astype(np.int32)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    _, _, late_v = val_splits(str(NN))

    v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    has_v = np.abs(wcp) > 1e-6

    pf_feed = np.add.reduceat(y_v.astype(np.int32), co_v[:-1])
    idcg_feed = idcg_of_k(pf_feed)
    g_feed = pf_feed / np.maximum(idcg_feed, 1e-9)  # P_f / IDCG(P_f)
    pf_row = np.repeat(pf_feed, m_v)
    g_row = np.repeat(g_feed, m_v)

    print("=== 1. MULTI-CLICK DISTRIBUTION ON VAL ===")
    for k in [1, 2, 3, 4, 5]:
        cnt = int((pf_feed == k).sum()) if k < 5 else int((pf_feed >= 5).sum())
        lbl = f"P_f == {k}" if k < 5 else "P_f >= 5"
        print(f"  {lbl:9s}: {cnt:5d} feeds ({100*cnt/len(m_v):5.2f}%) | mean g=P_f/IDCG = {g_feed[pf_feed==k if k<5 else pf_feed>=5].mean():.4f}")

    # Compute within-feed category count & softmax prob under v60
    p_v60 = np.empty_like(v60)
    cat_cnt_v = np.empty(len(y_v), dtype=np.int32)
    for i in range(len(m_v)):
        s, e = int(co_v[i]), int(co_v[i + 1])
        x = v60[s:e]
        ex = np.exp(x - x.max())
        p_v60[s:e] = ex / ex.sum()
        _, inv, cnts = np.unique(cat_v[s:e], return_inverse=True, return_counts=True)
        cat_cnt_v[s:e] = cnts[inv]

    pos = y_v == 1
    print("\n=== 2. DOES E[P_f / IDCG(P_f) | y_i=1] VARY BY ITEM PROPERTY? ===")
    slices = [
        ("ALL POS",       pos),
        ("is_fresh==1",   pos & fr_v),
        ("is_fresh==0",   pos & (~fr_v)),
        ("has_fut==1",    pos & has_v),
        ("has_fut==0",    pos & (~has_v)),
        ("f5 < 0.02",     pos & (f5_v < 0.02)),
        ("f5 > 0.20",     pos & (f5_v > 0.20)),
        ("cat_cnt == 1",  pos & (cat_cnt_v == 1)),
        ("cat_cnt >= 10", pos & (cat_cnt_v >= 10)),
        ("p_v60 > 0.15",  pos & (p_v60 > 0.15)),
        ("p_v60 < 0.02",  pos & (p_v60 < 0.02)),
    ]
    for nm, mk in slices:
        print(f"  {nm:15s} (n={mk.sum():5d}): mean P_f={pf_row[mk].mean():.3f} | E[P_f/IDCG]={g_row[mk].mean():.4f} | log_ratio={math.log(g_row[mk].mean()):+.4f}")

    # 3. Check EXACT cross-feed item score variance & ItemEB behavior on VAL (zero labels!)
    print("\n=== 3. CROSS-FEED ITEM APPEARANCES & EB SHRINKAGE ON VAL (ZERO LABELS!) ===")
    # Center v60 per feed (exact fc)
    v0 = fc(v60, m_v)
    nd0 = ndcg_by_group(y_v, v0, m_v, (None,))["ndcg"]
    print(f"  [BASE v60 no-EB] ALL={nd0.mean():.5f} LATE={nd0[late_v].mean():.5f}")

    # Group by item_id across all val feeds (purely transductive feature scores, 0 labels!)
    order = np.argsort(iid_v, kind="mergesort")
    iid_s = iid_v[order]
    v0_s = v0[order]
    splits = np.flatnonzero(np.diff(iid_s)) + 1
    starts = np.r_[0, splits]
    ends = np.r_[splits, len(iid_s)]
    cnts = ends - starts
    multi = cnts >= 2
    print(f"  Val unique items={len(cnts):,} | multi-feed items={multi.sum():,} ({100*cnts[multi].sum()/len(iid_v):.2f}% of rows)")

    # Compute LOO item mean score (other-feed mean of v0 for the same item!)
    sums = np.add.reduceat(v0_s, starts)
    cnt_row = np.empty(len(iid_v), dtype=np.int32)
    loo_mu = np.zeros(len(iid_v), dtype=np.float64)
    # Vectorized scatter back
    sum_s = np.repeat(sums, cnts)
    cnt_s = np.repeat(cnts, cnts)
    loo_s = np.where(cnt_s > 1, (sum_s - v0_s) / np.maximum(cnt_s - 1, 1), v0_s)
    loo_mu[order] = loo_s
    cnt_row[order] = cnt_s

    # Test flat_v049 (pr=1.0, al=0.50) vs grid of (pr, al) vs feed-z-normalized LOO EB!
    # Also compute feed-z-normalized v0_z before LOO averaging (removes feed-difficulty bias!)
    v0_z = np.empty_like(v0)
    for i in range(len(m_v)):
        s, e = int(co_v[i]), int(co_v[i + 1])
        sd = max(float(v0[s:e].std()), 1e-4)
        v0_z[s:e] = v0[s:e] / sd
    vz_s = v0_z[order]
    sumz_s = np.repeat(np.add.reduceat(vz_s, starts), cnts)
    looz_s = np.where(cnt_s > 1, (sumz_s - vz_s) / np.maximum(cnt_s - 1, 1), vz_s)
    looz_mu = np.zeros(len(iid_v), dtype=np.float64)
    looz_mu[order] = looz_s

    for name, src_mu in [("raw_LOO (flat_v049 family)", loo_mu), ("feedZ_LOO (scale-inv)", looz_mu)]:
        print(f"  --- {name} ---")
        for pr in (0.5, 1.0, 2.0, 4.0):
            for al in (0.25, 0.40, 0.50, 0.65):
                w_eb = al * (cnt_row - 1) / ((cnt_row - 1) + pr)
                sc = v0 + w_eb * (src_mu - (v0 if "raw" in name else v0_z))
                nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
                if (pr == 1.0 and al == 0.50) or (nd.mean() - nd0.mean() > 0.00018):
                    print(f"    pr={pr:3.1f} al={al:4.2f}: ALL={nd.mean():.5f} ({nd.mean()-nd0.mean():+.5f}) LA={nd[late_v].mean():.5f} ({nd[late_v].mean()-nd0[late_v].mean():+.5f})")


if __name__ == "__main__":
    main()
