#!/usr/bin/env python3
"""Fast (<10s, <300MB RAM) forensic audit of the 0.40357 -> 0.407+ gap:
  1. Day-by-day decay of `v060_FINAL` across val Days 21, 22, 23 (and `nocp` vs `wcp`!)
     to quantify exact temporal lag cost (train ends Day 20; test is Days 25-29!).
  2. Exact comparison of `val` vs `test_pub` vs `test_prv` on:
       - fresh_frac, has_fut_frac, multi-feed item density, history truncation (H>=256),
         `f1..f5` drift, and score sharpness!
  3. Exact check of raw parquet columns in `data/competition/` to guarantee ZERO unused raw columns!
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
COMP = ROOT / "data/competition"
SCR60 = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np
from avito.metrics import ndcg_by_group


def main():
    print("=== 1. RAW PARQUET SCHEMA CHECK ===")
    for sp in ("train", "val", "test"):
        pqs = sorted((COMP / sp).glob("*.parquet"))
        if pqs:
            sc = pl.read_parquet_schema(pqs[0])
            print(f"  {sp:5s} ({len(pqs)} files, e.g. {pqs[0].name}): {list(sc.keys())}")
        else:
            print(f"  {sp:5s}: subdirs={[p.name for p in sorted((COMP/sp).iterdir())]}")

    # 2. Day-by-day val decay (Moscow time = UTC+3)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.int8)
    ts_v = np.load(NN / "val/timestamp.npy").astype(np.int64)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]

    v60 = np.load(SCR60 / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    s2 = np.load(SCR60 / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    wcp = np.load(SCR60 / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)
    nocp = s2 - wcp
    ni2_tr = np.load(SCR60 / "outputs/ni2_full_g4_e60/val_scores_qsm.npy").astype(np.float64)
    ni2_pop = np.load(SCR60 / "outputs/gen9_ni2_poplight/val_scores_qsm.npy").astype(np.float64)

    nd_v60 = ndcg_by_group(y_v, v60, m_v, (None,))["ndcg"]
    nd_nc  = ndcg_by_group(y_v, nocp, m_v, (None,))["ndcg"]
    nd_ni2 = ndcg_by_group(y_v, ni2_tr, m_v, (None,))["ndcg"]
    nd_pop = ndcg_by_group(y_v, ni2_pop, m_v, (None,))["ndcg"]

    # Split val chronologically into 6 x 12-hour bins!
    t0_v = int(ts_v.min())
    bin12 = ((ts_v - t0_v) // (12 * 3600)).astype(np.int32)
    has_v = np.abs(wcp) > 1e-6
    fr_feed = np.add.reduceat(fr_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)
    hf_feed = np.add.reduceat(has_v.astype(np.float64), co_v[:-1]) / np.maximum(m_v, 1)

    print("\n=== 2. 12-HOUR CHRONOLOGICAL DECAY ACROSS VAL (DAYS 21-23, ZERO-VAL-LABEL NI2 vs POPLIGHT vs v60!) ===")
    print(f"{'Bin':8s} {'Feeds':5s} {'meanM':5s} {'fr%':5s} {'hf%':5s} | {'NI2_tr':7s} {'NI2_pop':7s} {'gap':7s} | {'nocp':7s} {'v60fin':7s} {'Q_v60':7s} {'Q_ni2':7s} {'Q_pop':7s}")
    for b in sorted(np.unique(bin12)):
        mk = bin12 == b
        if mk.sum() < 50: continue
        print(f"h{b*12:02d}-{(b+1)*12:02d}  {mk.sum():5d} {m_v[mk].mean():5.1f} {100*fr_feed[mk].mean():5.1f} {100*hf_feed[mk].mean():5.1f} | "
              f"{nd_ni2[mk].mean():.5f} {nd_pop[mk].mean():.5f} {nd_ni2[mk].mean()-nd_pop[mk].mean():+.5f} | "
              f"{nd_nc[mk].mean():.5f} {nd_v60[mk].mean():.5f} "
              f"{qsm_loss_np(v60,y_v,m_v,mk):.5f} {qsm_loss_np(ni2_tr,y_v,m_v,mk):.5f} {qsm_loss_np(ni2_pop,y_v,m_v,mk):.5f}")

    # 3. History truncation & test multi-feed item density!
    print("\n=== 3. HISTORY TRUNCATION (H==256) & MULTI-FEED ITEM DENSITY (VAL vs TEST_PUB vs TEST_PRV!) ===")
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    h_t = np.load(NN / "test/h.npy").astype(np.int32)
    ts_t = np.load(NN / "test/timestamp.npy").astype(np.int64)
    iid_v = np.load(NN / "val/item_id.npy").astype(np.int64)
    iid_t = np.load(NN / "test/item_id.npy").astype(np.int64)
    ord_t = np.argsort(ts_t, kind="mergesort")
    pub_t = np.zeros(len(m_t), dtype=bool); pub_t[ord_t[:int(round(0.30 * len(m_t)))]] = True
    prv_t = ~pub_t
    pub_r = np.repeat(pub_t, m_t)

    print(f"  H>=256: VAL={100*(h_v>=256).mean():.2f}% (max={h_v.max()}) | TEST_PUB={100*(h_t[pub_t]>=256).mean():.2f}% | TEST_PRV={100*(h_t[prv_t]>=256).mean():.2f}% (max={h_t.max()})")
    for nm, arr in [("VAL", iid_v), ("TEST_ALL", iid_t), ("TEST_PUB_only", iid_t[pub_r])]:
        _, cnts = np.unique(arr, return_counts=True)
        n = len(arr)
        p2 = 100.0 * cnts[cnts >= 2].sum() / n
        p5 = 100.0 * cnts[cnts >= 5].sum() / n
        p10 = 100.0 * cnts[cnts >= 10].sum() / n
        print(f"  {nm:14s}: rows={n:9,d} uniq={len(cnts):9,d} | in>=2 feeds={p2:5.2f}% | >=5={p5:5.2f}% | >=10={p10:5.2f}%")

    # Check how often TEST_PUB items also appear in TEST_PRV (future transductive bridge!)
    uniq_prv = np.unique(iid_t[~pub_r])
    in_prv = np.isin(iid_t[pub_r], uniq_prv)
    print(f"  TEST_PUB rows that ALSO appear later in TEST_PRV: {100*in_prv.mean():.2f}% ({in_prv.sum():,d}/{pub_r.sum():,d})")

    # 4. Exact f1..f5 shift between train(tail), val, test_pub, test_prv
    print("\n=== 4. F1..F5 DISTRIBUTION DRIFT (VAL vs TEST_PUB vs TEST_PRV) ===")
    for k in range(1, 6):
        av = np.load(F32 / f"val_f{k}.npy").astype(np.float64)
        at = np.load(F32 / f"test_f{k}.npy").astype(np.float64)
        print(f"  f{k}: VAL=({av.mean():.4f}±{av.std():.4f}) | PUB=({at[pub_r].mean():.4f}±{at[pub_r].std():.4f}) | PRV=({at[~pub_r].mean():.4f}±{at[~pub_r].std():.4f})")


if __name__ == "__main__":
    main()
