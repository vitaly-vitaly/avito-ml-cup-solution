#!/usr/bin/env python3
"""v090 Track D: Error Anatomy & Residual Signal Audit directly above LIVE (v080_gen11_gpu_fullval).

Measures:
  1. Exact NDCG breakdown of LIVE by M, H, positive freshness, has_fut, and top-1 category accuracy.
  2. Within-category vs cross-category loss decomposition (how much NDCG is lost to wrong category vs wrong item in right category!).
  3. Residual Rao-Z score above LIVE's calibrated softmax probabilities for key raw/f32/history/embedding features
     on ALL feeds, LATE feeds, and M>100 feeds (zero val-label fitting!).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
REPRO = ROOT / "runs/v090/repro"
OUT80 = ROOT / "scratch/v080"

from avito.megaranker_v2 import val_splits
from avito.metrics import ndcg_by_group
from tools.plateau_lib import offsets


def main():
    t0 = time.time()
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    h_v = np.load(NN / "val/h.npy").astype(np.int32)
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    cat_v = np.load(NN / "val/category_id.npy").astype(np.int32)
    stic_v = np.load(NN / "val/st_ic.npy").astype(np.int32)
    stip_v = np.load(NN / "val/st_ip.npy").astype(np.int32)
    co = offsets(m_v)
    st = co[:-1]
    _, _, late_v = val_splits(str(NN))

    sc = np.load(REPRO / "val_v090_repro_g3.npy").astype(np.float64)
    nd = ndcg_by_group(y_v, sc, m_v, (None,))["ndcg"]
    nd10 = ndcg_by_group(y_v, sc, m_v, (10,))["ndcg_at_10"]

    print(f"=== LIVE (v080_gen11_gpu_fullval) ERROR ANATOMY (N={len(m_v)} feeds) ===", flush=True)
    print(f"  Overall: NDCG={nd.mean():.5f} | NDCG@10={nd10.mean():.5f} | LATE={nd[late_v].mean():.5f}", flush=True)

    # 1. Breakdown by M
    print("\n  [By Feed Size M]")
    for lo, hi in [(5, 25), (26, 60), (61, 100), (101, 160), (161, 400)]:
        mk = (m_v >= lo) & (m_v <= hi)
        print(f"    M in [{lo:3d},{hi:3d}]: n={mk.sum():5d} ({100*mk.mean():4.1f}%) | NDCG={nd[mk].mean():.5f} | NDCG@10={nd10[mk].mean():.5f}")

    # 2. Breakdown by H
    print("\n  [By History Length H]")
    for lo, hi in [(0, 0), (1, 15), (16, 64), (65, 255), (256, 256)]:
        mk = (h_v >= lo) & (h_v <= hi)
        print(f"    H in [{lo:3d},{hi:3d}]: n={mk.sum():5d} ({100*mk.mean():4.1f}%) | NDCG={nd[mk].mean():.5f} | NDCG@10={nd10[mk].mean():.5f}")

    # 3. Category vs Within-Category Oracle Ceiling!
    #    - Oracle-Cat-Only: promote items in ANY positive category by +100, keeping LIVE's within-category order!
    #    - Oracle-WithinCat-Only: keep LIVE's category order (rank categories by LIVE's max score in cat), but sort items inside each cat by true y!
    sc_cat_oracle = sc.copy()
    sc_wcat_oracle = sc.copy()
    top1_hit = 0
    top1_right_cat = 0
    pos_in_top10 = 0
    n_pos_fresh_feeds = 0
    nd_fresh_pos = []
    nd_warm_pos = []

    for i in range(len(m_v)):
        a, b = int(co[i]), int(co[i + 1])
        yi = y_v[a:b]
        si = sc[a:b]
        ci = cat_v[a:b]
        order = np.argsort(-si)
        top1_idx = order[0]
        pos_cats = set(ci[yi > 0.5].tolist())
        if yi[top1_idx] > 0.5:
            top1_hit += 1
        if ci[top1_idx] in pos_cats:
            top1_right_cat += 1
        if yi[order[:10]].sum() > 0:
            pos_in_top10 += 1
        # Freshness of positives
        if (stic_v[a:b][yi > 0.5] == 0).all():
            nd_fresh_pos.append(nd[i])
        elif (stic_v[a:b][yi > 0.5] > 0).all():
            nd_warm_pos.append(nd[i])
        # Oracle-Cat-Only
        in_pcat = np.isin(ci, list(pos_cats))
        sc_cat_oracle[a:b] = si + 100.0 * in_pcat
        # Oracle-WithinCat-Only: sort items within same category by y, keeping exact category slots of LIVE!
        # Wait: exact category slots = replace each category's items in-place by putting positives first within that category's score slots
        si_new = si.copy()
        for c in pos_cats:
            idx_c = np.flatnonzero(ci == c)
            slots = np.sort(si[idx_c])[::-1]  # descending original scores in this category
            # put positives into the highest original slots of this category!
            ord_c = np.lexsort((-si[idx_c], -yi[idx_c]))
            si_new[idx_c[ord_c]] = slots
        sc_wcat_oracle[a:b] = si_new

    nd_cat_orc = ndcg_by_group(y_v, sc_cat_oracle, m_v, (None,))["ndcg"].mean()
    nd_wcat_orc = ndcg_by_group(y_v, sc_wcat_oracle, m_v, (None,))["ndcg"].mean()
    print(f"\n  [Category vs Within-Category Decomposition]")
    print(f"    Top-1 Hit@1           : {100*top1_hit/len(m_v):.2f}% | Top-1 Right Category: {100*top1_right_cat/len(m_v):.2f}% | Any Pos in Top-10: {100*pos_in_top10/len(m_v):.2f}%")
    print(f"    Feeds w/ all-fresh pos: n={len(nd_fresh_pos):5d} NDCG={np.mean(nd_fresh_pos):.5f} | all-warm pos: n={len(nd_warm_pos):5d} NDCG={np.mean(nd_warm_pos):.5f}")
    print(f"    Oracle Cross-Category Only (LIVE within-cat) : {nd_cat_orc:.5f} (+{nd_cat_orc - nd.mean():.5f} headroom)")
    print(f"    Oracle Within-Category Only (LIVE cat slots) : {nd_wcat_orc:.5f} (+{nd_wcat_orc - nd.mean():.5f} headroom)")

    # 4. Residual Rao-Z score above LIVE softmax probabilities for raw features & interactions
    mx = np.repeat(np.maximum.reduceat(sc, st), m_v)
    ex = np.exp(sc - mx)
    p = ex / np.repeat(np.add.reduceat(ex, st), m_v)
    pos_f = np.add.reduceat(y_v, st)
    yw = y_v / np.repeat(np.maximum(pos_f, 1.0), m_v)
    resid = yw - p  # sum=0 per feed!

    def rao_z(x: np.ndarray, mask_f: np.ndarray) -> float:
        # Per-feed weighted score statistic sum_f (sum_i resid_i * x_i) / sqrt(sum_f (sum_i resid_i * x_i)^2)
        g = np.add.reduceat(resid * x, st)[mask_f]
        sd = np.sqrt(np.sum(g * g))
        return float(np.sum(g) / max(sd, 1e-12))

    # Load f1..f5 f32 + st_ic + st_ip + fresh flags + within-category rank of LIVE score
    f_arrs = {f"f{k}": np.load(F32 / f"val_f{k}.npy").astype(np.float64) for k in range(1, 6)}
    all_m = np.ones(len(m_v), dtype=bool)
    m100_m = m_v > 100
    h0_m = h_v == 0
    h256_m = h_v == 256

    # Compute non-linear transforms of LIVE score (convexity / tail calibration check!)
    sc_c = sc - np.repeat(np.add.reduceat(sc, st) / m_v, m_v)
    sc_sd = np.sqrt(np.repeat(np.add.reduceat(sc_c * sc_c, st) / np.maximum(m_v, 1), m_v))
    sc_z = np.where(sc_sd > 1e-6, sc_c / np.maximum(sc_sd, 1e-6), 0.0)

    # Temperature calibration check per slice (is resid * sc nonzero on any slice?)
    feats = [
        ("LIVE_sc (temp cal)",      sc_c),
        ("LIVE_sc^2 (skew/tail)",   sc_z * np.abs(sc_z)),
        ("LIVE_sc * logM",          sc_c * np.repeat(np.log(m_v), m_v)),
        ("LIVE_sc * (H==0)",        sc_c * np.repeat((h_v == 0).astype(float), m_v)),
        ("LIVE_sc * (H==256)",      sc_c * np.repeat((h_v == 256).astype(float), m_v)),
        ("LIVE_sc * is_fresh",      sc_c * (stic_v == 0).astype(float)),
        ("is_fresh (st_ic==0)",     (stic_v == 0).astype(float)),
        ("log1p(st_ic)",            np.log1p(np.maximum(stic_v, 0))),
        ("log1p(st_ip)",            np.log1p(np.maximum(stip_v, 0))),
        ("f1_raw",                  np.nan_to_num(f_arrs["f1"])),
        ("f2_raw",                  np.nan_to_num(f_arrs["f2"])),
        ("f3_raw",                  np.nan_to_num(f_arrs["f3"])),
        ("f4_raw",                  np.nan_to_num(f_arrs["f4"])),
        ("f5_raw",                  np.nan_to_num(f_arrs["f5"])),
        ("f5_is_zero (1/62)",       (np.abs(f_arrs["f5"] - 1.0/62.0) < 1e-5).astype(float)),
        ("f5_is_missing (0.0)",     (f_arrs["f5"] == 0.0).astype(float)),
    ]
    print("\n  [Residual Rao-Z Score Above LIVE Softmax (|Z| > 2.5 noteworthy)]")
    print(f"    {'feature':26s} | {'ALL':>7s} | {'LATE':>7s} | {'M>100':>7s} | {'H==0':>7s} | {'H==256':>7s}")
    for nm, x in feats:
        print(
            f"    {nm:26s} | {rao_z(x, all_m):+7.2f} | {rao_z(x, late_v):+7.2f} | {rao_z(x, m100_m):+7.2f} | "
            f"{rao_z(x, h0_m):+7.2f} | {rao_z(x, h256_m):+7.2f}"
        )

    print(f"\n[DONE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
