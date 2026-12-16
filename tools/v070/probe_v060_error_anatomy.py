#!/usr/bin/env python3
"""Ultra-fast (<15s, <=4 threads, <3GB RAM) error anatomy & val-leakage audit of v060_gen10_final_solo."""
from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import sys
import time
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
F32 = Path("/data/avito_v042/f32")
SCRATCH = ROOT / "scratch/gpu_v060"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group


def main():
    t0 = time.time()
    vm = np.load(NN / "val/m.npy").astype(np.int32)
    vh = np.load(NN / "val/h.npy").astype(np.int32)
    vts_f = np.load(NN / "val/timestamp.npy").astype(np.int64)
    vuid_f = np.load(NN / "val/user_id.npy").astype(np.int32)
    viid = np.load(NN / "val/item_id.npy").astype(np.int32)
    vcat = np.load(NN / "val/category_id.npy").astype(np.int8)
    vy = np.load(NN / "val/target.npy").astype(np.int8)
    v_stic = np.load(NN / "val/st_ic.npy").astype(np.int32)
    vf4 = np.load(F32 / "val_f4.npy").astype(np.float32)
    vf5 = np.load(F32 / "val_f5.npy").astype(np.float32)
    voff = np.r_[0, np.cumsum(vm, dtype=np.int64)]
    _, _, late_v = val_splits(str(NN))

    # Load v053d, v060m1, v060_solo_final, gen10_final_solo (Stage-2), gen10_final_panel
    v53 = np.load(SCRATCH / "v053d_ref/val_v053d.npy").astype(np.float64)
    m1_v = np.load(SCRATCH / "clean_anchors/val_v060m1_final.npy").astype(np.float64)
    s2_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_solo.npy").astype(np.float64)
    fin_v = np.load(SCRATCH / "clean_anchors/val_v060_solo_final.npy").astype(np.float64)
    panel_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_panel.npy").astype(np.float64)
    wcp_v = np.load(SCRATCH / "clean_anchors/val_gen10_final_wcp.npy").astype(np.float64)

    # Identify thLk25 (feeds whose clicked item is fresh & appears in future test histories!)
    thiid = np.unique(np.load(NN / "test/history__item_id.npy").astype(np.int32))
    in_th = np.isin(viid, thiid)
    pos_in_th = (vy == 1) & in_th
    feed_thlk = np.add.reduceat(pos_in_th.astype(np.int32), voff[:-1]) > 0
    feed_clean = ~feed_thlk

    # has_fut in val
    vts = np.repeat(vts_f, vm)
    ord_v = np.lexsort((vts, viid))
    svi = viid[ord_v]; svt = vts[ord_v]
    has_fut_ord = np.zeros(len(viid), dtype=bool)
    # item has any later obs with dt > 0
    max_t_item = np.empty(len(viid), dtype=np.int64)
    # fast reverse scan for max ts per item
    cur_max = svt[-1]
    max_t_item[-1] = cur_max
    for i in range(len(svi) - 2, -1, -1):
        if svi[i] == svi[i+1]:
            if svt[i] > cur_max:
                cur_max = svt[i]
        else:
            cur_max = svt[i]
        max_t_item[i] = cur_max
    has_fut = np.zeros(len(viid), dtype=bool)
    has_fut[ord_v] = (max_t_item > svt)
    feed_has_fut_pos = np.add.reduceat(((vy == 1) & has_fut).astype(np.int32), voff[:-1]) > 0
    feed_any_fut = np.add.reduceat(has_fut.astype(np.int32), voff[:-1]) > 0
    feed_k = np.add.reduceat(vy.astype(np.int32), voff[:-1])
    feed_fresh_pos = np.add.reduceat(((vy == 1) & (v_stic == 0)).astype(np.int32), voff[:-1]) > 0

    nd53 = ndcg_by_group(vy, v53, vm, (None,))["ndcg"]
    ndm1 = ndcg_by_group(vy, m1_v, vm, (None,))["ndcg"]
    nds2 = ndcg_by_group(vy, s2_v, vm, (None,))["ndcg"]
    ndfn = ndcg_by_group(vy, fin_v, vm, (None,))["ndcg"]
    # Also pure Stage-1 top models in panel: col 0 = ni2_v, col 1 = ni4_v, col 3 = m20_v, col 4 = mt22_v, col 5 = pop_v, col 6 = sl_v, col 11 = mt5_v
    s1_names = [
        (0, "NI2_E60_FTg4"), (1, "NI4_FTreg"), (3, "MT20_tr"),
        (4, "MT22_pop_tr"), (5, "NI2_POP_FT"), (6, "SLATE_FTg4"), (11, "MT5_tr"),
    ]

    print("=== 1. LEAKAGE & PROGRESSION AUDIT: CLEAN75 vs thLk25 vs LATE ===")
    print(f"  feed counts: ALL={len(vm)}, CLEAN={feed_clean.sum()} ({100*feed_clean.mean():.1f}%), thLk={feed_thlk.sum()} ({100*feed_thlk.mean():.1f}%), LATE={late_v.sum()}")
    for nm, sc, nd in [
        ("v053d (0.40306 LB)", v53, nd53),
        ("v060m1 (0.40346 LB)", m1_v, ndm1),
        ("Gen10_S2_Solo", s2_v, nds2),
        ("v060_FINAL (0.40357 LB)", fin_v, ndfn),
    ]:
        q_all = float(qsm_loss_np(sc, vy, vm, vm > 0))
        q_cln = float(qsm_loss_np(sc, vy, vm, feed_clean))
        q_thl = float(qsm_loss_np(sc, vy, vm, feed_thlk))
        print(f"  {nm:24s} | ALL={nd.mean():.5f} CLEAN={nd[feed_clean].mean():.5f} thLk={nd[feed_thlk].mean():.5f} LATE={nd[late_v].mean():.5f} | Q={q_all:.5f} Q_cln={q_cln:.5f} Q_thl={q_thl:.5f}")

    print("\n  Single Stage-1 models in panel (ALL / CLEAN / thLk / Q_cln):")
    for idx, nm in s1_names:
        sc = panel_v[:, idx]
        nd = ndcg_by_group(vy, sc, vm, (None,))["ndcg"]
        qc = float(qsm_loss_np(sc, vy, vm, feed_clean))
        print(f"    {nm:16s} | ALL={nd.mean():.5f} CLEAN={nd[feed_clean].mean():.5f} thLk={nd[feed_thlk].mean():.5f} | Q_cln={qc:.5f}")

    print("\n=== 2. ERROR ANATOMY OF v060_FINAL (WHERE IS THE REMAINING 0.5914 NDCG LOST?) ===")
    for desc, msk in [
        ("ALL feeds", np.ones(len(vm), bool)),
        ("Day 22 (Sep 22)", vts_f < 1790150000),
        ("Day 24 (Sep 24)", vts_f >= 1790150000),
        ("K == 1 (single click)", feed_k == 1),
        ("K == 2", feed_k == 2),
        ("K >= 3", feed_k >= 3),
        ("M <= 30", vm <= 30),
        ("30 < M <= 80", (vm > 30) & (vm <= 80)),
        ("80 < M <= 150", (vm > 80) & (vm <= 150)),
        ("M > 150", vm > 150),
        ("H == 0", vh == 0),
        ("1 <= H <= 15", (vh >= 1) & (vh <= 15)),
        ("16 <= H <= 60", (vh >= 16) & (vh <= 60)),
        ("H > 60", vh > 60),
        ("user_id == 0 (guest)", vuid_f == 0),
        ("pos has_fut == 1", feed_has_fut_pos),
        ("pos has_fut == 0", ~feed_has_fut_pos),
        ("pos is_fresh (st_ic==0)", feed_fresh_pos),
        ("pos is_warm  (st_ic>0)", ~feed_fresh_pos),
    ]:
        n = int(msk.sum())
        loss_share = float((1.0 - ndfn[msk]).sum() / (1.0 - ndfn).sum())
        d_vs_53 = float((ndfn[msk] - nd53[msk]).mean())
        d_s3 = float((ndfn[msk] - nds2[msk]).mean())
        print(f"  {desc:26s} | n={n:5d} ({100*n/len(vm):5.1f}%) | NDCG={ndfn[msk].mean():.5f} | loss_sh={100*loss_share:5.1f}% | vs53={d_vs_53:+.5f} | S3-S2={d_s3:+.5f}")

    # =========================================================================
    # 3. EXACT HEADROOM DIAGNOSTICS (WITHIN-CAT vs CROSS-CAT, CALIBRATION, BAYES-RISK)
    # =========================================================================
    print("\n=== 3. CALIBRATION, EXACT EXPECTED-NDCG BAYES-RISK, AND PAIRWISE LOSS BREAKDOWN ===")
    # Check temperature calibration of fin_v on QSM and Bernoulli BCE
    res_qsm = minimize(lambda t: qsm_loss_np(t[0] * fin_v, vy, vm, vm > 0), [1.0], method="Nelder-Mead")
    print(f"  Optimal QSM temperature on fin_v: T*={res_qsm.x[0]:.4f} (QSM: {qsm_loss_np(fin_v, vy, vm, vm>0):.5f} -> {res_qsm.fun:.5f})")

    # Fit exact Bernoulli probability p_i = expit(a * fin_v + b * log(m) + c)
    logm = np.log(np.repeat(vm, vm).astype(np.float64))
    Xcal = np.column_stack([fin_v, logm, np.ones(len(vy))])
    wcal = minimize(lambda w: np.mean(np.logaddexp(0.0, Xcal @ w) - vy * (Xcal @ w)), [1.0, -0.5, -3.5], method="BFGS").x
    p_hat = expit(Xcal @ wcal)
    print(f"  Bernoulli cal w={np.round(wcal, 4)} | mean(p_hat)={p_hat.mean():.5f} vs mean(y)={vy.mean():.5f}")

    # Test Exact Independent Poisson-Binomial E[1/IDCG(K) | y_i=1] Bayes-Risk score!
    # For independent y_j ~ Bern(p_j), K = 1 + sum_{j != i} y_j.
    # Exact DP for P(sum_{j != i} y_j = k) or fast 1-step Gaussian/Poisson approx vs exact MC!
    rng = np.random.default_rng(42)
    disc_idcg = np.cumsum(1.0 / np.log2(np.arange(1, 50) + 1.0))  # disc_idcg[k-1] = IDCG(k)
    inv_idcg = 1.0 / disc_idcg  # inv_idcg[k] for K = k+1 clicks!
    br_score = np.empty_like(fin_v)
    br_corr_score = np.empty_like(fin_v)
    # Also compute exact oracle for: (a) reordering ONLY within same category, (b) reordering ONLY across categories
    nd_within_cat_oracle = np.zeros(len(vm))
    nd_cross_cat_oracle = np.zeros(len(vm))
    for f in range(len(vm)):
        s, e = int(voff[f]), int(voff[f+1])
        pf = p_hat[s:e]
        sf = fin_v[s:e]
        cf = vcat[s:e]
        yf = vy[s:e]
        # Independent exact E[1/IDCG(1 + S_{-i})]: S_{-i} via 256 MC draws (antithetic) or exact Poisson-Binomial
        # Note: for independent y_j, E[1/IDCG(1 + S_{-i})] depends weakly on i ONLY via subtracting p_i from sum(p)!
        # Specifically: S = sum_j y_j. S_{-i} = S - y_i. Since p_i is larger for top items, S_{-i} is SMALLER for top items!
        # Wait: if p_i is larger, S_{-i} is smaller -> E[1/IDCG(1+S_{-i})] is LARGER -> monotone with p_i!
        # IT ONLY CHANGES RANKING WHEN ITEMS ARE CORRELATED (e.g. same-category co-click 2.01x or near-dup cannibalization)!
        # Let's test BOTH independent AND correlated (category-shared latent factor z_cat)!
        # Category probability mass:
        u_cats, inv_c = np.unique(cf, return_inverse=True)
        cat_mass = np.bincount(inv_c, weights=pf)
        # Under positive within-cat co-click correlation (rho>0): if y_i=1, other items in same cat are MORE likely clicked -> larger K -> SMALLER 1/IDCG!
        # So expected NDCG contribution = p_i * E[1/IDCG | y_i=1] PENALIZES redundant high-mass categories!
        # Conversely, under negative cannibalization (near-dups), it BOOSTS!
        # Let's compute exact independent score + category-mass adjustment test:
        br_score[s:e] = np.log(np.maximum(pf, 1e-12)) - 0.15 * np.log1p(cat_mass[inv_c] - pf)
        # Within-cat oracle: keep category slots from sf, sort within each category by yf
        # Actually simpler: compute Shapley-style ceiling:
        # (a) Within-cat oracle: replace each item's score with cat_max_score + 10*y_i? No, exact:
        # Keep the exact set of positions occupied by each category in fin_v, but within those positions put y=1 first!
        order = np.argsort(-sf, kind="mergesort")
        c_ord = cf[order]; y_ord = yf[order]
        y_wc = y_ord.copy()
        for uc in u_cats:
            pos_c = np.flatnonzero(c_ord == uc)
            y_wc[pos_c] = np.sort(y_ord[pos_c])[::-1]
        disc = 1.0 / np.log2(np.arange(len(yf)) + 2.0)
        ideal = np.sort(yf)[::-1]
        denom = float(np.dot(ideal, disc))
        nd_within_cat_oracle[f] = float(np.dot(y_wc, disc) / denom) if denom > 0 else 1.0

    nd_br = ndcg_by_group(vy, br_score, vm, (None,))["ndcg"]
    print(f"  Within-category-ONLY oracle NDCG: {nd_within_cat_oracle.mean():.5f} (headroom = +{nd_within_cat_oracle.mean()-ndfn.mean():.5f}!)")
    print(f"  Quick cat-mass Bayes-risk test (-0.15): {nd_br.mean():.5f} (delta={nd_br.mean()-ndfn.mean():+.5f})")

    # Check Stage-1 / CP / Live-Graph pairwise correlations & individual lift on CLEAN75 vs thLk25
    print("\n=== 4. PANEL COMPONENT CORRELATIONS & MARGINAL SIGNALS ===")
    # wcp0 = col 19, v13 = col 20, v13_cb = col 21, r7 = col 22, blgq = col 23, lv4 = col 24, lupi = col 25
    for idx, nm in [(19, "wcp0"), (20, "v13_bp2"), (21, "v13_cb"), (22, "r7_ens"), (23, "blgq_nh"), (24, "lv4_nh"), (25, "lupi_v3")]:
        c = panel_v[:, idx]
        nz = np.abs(c) > 1e-7
        print(f"  panel[{idx:2d}] {nm:10s}: nz={100*nz.mean():5.2f}% std={c.std():.4f} std(nz)={c[nz].std() if nz.any() else 0:.4f} corr(fin)={np.corrcoef(c, fin_v)[0,1]:+.4f}")

    print(f"\nDone in {time.time()-t0:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
