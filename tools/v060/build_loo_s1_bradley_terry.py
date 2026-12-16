#!/usr/bin/env python3
"""Signal Engine #9: Leave-One-Feed-Out Stage-1 Personalization Decomposition &
Transductive Bradley-Terry Unlabeled Slate-Graph Strength (100% ZERO VAL LABELS!).

Physics:
  Every item `j` appears across multiple unlabeled candidate feeds in the split (`val` or `test`).
  Using ONLY zero-val-label train-only Stage-1 predictions (`tr_S1`: `s1_tr_mean`, `tr_NI4`,
  `s1_full_mean`, `s1_poplight_mean`) and strictly Leave-One-Feed-Out (excluding feed `f` itself!):
    1. `loo_s1_mean(j)`        : Average attractiveness of item `j` to OTHER users (transductive quality for cold items!)
    2. `pers_s1_loo(u,j)`      : `S1(u,j) - loo_s1_mean(j)` -> TRUE personal match surplus vs generic popularity!
    3. `polar_s1_std(j)`       : Std of `S1(u',j)` across other users -> polarizing niche item detector!
    4. `pers_s1_z(u,j)`        : `(S1(u,j) - loo_s1_mean(j)) / (polar_s1_std(j) + 0.3)` -> standardized personal match!
    5. `loo_psm_mean(j)`       : Average softmax win-probability of item `j` in OTHER slates!
    6. `pers_psm_loo(u,j)`     : `p_sm(u,j) - loo_psm_mean(j)` -> win-prob surplus for THIS user!
    7. `loo_top3_rate(j)`      : Fraction of OTHER slates where item `j` ranks Top-3!
    8. `bt_strength_loo(j)`    : 3-iter Transductive Bradley-Terry latent strength on the unlabeled
                                 (feed, item) bipartite graph: `S1_z(u,j) = item_bt(j) + feed_diff(u)`!
                                 Adjusts for slate difficulty (beating tough peers > beating weak peers!).
    9. `pers_bt_loo(u,j)`      : `S1_z(u,j) - bt_strength_loo(j) - feed_diff(u)` -> pure difficulty-adjusted personal match!
   10. `loo_ni4_pers(u,j)`     : Leave-one-out personalization surplus specifically for `tr_NI4`!
   11. `loo_full_pop_gap(j)`   : LOO mean `(s1_full - s1_poplight)` across other feeds for item `j`!
   12. `loo_cat_win_surp(j)`   : LOO average `(S1(u',j) - mean_S1_in_same_cat(u'))` across other feeds!
   13. `loo_item_exp_rate(j)`  : Scale-invariant exposure density `log1p(cnt_other / n_feeds * 10000)`!
   14. `loo_ind_ex_mean(j)`    : LOO mean of `ind_ex10[0]` (Fisher-LDA exemplar!) across other users -> visual magnetism!
   15. `pers_ind_ex_loo(u,j)`  : `ind_ex10[0](u,j) - loo_ind_ex_mean(j)` -> pure personal Fisher match!

Split-size invariance check:
  `val` has 14,423 feeds, `test` has 28,595 feeds (2x denser). All moments (mean, std, pers, bt)
  use Bayesian shrinkage proportional to `cnt / (cnt + k0)` -> let's explicitly print val vs test
  mean/std for every single column to verify ZERO distribution shift!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from avito.megaranker_v2 import val_splits

SCRATCH = ROOT / "scratch/gpu_v060"
ROOT = Path(__file__).resolve().parents[2]
OUT = SCRATCH / "loo_s1_bt"


def exact_rao_z(x: np.ndarray, base: np.ndarray, y: np.ndarray, m: np.ndarray, mask_f: np.ndarray | None = None) -> tuple[float, float]:
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    g_f = np.zeros(len(m), dtype=np.float64)
    v_f = np.zeros(len(m), dtype=np.float64)
    for f in range(len(m)):
        if mask_f is not None and not mask_f[f]:
            continue
        s, e = int(co[f]), int(co[f + 1])
        yf = y[s:e].astype(np.float64)
        pf = yf.sum()
        if pf <= 0:
            continue
        bf = base[s:e].astype(np.float64)
        bf -= bf.max()
        p = np.exp(bf); p /= p.sum()
        xf = np.nan_to_num(x[s:e].astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        xf -= (p * xf).sum()
        g_f[f] = float(((yf / pf - p) * xf).sum())
        v_f[f] = float((p * xf * xf).sum())
    act = (v_f > 1e-12)
    if mask_f is not None:
        act &= mask_f
    num = g_f[act].sum()
    se = np.sqrt((g_f[act] ** 2).sum())
    return float(num / max(se, 1e-12)), float(-0.5 * (num ** 2) / max(v_f[act].sum(), 1e-12) / max(1, int(act.sum())))


def build_split(split: str) -> tuple[np.ndarray, list[str]]:
    t0 = time.time()
    sd = ROOT / "artifacts/nn" / split
    m = np.load(sd / "m.npy").astype(np.int32)
    iid = np.load(sd / "item_id.npy").astype(np.int64)
    cat = np.load(sd / "category_id.npy").astype(np.int32)
    n_feeds = len(m)
    N = len(iid)
    fid = np.repeat(np.arange(n_feeds, dtype=np.int32), m)

    # Zero-val-label Stage-1 signals from s1_panel_s1only + ind_ex10!
    meta = json.loads((SCRATCH / "s1_panel/panel_names.json").read_text())
    stat_cols = meta["stat"]
    s1_cols = [c for c in stat_cols if not (c.startswith("r6_") or c in ("rv0", "wcp0", "v12_bp", "v12_minus_wcp0", "fj12_zb"))]
    P = np.load(SCRATCH / f"v060_feats_fp16/{split}_s1_panel_s1only.npy").astype(np.float32)
    idx_mean = s1_cols.index("s1_tr_mean")
    idx_ni4 = s1_cols.index("tr_NI4_full_luo_g16_next2_d320")
    idx_fp = s1_cols.index("s1_full_minus_pop")
    idx_pop = s1_cols.index("s1_poplight_mean")

    s1 = P[:, idx_mean].astype(np.float64)
    ni4 = P[:, idx_ni4].astype(np.float64)
    fp = P[:, idx_fp].astype(np.float64)
    pop = P[:, idx_pop].astype(np.float64)
    ind0 = np.load(SCRATCH / f"v060_feats_fp16/{split}_ind_ex10.npy")[:, 0].astype(np.float64)

    # Per-feed softmax prob, top3 indicator, and within-feed z-score of s1 & within-cat surplus
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    p_sm = np.empty(N, dtype=np.float64)
    is_top3 = np.zeros(N, dtype=np.float64)
    s1_z = np.empty(N, dtype=np.float64)
    cat_surp = np.zeros(N, dtype=np.float64)
    for f in range(n_feeds):
        s, e = int(co[f]), int(co[f + 1])
        bf = s1[s:e]
        mx = bf.max()
        ex = np.exp(bf - mx)
        p_sm[s:e] = ex / ex.sum()
        s1_z[s:e] = (bf - bf.mean()) / max(bf.std(), 1e-4)
        kk = min(3, e - s)
        top_k = np.argpartition(-bf, kk - 1)[:kk]
        is_top3[s + top_k] = 1.0
        # Within-cat surplus
        cf = cat[s:e]
        uc, inv, cnt = np.unique(cf, return_inverse=True, return_counts=True)
        csum = np.bincount(inv, weights=bf, minlength=len(uc))
        cmean = csum / cnt
        cat_surp[s:e] = bf - cmean[inv]

    # Map item_ids to compact 0..U-1
    uniq_i, inv_i, cnt_i = np.unique(iid, return_inverse=True, return_counts=True)
    U = len(uniq_i)
    cnt_row = cnt_i[inv_i].astype(np.float64)
    cnt_other = cnt_row - 1.0
    has_other = cnt_other > 0.0

    def loo_mean_std(x: np.ndarray, prior_m: float, k_shrink: float = 2.0):
        s1_i = np.bincount(inv_i, weights=x, minlength=U)
        s2_i = np.bincount(inv_i, weights=x * x, minlength=U)
        sum_o = s1_i[inv_i] - x
        sum2_o = s2_i[inv_i] - x * x
        # Empirical Bayes shrunk LOO mean (smooth for cnt_other == 0, 1, 2!)
        m_loo = (sum_o + k_shrink * prior_m) / (cnt_other + k_shrink)
        # LOO unbiased std (only meaningful when cnt_other >= 2)
        m_raw = np.where(has_other, sum_o / np.maximum(cnt_other, 1.0), prior_m)
        var_o = np.where(cnt_other >= 2.0, np.maximum((sum2_o - cnt_other * m_raw * m_raw) / np.maximum(cnt_other - 1.0, 1.0), 0.0), 0.0)
        # Shrink std toward global std when cnt_other < 3
        g_std = float(x.std())
        std_loo = np.sqrt((np.maximum(cnt_other - 1.0, 0.0) * var_o + 2.0 * g_std * g_std) / (np.maximum(cnt_other - 1.0, 0.0) + 2.0))
        return m_loo, std_loo

    loo_s1, std_s1 = loo_mean_std(s1, float(s1.mean()), k_shrink=2.0)
    loo_s1z, _ = loo_mean_std(s1_z, 0.0, k_shrink=2.0)
    loo_ni4, _ = loo_mean_std(ni4, float(ni4.mean()), k_shrink=2.0)
    loo_psm, _ = loo_mean_std(p_sm, float(p_sm.mean()), k_shrink=2.0)
    loo_top3, _ = loo_mean_std(is_top3, float(is_top3.mean()), k_shrink=2.0)
    loo_fp, _ = loo_mean_std(fp, float(fp.mean()), k_shrink=2.0)
    loo_pop, _ = loo_mean_std(pop, float(pop.mean()), k_shrink=2.0)
    loo_csurp, _ = loo_mean_std(cat_surp, 0.0, k_shrink=2.0)
    loo_ind0, _ = loo_mean_std(ind0, float(ind0.mean()), k_shrink=2.0)

    # 3-iteration Transductive Additive Decomposition (Bradley-Terry / Rasch model on unlabeled bipartite graph!):
    #   s1(f, j) ≈ item_bt[j] + feed_diff[f]
    # Because `feed_diff[f]` shifts ALL items in feed f equally, alternating projections estimate
    # difficulty-adjusted latent strength `item_bt[j]` (computed strictly LOO on final step!).
    item_bt = np.zeros(U, dtype=np.float64)
    feed_df = np.zeros(n_feeds, dtype=np.float64)
    m_f = m.astype(np.float64)
    cnt_f = cnt_i.astype(np.float64)
    for _ in range(4):
        # Update feed difficulty: feed_df[f] = mean_{j in f} (s1[f,j] - item_bt[j])
        resid_f = s1 - item_bt[inv_i]
        feed_df = np.bincount(fid, weights=resid_f, minlength=n_feeds) / np.maximum(m_f, 1.0)
        # Update shrunk item strength: item_bt[j] = sum_{f ni j} (s1[f,j] - feed_df[f]) / (cnt_i + 2.0)
        resid_i = s1 - feed_df[fid]
        item_bt = np.bincount(inv_i, weights=resid_i, minlength=U) / (cnt_f + 2.0)

    # Strictly Leave-One-Feed-Out final BT estimate for every row!
    resid_i_final = s1 - feed_df[fid]
    bt_sum = np.bincount(inv_i, weights=resid_i_final, minlength=U)
    bt_loo = (bt_sum[inv_i] - resid_i_final) / (cnt_other + 2.0)
    pers_bt_loo = (s1 - feed_df[fid]) - bt_loo

    names = [
        "loo_s1_mean", "pers_s1_loo", "polar_s1_std", "pers_s1_z",
        "loo_s1z_mean", "pers_s1z_loo",
        "loo_psm_mean", "pers_psm_loo", "loo_top3_rate",
        "bt_strength_loo", "pers_bt_loo",
        "loo_ni4_pers", "loo_fp_mean", "loo_pop_pers",
        "loo_cat_surp", "loo_ind0_mean", "pers_ind0_loo", "loo_exp_density",
    ]
    F = np.column_stack([
        loo_s1,
        s1 - loo_s1,
        std_s1,
        (s1 - loo_s1) / np.maximum(std_s1, 0.25),
        loo_s1z,
        s1_z - loo_s1z,
        loo_psm,
        p_sm - loo_psm,
        loo_top3,
        bt_loo,
        pers_bt_loo,
        ni4 - loo_ni4,
        loo_fp,
        pop - loo_pop,
        loo_csurp,
        loo_ind0,
        ind0 - loo_ind0,
        np.log1p(cnt_other * (10000.0 / float(n_feeds))),
    ]).astype(np.float32)
    print(f"[loo_s1_bt:{split}] shape={F.shape} uniq_items={U:,} has_other={has_other.mean():.3f} ({time.time()-t0:.1f}s)", flush=True)
    return F, names


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    Fv, names = build_split("val")
    Ft, _ = build_split("test")

    base = np.load(SCRATCH / "v053d_ref/val_v053d.npy")
    s1 = np.load(SCRATCH / "v053d_ref/val_s1.npy")
    y = np.load(ROOT / "artifacts/nn/val/target.npy").astype(np.float32)
    m = np.load(ROOT / "artifacts/nn/val/m.npy").astype(np.int32)
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    _, _, late_v = val_splits("artifacts/nn")
    tr_ids = np.unique(np.load(ROOT / "artifacts/nn/train/item_id.npy", mmap_mode="r"))
    val_ids = np.load(ROOT / "artifacts/nn/val/item_id.npy")
    is_cold = ~np.isin(val_ids, tr_ids)
    cold_f = np.array([is_cold[int(co[f]):int(co[f+1])].mean() >= 0.5 for f in range(len(m))], dtype=bool)

    print(f"\n[UNBIASED yp-RAO + VAL/TEST SHIFT AUDIT: Signal Engine #9 (LOO_S1 + Bradley-Terry)] ({time.time()-t0:.1f}s):", flush=True)
    keep = []
    for j, nm in enumerate(names):
        za, dqa = exact_rao_z(Fv[:, j], base, y, m)
        zl, _ = exact_rao_z(Fv[:, j], base, y, m, late_v)
        zc, _ = exact_rao_z(Fv[:, j], base, y, m, cold_f)
        zs, _ = exact_rao_z(Fv[:, j], s1, y, m)
        mv, sv = Fv[:, j].mean(), Fv[:, j].std()
        mt, st = Ft[:, j].mean(), Ft[:, j].std()
        star = " ***" if abs(za) >= 2.0 else (" *" if abs(za) >= 1.5 else "")
        print(f"  [{j:2d}] {nm:18s} | ALL={za:+6.2f}σ LATE={zl:+6.2f}σ COLD={zc:+6.2f}σ vsS1={zs:+6.2f}σ | v={mv:+.3f}±{sv:.3f} t={mt:+.3f}±{st:.3f}{star}", flush=True)
        if abs(za) >= 1.5 or abs(zl) >= 1.5 or abs(zc) >= 1.8:
            keep.append(j)

    np.save(OUT / "val_loo_s1_bt18.npy", Fv)
    np.save(OUT / "test_loo_s1_bt18.npy", Ft)
    if keep:
        np.save(SCRATCH / "v060_feats_fp16/val_loo_s1_bt.npy", Fv[:, keep].astype(np.float16))
        np.save(SCRATCH / "v060_feats_fp16/test_loo_s1_bt.npy", Ft[:, keep].astype(np.float16))
        (OUT / "kept_names.json").write_text(json.dumps([names[j] for j in keep], indent=2))
        print(f"\n[SAVED] {len(keep)} kept cols -> v060_feats_fp16/{{val,test}}_loo_s1_bt.npy: {[names[j] for j in keep]}", flush=True)


if __name__ == "__main__":
    main()
