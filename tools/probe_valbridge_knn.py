"""Fast scientific probe:
1. Same-split LOO Same-Category + TX-Only Graph KNN (currently MISSING from knn2 — targets fresh st_ic==0 items!)
2. Causal val->test Unlabeled History Bridge tested strictly forward on fit+tune -> unseen late!
3. Same-split Co-Impression Item-Item Graph (items co-shown in the same feeds -> positive/negative contrast!)
"""

import time
from pathlib import Path
import numpy as np
from tools.build_item_knn_graph import build_csr_from_pairs, map_ids
from tools.make_sub3 import zscore
from tools.score_global_choices import splits

NN = Path("artifacts/nn")


def build_split_hist_csr(sp, feed_mask=None):
    hs = np.load(NN / sp / "h.npy")
    hiid = np.load(NN / sp / "history__item_id.npy")
    hcat = np.load(NN / sp / "history__category_id.npy")
    htype = np.load(NN / sp / "history__event_type.npy")
    ho = np.r_[0, np.cumsum(hs, dtype=np.int64)]
    n_f = len(hs)
    fl = np.repeat(np.arange(n_f, dtype=np.int32), hs)
    if feed_mask is not None:
        ok = feed_mask[fl] & (hiid > 0)
    else:
        ok = hiid > 0
    return fl[ok], hiid[ok], hcat[ok], htype[ok], hs


def main():
    t0 = time.time()
    V = np.load("runs/v041/val.npz")
    y_v, m_v = V["y"], V["m"]
    s37 = V["s"] + 0.95 * V["b1"] + 1e3 * V["hits"] - 3.0 * V["neg"]
    fit_v, tune_v, late_v = splits()
    fresh_v = np.load(NN / "val/st_ic.npy") == 0
    r_late = np.repeat(late_v, m_v)
    st = np.r_[0, np.cumsum(m_v)[:-1]]
    ex = np.exp(np.clip(s37 - np.repeat(np.maximum.reduceat(s37, st), m_v), -30, 0))
    pr = ex / np.repeat(np.add.reduceat(ex, st), m_v)
    ky = np.repeat(np.add.reduceat(y_v, st), m_v)
    resid = y_v - pr * ky

    # Measure exact item overlap: how many test items/history items appear in val unlabeled histories/impressions?!
    v_ci = np.load(NN / "val/item_id.npy")
    v_hi = np.load(NN / "val/history__item_id.npy")
    t_ci = np.load(NN / "test/item_id.npy")
    t_hi = np.load(NN / "test/history__item_id.npy")
    t_fresh = np.load(NN / "test/st_ic.npy") == 0
    ts_t = np.load(NN / "test/timestamp.npy")
    m_t = np.load(NN / "test/m.npy")
    pub_r = np.repeat(ts_t <= np.quantile(ts_t, 0.30), m_t)

    v_h_set = np.unique(v_hi[v_hi > 0])
    v_c_set = np.unique(v_ci[v_ci > 0])
    in_vh = np.isin(t_ci, v_h_set)
    in_vc = np.isin(t_ci, v_c_set)
    print(f"TEST candidate overlap with VAL unlabeled histories: all={in_vh.mean():.4f} | PUB={in_vh[pub_r].mean():.4f} | fresh(st_ic==0)={in_vh[t_fresh].mean():.4f} | PUB&fresh={in_vh[pub_r&t_fresh].mean():.4f}")
    print(f"TEST candidate overlap with VAL impressions        : all={in_vc.mean():.4f} | PUB={in_vc[pub_r].mean():.4f} | fresh(st_ic==0)={in_vc[t_fresh].mean():.4f} | PUB&fresh={in_vc[pub_r&t_fresh].mean():.4f}")

    # Same check on VAL: fit+tune -> late!
    r_ft = np.repeat(fit_v | tune_v, m_v)
    hs_v = np.load(NN / "val/h.npy")
    h_ft = np.repeat(fit_v | tune_v, hs_v)
    ft_h_set = np.unique(v_hi[h_ft & (v_hi > 0)])
    ft_c_set = np.unique(v_ci[r_ft & (v_ci > 0)])
    in_fth = np.isin(v_ci[r_late], ft_h_set)
    in_ftc = np.isin(v_ci[r_late], ft_c_set)
    fr_l = fresh_v[r_late]
    print(f"LATE candidate overlap with fit+tune histories     : all={in_fth.mean():.4f} | fresh(st_ic==0)={in_fth[fr_l].mean():.4f}")
    print(f"LATE candidate overlap with fit+tune impressions   : all={in_ftc.mean():.4f} | fresh(st_ic==0)={in_ftc[fr_l].mean():.4f}")

    # Check direct signal of simple UNLABELED val-history popularity & val-impression count on LATE (from fit+tune only)!
    # Strictly causal: count of occurrences in fit+tune histories vs fit+tune impressions!
    uniq_h, cnt_h = np.unique(v_hi[h_ft & (v_hi > 0)], return_counts=True)
    uniq_c, cnt_c = np.unique(v_ci[r_ft & (v_ci > 0)], return_counts=True)
    def lookup_cnt(arr, u, c):
        p = np.searchsorted(u, arr)
        ok = (arr > 0) & (p < len(u)) & (u[np.minimum(p, len(u)-1)] == arr)
        out = np.zeros(len(arr), np.float32)
        out[ok] = c[p[ok]]
        return out
    lh = np.log1p(lookup_cnt(v_ci[r_late], uniq_h, cnt_h))
    lc = np.log1p(lookup_cnt(v_ci[r_late], uniq_c, cnt_c))
    # Also TX-only history count in fit+tune!
    ht_v = np.load(NN / "val/history__event_type.npy")
    uniq_tx, cnt_tx = np.unique(v_hi[h_ft & (v_hi > 0) & (ht_v != 1)], return_counts=True)
    ltx = np.log1p(lookup_cnt(v_ci[r_late], uniq_tx, cnt_tx))
    ratio_hc = lh - 0.5 * lc
    m_late = m_v[late_v]
    for nm, fv in [("ft_log_hist_cnt", lh), ("ft_log_tx_cnt", ltx), ("ft_log_imp_cnt", lc), ("ft_hist_m_05imp", ratio_hc)]:
        fz = zscore(fv.astype(np.float64), m_late)
        z_l = (resid[r_late] * fz).sum() / np.sqrt(((resid[r_late] * fz) ** 2).sum() + 1e-12)
        z_f = (resid[r_late][fr_l] * fz[fr_l]).sum() / np.sqrt(((resid[r_late][fr_l] * fz[fr_l]) ** 2).sum() + 1e-12)
        print(f"  {nm:20s} | late z={z_l:+6.2f}σ (fresh={z_f:+5.2f}σ) | nz={float((fv>0).mean()):.3f}")
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
