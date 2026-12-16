"""Deep orthogonal audit of Goldmine 1 (f1/f2/f3 dynamics & cross-user stats) and Goldmine 2 (In-Split Other-User History & Impression Physics)
DIRECTLY residualized on top of our 0.395558 LB champion v042a (AND on ~has_obs, AND on fresh st_ic==0, AND on late/llong)!
"""

import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from tools.f5_future import raw_column
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.score_global_choices import paired, splits

NN = Path("artifacts/nn")
C = Path("artifacts/future_counter/v1")


def feed_z(x, m):
    st = np.r_[0, np.cumsum(m)[:-1]]
    x64 = x.astype(np.float64)
    mu = np.repeat(np.add.reduceat(x64, st) / m, m)
    sd = np.repeat(np.sqrt(np.add.reduceat((x64 - mu) ** 2, st) / m), m) + 1e-9
    return (x64 - mu) / sd


def resid_tstat(feat, res_y, m, mask=None):
    fz = feed_z(feat, m)
    if mask is not None:
        fz = fz[mask]
        ry = res_y[mask]
    else:
        ry = res_y
    if len(fz) < 100 or fz.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(fz, ry)[0, 1] * np.sqrt(len(fz)))


def main():
    t0 = time.time()
    m = np.load(NN / "val/m.npy")
    h = np.load(NN / "val/h.npy")
    y = np.load(NN / "val/target.npy").astype(np.float64)
    uid_f = np.load(NN / "val/user_id.npy")
    ts_f = np.load(NN / "val/timestamp.npy").astype(np.int64)
    cid = np.load(NN / "val/item_id.npy")
    st_ic = np.load(NN / "val/st_ic.npy")
    has_obs = ~np.isnan(np.load(C / "val_x.npy", mmap_mode="r")[:, 0])
    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m > 150)
    r_late = np.repeat(late_v, m)
    fresh = st_ic == 0
    no_obs = ~has_obs

    # Reconstruct exact v042a (0.395558 LB) val score for TRUE orthogonal residualization!
    from tools.f5_future import fit_init
    from tools.make_sub3 import blend as ms_blend
    from tools.make_sub_v037 import raw_ens_stats

    v023_zv = np.load(C / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    bz_v = v023_zv + 0.075 * (M_zv - L_zv)
    mu_rv, sd_rv = raw_ens_stats("val", m)
    Xv_cal = np.column_stack([bz_v * sd_rv, mu_rv, np.ones(len(y))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0, Xv_cal @ w) - y * (Xv_cal @ w)), [1, 1, 0], method="BFGS")
    tau_g, _ = fit_init(bz_v, np.repeat(m, m).astype(np.float64), y.astype(np.float64))
    tau_fv = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rv)
    b1 = np.load("runs/mega-counter-v2/val_b1.npy").astype(np.float64)
    b1 = np.where(has_obs, b1 - b1[~has_obs].mean(), 0.0)
    v6 = np.load("runs/v042/counter_v6/val_V6_LGB31_3s.npy").astype(np.float64)
    v6 = np.where(has_obs, v6 - v6[~has_obs].mean(), 0.0)
    hits, _, _ = fixed_hits("val")
    neg = same_user_repeat_neg_mask("val")
    s42a = tau_fv * bz_v + 0.50 * b1 + 0.45 * v6 + 1e3 * hits - 3.0 * neg
    # Also add saved v042a OOF QSM if available!
    qsm_p = Path("runs/v042/v042a_qsm_oof.npy")
    if qsm_p.exists():
        s42a = s42a + np.load(qsm_p).astype(np.float64)

    # Softmax residual y - p_v042a within each feed!
    st = np.r_[0, np.cumsum(m)[:-1]]
    s_clip = np.clip(s42a, -20.0, 20.0)
    mx = np.repeat(np.maximum.reduceat(s_clip, st), m)
    ex = np.exp(s_clip - mx)
    p_sm = ex / np.repeat(np.add.reduceat(ex, st), m)
    yk = np.repeat(np.add.reduceat(y, st), m)
    res_y = y - p_sm * yk  # exact QuerySoftMax gradient residual!

    nd0 = ndcg_by_group(y, s42a, m, (None,))["ndcg"]
    print(f"Base val NDCG = {nd0.mean():.6f} (late={nd0[late_v].mean():.6f}, llong={nd0[llong_v].mean():.6f})")

    # ================= PART 1: WHAT ARE f1, f2, f3 REALLY?! =================
    print("\n--- PART 1: f1, f2, f3 MECHANISM & CROSS-USER / TEMPORAL DIAGNOSTIC ---")
    ts_r = np.repeat(ts_f, m)
    c_uid = np.repeat(uid_f, m)
    c_fid = np.repeat(np.arange(len(m), dtype=np.int32), m)
    vocab, c_idx = np.unique(cid, return_inverse=True)
    nV = len(vocab)
    imp_cnt = np.bincount(c_idx, minlength=nV).astype(np.float64)

    ord_i = np.lexsort((ts_r, cid))
    inv = np.empty_like(ord_i); inv[ord_i] = np.arange(len(cid))
    cid_s, ts_s = cid[ord_i], ts_r[ord_i]
    same_next = np.zeros(len(cid), dtype=bool)
    same_next[:-1] = (cid_s[:-1] == cid_s[1:]) & (ts_s[1:] > ts_s[:-1])
    same_prev = np.zeros(len(cid), dtype=bool)
    same_prev[1:] = (cid_s[:-1] == cid_s[1:]) & (ts_s[1:] > ts_s[:-1])
    dt_next = np.zeros(len(cid)); dt_next[:-1] = np.where(same_next[:-1], ts_s[1:] - ts_s[:-1], 0.0)
    dt_next = dt_next[inv]
    has_next = same_next[inv]
    has_prev = same_prev[inv]

    for fn in ("f1", "f2", "f3", "f4", "f5"):
        fv = raw_column("val", fn).astype(np.float64)
        fv_s = fv[ord_i]
        # 1. Check same-item variation within <60 seconds across different users!
        close60 = same_next[:-1] & ((ts_s[1:] - ts_s[:-1]) <= 60)
        abs_d60 = np.abs(fv_s[1:][close60] - fv_s[:-1][close60])
        frac_eq60 = (abs_d60 < 1e-6).mean() if len(abs_d60) else 0.0
        med_d60 = np.median(abs_d60) if len(abs_d60) else 0.0

        # 2. Pure OTHER-USER future value f_next (NO -f_self!) and pure OTHER-USER mean (LOO!)
        f_next_s = np.zeros(len(cid)); f_next_s[:-1] = np.where(same_next[:-1], fv_s[1:], 0.0)
        f_prev_s = np.zeros(len(cid)); f_prev_s[1:] = np.where(same_prev[1:], fv_s[:-1], 0.0)
        f_next = f_next_s[inv]
        f_prev = f_prev_s[inv]
        # Strictly other-user delta (f_next - f_prev) where BOTH exist! Zero contamination from f_self!
        both = has_next & has_prev
        df_other = np.where(both, f_next - f_prev, 0.0)

        # LOO mean of fv across ALL OTHER occurrences of this item in val!
        f_sum = np.bincount(c_idx, weights=fv, minlength=nV)
        f_loo = np.where(imp_cnt[c_idx] > 1, (f_sum[c_idx] - fv) / (imp_cnt[c_idx] - 1.0), fv)
        f_self_m_loo = np.where(imp_cnt[c_idx] > 1, fv - f_loo, 0.0)

        # Residual t-stats against v042a!
        z_next = resid_tstat(np.where(has_next, f_next, f_next[has_next].mean()), res_y, m, mask=has_next)
        z_prev = resid_tstat(np.where(has_prev, f_prev, f_prev[has_prev].mean()), res_y, m, mask=has_prev)
        z_othd = resid_tstat(df_other, res_y, m, mask=both)
        z_loo  = resid_tstat(f_loo, res_y, m, mask=(imp_cnt[c_idx] > 1))
        z_sml  = resid_tstat(f_self_m_loo, res_y, m, mask=(imp_cnt[c_idx] > 1))
        print(
            f"  {fn}: eq_within_60s={frac_eq60:.3f} (med|d|={med_d60:.4f}) | vs v042a resid: "
            f"f_next={z_next:+6.2f}σ  f_prev={z_prev:+6.2f}σ  (next-prev)={z_othd:+6.2f}σ | "
            f"LOO_mean={z_loo:+6.2f}σ  (self-LOO)={z_sml:+6.2f}σ"
        )

    # ================= PART 2: GOLDMINE 2 ORTHOGONAL TO v042a!! =================
    print("\n--- PART 2: IN-SPLIT OTHER-USER HISTORY + IMPRESSIONS RESIDUALIZED ON v042a! ---")
    hid = np.load(NN / "val/history__item_id.npy")
    htype = np.load(NN / "val/history__event_type.npy")
    hsrc = np.load(NN / "val/history__event_source.npy")
    h_uid = np.repeat(uid_f, h)
    h_ts = np.repeat(ts_f, h)
    h_fid = np.repeat(np.arange(len(h), dtype=np.int32), h)

    pos_h = np.searchsorted(vocab, hid)
    in_v = (pos_h < nV) & (vocab[np.minimum(pos_h, nV - 1)] == hid) & (hid > 0)
    h_idx = pos_h[in_v]
    ht_in = htype[in_v]
    hs_in = hsrc[in_v]
    hu_in = h_uid[in_v]
    hf_in = h_fid[in_v]
    hts_in = h_ts[in_v]

    # Exact self-user subtraction
    c_key = c_idx.astype(np.int64) * 1_000_000_000 + np.where(c_uid > 0, c_uid.astype(np.int64), -1 - c_fid.astype(np.int64))
    h_key = h_idx.astype(np.int64) * 1_000_000_000 + np.where(hu_in > 0, hu_in.astype(np.int64), -1 - hf_in.astype(np.int64))
    hk_u, hk_inv = np.unique(h_key, return_inverse=True)
    pk = np.searchsorted(hk_u, c_key)
    hit_self = (pk < len(hk_u)) & (hk_u[np.minimum(pk, len(hk_u) - 1)] == c_key)
    pk_c = np.minimum(pk, len(hk_u) - 1)

    def oth_count(w_h):
        tot = np.bincount(h_idx, weights=w_h, minlength=nV)
        su = np.bincount(hk_inv, weights=w_h)
        s = np.where(hit_self, su[pk_c], 0.0)
        return np.maximum(0.0, tot[c_idx] - s)

    # Also unique-users count (dedup per (item, user)!)
    u_ev_cnt = np.bincount(h_idx[np.unique(h_key, return_index=True)[1]], minlength=nV).astype(np.float64)
    oth_users = np.maximum(0.0, u_ev_cnt[c_idx] - hit_self.astype(np.float64))

    oth_ev = oth_count(np.ones(len(h_idx)))
    oth_tx = oth_count((ht_in > 1).astype(np.float64))
    oth_t1 = oth_count((ht_in == 1).astype(np.float64))
    oth_t3 = oth_count((ht_in == 3).astype(np.float64))
    oth_s2 = oth_count((hs_in == 2).astype(np.float64))
    oth_s3 = oth_count((hs_in == 3).astype(np.float64))

    # Split OTHER-USER events into STRICTLY PAST (hts <= c_ts) vs STRICTLY FUTURE (hts > c_ts) using median/bucket check!
    # Exact fast computation: sort h by (h_idx, hts), binary search per candidate (c_idx, c_ts)!
    ord_ht = np.lexsort((hts_in, h_idx))
    hi_s = h_idx[ord_ht]
    hts_s = hts_in[ord_ht]
    h_st = np.searchsorted(hi_s, np.arange(nV), side="left")
    h_en = np.searchsorted(hi_s, np.arange(nV), side="right")
    # Vectorized future count: for rows with tot_ev > 0
    fut_ev = np.zeros(len(cid), dtype=np.float64)
    past_ev = np.zeros(len(cid), dtype=np.float64)
    nz_rows = np.flatnonzero(oth_ev > 0)
    for r in nz_rows:
        vi = c_idx[r]
        s0, s1 = h_st[vi], h_en[vi]
        if s1 > s0:
            # Count hts > ts_r[r] (approx minus self if self was <= ts_r)
            k_p = np.searchsorted(hts_s[s0:s1], ts_r[r], side="right")
            past_ev[r] = k_p
            fut_ev[r] = (s1 - s0) - k_p
    # Subtract self from past_ev (since self history is at/before or at same feed)
    self_ev_all = np.where(hit_self, np.bincount(hk_inv)[pk_c], 0.0)
    past_ev = np.maximum(0.0, past_ev - self_ev_all)
    # Note: if self had a LATER feed in val, self_ev could be in fut_ev, tiny (<0.17% feeds)
    tot_imp = imp_cnt[c_idx]
    # Rate-normalized / split-size-invariant quantities!
    N_f = float(len(m))
    feats = {
        "oth_log_ev":        np.log1p(oth_ev),
        "oth_log_users":     np.log1p(oth_users),
        "oth_log_tx":        np.log1p(oth_tx),
        "oth_log_t3":        np.log1p(oth_t3),
        "oth_log_s2":        np.log1p(oth_s2),
        "oth_log_s3":        np.log1p(oth_s3),
        "oth_log_imp":       np.log1p(tot_imp),
        "oth_ev_per_imp":    np.log((oth_ev + 0.15) / (tot_imp + 1.5)),
        "oth_usr_per_imp":   np.log((oth_users + 0.10) / (tot_imp + 1.5)),
        "oth_tx_per_imp":    np.log((oth_tx + 0.05) / (tot_imp + 2.0)),
        "oth_fut_log_ev":    np.log1p(fut_ev),
        "oth_past_log_ev":   np.log1p(past_ev),
        "oth_fut_per_imp":   np.log((fut_ev + 0.10) / (tot_imp + 1.5)),
        "oth_past_per_imp":  np.log((past_ev + 0.10) / (tot_imp + 1.5)),
    }
    for name, arr in feats.items():
        za = resid_tstat(arr, res_y, m)
        zl = resid_tstat(arr, res_y, m, mask=r_late)
        zf = resid_tstat(arr, res_y, m, mask=fresh)
        zn = resid_tstat(arr, res_y, m, mask=no_obs)
        zfn = resid_tstat(arr, res_y, m, mask=(fresh & no_obs))
        print(f"  {name:18s} | vs v042a resid: ALL={za:+6.2f}σ | late={zl:+6.2f}σ | FRESH={zf:+6.2f}σ | ~obs={zn:+6.2f}σ | FRESH&~obs={zfn:+6.2f}σ")

    # Quick 1-parameter & 4-parameter Val NDCG test on top of s42a!
    print("\n--- DIRECT VAL NDCG GAIN ON TOP OF v042a BASE (ZERO VAL LABELS FOR 1-PARAM!) ---")
    for alpha in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        sc = s42a + alpha * feats["oth_usr_per_imp"]
        nd = ndcg_by_group(y, sc, m, (None,))["ndcg"]
        p = paired(nd, nd0, m > 0)
        print(
            f"  + {alpha:.2f}*oth_usr_per_imp | val={nd.mean():.6f} ({p['delta']:+.6f} CI[{p['cluster_ci95'][0]:+.5f},{p['cluster_ci95'][1]:+.5f}]) | "
            f"fit={nd[fit_v].mean()-nd0[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd0[tune_v].mean():+.5f} "
            f"late={nd[late_v].mean()-nd0[late_v].mean():+.5f} ll={nd[llong_v].mean()-nd0[llong_v].mean():+.5f}"
        )

    # Also test specifically strictly-future vs strictly-past vs all-other-users!
    for tag, arr in [("ALL oth_usr_per_imp", feats["oth_usr_per_imp"]), ("FUT fut_per_imp", feats["oth_fut_per_imp"]), ("PAST past_per_imp", feats["oth_past_per_imp"])]:
        sc = s42a + 0.18 * arr
        nd = ndcg_by_group(y, sc, m, (None,))["ndcg"]
        p = paired(nd, nd0, m > 0)
        print(f"  + 0.18*{tag:20s} | val={nd.mean():.6f} ({p['delta']:+.6f}) | fit={nd[fit_v].mean()-nd0[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd0[tune_v].mean():+.5f} late={nd[late_v].mean()-nd0[late_v].mean():+.5f}")

    print(f"\nDONE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
