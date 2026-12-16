"""Build Global Signals v3 (strictly causal, zero leakage, exact val/test parity!):
  1. Per-Item 10-event-type history profile across 584M train histories (log counts + smoothed rates + pos/neg intent ratio)
  2. Temporal Popularity Surge (Sep 16-19 vs Sep 5-15 daily rates) in histories & impressions + Organic Demand per Imp
  3. Recent-4d user_embedding history centroid + Positive-intent (htype 3,7,9) vs Negative-intent (5,6,8) centroids
  4. Within-Category Audience Contrast: cos(u, i_uhist) - cos(u, cat_uhist)!
  5. Unlabeled Same-Split LOO Item Baselines (f1, f2, f3, ucos -> extends it_mf1/it_f2_z to BRAND-NEW items!)
     + Fresh scaled split htype 1,3,7,9 vs 5,6,8 counts!

Saves to runs/v042/global_signals_v3/{val,test}_signals_v3.npy + feature_names.json and audits z-stats!
"""

import argparse
import ctypes
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from avito.seqrank import STAT_CUTOFFS
from tools.make_sub3 import zscore
from tools.make_sub_v037 import raw_ens_stats

NN = Path("artifacts/nn")
OUT = Path("runs/v042/global_signals_v3")


def norm_rows(x):
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    nth = args.threads
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    lib = ctypes.CDLL(str(Path("tools/global_signals_v3.so").resolve()))
    lib.accum_v3_histories.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
    ]
    lib.accum_v3_impressions.argtypes = [
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int8),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]

    iid_v, iid_t = np.load(NN / "val/item_id.npy"), np.load(NN / "test/item_id.npy")
    cand_u = np.unique(np.concatenate([iid_v, iid_t]))
    cand_u = cand_u[cand_u > 0]
    max_i = int(cand_u.max()) + 1
    c_map = np.full(max_i, -1, np.int32)
    c_map[cand_u] = np.arange(len(cand_u), dtype=np.int32)
    nc = len(cand_u)
    print(f"Unique cand items: {nc:,}", flush=True)

    m_tr = np.load(NN / "train/m.npy")
    h_tr = np.load(NN / "train/h.npy")
    co_tr = np.ascontiguousarray(np.r_[0, np.cumsum(m_tr, dtype=np.int64)], dtype=np.int64)
    ho_tr = np.ascontiguousarray(np.r_[0, np.cumsum(h_tr, dtype=np.int64)], dtype=np.int64)
    ts_tr = np.ascontiguousarray(np.load(NN / "train/timestamp.npy"), dtype=np.int64)
    rec_cutoff = int(STAT_CUTOFFS[1])  # Sep 15 cutoff -> last 4 days (Sep 16-19) vs first 10 days (Sep 5-15)!
    is_rand_f = np.ascontiguousarray((np.load("artifacts/random_feeds/train_adv.npy") > 0.5).astype(np.uint8))
    ue_tr = np.load(NN / "train/user_embedding.npy", mmap_mode="r")
    iid_tr = np.load(NN / "train/item_id.npy", mmap_mode="r")
    y_tr = np.load(NN / "train/target.npy", mmap_mode="r")
    hiid_tr = np.load(NN / "train/history__item_id.npy", mmap_mode="r")
    htype_tr = np.load(NN / "train/history__event_type.npy", mmap_mode="r")
    hcat_tr = np.load(NN / "train/history__category_id.npy", mmap_mode="r")
    nf = len(m_tr)

    ht_cnt = np.zeros((nc, 11), dtype=np.int32)
    h_rec = np.zeros(nc, dtype=np.int32)
    h_old = np.zeros(nc, dtype=np.int32)
    u_rec = np.zeros((nc, 128), dtype=np.float32)
    u_htpos = np.zeros((nc, 128), dtype=np.float32)
    u_htneg = np.zeros((nc, 128), dtype=np.float32)
    cat_uhist = np.zeros((64, 128), dtype=np.float32)

    lib.accum_v3_histories(
        nf, ho_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ts_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        rec_cutoff, ue_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        hiid_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), htype_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        hcat_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        max_i, c_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), nc,
        ht_cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        h_rec.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        h_old.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        u_rec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        u_htpos.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        u_htneg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cat_uhist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        nth,
    )
    print(f"584M histories v3 done in {time.time()-t0:.1f}s", flush=True)

    imp_rec = np.zeros(nc, dtype=np.int32)
    imp_old = np.zeros(nc, dtype=np.int32)
    r_rec_ic = np.zeros(nc, dtype=np.int32)
    r_rec_ip = np.zeros(nc, dtype=np.int32)
    lib.accum_v3_impressions(
        nf, co_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)), ts_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        rec_cutoff, is_rand_f.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        iid_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), y_tr.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        max_i, c_map.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), nc,
        imp_rec.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        imp_old.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        r_rec_ic.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        r_rec_ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        nth,
    )
    print(f"246.7M impressions v3 done in {time.time()-t0:.1f}s", flush=True)

    has_urec = np.linalg.norm(u_rec, axis=1) > 1e-6
    has_upos = np.linalg.norm(u_htpos, axis=1) > 1e-6
    has_uneg = np.linalg.norm(u_htneg, axis=1) > 1e-6
    u_rec_n = norm_rows(u_rec)
    u_pos_n = norm_rows(u_htpos)
    u_neg_n = norm_rows(u_htneg)
    cat_u_n = norm_rows(cat_uhist)
    del u_rec, u_htpos, u_htneg

    ht_tot = ht_cnt[:, 1:].sum(axis=1).astype(np.float32)
    ht_pos_c = (ht_cnt[:, 3] + ht_cnt[:, 7] + ht_cnt[:, 9]).astype(np.float32)
    ht_neg_c = (ht_cnt[:, 5] + ht_cnt[:, 6] + ht_cnt[:, 8]).astype(np.float32)
    imp_tot = (imp_rec + imp_old).astype(np.float32)

    feat_names = (
        [f"ht3_lcnt_{t}" for t in range(1, 11)]
        + [f"ht3_rate_{t}" for t in range(1, 11)]
        + ["ht3_pos_neg_ratio", "ht3_pos_rate", "ht3_neg_rate",
           "pop3_h_surge", "pop3_imp_surge", "pop3_hist_per_imp", "pop3_htpos_per_imp", "pop3_rand_rec_ctr",
           "ic3_cos_rec4d", "ic3_cos_htpos", "ic3_cos_htneg", "ic3_cos_htpos_m_neg", "ic3_cos_cat", "ic3_within_cat_uhist",
           "loo3_f1", "loo3_f1_resid", "loo3_f2", "loo3_f2_resid", "loo3_f3_resid", "loo3_ucos_resid",
           "vt3_htpos_lcnt", "vt3_htneg_lcnt", "vt3_ht1_lcnt"]
    )
    NF = len(feat_names)
    (OUT / "feature_names.json").write_text(json.dumps(feat_names, indent=2))

    nx = json.loads(open("runs/v042/standalone_533k/feature_names.json").read())
    n1 = json.loads(open("runs/v042/global_signals/feature_names.json").read())
    m_v_len = len(np.load(NN / "val/m.npy"))

    for sp in ("val", "test"):
        t1 = time.time()
        m = np.load(NN / sp / "m.npy")
        iid = np.load(NN / sp / "item_id.npy")
        cat = np.load(NN / sp / "category_id.npy")
        ue_n = norm_rows(np.load(NN / sp / "user_embedding.npy").astype(np.float32))
        ue_r = np.repeat(ue_n, m, axis=0)
        X170 = np.load(f"runs/v042/standalone_533k/{sp}_X170.npy")
        X1 = np.load(f"runs/v042/global_signals/{sp}_signals.npy")
        n = len(iid)
        X = np.full((n, NF), np.nan, dtype=np.float32)

        ok_i = (iid > 0) & (iid < max_i)
        cl = np.where(ok_i, c_map[np.minimum(iid, max_i - 1)], -1)
        ok_c = cl >= 0
        cl0 = np.maximum(cl, 0)

        idx = 0
        for t in range(1, 11):
            X[:, idx] = np.log1p(np.where(ok_c, ht_cnt[cl0, t], 0)).astype(np.float32)
            idx += 1
        has_ht = ok_c & (ht_tot[cl0] > 0)
        for t in range(1, 11):
            X[:, idx] = np.where(has_ht, (ht_cnt[cl0, t] + 0.1) / (ht_tot[cl0] + 5.0), np.nan)
            idx += 1
        X[:, idx] = np.where(has_ht, np.log((ht_pos_c[cl0] + 1.0) / (ht_neg_c[cl0] + 1.0)), np.nan); idx += 1
        X[:, idx] = np.where(has_ht, (ht_pos_c[cl0] + 0.2) / (ht_tot[cl0] + 5.0), np.nan); idx += 1
        X[:, idx] = np.where(has_ht, (ht_neg_c[cl0] + 0.2) / (ht_tot[cl0] + 5.0), np.nan); idx += 1

        # Temporal surge & organic demand (23..27)
        X[:, idx] = np.where(has_ht, np.log1p(h_rec[cl0] / 4.0) - np.log1p(h_old[cl0] / 10.0), np.nan); idx += 1
        has_imp = ok_c & (imp_tot[cl0] > 0)
        X[:, idx] = np.where(has_imp, np.log1p(imp_rec[cl0] / 4.0) - np.log1p(imp_old[cl0] / 10.0), np.nan); idx += 1
        X[:, idx] = np.log1p(np.where(ok_c, ht_tot[cl0], 0)) - np.log1p(np.where(ok_c, imp_tot[cl0], 0)); idx += 1
        X[:, idx] = np.log1p(np.where(ok_c, ht_pos_c[cl0], 0)) - np.log1p(np.where(ok_c, imp_tot[cl0], 0)); idx += 1
        has_rr = ok_c & (r_rec_ic[cl0] > 0)
        X[:, idx] = np.where(has_rr, (r_rec_ip[cl0] + 0.16) / (r_rec_ic[cl0] + 10.0), np.nan); idx += 1

        # Audience centroids & within-category contrast (28..33)
        c_rec = np.where(ok_c & has_urec[cl0], np.sum(ue_r * u_rec_n[cl0], axis=1), np.nan)
        c_pos = np.where(ok_c & has_upos[cl0], np.sum(ue_r * u_pos_n[cl0], axis=1), np.nan)
        c_neg = np.where(ok_c & has_uneg[cl0], np.sum(ue_r * u_neg_n[cl0], axis=1), np.nan)
        c_cat = np.where((cat > 0) & (cat < 64), np.sum(ue_r * cat_u_n[np.clip(cat, 0, 63)], axis=1), np.nan)
        ic_hist = X1[:, n1.index("ic_cos_hist")]
        X[:, idx] = c_rec; idx += 1
        X[:, idx] = c_pos; idx += 1
        X[:, idx] = c_neg; idx += 1
        X[:, idx] = np.where(np.isfinite(c_pos) & np.isfinite(c_neg), c_pos - c_neg, np.nan); idx += 1
        X[:, idx] = c_cat; idx += 1
        X[:, idx] = np.where(np.isfinite(ic_hist) & np.isfinite(c_cat), ic_hist - c_cat, np.nan); idx += 1

        # Unlabeled same-split LOO baselines (f1, f2, f3, ucos - ZERO f5!) (34..39)
        max_s = int(iid.max()) + 1
        cnt_s = np.bincount(iid[iid > 0], minlength=max_s)
        c_loo = np.where(iid > 0, cnt_s[np.maximum(iid, 0)] - 1, 0)
        def loo_mean(arr):
            sf = np.bincount(iid[iid > 0], weights=arr[iid > 0].astype(np.float64), minlength=max_s)
            return np.where(c_loo > 0, (sf[np.maximum(iid, 0)] - arr) / np.maximum(c_loo, 1), np.nan).astype(np.float32)
        f1 = X170[:, nx.index("f1")]
        f2 = X170[:, nx.index("f2")]
        f3 = X170[:, nx.index("f3")]
        ucos = X170[:, nx.index("ucos")]
        lf1, lf2, lf3, luc = loo_mean(f1), loo_mean(f2), loo_mean(f3), loo_mean(ucos)
        X[:, idx] = lf1; idx += 1
        X[:, idx] = f1 - lf1; idx += 1
        X[:, idx] = lf2; idx += 1
        X[:, idx] = f2 - lf2; idx += 1
        X[:, idx] = f3 - lf3; idx += 1
        X[:, idx] = ucos - luc; idx += 1

        # Fresh unlabeled split history event_type counts (density-scaled to val!) (40..42)
        hi = np.load(NN / sp / "history__item_id.npy")
        ht = np.load(NN / sp / "history__event_type.npy")
        sc_f = m_v_len / float(len(m))
        m_p = (hi > 0) & ((ht == 3) | (ht == 7) | (ht == 9))
        m_n = (hi > 0) & ((ht == 5) | (ht == 6) | (ht == 8))
        m_1 = (hi > 0) & (ht == 1)
        cp = np.bincount(hi[m_p], minlength=max_s)
        cn = np.bincount(hi[m_n], minlength=max_s)
        c1 = np.bincount(hi[m_1], minlength=max_s)
        X[:, idx] = np.log1p(np.where(iid > 0, cp[np.maximum(iid, 0)] * sc_f, 0.0)).astype(np.float32); idx += 1
        X[:, idx] = np.log1p(np.where(iid > 0, cn[np.maximum(iid, 0)] * sc_f, 0.0)).astype(np.float32); idx += 1
        X[:, idx] = np.log1p(np.where(iid > 0, c1[np.maximum(iid, 0)] * sc_f, 0.0)).astype(np.float32); idx += 1
        assert idx == NF

        np.save(OUT / f"{sp}_signals_v3.npy", X)
        print(f"Saved {sp} signals_v3 {X.shape} in {time.time()-t1:.1f}s (total {time.time()-t0:.1f}s)", flush=True)

    # Audit ALL 43 v3 signals vs calibrated v037 residual!
    V = np.load("runs/v041/val.npz")
    m_v, y_v = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xc = np.column_stack([V["z"] * sd_rv, mu_rv, V["b1"], np.ones(len(y_v))])
    w0 = minimize(lambda w: np.mean(np.logaddexp(0, Xc @ w) - y_v * (Xc @ w)), [1, 1, 1, 0], method="BFGS").x
    p0 = expit(Xc @ w0)
    r0 = y_v - p0
    Xv = np.load(OUT / "val_signals_v3.npy")
    Xt = np.load(OUT / "test_signals_v3.npy")
    print("\n=== GLOBAL SIGNALS v3 AUDIT (feed-zscored vs calibrated v037 residual) ===", flush=True)
    rows = []
    for j, nm in enumerate(feat_names):
        x, xt = Xv[:, j], Xt[:, j]
        ok, okt = np.isfinite(x), np.isfinite(xt)
        if ok.mean() < 0.005:
            continue
        x_fill = np.where(ok, x, np.nanmedian(x[ok]))
        xz = zscore(x_fill, m_v)
        zs = np.sum(xz[ok] * r0[ok]) / (np.sqrt(np.sum((xz[ok] ** 2) * p0[ok] * (1 - p0[ok]))) + 1e-9)
        rows.append((abs(zs), zs, nm, ok.mean(), okt.mean(), float(np.nanmean(x[ok])), float(np.nanmean(xt[okt]))))
    for _, zs, nm, cv, ct, mv, mt in sorted(rows, reverse=True)[:25]:
        print(f"  {nm:22s}: z={zs:+6.2f}σ | cov v/t={cv:.3f}/{ct:.3f} | mean v/t={mv:+.4f}/{mt:+.4f}", flush=True)


if __name__ == "__main__":
    main()
