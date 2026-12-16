"""Build exact hivaze-style exploration probability p_random per train feed (no scipy needed).

Combines:
  1. Out-of-sample LightGBM position-rank proxy z = Spearman(pred, pos) * sqrt(M - 1)
  2. Position hole ratio log(gap_share + 0.01) computed by lib_hivaze_feats.so
  3. Per-feed-size-bin 2-component EM with random component z ~ N(0, 1)
Saves float32 p_random.npy [N_train_feeds] under --out-dir/train/p_random.npy.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np


def _norm_pdf(x: np.ndarray, mu: float = 0.0, sd: float = 1.0) -> np.ndarray:
    z = (x - mu) / sd
    return np.exp(-0.5 * z * z) / (sd * math.sqrt(2.0 * math.pi))


def _feed_spearman_z(pos: np.ndarray, pred: np.ndarray, co: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Vectorized fast Spearman z = rho * sqrt(M - 1) per feed."""
    z = np.full(len(m), np.nan, dtype=np.float64)
    for f in range(len(m)):
        o = int(co[f])
        k = int(m[f])
        if k < 5:
            continue
        a = pos[o : o + k].astype(np.float64)
        b = pred[o : o + k].astype(np.float64)
        # Fast rank via argsort(argsort) — ties are negligible for continuous LightGBM preds and unique pos
        ra = np.empty(k, dtype=np.float64)
        rb = np.empty(k, dtype=np.float64)
        ra[np.argsort(a, kind="mergesort")] = np.arange(k, dtype=np.float64)
        rb[np.argsort(b, kind="mergesort")] = np.arange(k, dtype=np.float64)
        ra -= ra.mean()
        rb -= rb.mean()
        denom = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
        if denom > 0.0:
            z[f] = float((ra * rb).sum()) / denom * math.sqrt(k - 1.0)
    return z


def _build_proxy_X(nn_dir: Path, f32_dir: Path | None, hfeat_dir: Path, sel: np.ndarray, m_all: np.ndarray, co_all: np.ndarray, h_all: np.ndarray):
    m = m_all[sel]
    co = np.r_[0, np.cumsum(m[:-1], dtype=np.int64)]
    tot = int(m.sum())
    rows = np.repeat(co_all[sel] - co, m) + np.arange(tot, dtype=np.int64)
    sd = nn_dir / "train"

    cols = []
    for k in ("f1", "f2", "f3", "f4", "f5"):
        if f32_dir is not None and (f32_dir / f"train_{k}.npy").exists():
            arr = np.load(f32_dir / f"train_{k}.npy", mmap_mode="r")[rows].astype(np.float32)
        else:
            arr = np.load(sd / f"{k}.npy", mmap_mode="r")[rows].astype(np.float32)
        cols.append(arr)
    cols.append(np.load(sd / "category_id.npy", mmap_mode="r")[rows].astype(np.float32))
    # Add ctx21 key columns (knn_u, knn_h, ucent, hcent, hn_rrw, hs_t10) + xp_imp_c50 + M + H
    ctx = np.load(hfeat_dir / "train/ctx21.npy", mmap_mode="r")[rows][:, [0, 3, 4, 6, 7, 10, 12, 17]].astype(np.float32)
    xp = np.load(hfeat_dir / "train/xp_imp_c50.npy", mmap_mode="r")[rows].astype(np.float32)
    M_r = np.repeat(m.astype(np.float32), m)
    H_r = np.repeat(h_all[sel].astype(np.float32), m)

    # Within-feed mean-centered f1, f3, f4, f5
    st = co
    rel_cols = []
    for c_arr in (cols[0], cols[2], cols[3], cols[4]):
        mu = np.repeat(np.add.reduceat(c_arr.astype(np.float64), st) / m, m).astype(np.float32)
        rel_cols.append(c_arr - mu)

    X = np.column_stack(cols + rel_cols + [ctx, xp, M_r, H_r])
    pos = np.load(sd / "pos.npy", mmap_mode="r")[rows].astype(np.int32)
    return X, pos, co, m


def _em_posterior(z: np.ndarray, g: np.ndarray, iters: int = 400) -> np.ndarray:
    pi = 0.15
    mu, s = float(np.median(z) + 0.5), float(np.std(z) + 1e-3)
    ar, br = float(np.quantile(g, 0.2)), float(np.std(g) + 1e-3)
    ap, bp = float(np.median(g)), float(np.std(g) + 1e-3)
    floor = 0.05
    r = np.zeros_like(z)
    for _ in range(iters):
        a = pi * _norm_pdf(z, 0.0, 1.0) * _norm_pdf(g, ar, br)
        b = (1.0 - pi) * _norm_pdf(z, mu, s) * _norm_pdf(g, ap, bp)
        r = a / (a + b + 1e-300)
        w = 1.0 - r
        sr = max(float(r.sum()), 1e-6)
        sw = max(float(w.sum()), 1e-6)
        pi = float(r.mean())
        mu = float((w * z).sum() / sw)
        s = max(math.sqrt(float((w * (z - mu) ** 2).sum() / sw)), floor)
        ar = float((r * g).sum() / sr)
        br = max(math.sqrt(float((r * (g - ar) ** 2).sum() / sr)), floor)
        ap = float((w * g).sum() / sw)
        bp = max(math.sqrt(float((w * (g - ap) ** 2).sum() / sw)), floor)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn-dir", type=Path, default=Path("artifacts/nn"))
    ap.add_argument("--f32-dir", type=Path, default=Path("/workspace/avito/f32"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--threads", type=int, default=48)
    a = ap.parse_args()

    out_p = a.hfeat_dir / "train/p_random.npy"
    if out_p.exists():
        print("[p_random] already exists, skipping", flush=True)
        return

    t0 = time.time()
    f32 = a.f32_dir if a.f32_dir.exists() else None
    m_all = np.load(a.nn_dir / "train/m.npy").astype(np.int64)
    h_all = np.load(a.nn_dir / "train/h.npy").astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all[:-1], dtype=np.int64)]
    gs = np.load(a.hfeat_dir / "train/gap_share.npy").astype(np.float64)
    n_feeds = len(m_all)

    # Fit 2-fold out-of-sample LightGBM position proxy so EVERY train feed gets an unbiased z!
    rng = np.random.default_rng(11)
    perm = rng.permutation(n_feeds)
    half = n_feeds // 2
    folds = [(perm[:200_000], perm[half:]), (perm[half : half + 200_000], perm[:half])]
    z_all = np.full(n_feeds, np.nan, dtype=np.float64)

    for fi, (tr_f, sc_f) in enumerate(folds):
        tr_f = np.sort(tr_f)
        sc_f = np.sort(sc_f)
        Xtr, pos_tr, co_tr, m_tr = _build_proxy_X(a.nn_dir, f32, a.hfeat_dir, tr_f, m_all, co_all, h_all)
        # Normalized position rank inside feed [0, 1]
        ytr = np.empty(len(pos_tr), dtype=np.float32)
        for i in range(len(m_tr)):
            o, k = int(co_tr[i]), int(m_tr[i])
            rk = np.empty(k, dtype=np.float32)
            rk[np.argsort(pos_tr[o : o + k], kind="mergesort")] = np.arange(k, dtype=np.float32)
            ytr[o : o + k] = rk / max(1, k - 1)

        ds = lgb.Dataset(Xtr, label=ytr, categorical_feature=[5])
        booster = lgb.train(
            dict(
                objective="regression", learning_rate=0.1, num_leaves=127, min_data_in_leaf=200,
                feature_fraction=0.9, bagging_fraction=0.5, bagging_freq=1,
                num_threads=a.threads, force_row_wise=True, verbose=-1,
            ),
            ds, num_boost_round=300,
        )
        del Xtr, ytr, ds
        print(f"[p_random] fold {fi} proxy fit in {time.time()-t0:.1f}s; scoring {len(sc_f):,} feeds...", flush=True)

        chunk = 250_000
        for s in range(0, len(sc_f), chunk):
            sel = sc_f[s : s + chunk]
            Xsc, pos_sc, co_sc, m_sc = _build_proxy_X(a.nn_dir, f32, a.hfeat_dir, sel, m_all, co_all, h_all)
            pred = booster.predict(Xsc, num_threads=a.threads)
            z_all[sel] = _feed_spearman_z(pos_sc, pred, co_sc, m_sc)

    # Fit EM per feed-size bin (exact hivaze bins)
    log_gs = np.log(gs + 0.01)
    bins = (5, 10, 20, 35, 50, 75, 100, 150, 200, 250, 305)
    p_rand = np.zeros(n_feeds, dtype=np.float32)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mk = (m_all >= lo) & (m_all < hi) & np.isfinite(z_all)
        if mk.sum() < 100:
            continue
        post = _em_posterior(z_all[mk], log_gs[mk])
        p_rand[mk] = post.astype(np.float32)
        print(f"  M in [{lo:3d},{hi:3d}): n={mk.sum():7,d} | mean_p={post.mean():.4f} | p>0.5={(post>0.5).sum():6,d} | p>0.9={(post>0.9).sum():6,d}", flush=True)

    np.save(out_p, p_rand)
    np.save(a.hfeat_dir / "train/z_pos.npy", z_all.astype(np.float32))
    m50 = m_all >= 50
    print(f"[p_random] SAVED {out_p} in {time.time()-t0:.1f}s | M>=50 & p>0.5 = {int(((p_rand>0.5)&m50).sum()):,} feeds!", flush=True)


if __name__ == "__main__":
    main()
