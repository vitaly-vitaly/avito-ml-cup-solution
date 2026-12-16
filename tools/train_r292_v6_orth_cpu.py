"""Zero-Memorization Orthogonal 292k Residual Suite (R292_v6_ORTH) — CPU or GPU!

Fixes the exact root cause discovered in the plateau audit:
  - Old rv0 (r1_xg + r1_cb, only 80 cols) had corr=0.0056 with v049 Stage-1 and gave -0.00419 QSM (+0.00160 NDCG)
    because its base_margin was 100% un-memorized L6+M6 (zero neural-prior overfitting!).
  - R5 (resid_v5_muon) used memorized MT18/MR3/DIR2 (-0.090 QSM train-val gap) + 15 neural-disagreement cols,
    collapsing orthogonality (corr=0.649) and shrinking lift to -0.00034 QSM!

R292_v6_ORTH restores 100% un-memorized L6+M6 base_margin across ALL 292,754 randomized train feeds
AND expands the feature universe to ALL clean, parity-verified, lag-stable, zero-s1 blocks (~336 cols):
  - X170 (170 cols: category competition, history attention, cc diffusion, f1..f5, phi5 — includes 9 top +2.3..+2.8s signals!)
  - g16 (16 raw + 16 feed_z + 8 gap_top = 40 cols)
  - gk26 (26 raw + 20 feed_z = 46 cols, matching rv0!)
  - ctx21 + covis3 + xp_imp_c50 + z/gap top-4 (33 cols, ZERO luo5!)
  - hdiv8 (8 cols, incl. hdiv_r16_cat_match +2.64s!)
  - lag-stable coec ONLY: [0, 5, 6, 10, 11] + z [0, 5, 10] (8 cols — DROPS lag-drifting 1d/3d/vel/mom!)
  - pure zero-s1 sh28 ONLY: [0..17, 20, 25] + z [0, 10, 12, 16, 25] (25 cols — incl. sl_samecat_frac +2.84s, ZERO s1 leak!)
  - un-memorized L6+M6 feed context (s_z, s_gap) + is_anon interactions (6 cols)
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.valstack import soft_target
from tools.make_sub_v043 import fc
from tools.train_v5_standalone_292k_cpu import BASE, G16, GK, NN, S533, feed_z_and_gap, feed_z_only

S533_SCORES = Path("/data/avito_v043_archive/random_533k_scores")
COEC_STABLE_COLS = [0, 5, 6, 10, 11]  # all-time / rand_ctr / exp_pos_qual ONLY (drops 1d/3d/vel/mom!)
SH_PURE_COLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 20, 25]  # ZERO s1 dependency!
SH_Z_IDX = [0, 10, 12, 16, 19]  # indices within SH_PURE_COLS -> sh_h64_max, samecat_max, tx_max, sl_max_cos_any, sl_samecat_frac
GK_TOP20 = [0, 1, 2, 3, 4, 7, 9, 11, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25]
G16_TOP8 = [0, 2, 3, 6, 9, 11, 13, 14]


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def frcen(x: np.ndarray, fresh_mask: np.ndarray) -> np.ndarray:
    y = x.astype(np.float64).copy()
    y[fresh_mask] -= y[fresh_mask].mean()
    y[~fresh_mask] -= y[~fresh_mask].mean()
    return y.astype(np.float32)


def load_l6m6_prior_292k(feeds_292k: np.ndarray, scores_dir: Path = S533_SCORES) -> np.ndarray:
    """Exact un-memorized 0.55*L6 + 0.45*M6 prior aligned to feeds_292k (identical to rv0!)."""
    feeds_533k = np.load(scores_dir / "feeds_533k.npy").astype(np.int64)
    s_533k = (
        0.55 * np.load(scores_dir / "L6_533k.npy").astype(np.float64)
        + 0.45 * np.load(scores_dir / "M6_533k.npy").astype(np.float64)
    )
    tr_m_all = np.load(NN / "train/m.npy").astype(np.int64)
    co_533 = np.r_[0, np.cumsum(tr_m_all[feeds_533k], dtype=np.int64)]
    pos = np.searchsorted(feeds_533k, feeds_292k)
    assert (feeds_533k[pos] == feeds_292k).all(), "feeds_292k must be subset of feeds_533k!"
    s_tr = np.concatenate([s_533k[co_533[p] : co_533[p + 1]] for p in pos])
    del s_533k
    return s_tr


def load_l6m6_prior_vt(split: str) -> np.ndarray:
    sL = np.mean([np.load(f"runs/seq/pod_sync2/L{i}/{split}_scores.npy").astype(np.float64) for i in range(1, 7)], axis=0)
    sM = np.mean(
        [np.load(f"runs/takeover/2026-11-17/remote4090/M{i}/{split}_scores.npy").astype(np.float64) for i in range(4, 10)],
        axis=0,
    )
    return 0.55 * sL + 0.45 * sM


def build_clean_orth_matrix(
    split: str, s_prior: np.ndarray, feeds: np.ndarray | None = None, rows: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble 336-col zero-drift, zero-memorization float32 matrix identically across train_292k/val/test."""
    raw_sp = "train" if split == "train_292k" else split
    sd = NN / raw_sp
    if split == "train_292k":
        assert feeds is not None and rows is not None
        m = np.load(BASE / "train_292k_m.npy").astype(np.int32)
        h = np.load(sd / "h.npy")[feeds].astype(np.float32)
        uid = np.load(sd / "user_id.npy")[feeds]
        X170 = np.load(BASE / "train_292k_X170.npy", mmap_mode="r")
        g16 = np.asarray(np.load(G16 / "train_g16.npy", mmap_mode="r")[rows], dtype=np.float32)
        gk = np.asarray(np.load(GK / "train_292k_gk_ev.npy", mmap_mode="r"), dtype=np.float32)
        hfd = BASE / "hfeat/train_292k"
        coec_all = np.load(BASE / "coec12/train_292k_coec12.npy", mmap_mode="r")
        hdiv = np.asarray(np.load(BASE / "hdiv8/train_292k_hdiv8.npy", mmap_mode="r"), dtype=np.float32)
        sh_all = np.load(BASE / "slate_hist_sim/train_292k_sh28.npy", mmap_mode="r")
    else:
        m = np.load(sd / "m.npy").astype(np.int32)
        h = np.load(sd / "h.npy").astype(np.float32)
        uid = np.load(sd / "user_id.npy")
        X170 = np.load(S533 / f"{split}_X170.npy", mmap_mode="r")
        g16 = np.asarray(np.load(G16 / f"{split}_g16.npy", mmap_mode="r"), dtype=np.float32)
        gk = np.asarray(np.load(GK / f"{split}_gk_ev.npy", mmap_mode="r"), dtype=np.float32)
        hfd = BASE / f"hfeat/{split}"
        coec_all = np.load(BASE / f"coec12/{split}_coec12.npy", mmap_mode="r")
        hdiv = np.asarray(np.load(BASE / f"hdiv8/{split}_hdiv8.npy", mmap_mode="r"), dtype=np.float32)
        sh_all = np.load(BASE / f"slate_hist_sim/{split}_sh28.npy", mmap_mode="r")

    n = int(m.sum())
    n_cols = 170 + 16 + 16 + len(G16_TOP8) + 26 + len(GK_TOP20) + 21 + 3 + 1 + 8 + 8 + len(COEC_STABLE_COLS) + 3 + len(SH_PURE_COLS) + len(SH_Z_IDX) + 6
    X = np.empty((n, n_cols), dtype=np.float32)

    # 1. X170 (chunked to prevent double-RAM spike)
    for s in range(0, n, 2_000_000):
        e = min(s + 2_000_000, n)
        X[s:e, :170] = np.nan_to_num(np.asarray(X170[s:e], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    c = 170

    # 2. g16 (16 raw + 16 z + 8 gap_top = 40)
    g16 = np.clip(np.nan_to_num(g16, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    X[:, c : c + 16] = g16
    c += 16
    for j in range(16):
        X[:, c] = feed_z_only(g16[:, j], m)
        c += 1
    for j in G16_TOP8:
        _, g = feed_z_and_gap(g16[:, j], m)
        X[:, c] = g
        c += 1
    del g16

    # 3. gk26 (26 raw + 20 z = 46)
    gk = np.clip(np.nan_to_num(gk, nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    X[:, c : c + 26] = gk
    c += 26
    for j in GK_TOP20:
        X[:, c] = feed_z_only(gk[:, j], m)
        c += 1
    del gk

    # 4. ctx21 + covis3 + xp_imp_c50 + z/gap top-4 (33)
    ctx21 = np.clip(np.nan_to_num(np.asarray(np.load(hfd / "ctx21.npy", mmap_mode="r"), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    cov3 = np.nan_to_num(np.asarray(np.load(hfd / "covis3.npy", mmap_mode="r"), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    xp50 = np.nan_to_num(np.asarray(np.load(hfd / "xp_imp_c50.npy", mmap_mode="r"), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    X[:, c : c + 21] = ctx21
    c += 21
    X[:, c : c + 3] = cov3
    c += 3
    X[:, c] = xp50
    c += 1
    for arr in (ctx21[:, 0], ctx21[:, 12], cov3[:, 0], xp50):
        z, g = feed_z_and_gap(arr, m)
        X[:, c] = z
        X[:, c + 1] = g
        c += 2
    del ctx21, cov3, xp50

    # 5. hdiv8 (8)
    X[:, c : c + 8] = np.nan_to_num(hdiv, nan=0.0, posinf=0.0, neginf=0.0)
    c += 8
    del hdiv

    # 6. Lag-stable coec ONLY (5 + 3 z = 8)
    coec_s = np.clip(np.nan_to_num(np.asarray(coec_all[:, COEC_STABLE_COLS], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    X[:, c : c + len(COEC_STABLE_COLS)] = coec_s
    c += len(COEC_STABLE_COLS)
    for idx_c in (0, 1, 3):  # log_imp_all, all_a5, rand_ctr_a3
        X[:, c] = feed_z_only(coec_s[:, idx_c], m)
        c += 1
    del coec_s

    # 7. Pure zero-s1 sh28 ONLY (20 + 5 z = 25)
    sh_p = np.clip(np.nan_to_num(np.asarray(sh_all[:, SH_PURE_COLS], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0), -10.0, 10.0)
    X[:, c : c + len(SH_PURE_COLS)] = sh_p
    c += len(SH_PURE_COLS)
    for idx_s in SH_Z_IDX:
        X[:, c] = feed_z_only(sh_p[:, idx_s], m)
        c += 1
    del sh_p

    # 8. Un-memorized L6+M6 feed context + is_anon interactions (6)
    sz, sg = feed_z_and_gap(s_prior, m)
    is_anon = np.repeat((uid == 0).astype(np.float32), m)
    h_log = np.repeat(np.log1p(h), m)
    X[:, c] = sz
    X[:, c + 1] = sg
    X[:, c + 2] = is_anon
    X[:, c + 3] = is_anon * h_log
    X[:, c + 4] = is_anon * X[:, 4]   # is_anon * f5
    X[:, c + 5] = is_anon * X[:, 14]  # is_anon * ucos
    c += 6
    assert c == n_cols, f"{c} != {n_cols}"
    return X, m


def calibrate_margin(s_tr: np.ndarray, m_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    lm = np.repeat(np.log(m_tr.astype(np.float64)), m_tr)
    sub = slice(None, None, 8)
    xs, lms, ys = s_tr[sub], lm[sub], y_tr[sub].astype(np.float64)
    return minimize(
        lambda w: np.mean(np.logaddexp(0.0, w[0] * xs + w[1] * lms + w[2]) - ys * (w[0] * xs + w[1] * lms + w[2])),
        [1.0, 0.0, -3.5],
        method="BFGS",
    ).x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="xgb_d6,xgb_lg63,lgb_softce,cb_qsm")
    ap.add_argument("--out", type=Path, default=BASE / "resid_v6_orth")
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--cb-feeds", type=int, default=160000)
    ap.add_argument("--threads", type=int, default=28)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    want = [s.strip() for s in a.models.split(",") if s.strip()]

    feeds_all = np.load(GK / "feeds_292k.npy").astype(np.int64)
    m_full = np.load(NN / "train/m.npy")
    co_full = np.r_[0, np.cumsum(m_full, dtype=np.int64)]
    rows_all = np.concatenate([np.arange(co_full[f], co_full[f + 1], dtype=np.int64) for f in feeds_all])

    s_tr = load_l6m6_prior_292k(feeds_all)
    s_v = load_l6m6_prior_vt("val")
    s_t = load_l6m6_prior_vt("test")

    X_tr, m_tr = build_clean_orth_matrix("train_292k", s_tr, feeds_all, rows_all)
    X_v, m_v = build_clean_orth_matrix("val", s_v)
    X_t, m_t = build_clean_orth_matrix("test", s_t)
    y_tr = np.load(BASE / "train_292k_y.npy").astype(np.float32)
    y_v = np.load(NN / "val/target.npy").astype(np.float32)
    fr_v = np.load(NN / "val/st_ic.npy") == 0
    fr_t = np.load(NN / "test/st_ic.npy") == 0
    _, _, late_v = val_splits(str(NN))
    ts_vf = np.load(NN / "val/timestamp.npy").astype(np.int64)
    day_v = (ts_vf + 10800) // 86400
    dv_u, dv_c = np.unique(day_v, return_counts=True)
    d1, d2 = sorted(dv_u[np.argsort(dv_c)[-2:]])
    d22, d24 = day_v <= d1, day_v >= d2
    ts_tf = np.load(NN / "test/timestamp.npy").astype(np.int64)
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), m_t)
    del rows_all
    malloc_trim()

    w_cal = calibrate_margin(s_tr, m_tr, y_tr)
    bm_tr = (w_cal[0] * s_tr + w_cal[1] * np.repeat(np.log(m_tr.astype(np.float64)), m_tr) + w_cal[2]).astype(np.float32)
    bm_v = (w_cal[0] * s_v + w_cal[1] * np.repeat(np.log(m_v.astype(np.float64)), m_v) + w_cal[2]).astype(np.float32)
    bm_v_c = fc((w_cal[0] * s_v).astype(np.float64), m_v)
    print(f"[R292_v6_ORTH] X_tr={X_tr.shape} ({X_tr.nbytes/1e9:.2f} GB) cal={np.round(w_cal,4)} ({time.time()-t0:.1f}s)", flush=True)

    # Load cached v049 Stage-1 and full v049 (if available) for orthogonal audit!
    cache_dir = Path("runs/plateau_audit/cache")
    s1_49 = np.load(cache_dir / "v049_s1_vo.npy").astype(np.float64) if (cache_dir / "v049_s1_vo.npy").exists() else bm_v_c
    rv0_v = np.load(cache_dir / "rv_v.npy").astype(np.float64) if (cache_dir / "rv_v.npy").exists() else None
    if (cache_dir / "v049_s2_o.npy").exists() and rv0_v is not None:
        v49_full = s1_49 + rv0_v + np.load(cache_dir / "wcp_v.npy").astype(np.float64) + np.load(cache_dir / "v049_s2_o.npy").astype(np.float64)
    else:
        v49_full = None
    nd0 = ndcg_by_group(y_v, bm_v_c, m_v, (None,))["ndcg"]
    q0 = qsm_loss_np(bm_v_c, y_v, m_v, m_v > 0)
    nd_s1 = ndcg_by_group(y_v, s1_49, m_v, (None,))["ndcg"]
    q_s1 = qsm_loss_np(s1_49, y_v, m_v, m_v > 0)
    print(f"  [BASE L6+M6] val={nd0.mean():.5f} Q={q0:.5f} | [v049 S1] val={nd_s1.mean():.5f} Q={q_s1:.5f}", flush=True)

    def report_and_save(tag: str, dv_raw: np.ndarray, dt_raw: np.ndarray):
        dv = frcen(fc(dv_raw.astype(np.float64), m_v), fr_v)
        dt = frcen(fc(dt_raw.astype(np.float64), m_t), fr_t)
        np.save(a.out / f"val_{tag}.npy", dv)
        np.save(a.out / f"test_{tag}.npy", dt)
        nd_lm = ndcg_by_group(y_v, bm_v_c + dv, m_v, (None,))["ndcg"]
        q_lm = qsm_loss_np(bm_v_c + dv, y_v, m_v, m_v > 0)
        nd_s = ndcg_by_group(y_v, s1_49 + dv, m_v, (None,))["ndcg"]
        q_s = qsm_loss_np(s1_49 + dv, y_v, m_v, m_v > 0)
        corr_s1 = float(np.corrcoef(dv, s1_49)[0, 1])
        corr_rv = float(np.corrcoef(dv, rv0_v)[0, 1]) if rv0_v is not None else 0.0
        extra_v49 = ""
        if v49_full is not None:
            nd_49 = ndcg_by_group(y_v, v49_full, m_v, (None,))["ndcg"]
            q_49 = qsm_loss_np(v49_full, y_v, m_v, m_v > 0)
            nd_49p = ndcg_by_group(y_v, v49_full + 0.5 * dv, m_v, (None,))["ndcg"]
            q_49p = qsm_loss_np(v49_full + 0.5 * dv, y_v, m_v, m_v > 0)
            extra_v49 = f" | +0.5*on_v49: dALL={nd_49p.mean()-nd_49.mean():+.5f} d22={nd_49p[d22].mean()-nd_49[d22].mean():+.5f} d24={nd_49p[d24].mean()-nd_49[d24].mean():+.5f} dQ={q_49p-q_49:+.5f}"
        print(
            f"  [{tag:14s}] on_L6M6: dALL={nd_lm.mean()-nd0.mean():+.5f} dQ={q_lm-q0:+.5f} "
            f"| on_S1_49: dALL={nd_s.mean()-nd_s1.mean():+.5f} d22={nd_s[d22].mean()-nd_s1[d22].mean():+.5f} d24={nd_s[d24].mean()-nd_s1[d24].mean():+.5f} dQ={q_s-q_s1:+.5f} "
            f"| corr(s1)={corr_s1:+.3f} corr(rv0)={corr_rv:+.3f} "
            f"| sd v/tp/pr={dv.std():.4f}/{dt[pub_r].std():.4f}/{dt[~pub_r].std():.4f}{extra_v49}",
            flush=True,
        )

    cat_idx = 169
    preds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    if "xgb_d6" in want:
        t1 = time.time()
        print("\n=== [1] R6_XGB_d6 (2 seeds, un-memorized L6+M6 margin, 336 clean cols) ===", flush=True)
        dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, base_margin=bm_tr, max_bin=256)
        dv_m, dt_m = xgb.DMatrix(X_v), xgb.DMatrix(X_t)
        p = dict(
            objective="binary:logistic", tree_method="hist", device=a.device, nthread=a.threads,
            learning_rate=0.03, max_depth=6, min_child_weight=100.0, subsample=0.80,
            colsample_bytree=0.50, reg_lambda=60.0, reg_alpha=5.0, max_bin=256,
        )
        dv_o = np.zeros(len(y_v), dtype=np.float64)
        dt_o = np.zeros(len(X_t), dtype=np.float64)
        for sd in (60101, 60102):
            bst = xgb.train({**p, "seed": sd}, dtr, num_boost_round=950)
            dv_o += bst.predict(dv_m, output_margin=True) / 2.0
            dt_o += bst.predict(dt_m, output_margin=True) / 2.0
            del bst
        report_and_save("R6_XGB_d6", dv_o, dt_o)
        preds["R6_XGB_d6"] = (np.load(a.out / "val_R6_XGB_d6.npy"), np.load(a.out / "test_R6_XGB_d6.npy"))
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dv_m, dt_m
        malloc_trim()

    if "xgb_lg63" in want:
        t1 = time.time()
        print("\n=== [2] R6_XGB_lg63 (2 seeds, lossguide 63-leaf, un-memorized L6+M6 margin) ===", flush=True)
        dtr = xgb.QuantileDMatrix(X_tr, label=y_tr, base_margin=bm_tr, max_bin=256)
        dv_m, dt_m = xgb.DMatrix(X_v), xgb.DMatrix(X_t)
        p = dict(
            objective="binary:logistic", tree_method="hist", grow_policy="lossguide", device=a.device, nthread=a.threads,
            learning_rate=0.025, max_leaves=63, max_depth=10, min_child_weight=140.0, subsample=0.80,
            colsample_bytree=0.45, reg_lambda=80.0, reg_alpha=5.0, max_bin=256,
        )
        dv_o = np.zeros(len(y_v), dtype=np.float64)
        dt_o = np.zeros(len(X_t), dtype=np.float64)
        for sd in (60201, 60202):
            bst = xgb.train({**p, "seed": sd}, dtr, num_boost_round=950)
            dv_o += bst.predict(dv_m, output_margin=True) / 2.0
            dt_o += bst.predict(dt_m, output_margin=True) / 2.0
            del bst
        report_and_save("R6_XGB_lg63", dv_o, dt_o)
        preds["R6_XGB_lg63"] = (np.load(a.out / "val_R6_XGB_lg63.npy"), np.load(a.out / "test_R6_XGB_lg63.npy"))
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dv_m, dt_m
        malloc_trim()

    if "lgb_softce" in want:
        t1 = time.time()
        print("\n=== [3] R6_LGB_SoftCE (Bayes-optimal expected-NDCG y/IDCG(K), 2 seeds, un-memorized L6+M6) ===", flush=True)
        y_soft_tr = soft_target(y_tr.astype(np.int8), m_tr)
        y_soft_v = soft_target(y_v.astype(np.int8), m_v)
        w_sc = calibrate_margin(s_tr, m_tr, y_soft_tr)
        bm_tr_s = (w_sc[0] * s_tr + w_sc[1] * np.repeat(np.log(m_tr.astype(np.float64)), m_tr) + w_sc[2]).astype(np.float32)
        bm_v_s = (w_sc[0] * s_v + w_sc[1] * np.repeat(np.log(m_v.astype(np.float64)), m_v) + w_sc[2]).astype(np.float32)
        dtr = lgb.Dataset(X_tr, label=y_soft_tr, init_score=bm_tr_s, categorical_feature=[cat_idx], free_raw_data=False)
        dva = lgb.Dataset(X_v, label=y_soft_v, init_score=bm_v_s, categorical_feature=[cat_idx], reference=dtr, free_raw_data=False)
        dv_o = np.zeros(len(y_v), dtype=np.float64)
        dt_o = np.zeros(len(X_t), dtype=np.float64)
        for sd in (60301, 60302):
            params = dict(
                objective="cross_entropy", metric="cross_entropy", learning_rate=0.035, num_leaves=79,
                min_data_in_leaf=500, feature_fraction=0.45, bagging_fraction=0.80, bagging_freq=1,
                lambda_l2=60.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1, seed=sd,
            )
            mod = lgb.train(params, dtr, num_boost_round=900, valid_sets=[dva], callbacks=[lgb.log_evaluation(300)])
            dv_o += mod.predict(X_v, raw_score=True, num_threads=a.threads) / 2.0
            dt_o += mod.predict(X_t, raw_score=True, num_threads=a.threads) / 2.0
            del mod
        report_and_save("R6_LGB_SoftCE", dv_o, dt_o)
        preds["R6_LGB_SoftCE"] = (np.load(a.out / "val_R6_LGB_SoftCE.npy"), np.load(a.out / "test_R6_LGB_SoftCE.npy"))
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva, y_soft_tr, y_soft_v
        malloc_trim()

    if "lgb_bce" in want:
        t1 = time.time()
        print("\n=== [4] R6_LGB_BCE (binary log-odds residual, leaves=79, un-memorized L6+M6) ===", flush=True)
        dtr = lgb.Dataset(X_tr, label=y_tr, init_score=bm_tr, categorical_feature=[cat_idx], free_raw_data=False)
        dva = lgb.Dataset(X_v, label=y_v, init_score=bm_v, categorical_feature=[cat_idx], reference=dtr, free_raw_data=False)
        params = dict(
            objective="binary", metric="binary_logloss", learning_rate=0.035, num_leaves=79,
            min_data_in_leaf=500, feature_fraction=0.45, bagging_fraction=0.80, bagging_freq=1,
            lambda_l2=60.0, max_bin=255, num_threads=a.threads, force_col_wise=True, verbose=-1, seed=60401,
        )
        mod = lgb.train(params, dtr, num_boost_round=900, valid_sets=[dva], callbacks=[lgb.log_evaluation(300)])
        dv_o = mod.predict(X_v, raw_score=True, num_threads=a.threads)
        dt_o = mod.predict(X_t, raw_score=True, num_threads=a.threads)
        report_and_save("R6_LGB_BCE", dv_o, dt_o)
        preds["R6_LGB_BCE"] = (np.load(a.out / "val_R6_LGB_BCE.npy"), np.load(a.out / "test_R6_LGB_BCE.npy"))
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del dtr, dva, mod
        malloc_trim()

    if "cb_qsm" in want:
        t1 = time.time()
        print(f"\n=== [5] R6_CB_QSM_d6 (CatBoost QuerySoftMax depth=6, device={a.device}) ===", flush=True)
        n_f = len(m_tr)
        if a.device == "cpu" and a.cb_feeds < n_f:
            rng = np.random.default_rng(60501)
            sel_f = np.sort(rng.choice(n_f, size=a.cb_feeds, replace=False))
            fmask = np.zeros(n_f, dtype=bool)
            fmask[sel_f] = True
            rmask = np.repeat(fmask, m_tr)
            X_cb = X_tr[rmask]
            y_cb = y_tr[rmask]
            bm_cb = bm_tr[rmask]
            gid_cb = np.repeat(np.arange(len(sel_f), dtype=np.int32), m_tr[sel_f])
        else:
            X_cb, y_cb, bm_cb = X_tr, y_tr, bm_tr
            gid_cb = np.repeat(np.arange(n_f, dtype=np.int32), m_tr)
        p_tr = Pool(X_cb, label=y_cb, group_id=gid_cb, baseline=bm_cb)
        gid_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
        gid_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)
        p_v0 = Pool(X_v, group_id=gid_v, baseline=np.zeros(len(X_v), np.float64))
        p_t0 = Pool(X_t, group_id=gid_t, baseline=np.zeros(len(X_t), np.float64))
        dv_o = np.zeros(len(y_v), dtype=np.float64)
        dt_o = np.zeros(len(X_t), dtype=np.float64)
        for sd in (60501, 60502):
            cb = CatBoostRanker(
                loss_function="QuerySoftMax", iterations=1100, learning_rate=0.045, depth=6,
                l2_leaf_reg=50.0, border_count=128, task_type=("GPU" if a.device == "cuda" else "CPU"),
                thread_count=a.threads, random_seed=sd, verbose=300,
            )
            cb.fit(p_tr)
            dv_o += cb.predict(p_v0) / 2.0
            dt_o += cb.predict(p_t0) / 2.0
            del cb
        report_and_save("R6_CB_QSM_d6", dv_o, dt_o)
        preds["R6_CB_QSM_d6"] = (np.load(a.out / "val_R6_CB_QSM_d6.npy"), np.load(a.out / "test_R6_CB_QSM_d6.npy"))
        print(f"  done in {(time.time()-t1)/60:.1f}m", flush=True)
        del p_tr, p_v0, p_t0
        malloc_trim()

    if len(preds) >= 2:
        dv_e = np.mean([v for v, _ in preds.values()], axis=0)
        dt_e = np.mean([t for _, t in preds.values()], axis=0)
        report_and_save("R6_ORTH_ENS", dv_e, dt_e)
    print(f"[R292_v6_ORTH] DONE in {(time.time()-t0)/60:.1f}m -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
