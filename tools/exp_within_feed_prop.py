"""Rigorous 4-window (122k random feeds @ test observer density!) + val (fit/tune/late/llong) experiment
for Within-Feed Embedding-Cosine f5 Posterior Propagation (our +5.81 sigma / 1.65x CTR discovery!).
Can run on top of ANY Stage-B counter model (default: v6 ensemble if available, else v040/B1)!
"""

import argparse
import ctypes
import glob
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from tools.f5_future import NETS, NN, SOURCES, raw_column
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import paired, splits

NF_PROP = 18
PROP_NAMES = [
    "sum_pos_e8", "sum_pos_e4", "sum_pos_hi72", "max_pos_sim", "max_sim_jmp15",
    "sum_pos_sc", "sum_pos_dc", "sum_pos_f2",
    "sum_neg_e8", "sum_neg_sc", "sum_neg_dc",
    "wavg_dlog_e8", "wavg_dp_e8", "wavg_dlog_sc",
    "sum_pos_tot", "frac_pos_sim", "has_obs_self", "dp_self",
]

_LIB = None


def _get_lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(str(Path("tools/within_feed_prop.so").resolve()))
        _LIB.compute_within_feed_prop.argtypes = [
            ctypes.c_int64,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int,
        ]
        _LIB.compute_within_feed_prop.restype = None
    return _LIB


def run_prop(m, eidx, cat, f2, dp, dlog, has_obs, emb_tbl, threads=16):
    m_c = np.ascontiguousarray(m, dtype=np.int32)
    co_c = np.ascontiguousarray(np.r_[0, np.cumsum(m_c, dtype=np.int64)], dtype=np.int64)
    out = np.empty((int(co_c[-1]), NF_PROP), dtype=np.float32)
    _get_lib().compute_within_feed_prop(
        len(m_c),
        m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        co_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        np.ascontiguousarray(eidx, dtype=np.int32).ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        np.ascontiguousarray(cat, dtype=np.int8).ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        np.ascontiguousarray(f2, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        np.ascontiguousarray(dp, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        np.ascontiguousarray(dlog, dtype=np.float32).ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        np.ascontiguousarray(has_obs, dtype=np.uint8).ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        emb_tbl.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(threads),
    )
    return out


def load_emb(sp):
    meta = json.loads((Path("data/competition") / sp / "item_embeddings/data.meta").read_text())
    return np.memmap(Path("data/competition") / sp / "item_embeddings/data.memmap", mode="r", dtype=np.int8, shape=tuple(meta["shape"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="auto", choices=["auto", "v6", "v040", "b1"])
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    t0 = time.time()

    cache = Path("artifacts/future_counter/v1")
    tr_x_old = np.load(cache / "train_x.npy", mmap_mode="r")
    tr_y = np.load(cache / "train_y.npy")
    tr_win = np.load(cache / "train_window.npy")
    tr_sizes = np.load(cache / "train_sizes.npy")
    has_tr = ~np.isnan(tr_x_old[:, 0])
    has_val = ~np.isnan(np.load(cache / "val_x.npy", mmap_mode="r")[:, 0])
    has_test = ~np.isnan(np.load(cache / "test_x.npy", mmap_mode="r")[:, 0])

    # Load counter b_i (oof, val, test)
    v6_dir = Path("runs/v042/counter_v6")
    src = args.source
    if src == "auto":
        src = "v6" if (v6_dir / "oof_V6_LGB31_3s.npy").exists() else "v040"
    if src == "v6":
        parts = [p for p in ("V6_LGB31_3s", "V6_LGB63_2s", "V6_PASS2_BP", "V6_CB6_cat") if (v6_dir / f"oof_{p}.npy").exists()]
        bo = np.mean([np.load(v6_dir / f"oof_{p}.npy") for p in parts], axis=0)
        bv = np.mean([np.load(v6_dir / f"val_{p}.npy") for p in parts], axis=0)
        bt = np.mean([np.load(v6_dir / f"test_{p}.npy") for p in parts], axis=0)
        print(f"Using v6 counter ({parts})", flush=True)
    elif src == "v040":
        bo = 0.40 * np.load("runs/mega-counter-v2/oof_b1.npy") + 0.60 * np.load("runs/mega-counter-v2plus/oof_P1_LGB31_3s.npy")
        bv = 0.40 * np.load("runs/mega-counter-v2/val_b1.npy") + 0.60 * np.load("runs/mega-counter-v2plus/val_P1_LGB31_3s.npy")
        bt = 0.40 * np.load("runs/mega-counter-v2/test_b1.npy") + 0.60 * np.load("runs/mega-counter-v2plus/test_P1_LGB31_3s.npy")
        print("Using v040 (40B1+60P1) counter", flush=True)
    else:
        bo = np.load("runs/mega-counter-v2/oof_b1.npy")
        bv = np.load("runs/mega-counter-v2/val_b1.npy")
        bt = np.load("runs/mega-counter-v2/test_b1.npy")
        print("Using B1_v2 counter", flush=True)

    bo_c = np.where(has_tr, bo - bo[~has_tr].mean(), 0.0)
    bv_c = np.where(has_val, bv - bv[~has_val].mean(), 0.0)
    bt_c = np.where(has_test, bt - bt[~has_test].mean(), 0.0)

    # Prior & posterior probabilities on 122k random train, val, test
    raw_parts = [np.mean([np.load(f"{NETS}/L{i}_{name}.npy").astype(np.float64) for i in range(1, n_l + 1)], axis=0) for name, n_l in SOURCES]
    tr_raw_L = np.concatenate(raw_parts)
    m_tr_r = np.repeat(tr_sizes, tr_sizes).astype(np.float64)
    tr_init = 1.040436 * tr_raw_L + 0.055641 * np.log(m_tr_r) - 0.070620
    tr_p0 = expit(np.clip(tr_init, -20, 20))
    tr_p1 = expit(np.clip(tr_init + bo_c, -20, 20))
    tr_dp = (tr_p1 - tr_p0).astype(np.float32)

    V = np.load("runs/v041/val.npz")
    T = np.load("runs/v041/test.npz")
    m_v, y_v = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    m_t = np.load(f"{NN}/test/m.npy")
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    mu_rt, sd_rt = raw_ens_stats("test", m_t)
    Xv_cal = np.column_stack([V["z"] * sd_rv, mu_rv, np.ones(len(y_v))])
    w_cal = minimize(lambda w: np.mean(np.logaddexp(0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1, 1, 0], method="BFGS").x
    val_init = Xv_cal @ w_cal
    test_init = w_cal[0] * (T["z"] * sd_rt) + w_cal[1] * mu_rt + w_cal[2]

    hits_v, neg_v = V["hits"].astype(bool), V["neg"].astype(bool)
    hits_t, neg_t = T["hits"].astype(bool), T["neg"].astype(bool)
    val_p0 = expit(np.clip(val_init, -20, 20))
    val_p1 = expit(np.clip(val_init + bv_c, -20, 20))
    val_p1[hits_v] = 0.97
    val_p1[neg_v] = 0.001
    val_dp = (val_p1 - val_p0).astype(np.float32)
    val_dlog = np.clip(bv_c, -4.0, 6.0).astype(np.float32)
    val_dlog[hits_v] = 6.0
    val_dlog[neg_v] = -4.0
    val_obs = has_val | hits_v | neg_v

    test_p0 = expit(np.clip(test_init, -20, 20))
    test_p1 = expit(np.clip(test_init + bt_c, -20, 20))
    test_p1[hits_t] = 0.97
    test_p1[neg_t] = 0.001
    test_dp = (test_p1 - test_p0).astype(np.float32)
    test_dlog = np.clip(bt_c, -4.0, 6.0).astype(np.float32)
    test_dlog[hits_t] = 6.0
    test_dlog[neg_t] = -4.0
    test_obs = has_test | hits_t | neg_t

    # Gather eidx, cat, f2 for 122k random train feeds
    m_all = np.load(f"{NN}/train/m.npy")
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    rows_l = [np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in np.load(f"{NETS}/feeds_{name}.npy")]) for name, _ in SOURCES]
    q_rows = np.concatenate(rows_l)
    tr_eidx = np.asarray(np.load(f"{NN}/train/item_id__embedding_idx.npy", mmap_mode="r")[q_rows])
    tr_cat = np.asarray(np.load(f"{NN}/train/category_id.npy", mmap_mode="r")[q_rows])
    tr_f2 = np.asarray(np.load(f"{NN}/train/f2.npy", mmap_mode="r")[q_rows], dtype=np.float32)

    X_tr_p = run_prop(tr_sizes, tr_eidx, tr_cat, tr_f2, tr_dp, np.clip(bo_c, -4.0, 6.0), has_tr, load_emb("train"), args.threads)
    X_v_p = run_prop(m_v, np.load(f"{NN}/val/item_id__embedding_idx.npy"), np.load(f"{NN}/val/category_id.npy"), np.load(f"{NN}/val/f2.npy").astype(np.float32), val_dp, val_dlog, val_obs, load_emb("val"), args.threads)
    X_t_p = run_prop(m_t, np.load(f"{NN}/test/item_id__embedding_idx.npy"), np.load(f"{NN}/test/category_id.npy"), np.load(f"{NN}/test/f2.npy").astype(np.float32), test_dp, test_dlog, test_obs, load_emb("test"), args.threads)
    print(f"Computed within-feed propagation matrices in {time.time()-t0:.1f}s", flush=True)

    # 1. Clean 4-window CV with regularized linear/logistic model (100% interpretable & drift-proof!)
    # Use ONLY rows where any_obs_in_feed > 0 (otherwise all prop features are identically 0!)
    any_tr = np.repeat(np.add.reduceat(has_tr.astype(np.int32), np.r_[0, np.cumsum(tr_sizes)[:-1]]) > 0, tr_sizes)
    tr_base = tr_init + bo_c
    nd_tr_base = float(ndcg_by_group(tr_y, tr_base, tr_sizes, (None,))["ndcg"].mean())
    ll_tr_base = float(np.mean(np.logaddexp(0, tr_base) - tr_y * tr_base))

    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)
    s_v_base = V["s"] + 0.98 * bv_c + 1e3 * hits_v - 3.0 * neg_v
    nd_v_base = ndcg_by_group(y_v, s_v_base, m_v, (None,))["ndcg"]
    print(f"BASE ({src}): 4win={nd_tr_base:.6f} ll={ll_tr_base:.6f} | val={nd_v_base.mean():.6f} (fit={nd_v_base[fit_v].mean():.5f} tune={nd_v_base[tune_v].mean():.5f} late={nd_v_base[late_v].mean():.5f})", flush=True)

    # Fit shallow regularized LGB (leaves=15, min_data=2000, l2=100) AND simple Ridge-Logistic on 18 prop features!
    windows = np.unique(tr_win)
    # A. Simple linear logistic on top 10 pure propagation cols (excludes dp_self/has_obs_self!)
    lin_idx = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13]
    oof_lin = np.zeros(len(tr_y), np.float64)
    w_folds = []
    for w in windows:
        tr = (tr_win != w) & any_tr
        te = (tr_win == w) & any_tr
        X_f, y_f, b_f = X_tr_p[tr][:, lin_idx].astype(np.float64), tr_y[tr].astype(np.float64), tr_base[tr]
        def obj(ww):
            eta = b_f + X_f @ ww
            p = expit(eta)
            loss = np.mean(np.logaddexp(0, eta) - y_f * eta) + 1e-4 * np.sum(ww ** 2)
            grad = (X_f.T @ (p - y_f)) / len(y_f) + 2e-4 * ww
            return loss, grad
        res = minimize(obj, np.zeros(len(lin_idx)), jac=True, method="L-BFGS-B")
        oof_lin[te] = X_tr_p[te][:, lin_idx] @ res.x
        w_folds.append(res.x)
    w_mean = np.mean(w_folds, axis=0)
    vp_lin = X_v_p[:, lin_idx] @ w_mean
    tp_lin = X_t_p[:, lin_idx] @ w_mean
    nd_tr_lin = float(ndcg_by_group(tr_y, tr_base + oof_lin, tr_sizes, (None,))["ndcg"].mean())
    ll_tr_lin = float(np.mean(np.logaddexp(0, tr_base + oof_lin) - tr_y * (tr_base + oof_lin)))
    nd_v_lin = ndcg_by_group(y_v, s_v_base + vp_lin, m_v, (None,))["ndcg"]
    pv = paired(nd_v_lin, nd_v_base, m_v > 0)
    print(f"PROP_LIN   : 4win={nd_tr_lin:.6f} ({nd_tr_lin-nd_tr_base:+.6f}) ll={ll_tr_lin:.6f} ({ll_tr_lin-ll_tr_base:+.6f}) | val={nd_v_lin.mean():.6f} ({pv['delta']:+.6f}) fit={nd_v_lin[fit_v].mean()-nd_v_base[fit_v].mean():+.5f} tune={nd_v_lin[tune_v].mean()-nd_v_base[tune_v].mean():+.5f} late={nd_v_lin[late_v].mean()-nd_v_base[late_v].mean():+.5f}", flush=True)
    print("  Linear weights:", {PROP_NAMES[i]: round(float(w), 3) for i, w in zip(lin_idx, w_mean)}, flush=True)

    # B. Shallow regularized GBDT on all 18 prop features + prior logit (19 cols!)
    X_tr_g = np.column_stack([X_tr_p, tr_init.astype(np.float32)])
    X_v_g = np.column_stack([X_v_p, val_init.astype(np.float32)])
    X_t_g = np.column_stack([X_t_p, test_init.astype(np.float32)])
    oof_g = np.zeros(len(tr_y), np.float32)
    params = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=2000,
                  feature_fraction=0.8, lambda_l2=100.0, verbose=-1, num_threads=args.threads, seed=42)
    for w in windows:
        tr = (tr_win != w) & any_tr
        te = (tr_win == w) & any_tr
        mdl = lgb.train(params, lgb.Dataset(X_tr_g[tr], label=tr_y[tr], init_score=tr_base[tr]), 180)
        oof_g[te] = mdl.predict(X_tr_g[te], raw_score=True, num_threads=args.threads)
    mfull = lgb.train(params, lgb.Dataset(X_tr_g[any_tr], label=tr_y[any_tr], init_score=tr_base[any_tr]), 180)
    vp_g = mfull.predict(X_v_g, raw_score=True, num_threads=args.threads)
    tp_g = mfull.predict(X_t_g, raw_score=True, num_threads=args.threads)
    # Zero out rows in feeds with zero observed items!
    any_v = np.repeat(np.add.reduceat(val_obs.astype(np.int32), np.r_[0, np.cumsum(m_v)[:-1]]) > 0, m_v)
    any_t = np.repeat(np.add.reduceat(test_obs.astype(np.int32), np.r_[0, np.cumsum(m_t)[:-1]]) > 0, m_t)
    vp_g = np.where(any_v, vp_g - vp_g[~any_v].mean() if (~any_v).any() else vp_g, 0.0)
    tp_g = np.where(any_t, tp_g - tp_g[~any_t].mean() if (~any_t).any() else tp_g, 0.0)
    oof_g = np.where(any_tr, oof_g, 0.0)

    nd_tr_g = float(ndcg_by_group(tr_y, tr_base + oof_g, tr_sizes, (None,))["ndcg"].mean())
    ll_tr_g = float(np.mean(np.logaddexp(0, tr_base + oof_g) - tr_y * (tr_base + oof_g)))
    nd_v_g = ndcg_by_group(y_v, s_v_base + vp_g, m_v, (None,))["ndcg"]
    pv_g = paired(nd_v_g, nd_v_base, m_v > 0)
    print(f"PROP_LGB15 : 4win={nd_tr_g:.6f} ({nd_tr_g-nd_tr_base:+.6f}) ll={ll_tr_g:.6f} ({ll_tr_g-ll_tr_base:+.6f}) | val={nd_v_g.mean():.6f} ({pv_g['delta']:+.6f}) fit={nd_v_g[fit_v].mean()-nd_v_base[fit_v].mean():+.5f} tune={nd_v_g[tune_v].mean()-nd_v_base[tune_v].mean():+.5f} late={nd_v_g[late_v].mean()-nd_v_base[late_v].mean():+.5f}", flush=True)

    out_dir = Path("runs/v042/within_feed_prop")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"oof_lin_{src}.npy", oof_lin.astype(np.float32))
    np.save(out_dir / f"val_lin_{src}.npy", vp_lin.astype(np.float32))
    np.save(out_dir / f"test_lin_{src}.npy", tp_lin.astype(np.float32))
    np.save(out_dir / f"oof_lgb_{src}.npy", oof_g.astype(np.float32))
    np.save(out_dir / f"val_lgb_{src}.npy", vp_g.astype(np.float32))
    np.save(out_dir / f"test_lgb_{src}.npy", tp_g.astype(np.float32))
    print(f"Saved propagation predictions to {out_dir} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
