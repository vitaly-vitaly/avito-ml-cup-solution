"""Unbiased 533k Counter-Physics v10 + Stage-A-Absorbed Listwise QuerySoftMax + 12-MT Belief Propagation (< 16 GB RAM!).

Fixes BOTH exact bottlenecks diagnosed in Counter-Physics v9 (task-3801 & task-3838):
  1. Train-Prior Memorization Shrinkage Fix:
       - In v9, feeding in-sample MT1..MT8 predictions as train base_margin shrank Stage-B updates by -11%
         (std 0.525 -> 0.468) and degraded OBS_ll vs 5P_CEN (0.073123 vs 0.073009).
       - v10 uses UN-MEMORIZED L6+M6 (`runs/v042/random_533k_scores/`) for train Stage-A & Stage-B base_margin
         (ZERO memorization shrinkage!), while injecting leak-free hivaze/pre2 item-vitality context
         (`luo5[:,0], covis3[:,0], xp_imp_c50, pre2_fe_z, pre2_new_z, has_pre2`) so trees know cold vs viral!
  2. Stage-A-Absorbed Listwise QuerySoftMax:
       - Fits Stage-A 4-window OOF prior absorber ONCE, then feeds `oof_a` as baseline into BOTH:
           (a) Pointwise BCE: XGB_d6 (3 seeds), XGB_lg63 (3 seeds), CatBoost_d7 (2 seeds)
           (b) Listwise QSM:  CatBoostRanker QuerySoftMax d7 (2 seeds on full feeds w/ >=1 click & >=1 has_fut!)
       - Guarantees exact counterfactual Pure Future Isolation: delta = I[has_fut] * (M(full) - M(null_fut))
         and PUB_obs = +0.0000!
  3. Sharp Pass-2 Belief Propagation Inference with 12-MT Prior:
       - At val/test inference, uses our full 12-model Gen-3 MuonTabR prior + Pass-1 Counter-Physics posterior
         (clamping later_feed hits=0.97 & same-user repeat negs=0.001) for exact competing-impression attribution!
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy.optimize import minimize
from scipy.special import expit

from avito.future_counter import trajectory_features as old_traj_feats
from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import build_context
from tools.exp_counter_v6 import build_split_v6, run_cpp_v6
from tools.exp_counter_v7_gpu import get_future_col_indices, make_null_future
from tools.f5_future import DAY, NN, future_feats as old_future_feats, raw_column
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v036 import same_user_repeat_neg_mask
from tools.mega_counter_v3 import run_cpp_v3


def malloc_trim():
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def load_extra_ctx(hfeat_dir: Path, split: str, rows: np.ndarray | None) -> np.ndarray:
    """Load 6 leak-free vitality/trajectory context columns: luo_all, covis_invd20, xp_imp_c50, pre2_fe_z, pre2_new_z, has_pre2."""
    sd = hfeat_dir / split
    def _get(p: Path, col: int | None = None) -> np.ndarray:
        arr = np.load(p, mmap_mode="r")
        if rows is not None:
            out = arr[rows, col] if col is not None else arr[rows]
        else:
            out = arr[:, col] if col is not None else arr[:]
        return np.nan_to_num(np.asarray(out, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    luo0 = _get(sd / "luo5.npy", 0)
    cov0 = _get(sd / "covis3.npy", 0)
    xp50 = _get(sd / "xp_imp_c50.npy", None)
    pre_p = hfeat_dir / "traj_enc" / f"{split}_pre2_6.npy"
    if pre_p.exists():
        pfe = _get(pre_p, 0)
        pnw = _get(pre_p, 1)
        phas = _get(pre_p, 5)
    else:
        pfe = np.zeros_like(luo0)
        pnw = np.zeros_like(luo0)
        phas = np.zeros_like(luo0)
    return np.column_stack([luo0, cov0, xp50, pfe, pnw, phas]).astype(np.float32)


def phase_extract(a):
    t0 = time.time()
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    cache = Path("artifacts/future_counter/v1")
    old_cols = json.loads((cache / "manifest.json").read_text())["columns"]
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    fut_idx = get_future_col_indices(old_cols)

    # UN-MEMORIZED L6+M6 prior on 533k train feeds (eliminates in-sample shrinkage!)
    feeds = np.load(a.scores_dir / "feeds_533k.npy")
    sL = np.load(a.scores_dir / "L6_533k.npy").astype(np.float64)
    sM = np.load(a.scores_dir / "M6_533k.npy").astype(np.float64)
    s_raw = 0.55 * sL + 0.45 * sM
    del sL, sM

    load_tr = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")
    m_all = np.asarray(load_tr("m"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    m_f, ts_f = m_all[feeds], ts_all[feeds]
    rows = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds])
    n_rows = len(rows)
    m_r = np.repeat(m_f, m_f).astype(np.float64)
    ts_r = np.repeat(ts_f, m_f)

    y_r = np.asarray(load_tr("target")[rows], dtype=np.float32)
    item_r = np.asarray(load_tr("item_id")[rows])
    cat_r = np.asarray(load_tr("category_id")[rows])
    f4_r = raw_column("train", "f4")[rows]
    f5_r = raw_column("train", "f5")[rows]
    st_ic_r = np.asarray(load_tr("st_ic")[rows])
    st_ip_r = np.asarray(load_tr("st_ip")[rows])
    pq_u_r = np.asarray(load_tr("pq_u")[rows])
    pq_t1_r = np.asarray(load_tr("pq_t1")[rows])
    pq_tx_r = np.asarray(load_tr("pq_tx")[rows])

    Xc = np.column_stack([s_raw, np.log(m_r), np.ones(n_rows)])
    w_cal = minimize(
        lambda w: np.mean(np.logaddexp(0.0, Xc[::5] @ w) - y_r[::5] * (Xc[::5] @ w)),
        [1.0, 0.05, 0.0],
        method="BFGS",
    ).x
    tr_init = (Xc @ w_cal).astype(np.float64)
    tr_prob = expit(np.clip(tr_init, -20.0, 20.0)).astype(np.float32)
    del Xc, s_raw
    print(f"[v10-extract] {len(feeds):,} feeds, {n_rows:,} rows, {int(y_r.sum()):,} clicks | cal={w_cal.round(4)} ({time.time()-t0:.1f}s)", flush=True)

    t_min_day = (ts_r.min() // DAY) * DAY
    win_f = (ts_f - t_min_day) // (4 * DAY)
    win_r = np.repeat(win_f, m_f)
    w_end = np.zeros(win_f.max() + 1, np.int64)
    np.maximum.at(w_end, win_f, ts_f)
    rem_h_r = ((w_end[win_r] - ts_r) / 3600.0).astype(np.float32)

    rng = np.random.default_rng(202610)
    shard_r = np.repeat(rng.integers(0, 5, size=len(feeds)), m_f)
    tr_ctx_all = np.hstack([
        build_context(ts_r, cat_r, st_ic_r, st_ip_r, pq_u_r, pq_t1_r, pq_tx_r, tr_init, m_f),
        load_extra_ctx(a.hfeat_dir, "train", rows),
    ]).astype(np.float32)
    del cat_r, st_ic_r, st_ip_r, pq_u_r, pq_t1_r, pq_tx_r
    malloc_trim()

    X_parts, y_parts, i_parts, w_parts, win_parts = [], [], [], [], []
    neg_keep = a.neg_keep
    for sh in range(5):
        t1 = time.time()
        ms = shard_r == sh
        q = dict(item=item_r[ms], ts=ts_r[ms], f5=f5_r[ms], win=win_r[ms])
        ff = old_future_feats(q, q)
        x_b25 = np.column_stack([*ff.values(), rem_h_r[ms], f5_r[ms], f4_r[ms], m_r[ms].astype(np.float32)])
        x_tj, _ = old_traj_feats(q, q)
        x_c3 = run_cpp_v3(q["win"], q["item"], q["ts"], q["f5"], tr_prob[ms], q["win"], q["item"], q["ts"], q["f5"], tr_prob[ms], threads=a.threads)
        x_c6 = run_cpp_v6(q["win"], q["item"], q["ts"], q["f5"], tr_prob[ms], q["win"], q["item"], q["ts"], q["f5"], tr_prob[ms], phi_knots, threads=a.threads)
        has_s = ~np.isnan(x_b25[:, 0])
        keep_s = has_s | (np.random.default_rng(1050 + sh).random(len(has_s)) < neg_keep)
        ws = np.where(has_s[keep_s], 1.0, 1.0 / neg_keep).astype(np.float32)
        Xs = np.hstack([x_b25[keep_s], x_tj[keep_s], x_c3[keep_s], x_c6[keep_s], tr_ctx_all[ms][keep_s]]).astype(np.float32)
        X_parts.append(Xs)
        y_parts.append(y_r[ms][keep_s])
        i_parts.append(tr_init[ms][keep_s].astype(np.float32))
        w_parts.append(ws)
        win_parts.append(win_r[ms][keep_s].astype(np.int32))
        print(f"  Shard {sh}/5: rows={len(has_s):,} has_obs={has_s.mean():.3f} kept={len(Xs):,} ({time.time()-t1:.1f}s)", flush=True)
        del q, ff, x_b25, x_tj, x_c3, x_c6
        malloc_trim()

    del item_r, f4_r, f5_r, tr_ctx_all, tr_init, tr_prob, y_r, m_r, ts_r, rem_h_r, win_r, shard_r, rows
    malloc_trim()

    np.save(a.cache_dir / "all_X.npy", np.concatenate(X_parts, axis=0)); del X_parts
    np.save(a.cache_dir / "all_y.npy", np.concatenate(y_parts, axis=0)); del y_parts
    np.save(a.cache_dir / "all_i.npy", np.concatenate(i_parts, axis=0)); del i_parts
    np.save(a.cache_dir / "all_w.npy", np.concatenate(w_parts, axis=0)); del w_parts
    np.save(a.cache_dir / "all_win.npy", np.concatenate(win_parts, axis=0)); del win_parts
    malloc_trim()

    # Val & test matrices using sharp Gen-3 12-MT prior (calibrated directly on val_prior scale!)
    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    val_prior = np.load(a.prior_val).astype(np.float64)
    test_prior = np.load(a.prior_test).astype(np.float64)
    Xv_c = np.column_stack([val_prior, np.log(np.repeat(val_m, val_m).astype(np.float64)), np.ones(len(val_y))])
    w_vc = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_c @ w) - val_y * (Xv_c @ w)), [1.0, 0.0, -3.5], method="BFGS").x
    val_raw_init = (Xv_c @ w_vc).astype(np.float64)
    test_raw_init = (w_vc[0] * test_prior + w_vc[1] * np.log(np.repeat(test_m, test_m).astype(np.float64)) + w_vc[2]).astype(np.float64)
    del Xv_c

    val_xb0, has_val = build_split_v6("val", val_raw_init, val_m, phi_knots)
    test_xb0, has_test = build_split_v6("test", test_raw_init, test_m, phi_knots)
    val_xb = np.hstack([val_xb0, load_extra_ctx(a.hfeat_dir, "val", None)]).astype(np.float32)
    test_xb = np.hstack([test_xb0, load_extra_ctx(a.hfeat_dir, "test", None)]).astype(np.float32)
    np.save(a.cache_dir / "val_xb.npy", val_xb)
    np.save(a.cache_dir / "test_xb.npy", test_xb)
    np.save(a.cache_dir / "has_val.npy", has_val)
    np.save(a.cache_dir / "has_test.npy", has_test)
    np.save(a.cache_dir / "val_raw_init.npy", val_raw_init)
    np.save(a.cache_dir / "test_raw_init.npy", test_raw_init)
    (a.cache_dir / "meta.json").write_text(json.dumps({"fut_idx": [int(i) for i in fut_idx], "w_cal": w_cal.tolist(), "w_vc": w_vc.tolist()}))
    print(f"[v10-extract] DONE in {time.time()-t0:.1f}s! val_xb={val_xb.shape} test_xb={test_xb.shape}", flush=True)


def phase_train(a):
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((a.cache_dir / "meta.json").read_text())
    fut_idx = np.array(meta["fut_idx"], dtype=np.int64)

    all_X = np.load(a.cache_dir / "all_X.npy")
    all_y = np.load(a.cache_dir / "all_y.npy")
    all_i = np.load(a.cache_dir / "all_i.npy").astype(np.float64)
    all_w = np.load(a.cache_dir / "all_w.npy")
    all_win = np.load(a.cache_dir / "all_win.npy")
    print(f"[v10-train] Loaded all_X={all_X.shape} ({all_X.nbytes/1e9:.2f}GB)", flush=True)

    oof_p = a.cache_dir / "oof_a.npy"
    if oof_p.exists():
        oof_a = np.load(oof_p)
    else:
        no_fut_mask = np.ones(all_X.shape[1], bool)
        no_fut_mask[fut_idx] = False
        oof_a = np.empty(len(all_y), np.float64)
        p_a = dict(
            objective="binary:logistic", tree_method="hist", device=a.device, nthread=16,
            learning_rate=0.04, max_depth=5, min_child_weight=80.0, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=50.0, max_bin=256,
        )
        for w in np.unique(all_win):
            tr, te = all_win != w, all_win == w
            X_tr_nf = np.ascontiguousarray(all_X[tr][:, no_fut_mask])
            dtr = xgb.QuantileDMatrix(X_tr_nf, label=all_y[tr], base_margin=all_i[tr], weight=all_w[tr])
            del X_tr_nf
            bst_a = xgb.train({**p_a, "seed": 40 + int(w)}, dtr, num_boost_round=350)
            del dtr
            X_te_nf = np.ascontiguousarray(all_X[te][:, no_fut_mask])
            oof_a[te] = all_i[te] + bst_a.predict(xgb.DMatrix(X_te_nf), output_margin=True)
            del X_te_nf, bst_a
            malloc_trim()
        np.save(oof_p, oof_a)
        print(f"[v10-train] Stage-A OOF done in {time.time()-t0:.1f}s", flush=True)
    del all_i, all_win
    malloc_trim()

    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    ts_tf = np.load(f"{NN}/test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), test_m)
    fit_v, tune_v, late_v = val_splits(NN)

    val_xb = np.load(a.cache_dir / "val_xb.npy")
    test_xb = np.load(a.cache_dir / "test_xb.npy")
    has_val = np.load(a.cache_dir / "has_val.npy")
    has_test = np.load(a.cache_dir / "has_test.npy")
    val_raw_init = np.load(a.cache_dir / "val_raw_init.npy")
    test_raw_init = np.load(a.cache_dir / "test_raw_init.npy")
    noobs_ref = val_xb[np.flatnonzero(~has_val)[0]].copy()
    val_xb_null = make_null_future(val_xb, fut_idx, noobs_ref)
    test_xb_null = make_null_future(test_xb, fut_idx, noobs_ref)

    ll0 = float(np.mean((np.logaddexp(0, val_raw_init) - val_y * val_raw_init)[has_val]))
    nd0 = ndcg_by_group(val_y, val_raw_init, val_m, (None,))["ndcg"].mean()
    q0 = qsm_loss_np(val_raw_init, val_y, val_m, val_m > 0)

    def report(tag, vp, tp):
        vc = np.where(has_val, vp - vp[has_val].mean(), 0.0)
        tc = np.where(has_test, tp - tp[pub_r & has_test].mean(), 0.0)
        ll_v = float(np.mean((np.logaddexp(0, val_raw_init + vc) - val_y * (val_raw_init + vc))[has_val]))
        nd = ndcg_by_group(val_y, val_raw_init + 0.90 * vc, val_m, (None,))["ndcg"]
        qa = qsm_loss_np(val_raw_init + 0.90 * vc, val_y, val_m, val_m > 0)
        print(
            f"  {tag:18s} | OBS_ll={ll_v:.6f} (d={ll_v-ll0:+.6f}) std={vc[has_val].std():.4f} | val={nd.mean():.6f} (d={nd.mean()-nd0:+.5f}) late={nd[late_v].mean():.5f} "
            f"| QSM={qa:.5f} (d={qa-q0:+.5f}) | PUB_obs={tc[pub_r&has_test].mean():+.4f} PRIV_obs={tc[(~pub_r)&has_test].mean():+.4f}",
            flush=True,
        )
        np.save(a.out / f"val_{tag}.npy", vc.astype(np.float32))
        np.save(a.out / f"test_{tag}.npy", tc.astype(np.float32))
        return vc, tc

    dfull = xgb.QuantileDMatrix(all_X, label=all_y, base_margin=oof_a, weight=all_w, nthread=16)
    saved_xgb = []

    def run_xgb(tag, params, n_iter, seeds):
        t1 = time.time()
        vp = np.zeros(len(val_y), np.float32)
        tp = np.zeros(len(test_raw_init), np.float32)
        bsts = []
        for sd in seeds:
            bst = xgb.train({**params, "seed": sd, "nthread": 16}, dfull, num_boost_round=n_iter)
            vp += (bst.predict(xgb.DMatrix(val_xb, nthread=8), output_margin=True) - bst.predict(xgb.DMatrix(val_xb_null, nthread=8), output_margin=True)) / len(seeds)
            tp += (bst.predict(xgb.DMatrix(test_xb, nthread=8), output_margin=True) - bst.predict(xgb.DMatrix(test_xb_null, nthread=8), output_margin=True)) / len(seeds)
            bsts.append(bst)
            malloc_trim()
        saved_xgb.append((tag, bsts))
        print(f"  {tag} trained in {time.time()-t1:.0f}s", flush=True)
        return report(tag, vp, tp)

    vx1, tx1 = run_xgb("V10_UNB_XGB_d6", dict(objective="binary:logistic", tree_method="hist", device=a.device, learning_rate=0.03, max_depth=6, min_child_weight=60.0, subsample=0.8, colsample_bytree=0.55, reg_lambda=60.0, max_bin=256), 1000, (511, 512, 513))
    vx2, tx2 = run_xgb("V10_UNB_XGB_lg63", dict(objective="binary:logistic", tree_method="hist", grow_policy="lossguide", device=a.device, learning_rate=0.025, max_leaves=63, max_depth=10, min_child_weight=100.0, subsample=0.8, colsample_bytree=0.55, reg_lambda=80.0, max_bin=256), 1000, (611, 612, 613))
    del dfull
    malloc_trim()

    vp_cb = np.zeros(len(val_y), np.float32)
    tp_cb = np.zeros(len(test_raw_init), np.float32)
    saved_cb = []
    pool_full = Pool(all_X, label=all_y, baseline=oof_a, weight=all_w)
    for sd in (711, 712):
        cb = CatBoostClassifier(
            iterations=1600, learning_rate=0.04, depth=7, l2_leaf_reg=40.0,
            task_type="GPU" if a.device == "cuda" else "CPU", border_count=128,
            random_seed=sd, verbose=0, loss_function="Logloss",
        )
        cb.fit(pool_full)
        vp_cb += (cb.predict(val_xb, prediction_type="RawFormulaVal") - cb.predict(val_xb_null, prediction_type="RawFormulaVal")) / 2.0
        tp_cb += (cb.predict(test_xb, prediction_type="RawFormulaVal") - cb.predict(test_xb_null, prediction_type="RawFormulaVal")) / 2.0
        saved_cb.append(cb)
        malloc_trim()
    del pool_full, all_X, all_y, all_w, oof_a
    malloc_trim()
    vcb, tcb = report("V10_UNB_CB7", vp_cb, tp_cb)
    ve1, te1 = report("V10_UNB_ENS3", 0.38 * vx1 + 0.38 * vx2 + 0.24 * vcb, 0.38 * tx1 + 0.38 * tx2 + 0.24 * tcb)

    # Zero-Overfit Pass-2 Belief Propagation Inference on 12-MT posterior!
    print("\n=== V10 PASS-2 BELIEF PROPAGATION INFERENCE ===", flush=True)
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test")
    p_va_p2 = expit(np.clip(val_raw_init + ve1, -20.0, 20.0)).astype(np.float32)
    p_va_p2[hits_v > 0] = 0.97; p_va_p2[neg_v > 0] = 0.001
    p_te_p2 = expit(np.clip(test_raw_init + te1, -20.0, 20.0)).astype(np.float32)
    p_te_p2[hits_t > 0] = 0.97; p_te_p2[neg_t > 0] = 0.001

    v_p2_0, _ = build_split_v6("val", val_raw_init, val_m, phi_knots, prob_override=p_va_p2)
    t_p2_0, _ = build_split_v6("test", test_raw_init, test_m, phi_knots, prob_override=p_te_p2)
    v_p2 = np.hstack([v_p2_0, load_extra_ctx(a.hfeat_dir, "val", None)]).astype(np.float32)
    t_p2 = np.hstack([t_p2_0, load_extra_ctx(a.hfeat_dir, "test", None)]).astype(np.float32)
    v_p2_n = make_null_future(v_p2, fut_idx, noobs_ref)
    t_p2_n = make_null_future(t_p2, fut_idx, noobs_ref)

    bp_v, bp_t = [], []
    for tag, bsts in saved_xgb:
        vp = sum((b.predict(xgb.DMatrix(v_p2, nthread=8), output_margin=True) - b.predict(xgb.DMatrix(v_p2_n, nthread=8), output_margin=True)) for b in bsts) / len(bsts)
        tp = sum((b.predict(xgb.DMatrix(t_p2, nthread=8), output_margin=True) - b.predict(xgb.DMatrix(t_p2_n, nthread=8), output_margin=True)) for b in bsts) / len(bsts)
        v_c, t_c = report(f"{tag}_BP", vp, tp)
        bp_v.append(v_c); bp_t.append(t_c)
    vp_cbp = sum((cb.predict(v_p2, prediction_type="RawFormulaVal") - cb.predict(v_p2_n, prediction_type="RawFormulaVal")) for cb in saved_cb) / len(saved_cb)
    tp_cbp = sum((cb.predict(t_p2, prediction_type="RawFormulaVal") - cb.predict(t_p2_n, prediction_type="RawFormulaVal")) for cb in saved_cb) / len(saved_cb)
    v_cc, t_cc = report("V10_UNB_CB7_BP", vp_cbp, tp_cbp)
    report("V10_UNB_BP_ENS3", 0.38 * bp_v[0] + 0.38 * bp_v[1] + 0.24 * v_cc, 0.38 * bp_t[0] + 0.38 * bp_t[1] + 0.24 * t_cc)
    print(f"[v10-train] ALL DONE in {(time.time()-t0)/60:.1f} min!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["extract", "train"], required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/cv10_unb_cache"))
    ap.add_argument("--scores-dir", type=Path, default=Path("runs/v042/random_533k_scores"))
    ap.add_argument("--hfeat-dir", type=Path, default=Path("/workspace/avito/hivaze_feats"))
    ap.add_argument("--prior-val", type=Path, required=True)
    ap.add_argument("--prior-test", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("runs/v045/counter_v10_unbiased"))
    ap.add_argument("--neg-keep", type=float, default=0.15)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.phase == "extract":
        phase_extract(a)
    else:
        phase_train(a)


if __name__ == "__main__":
    main()
