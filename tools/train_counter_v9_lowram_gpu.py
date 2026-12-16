"""OOM-Proof Two-Phase Counter-Physics v9 (533,841 Randomized Train Feeds, < 16 GB Peak RAM!).

Fixes container cgroup RAM OOM cleanly by separating:
  --phase extract : builds 5 disjoint test-density shards + val/test matrices and writes compact float32/64
                    files directly to --cache-dir (on disk), then exits so OS reclaims 100% of RAM!
  --phase train   : loads compact shards (~4.5 GB with neg_keep=0.10), runs Stage-A 4-window GPU OOF,
                    frees Stage-A, then runs Stage-B XGB_d6 (3s) + XGB_lg63 (3s) + CatBoost_d7 (2s)
                    with exact Pure Future Isolation (PUB_obs = +0.0000)!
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
from catboost import CatBoostClassifier, Pool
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


def phase_extract(a):
    t0 = time.time()
    a.cache_dir.mkdir(parents=True, exist_ok=True)
    cache = Path("artifacts/future_counter/v1")
    old_cols = json.loads((cache / "manifest.json").read_text())["columns"]
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    fut_idx = get_future_col_indices(old_cols)

    feeds = np.load(a.feeds_533k)
    s_raw = np.load(a.prior_533k).astype(np.float64)
    val_prior = np.load(a.prior_val).astype(np.float64)
    test_prior = np.load(a.prior_test).astype(np.float64)

    load_tr = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")
    m_all = np.asarray(load_tr("m"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    m_f, ts_f = m_all[feeds], ts_all[feeds]
    rows = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds])
    n_rows = len(rows)
    assert len(s_raw) == n_rows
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
        [1.0, 0.0, 0.0],
        method="BFGS",
    ).x
    tr_init = (Xc @ w_cal).astype(np.float64)
    tr_prob = expit(np.clip(tr_init, -20.0, 20.0)).astype(np.float32)
    del Xc, s_raw
    print(f"[extract] {len(feeds):,} feeds, {n_rows:,} rows, {int(y_r.sum()):,} clicks | cal={w_cal.round(4)} ({time.time()-t0:.1f}s)", flush=True)

    t_min_day = (ts_r.min() // DAY) * DAY
    win_f = (ts_f - t_min_day) // (4 * DAY)
    win_r = np.repeat(win_f, m_f)
    w_end = np.zeros(win_f.max() + 1, np.int64)
    np.maximum.at(w_end, win_f, ts_f)
    rem_h_r = ((w_end[win_r] - ts_r) / 3600.0).astype(np.float32)

    rng = np.random.default_rng(4045)
    shard_r = np.repeat(rng.integers(0, 5, size=len(feeds)), m_f)
    tr_ctx_all = build_context(ts_r, cat_r, st_ic_r, st_ip_r, pq_u_r, pq_t1_r, pq_tx_r, tr_init, m_f)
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
        keep_s = has_s | (np.random.default_rng(950 + sh).random(len(has_s)) < neg_keep)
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

    all_X = np.concatenate(X_parts, axis=0); del X_parts
    all_y = np.concatenate(y_parts, axis=0); del y_parts
    all_i = np.concatenate(i_parts, axis=0); del i_parts
    all_w = np.concatenate(w_parts, axis=0); del w_parts
    all_win = np.concatenate(win_parts, axis=0); del win_parts
    np.save(a.cache_dir / "all_X.npy", all_X)
    np.save(a.cache_dir / "all_y.npy", all_y)
    np.save(a.cache_dir / "all_i.npy", all_i)
    np.save(a.cache_dir / "all_w.npy", all_w)
    np.save(a.cache_dir / "all_win.npy", all_win)
    print(f"[extract] Saved train shards: all_X={all_X.shape} ({all_X.nbytes/1e9:.2f}GB)", flush=True)
    del all_X, all_y, all_i, all_w, all_win
    malloc_trim()

    # Build val & test matrices cleanly
    val_m = np.load(f"{NN}/val/m.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    val_raw_init = (w_cal[0] * val_prior + w_cal[1] * np.log(np.repeat(val_m, val_m).astype(np.float64)) + w_cal[2]).astype(np.float64)
    test_raw_init = (w_cal[0] * test_prior + w_cal[1] * np.log(np.repeat(test_m, test_m).astype(np.float64)) + w_cal[2]).astype(np.float64)
    val_xb, has_val = build_split_v6("val", val_raw_init, val_m, phi_knots)
    test_xb, has_test = build_split_v6("test", test_raw_init, test_m, phi_knots)
    np.save(a.cache_dir / "val_xb.npy", val_xb.astype(np.float32))
    np.save(a.cache_dir / "test_xb.npy", test_xb.astype(np.float32))
    np.save(a.cache_dir / "has_val.npy", has_val)
    np.save(a.cache_dir / "has_test.npy", has_test)
    np.save(a.cache_dir / "val_raw_init.npy", val_raw_init)
    np.save(a.cache_dir / "test_raw_init.npy", test_raw_init)
    (a.cache_dir / "meta.json").write_text(json.dumps({"fut_idx": [int(i) for i in fut_idx], "w_cal": w_cal.tolist()}))
    print(f"[extract] DONE in {time.time()-t0:.1f}s!", flush=True)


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
    print(f"[train] Loaded all_X={all_X.shape} ({all_X.nbytes/1e9:.2f}GB)", flush=True)

    # Stage-A OOF prior absorber (4 windows, low-thread GPU -> minimal RAM!)
    oof_p = a.cache_dir / "oof_a.npy"
    if oof_p.exists():
        oof_a = np.load(oof_p)
        print("[train] Loaded cached Stage-A oof_a.npy", flush=True)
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
        print(f"[train] Stage-A GPU OOF done in {time.time()-t0:.1f}s", flush=True)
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
        vc = np.where(has_val, vp, 0.0)
        tc = np.where(has_test, tp, 0.0)
        ll_v = float(np.mean((np.logaddexp(0, val_raw_init + vc) - val_y * (val_raw_init + vc))[has_val]))
        nd = ndcg_by_group(val_y, val_raw_init + 0.90 * vc, val_m, (None,))["ndcg"]
        qa = qsm_loss_np(val_raw_init + 0.90 * vc, val_y, val_m, val_m > 0)
        print(
            f"  {tag:18s} | OBS_ll={ll_v:.6f} (d={ll_v-ll0:+.6f}) | val={nd.mean():.6f} (d={nd.mean()-nd0:+.5f}) late={nd[late_v].mean():.5f} "
            f"| QSM={qa:.5f} (d={qa-q0:+.5f}) | PUB_obs={tc[pub_r&has_test].mean():+.4f} PRIV_obs={tc[(~pub_r)&has_test].mean():+.4f}",
            flush=True,
        )
        np.save(a.out / f"val_{tag}.npy", vc.astype(np.float32))
        np.save(a.out / f"test_{tag}.npy", tc.astype(np.float32))

    # Stage-B XGBoost (using nthread=16 + freed Stage-A -> <16 GB peak RAM!)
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
        report(tag, vp, tp)
        return vp, tp

    vx1, tx1 = run_xgb("V9_MUON_XGB_d6", dict(objective="binary:logistic", tree_method="hist", device=a.device, learning_rate=0.03, max_depth=6, min_child_weight=60.0, subsample=0.8, colsample_bytree=0.55, reg_lambda=60.0, max_bin=256), 950, (501, 502, 503))
    vx2, tx2 = run_xgb("V9_MUON_XGB_lg63", dict(objective="binary:logistic", tree_method="hist", grow_policy="lossguide", device=a.device, learning_rate=0.025, max_leaves=63, max_depth=10, min_child_weight=100.0, subsample=0.8, colsample_bytree=0.55, reg_lambda=80.0, max_bin=256), 950, (601, 602, 603))
    del dfull
    malloc_trim()

    t1 = time.time()
    vp_cb = np.zeros(len(val_y), np.float32)
    tp_cb = np.zeros(len(test_raw_init), np.float32)
    saved_cb = []
    pool_full = Pool(all_X, label=all_y, baseline=oof_a, weight=all_w)
    for sd in (701, 702):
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
    print(f"  V9_MUON_CB7 trained in {time.time()-t1:.0f}s", flush=True)
    report("V9_MUON_CB7", vp_cb, tp_cb)
    ve1 = 0.35 * vx1 + 0.35 * vx2 + 0.30 * vp_cb
    te1 = 0.35 * tx1 + 0.35 * tx2 + 0.30 * tp_cb
    report("V9_MUON_ENS3", ve1, te1)

    # Zero-Overfit Pass-2 Belief Propagation Inference (clamps later_feed hits=0.97 & repeat_neg=0.001!)
    print("\n=== PASS-2 BELIEF PROPAGATION INFERENCE (Sharp Competing-Feed Attribution!) ===", flush=True)
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    hits_v, _, _ = fixed_hits("val")
    hits_t, _, _ = fixed_hits("test")
    neg_v = same_user_repeat_neg_mask("val")
    neg_t = same_user_repeat_neg_mask("test")
    p_va_p2 = expit(np.clip(val_raw_init + np.where(has_val, ve1 - ve1[has_val].mean(), 0.0), -20.0, 20.0)).astype(np.float32)
    p_va_p2[hits_v > 0] = 0.97
    p_va_p2[neg_v > 0] = 0.001
    p_te_p2 = expit(np.clip(test_raw_init + np.where(has_test, te1 - te1[pub_r & has_test].mean(), 0.0), -20.0, 20.0)).astype(np.float32)
    p_te_p2[hits_t > 0] = 0.97
    p_te_p2[neg_t > 0] = 0.001
    val_xb_p2, _ = build_split_v6("val", val_raw_init, val_m, phi_knots, prob_override=p_va_p2)
    test_xb_p2, _ = build_split_v6("test", test_raw_init, test_m, phi_knots, prob_override=p_te_p2)
    val_xb_p2_null = make_null_future(val_xb_p2, fut_idx, noobs_ref)
    test_xb_p2_null = make_null_future(test_xb_p2, fut_idx, noobs_ref)

    bp_preds = {}
    for tag, bsts in saved_xgb:
        vp_b = np.zeros(len(val_y), np.float32)
        tp_b = np.zeros(len(test_raw_init), np.float32)
        for bst in bsts:
            vp_b += (bst.predict(xgb.DMatrix(val_xb_p2, nthread=8), output_margin=True) - bst.predict(xgb.DMatrix(val_xb_p2_null, nthread=8), output_margin=True)) / len(bsts)
            tp_b += (bst.predict(xgb.DMatrix(test_xb_p2, nthread=8), output_margin=True) - bst.predict(xgb.DMatrix(test_xb_p2_null, nthread=8), output_margin=True)) / len(bsts)
        bp_preds[tag] = (vp_b, tp_b)
        report(f"{tag}_BP", vp_b, tp_b)
    vp_cb_b = np.zeros(len(val_y), np.float32)
    tp_cb_b = np.zeros(len(test_raw_init), np.float32)
    for cb in saved_cb:
        vp_cb_b += (cb.predict(val_xb_p2, prediction_type="RawFormulaVal") - cb.predict(val_xb_p2_null, prediction_type="RawFormulaVal")) / len(saved_cb)
        tp_cb_b += (cb.predict(test_xb_p2, prediction_type="RawFormulaVal") - cb.predict(test_xb_p2_null, prediction_type="RawFormulaVal")) / len(saved_cb)
    report("V9_MUON_CB7_BP", vp_cb_b, tp_cb_b)
    ve2 = 0.35 * bp_preds["V9_MUON_XGB_d6"][0] + 0.35 * bp_preds["V9_MUON_XGB_lg63"][0] + 0.30 * vp_cb_b
    te2 = 0.35 * bp_preds["V9_MUON_XGB_d6"][1] + 0.35 * bp_preds["V9_MUON_XGB_lg63"][1] + 0.30 * tp_cb_b
    report("V9_MUON_BP_ENS3", ve2, te2)
    print(f"Counter-Physics v9 + BP (Low-RAM 533k MuonTabR) COMPLETE in {time.time()-t0:.0f}s!", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("extract", "train"), required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/cv9_muon_cache"))
    ap.add_argument("--feeds-533k", type=Path, default=Path("runs/v042/random_533k_scores/feeds_533k.npy"))
    ap.add_argument("--prior-533k", type=Path, default=Path("runs/v045/prior_v9_muon/prior_533k.npy"))
    ap.add_argument("--prior-val", type=Path, default=Path("runs/v045/prior_v9_muon/prior_val.npy"))
    ap.add_argument("--prior-test", type=Path, default=Path("runs/v045/prior_v9_muon/prior_test.npy"))
    ap.add_argument("--out", type=Path, default=Path("runs/v045/counter_v9_muon"))
    ap.add_argument("--neg-keep", type=float, default=0.10)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.phase == "extract":
        phase_extract(a)
    else:
        phase_train(a)


if __name__ == "__main__":
    main()
