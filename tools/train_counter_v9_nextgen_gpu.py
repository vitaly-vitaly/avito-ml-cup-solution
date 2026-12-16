"""Counter-Physics v9 on ALL 533,841 RANDOMIZED TRAIN FEEDS using our Upgraded Next-Gen Stage-1 Prior!
Why this directly amplifies Public LB (2.5x Public LB multiplier on Counter-Physics!):
  - Counter-Physics v8 used 6L+6M (val 0.39626) for BOTH:
      (a) competing-feed probability attribution (tr_prob -> kern_ev_up_attr in C++ physics v6!), AND
      (b) Stage-A OOF prior absorber & residual base_margin!
  - Replacing 6L+6M with our 6-Model Next-Gen Stage-1 Ensemble (+0.003+ NDCG, much sharper probabilities!)
    strictly sharpens competing-feed click attribution (when item i appears in feed A and feed B before an f5 jump,
    a sharper Stage-1 prior attributes the jump far more accurately to whichever user actually clicked!)
    AND provides a genuinely distinct residual base_margin!
  - Strictly preserves Exact Pure Future Isolation: b_pure(x) = M(x) - M(x_fut = noobs_ref) -> PUB_obs ~ 0.0000!
"""

import argparse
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
from tools.mega_counter_v3 import run_cpp_v3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feeds-533k", type=Path, default=Path("runs/v042/random_533k_scores/feeds_533k.npy"))
    ap.add_argument("--prior-533k", type=Path, required=True, help="Flat float32/64 Next-Gen Stage-1 logits on feeds_533k")
    ap.add_argument("--prior-val", type=Path, required=True, help="Next-Gen Stage-1 logits on val")
    ap.add_argument("--prior-test", type=Path, required=True, help="Next-Gen Stage-1 logits on test")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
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
    assert len(s_raw) == n_rows, f"prior_533k len {len(s_raw)} != {n_rows}"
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

    # Calibrate Next-Gen prior cleanly on 533k feeds (3 params: a*s_raw + b*log(m) + c)
    Xc = np.column_stack([s_raw, np.log(m_r), np.ones(n_rows)])
    sub_cal = np.arange(0, n_rows, 5)
    w_cal = minimize(
        lambda w: np.mean(np.logaddexp(0.0, Xc[sub_cal] @ w) - y_r[sub_cal] * (Xc[sub_cal] @ w)),
        [1.0, 0.0, 0.0], method="BFGS",
    ).x
    tr_init = (Xc @ w_cal).astype(np.float64)
    tr_prob = expit(np.clip(tr_init, -20.0, 20.0)).astype(np.float32)
    print(f"533k Next-Gen Counter v9: {len(feeds):,} feeds, {n_rows:,} rows, {int(y_r.sum()):,} clicks | cal={w_cal.round(4)} ({time.time()-t0:.1f}s)", flush=True)

    # 5 disjoint test-density shards (~7,600 feeds/day each) x 4-day windows (different seed from v8 for extra shard diversity!)
    t_min_day = (ts_r.min() // DAY) * DAY
    win_f = (ts_f - t_min_day) // (4 * DAY)
    win_r = np.repeat(win_f, m_f)
    w_end = np.zeros(win_f.max() + 1, np.int64)
    np.maximum.at(w_end, win_f, ts_f)
    rem_h_r = ((w_end[win_r] - ts_r) / 3600.0).astype(np.float32)

    rng = np.random.default_rng(4044)
    shard_r = np.repeat(rng.integers(0, 5, size=len(feeds)), m_f)

    X_parts, y_parts, i_parts, w_parts, win_parts, has_parts = [], [], [], [], [], []
    tr_ctx_all = build_context(ts_r, cat_r, st_ic_r, st_ip_r, pq_u_r, pq_t1_r, pq_tx_r, tr_init, m_f)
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
        keep_s = has_s | (np.random.default_rng(900 + sh).random(len(has_s)) < 0.15)
        ws = np.where(has_s[keep_s], 1.0, 1.0 / 0.15).astype(np.float32)
        Xs = np.hstack([x_b25[keep_s], x_tj[keep_s], x_c3[keep_s], x_c6[keep_s], tr_ctx_all[ms][keep_s]]).astype(np.float32)
        X_parts.append(Xs); y_parts.append(y_r[ms][keep_s]); i_parts.append(tr_init[ms][keep_s])
        w_parts.append(ws); win_parts.append(win_r[ms][keep_s]); has_parts.append(has_s[keep_s])
        print(f"  Shard {sh}/5: rows={len(has_s):,} has_obs={has_s.mean():.3f} kept={len(Xs):,} ({time.time()-t1:.1f}s)", flush=True)

    all_X = np.concatenate(X_parts, axis=0)
    all_y = np.concatenate(y_parts, axis=0)
    all_i = np.concatenate(i_parts, axis=0)
    all_w = np.concatenate(w_parts, axis=0)
    all_win = np.concatenate(win_parts, axis=0)
    all_has = np.concatenate(has_parts, axis=0)
    del X_parts, y_parts, i_parts, w_parts, win_parts, has_parts, tr_ctx_all
    del feeds, s_raw, m_all, ts_all, co_all, m_f, ts_f, rows, m_r, ts_r
    del y_r, item_r, cat_r, f4_r, f5_r, st_ic_r, st_ip_r, pq_u_r, pq_t1_r, pq_tx_r
    del Xc, tr_init, tr_prob, win_f, win_r, rem_h_r, shard_r
    import gc
    gc.collect()

    # Build val & test matrices using the EXACT SAME Next-Gen Stage-1 calibrated prior!
    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    ts_tf = np.load(f"{NN}/test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), test_m)
    fit_v, tune_v, late_v = val_splits(NN)

    val_raw_init = w_cal[0] * val_prior + w_cal[1] * np.log(np.repeat(val_m, val_m).astype(np.float64)) + w_cal[2]
    test_raw_init = w_cal[0] * test_prior + w_cal[1] * np.log(np.repeat(test_m, test_m).astype(np.float64)) + w_cal[2]
    val_xb, has_val = build_split_v6("val", val_raw_init, val_m, phi_knots)
    test_xb, has_test = build_split_v6("test", test_raw_init, test_m, phi_knots)
    noobs_ref = val_xb[np.flatnonzero(~has_val)[0]].copy()
    val_xb_null = make_null_future(val_xb, fut_idx, noobs_ref)
    test_xb_null = make_null_future(test_xb, fut_idx, noobs_ref)

    # Stage-A OOF prior absorber (4 windows)
    no_fut_mask = np.ones(all_X.shape[1], bool)
    no_fut_mask[fut_idx] = False
    oof_a = np.empty(len(all_y), np.float64)
    p_a = dict(objective="binary:logistic", tree_method="hist", device=a.device, learning_rate=0.04,
               max_depth=5, min_child_weight=80.0, subsample=0.8, colsample_bytree=0.8, reg_lambda=50.0, max_bin=256)
    for w in np.unique(all_win):
        tr, te = all_win != w, all_win == w
        dtr = xgb.QuantileDMatrix(all_X[tr][:, no_fut_mask], label=all_y[tr], base_margin=all_i[tr], weight=all_w[tr])
        bst_a = xgb.train({**p_a, "seed": 40 + int(w)}, dtr, num_boost_round=350)
        oof_a[te] = all_i[te] + bst_a.predict(xgb.DMatrix(all_X[te][:, no_fut_mask]), output_margin=True)
        del dtr
    print(f"Stage-A GPU OOF done in {time.time()-t0:.1f}s", flush=True)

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

    dfull = xgb.QuantileDMatrix(all_X, label=all_y, base_margin=oof_a, weight=all_w)

    def run_xgb(tag, params, n_iter, seeds):
        t1 = time.time()
        vp = np.zeros(len(val_y), np.float32); tp = np.zeros(len(test_raw_init), np.float32)
        for sd in seeds:
            bst = xgb.train({**params, "seed": sd}, dfull, num_boost_round=n_iter)
            vp += (bst.predict(xgb.DMatrix(val_xb), output_margin=True) - bst.predict(xgb.DMatrix(val_xb_null), output_margin=True)) / len(seeds)
            tp += (bst.predict(xgb.DMatrix(test_xb), output_margin=True) - bst.predict(xgb.DMatrix(test_xb_null), output_margin=True)) / len(seeds)
            del bst
        print(f"  {tag} trained in {time.time()-t1:.0f}s", flush=True)
        report(tag, vp, tp)
        return vp, tp

    vx1, tx1 = run_xgb("V9_NG_XGB_d6", dict(objective="binary:logistic", tree_method="hist", device=a.device, learning_rate=0.03, max_depth=6, min_child_weight=60.0, subsample=0.8, colsample_bytree=0.55, reg_lambda=60.0, max_bin=256), 950, (501, 502, 503))
    vx2, tx2 = run_xgb("V9_NG_XGB_lg63", dict(objective="binary:logistic", tree_method="hist", grow_policy="lossguide", device=a.device, learning_rate=0.025, max_leaves=63, max_depth=10, min_child_weight=100.0, subsample=0.8, colsample_bytree=0.55, reg_lambda=80.0, max_bin=256), 950, (601, 602, 603))
    del dfull
    gc.collect()

    t1 = time.time()
    vp_cb = np.zeros(len(val_y), np.float32); tp_cb = np.zeros(len(test_raw_init), np.float32)
    pool_full = Pool(all_X, label=all_y, baseline=oof_a, weight=all_w)
    for sd in (701, 702):
        cb = CatBoostClassifier(iterations=1600, learning_rate=0.04, depth=7, l2_leaf_reg=40.0,
                                task_type="GPU" if a.device == "cuda" else "CPU", border_count=128,
                                random_seed=sd, verbose=0, loss_function="Logloss")
        cb.fit(pool_full)
        vp_cb += (cb.predict(val_xb, prediction_type="RawFormulaVal") - cb.predict(val_xb_null, prediction_type="RawFormulaVal")) / 2.0
        tp_cb += (cb.predict(test_xb, prediction_type="RawFormulaVal") - cb.predict(test_xb_null, prediction_type="RawFormulaVal")) / 2.0
    print(f"  V9_NG_CB7 trained in {time.time()-t1:.0f}s", flush=True)
    report("V9_NG_CB7", vp_cb, tp_cb)
    report("V9_NG_ENS3", 0.35 * vx1 + 0.35 * vx2 + 0.30 * vp_cb, 0.35 * tx1 + 0.35 * tx2 + 0.30 * tp_cb)
    print(f"Counter-Physics v9 (Next-Gen 533k) COMPLETE in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
