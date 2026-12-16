"""Fast CatBoost (B3_CB6_fast) + PyTorch Residual MLP (B4_MLP) finisher for Mega Counter-Physics v2.

Reuses the exact same 136-feature 5x adv>0.5 augmented Stage-B setup as mega_counter_engine.py,
using Bernoulli subsample=0.6 & 600 iterations for CatBoost (3x faster) + 6-epoch PyTorch MLP.
Produces oof_b3/val_b3/test_b3 and oof_b4/val_b4/test_b4 in runs/mega-counter-v2/.
"""

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostClassifier, Pool

from avito.future_counter import trajectory_features as old_traj_feats
from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import CTX_NAMES, build_context
from tools.f5_future import DAY, NETS, NN, OBSERVER_SHARE, SOURCES, fit_init, future_feats as old_future_feats, raw_column
from tools.mega_counter_engine import CPP_NAMES, N_CPP, build_split_matrix, fit_predict_mlp, run_cpp_v2, subsample_for_stageb
from tools.score_global_choices import get_base, splits


def main():
    t0 = time.time()
    out_dir = Path("runs/mega-counter-v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = Path("artifacts/future_counter/v1")
    meta = json.loads((cache / "manifest.json").read_text())
    old_cols = meta["columns"]

    tr_x_old = np.load(cache / "train_x.npy", mmap_mode="r")
    tr_y = np.load(cache / "train_y.npy")
    tr_init = np.load(cache / "train_init.npy")
    tr_win = np.load(cache / "train_window.npy")
    tr_sizes = np.load(cache / "train_sizes.npy")
    tr_fwin = np.load(cache / "train_feed_window.npy")

    val_z = np.load(cache / "val_z.npy")
    test_z = np.load(cache / "test_z.npy")
    val_hits = np.load(cache / "val_hits.npy")
    val_m = np.load(f"{NN}/val/m.npy")
    val_y = np.load(f"{NN}/val/target.npy")
    _, tune_v, late_v = splits()
    v026, _ = get_base("val")
    v026_nd = ndcg_by_group(val_y, v026 + 1e3 * val_hits, val_m, (None,))["ndcg"]
    v023_nd = ndcg_by_group(val_y, val_z + 1e3 * val_hits, val_m, (None,))["ndcg"]
    tau_val, c_val = fit_init(val_z, np.repeat(val_m, val_m).astype(np.float64), val_y.astype(np.float64))

    val_xb, has_val = build_split_matrix("val", val_z, tau_val, c_val)
    test_xb, has_test = build_split_matrix("test", test_z, tau_val, c_val)

    load_tr = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")
    m_all = np.asarray(load_tr("m"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    item_all = load_tr("item_id")
    cat_all = load_tr("category_id")
    st_ic_all, st_ip_all = load_tr("st_ic"), load_tr("st_ip")
    pq_u_all, pq_t1_all, pq_tx_all = load_tr("pq_u"), load_tr("pq_t1"), load_tr("pq_tx")
    f5_all = raw_column("train", "f5")

    rng = np.random.default_rng(0)
    rows_list, ts_list, obs_list = [], [], []
    for name, _ in SOURCES:
        feeds = np.load(f"{NETS}/feeds_{name}.npy")
        rows = np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in feeds])
        m = m_all[feeds]
        rows_list.append(rows)
        ts_list.append(np.repeat(ts_all[feeds], m))
        obs_list.append(np.repeat(rng.random(len(feeds)) < OBSERVER_SHARE[name], m))
    q_rows = np.concatenate(rows_list)
    q_ts = np.concatenate(ts_list)
    q_obs = np.concatenate(obs_list)
    q_item = np.asarray(item_all[q_rows])
    q_f5 = f5_all[q_rows]
    t_min_day = (q_ts.min() // DAY) * DAY
    q_win = (q_ts - t_min_day) // (4 * DAY)

    tr_cpp0 = run_cpp_v2(q_win, q_item, q_ts, q_f5, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], threads=24)
    tr_ctx = build_context(
        q_ts, np.asarray(cat_all[q_rows]),
        np.asarray(st_ic_all[q_rows]), np.asarray(st_ip_all[q_rows]),
        np.asarray(pq_u_all[q_rows]), np.asarray(pq_t1_all[q_rows]), np.asarray(pq_tx_all[q_rows]),
        tr_init, tr_sizes,
    )
    tr_xb0 = np.hstack([tr_x_old, tr_cpp0, tr_ctx]).astype(np.float32)
    has_tr0 = ~np.isnan(tr_x_old[:, 0])

    # Stage A OOF
    no_future_old = [old_cols.index(c) for c in ("rem_h", "f5", "f4", "m", "past_delta", "past_hours", "past_rate")]
    no_future_cpp = [CPP_NAMES.index(c) for c in ("n_obs_past", "n_pos_steps_past", "n_neg_steps_past", "past1_d", "past1_dt", "past2_d", "past2_dt", "past_span_h", "is_f5_zero", "is_f5_cold", "is_f5_cap")]
    tr_xa = np.hstack([tr_x_old[:, no_future_old], tr_cpp0[:, no_future_cpp], tr_ctx])
    cat_idx_a = len(no_future_old) + len(no_future_cpp) + CTX_NAMES.index("category_id")
    params_a = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500,
                    feature_fraction=0.85, lambda_l2=30.0, verbose=-1, num_threads=24, force_col_wise=True, seed=1)
    windows = np.unique(tr_fwin)
    oof_a = np.empty(len(tr_y), np.float64)
    for w in windows:
        tr, te = tr_win != w, tr_win == w
        m_a = lgb.train(params_a, lgb.Dataset(tr_xa[tr], label=tr_y[tr], init_score=tr_init[tr], categorical_feature=[cat_idx_a]), 240)
        oof_a[te] = tr_init[te] + m_a.predict(tr_xa[te], raw_score=True, num_threads=24)
    del tr_xa

    # Build 3x augmented pools (Pool 0 + 2 adv>0.5 pools -> ~13M subsampled rows, 2x faster!)
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    perm_adv = np.random.default_rng(2026).permutation(np.flatnonzero(adv > 0.5))
    pool_data = []
    X0s, y0s, i0s, w0s = subsample_for_stageb(tr_xb0, tr_y, oof_a, has_tr0, noobs_keep=0.20, seed=10)
    keep0 = has_tr0 | (np.random.default_rng(10).random(len(tr_y)) < 0.20)
    pool_data.append((X0s, y0s, i0s, w0s, tr_win[keep0]))

    q_dict = dict(item=q_item, ts=q_ts, f5=q_f5, win=q_win)
    for k in range(1, 3):
        o_feeds = np.sort(perm_adv[(k - 1) * 100_000 : k * 100_000])
        o_rows = np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in o_feeds])
        o_m = m_all[o_feeds]
        o_ts = np.repeat(ts_all[o_feeds], o_m)
        o_item = np.asarray(item_all[o_rows])
        o_f5 = f5_all[o_rows]
        o_win = (o_ts - t_min_day) // (4 * DAY)
        ok = (o_win >= 0) & (o_win <= q_win.max())
        o_ts, o_item, o_f5, o_win = o_ts[ok], o_item[ok], o_f5[ok], o_win[ok]
        o_dict = dict(item=o_item, ts=o_ts, f5=o_f5, win=o_win)
        ff = old_future_feats(q_dict, o_dict)
        x_b25 = np.column_stack([*ff.values(), tr_x_old[:, 21], tr_x_old[:, 22], tr_x_old[:, 23], tr_x_old[:, 24]])
        x_tj, _ = old_traj_feats(q_dict, o_dict)
        x_cp = run_cpp_v2(q_win, q_item, q_ts, q_f5, o_win, o_item, o_ts, o_f5, threads=24)
        has_k = ~np.isnan(x_b25[:, 0])
        keep_k = has_k | (np.random.default_rng(10 + k).random(len(tr_y)) < 0.20)
        wk = np.where(has_k[keep_k], 1.0, 5.0).astype(np.float32)
        Xk = np.hstack([x_b25[keep_k], x_tj[keep_k], x_cp[keep_k], tr_ctx[keep_k]]).astype(np.float32)
        pool_data.append((Xk, tr_y[keep_k], oof_a[keep_k], wk, tr_win[keep_k]))

    all_X = np.concatenate([p[0] for p in pool_data], axis=0)
    all_y = np.concatenate([p[1] for p in pool_data], axis=0)
    all_i = np.concatenate([p[2] for p in pool_data], axis=0)
    all_w = np.concatenate([p[3] for p in pool_data], axis=0)
    all_win = np.concatenate([p[4] for p in pool_data], axis=0)
    del pool_data
    print(f"3x augmented Stage-B train set: {all_X.shape} in {time.time()-t0:.1f}s", flush=True)

    base_tr_nd = ndcg_by_group(tr_y, tr_init, tr_sizes, (None,))["ndcg"]

    def report(tag, oof, val_p):
        oof_c = np.where(has_tr0, oof, oof[~has_tr0].mean())
        val_c = np.where(has_val, val_p, val_p[~has_val].mean())
        for a in (0.85, 1.0):
            nd_tr = ndcg_by_group(tr_y, tr_init + a * oof_c, tr_sizes, (None,))["ndcg"]
            nd_va = ndcg_by_group(val_y, tau_val * val_z + a * val_c + 1e3 * val_hits, val_m, (None,))["ndcg"]
            print(f"  {tag:24s} a={a:.2f} | 4win={nd_tr.mean():.6f} (d={nd_tr.mean()-base_tr_nd.mean():+.6f}) | val={nd_va.mean():.6f} (vs26 {nd_va.mean()-v026_nd.mean():+.6f}) | tune={nd_va[tune_v].mean()-v026_nd[tune_v].mean():+.6f} | late_vs23={nd_va[late_v].mean()-v023_nd[late_v].mean():+.6f}", flush=True)

    # B3: Fast CatBoost depth=6 (600 iters, Bernoulli subsample=0.6 -> ~3.5 min/fold!)
    oof_b3 = np.zeros(len(tr_y), np.float32)
    for w in windows:
        t1 = time.time()
        tr, te = all_win != w, tr_win == w
        cb = CatBoostClassifier(
            iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=30.0,
            bootstrap_type="Bernoulli", subsample=0.6, rsm=0.7,
            border_count=128, thread_count=24, random_seed=300 + int(w), verbose=0, loss_function="Logloss",
        )
        cb.fit(Pool(all_X[tr], label=all_y[tr], baseline=all_i[tr], weight=all_w[tr]))
        oof_b3[te] = cb.predict(tr_xb0[te], prediction_type="RawFormulaVal")
        print(f"  B3_CB6 fold {int(w)} done in {time.time()-t1:.0f}s", flush=True)
    cb_full = CatBoostClassifier(
        iterations=600, learning_rate=0.05, depth=6, l2_leaf_reg=30.0,
        bootstrap_type="Bernoulli", subsample=0.6, rsm=0.7,
        border_count=128, thread_count=24, random_seed=399, verbose=0, loss_function="Logloss",
    )
    cb_full.fit(Pool(all_X, label=all_y, baseline=all_i, weight=all_w))
    val_b3 = cb_full.predict(val_xb, prediction_type="RawFormulaVal")
    test_b3 = cb_full.predict(test_xb, prediction_type="RawFormulaVal")
    report("B3_CB6_fast [const]", oof_b3, val_b3)
    np.save(out_dir / "oof_b3.npy", oof_b3)
    np.save(out_dir / "val_b3.npy", val_b3)
    np.save(out_dir / "test_b3.npy", test_b3)

    # B4: PyTorch Residual MLP (fast 6 epochs!)
    oof_b4 = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr, te = all_win != w, tr_win == w
        [p_te] = fit_predict_mlp(all_X[tr], all_y[tr], all_i[tr], all_w[tr], [tr_xb0[te]], seed=400 + int(w), epochs=6)
        oof_b4[te] = p_te
    val_b4, test_b4 = fit_predict_mlp(all_X, all_y, all_i, all_w, [val_xb, test_xb], seed=499, epochs=6)
    report("B4_MLP [const]", oof_b4, val_b4)
    np.save(out_dir / "oof_b4.npy", oof_b4)
    np.save(out_dir / "val_b4.npy", val_b4)
    np.save(out_dir / "test_b4.npy", test_b4)

    # Blend all 4 Stage-B models!
    oof_b1, val_b1 = np.load(out_dir / "oof_b1.npy"), np.load(out_dir / "val_b1.npy")
    oof_b2, val_b2 = np.load(out_dir / "oof_b2.npy"), np.load(out_dir / "val_b2.npy")
    oof_ens = 0.30 * oof_b1 + 0.25 * oof_b2 + 0.30 * oof_b3 + 0.15 * oof_b4
    val_ens = 0.30 * val_b1 + 0.25 * val_b2 + 0.30 * val_b3 + 0.15 * val_b4
    print("\n=== 4-FAMILY MEGA STAGE-B ENSEMBLE ===", flush=True)
    report("B1+B2+B3+B4 [const]", oof_ens, val_ens)
    print(f"Finished in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
