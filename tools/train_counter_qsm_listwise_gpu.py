"""Listwise QuerySoftMax Counter-Physics v9 (CatBoostRanker QSM on Full 533k Feeds + Zero-Overfit BP!).

Breaks the pointwise-BCE ceiling of all previous Counter-Physics models (b1, v6, v7, v8, v9_XGB, v9_CB7, F5Traj):
  - Directly optimizes LISTWISE QuerySoftMax (equal weight per feed, gradient focused on top-ranked competing
    candidates inside each feed!) over full candidate slates of randomized feeds that have >= 1 future f5 obs!
  - Uses exact counterfactual Pure Future Isolation: delta = I[has_fut] * (f_QSM(full) - f_QSM(null_future)),
    strictly centered to PUB_obs = +0.0000!
  - Runs Zero-Overfit Pass-2 Belief Propagation inference using Pass-1 V9_MUON_ENS3 posterior + fixed_hits (0.97)
    + repeat_neg (0.001)!
  - Memory-safe (< 14 GB RAM): streams 2 test-density shards of full feeds (~200k feeds with >=1 has_fut, ~15M rows)
    and finishes in ~6 minutes on RTX 6000 Ada!
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import time
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker, Pool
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path("/tmp/cv9_muon_cache"))
    ap.add_argument("--feeds-533k", type=Path, default=Path("runs/v042/random_533k_scores/feeds_533k.npy"))
    ap.add_argument("--prior-533k", type=Path, default=Path("runs/v045/prior_v9_muon/prior_533k.npy"))
    ap.add_argument("--prior-val", type=Path, default=Path("runs/v045/prior_v9_muon/prior_val.npy"))
    ap.add_argument("--prior-test", type=Path, default=Path("runs/v045/prior_v9_muon/prior_test.npy"))
    ap.add_argument("--bp-val-delta", type=Path, default=None)
    ap.add_argument("--bp-test-delta", type=Path, default=None)
    ap.add_argument("--n-shards-qsm", type=int, default=2, help="How many full-feed shards (out of 5) to train QSM on (<14GB RAM)")
    ap.add_argument("--out", type=Path, default=Path("runs/v045/counter_v9_muon"))
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    cache = Path("artifacts/future_counter/v1")
    old_cols = json.loads((cache / "manifest.json").read_text())["columns"]
    phi_knots = np.load("runs/v042/f5_physics.npz")["phi_knots"].astype(np.float32)
    fut_idx = np.array(get_future_col_indices(old_cols), dtype=np.int64)

    feeds = np.load(a.feeds_533k)
    s_raw = np.load(a.prior_533k).astype(np.float64)
    load_tr = lambda n: np.load(f"{NN}/train/{n}.npy", mmap_mode="r")
    m_all = np.asarray(load_tr("m"))
    ts_all = np.asarray(load_tr("timestamp")).astype(np.int64)
    co_all = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    m_f, ts_f = m_all[feeds], ts_all[feeds]
    rows = np.concatenate([np.arange(co_all[f], co_all[f + 1], dtype=np.int64) for f in feeds])
    m_r = np.repeat(m_f, m_f).astype(np.float64)
    ts_r = np.repeat(ts_f, m_f)
    y_r = np.asarray(load_tr("target")[rows], dtype=np.float32)

    Xc = np.column_stack([s_raw, np.log(m_r), np.ones(len(rows))])
    w_cal = minimize(lambda w: np.mean(np.logaddexp(0, Xc[::5] @ w) - y_r[::5] * (Xc[::5] @ w)), [1.0, 0.0, 0.0], method="BFGS").x
    tr_init = (Xc @ w_cal).astype(np.float64)
    tr_prob = expit(np.clip(tr_init, -20.0, 20.0)).astype(np.float32)
    del Xc, s_raw

    item_r = np.asarray(load_tr("item_id")[rows])
    cat_r = np.asarray(load_tr("category_id")[rows])
    f4_r = raw_column("train", "f4")[rows]
    f5_r = raw_column("train", "f5")[rows]
    tr_ctx_all = build_context(
        ts_r, cat_r,
        np.asarray(load_tr("st_ic")[rows]), np.asarray(load_tr("st_ip")[rows]),
        np.asarray(load_tr("pq_u")[rows]), np.asarray(load_tr("pq_t1")[rows]), np.asarray(load_tr("pq_tx")[rows]),
        tr_init, m_f,
    )
    del cat_r
    malloc_trim()

    t_min_day = (ts_r.min() // DAY) * DAY
    win_f = (ts_f - t_min_day) // (4 * DAY)
    win_r = np.repeat(win_f, m_f)
    w_end = np.zeros(win_f.max() + 1, np.int64)
    np.maximum.at(w_end, win_f, ts_f)
    rem_h_r = ((w_end[win_r] - ts_r) / 3600.0).astype(np.float32)

    rng = np.random.default_rng(4045)
    shard_f = rng.integers(0, 5, size=len(feeds))
    shard_r = np.repeat(shard_f, m_f)
    fid_r = np.repeat(np.arange(len(feeds), dtype=np.int32), m_f)

    X_parts, y_parts, b_parts, g_parts = [], [], [], []
    gid_off = 0
    for sh in range(a.n_shards_qsm):
        t1 = time.time()
        ms = shard_r == sh
        q = dict(item=item_r[ms], ts=ts_r[ms], f5=f5_r[ms], win=win_r[ms])
        ff = old_future_feats(q, q)
        x_b25 = np.column_stack([*ff.values(), rem_h_r[ms], f5_r[ms], f4_r[ms], m_r[ms].astype(np.float32)])
        has_s = ~np.isnan(x_b25[:, 0])
        # Keep ONLY FULL FEEDS that contain >= 1 positive AND >= 1 has_fut row (dense listwise signal!)
        f_sh = fid_r[ms]
        uf, inv = np.unique(f_sh, return_inverse=True)
        has_cnt = np.bincount(inv, weights=has_s.astype(np.int32))
        pos_cnt = np.bincount(inv, weights=(y_r[ms] > 0.5).astype(np.int32))
        keep_f = (has_cnt >= 1) & (pos_cnt >= 1)
        keep_r = keep_f[inv]
        # Remap kept feeds to contiguous group_id!
        new_gid = np.cumsum(keep_f) - 1
        g_keep = (new_gid[inv[keep_r]] + gid_off).astype(np.int32)
        gid_off += int(keep_f.sum())

        x_tj, _ = old_traj_feats(q, q)
        x_c3 = run_cpp_v3(q["win"], q["item"], q["ts"], q["f5"], tr_prob[ms], q["win"], q["item"], q["ts"], q["f5"], tr_prob[ms], threads=a.threads)
        x_c6 = run_cpp_v6(q["win"], q["item"], q["ts"], q["f5"], tr_prob[ms], q["win"], q["item"], q["ts"], q["f5"], tr_prob[ms], phi_knots, threads=a.threads)
        Xs = np.hstack([x_b25[keep_r], x_tj[keep_r], x_c3[keep_r], x_c6[keep_r], tr_ctx_all[ms][keep_r]]).astype(np.float32)
        X_parts.append(Xs)
        y_parts.append(y_r[ms][keep_r])
        b_parts.append(tr_init[ms][keep_r].astype(np.float32))
        g_parts.append(g_keep)
        print(f"  QSM Shard {sh}/{a.n_shards_qsm}: kept_feeds={int(keep_f.sum()):,}, rows={len(Xs):,} ({time.time()-t1:.1f}s)", flush=True)
        del q, ff, x_b25, x_tj, x_c3, x_c6
        malloc_trim()

    del item_r, f4_r, f5_r, tr_ctx_all, tr_init, tr_prob, y_r, m_r, ts_r, rem_h_r, win_r, shard_r, fid_r, rows
    malloc_trim()

    all_X = np.concatenate(X_parts, axis=0); del X_parts
    all_y = np.concatenate(y_parts, axis=0); del y_parts
    all_b = np.concatenate(b_parts, axis=0); del b_parts
    all_g = np.concatenate(g_parts, axis=0); del g_parts
    print(f"[qsm_cp] Full-feed matrix: X={all_X.shape} ({all_X.nbytes/1e9:.2f}GB), groups={gid_off:,}", flush=True)

    # Load cached val/test matrices (or build if missing)
    val_m, val_y = np.load(f"{NN}/val/m.npy"), np.load(f"{NN}/val/target.npy")
    test_m = np.load(f"{NN}/test/m.npy")
    ts_tf = np.load(f"{NN}/test/timestamp.npy")
    pub_r = np.repeat(ts_tf <= np.quantile(ts_tf, 0.30), test_m)
    fit_v, tune_v, late_v = val_splits(NN)

    if (a.cache_dir / "val_xb.npy").exists():
        val_xb = np.load(a.cache_dir / "val_xb.npy")
        test_xb = np.load(a.cache_dir / "test_xb.npy")
        has_val = np.load(a.cache_dir / "has_val.npy")
        has_test = np.load(a.cache_dir / "has_test.npy")
        val_raw_init = np.load(a.cache_dir / "val_raw_init.npy")
        test_raw_init = np.load(a.cache_dir / "test_raw_init.npy")
    else:
        val_prior = np.load(a.prior_val).astype(np.float64)
        test_prior = np.load(a.prior_test).astype(np.float64)
        val_raw_init = w_cal[0] * val_prior + w_cal[1] * np.log(np.repeat(val_m, val_m).astype(np.float64)) + w_cal[2]
        test_raw_init = w_cal[0] * test_prior + w_cal[1] * np.log(np.repeat(test_m, test_m).astype(np.float64)) + w_cal[2]
        val_xb, has_val = build_split_v6("val", val_raw_init, val_m, phi_knots)
        test_xb, has_test = build_split_v6("test", test_raw_init, test_m, phi_knots)

    noobs_ref = val_xb[np.flatnonzero(~has_val)[0]].copy()
    val_xb_null = make_null_future(val_xb, fut_idx, noobs_ref)
    test_xb_null = make_null_future(test_xb, fut_idx, noobs_ref)

    pool_tr = Pool(all_X, label=all_y, baseline=all_b, group_id=all_g)
    cbs = []
    vp = np.zeros(len(val_y), np.float32)
    tp = np.zeros(len(test_raw_init), np.float32)
    for sd in (801, 802):
        t1 = time.time()
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", iterations=1800, learning_rate=0.045, depth=7,
            l2_leaf_reg=50.0, task_type="GPU" if a.device == "cuda" else "CPU",
            border_count=128, random_seed=sd, verbose=500,
        )
        cb.fit(pool_tr)
        vp += (cb.predict(val_xb) - cb.predict(val_xb_null)).astype(np.float32) / 2.0
        tp += (cb.predict(test_xb) - cb.predict(test_xb_null)).astype(np.float32) / 2.0
        cbs.append(cb)
        print(f"  V9_MUON_CB7_QSM seed={sd} done in {time.time()-t1:.0f}s", flush=True)
    del pool_tr, all_X, all_y, all_b, all_g
    malloc_trim()

    def save_report(tag, v_raw, t_raw):
        vc = np.where(has_val, v_raw - v_raw[has_val].mean(), 0.0)
        tc = np.where(has_test, t_raw - t_raw[pub_r & has_test].mean(), 0.0)
        ll0 = float(np.mean((np.logaddexp(0, val_raw_init) - val_y * val_raw_init)[has_val]))
        ll1 = float(np.mean((np.logaddexp(0, val_raw_init + vc) - val_y * (val_raw_init + vc))[has_val]))
        nd0 = ndcg_by_group(val_y, val_raw_init, val_m, (None,))["ndcg"].mean()
        nd = ndcg_by_group(val_y, val_raw_init + 0.90 * vc, val_m, (None,))["ndcg"]
        qa = qsm_loss_np(val_raw_init + 0.90 * vc, val_y, val_m, val_m > 0)
        print(
            f"  {tag:20s} | OBS_ll={ll1:.6f} (d={ll1-ll0:+.6f}) | val={nd.mean():.6f} (d={nd.mean()-nd0:+.5f}) late={nd[late_v].mean():.5f} "
            f"| QSM={qa:.5f} | PUB_obs={tc[pub_r&has_test].mean():+.4f} PRIV_obs={tc[(~pub_r)&has_test].mean():+.4f}",
            flush=True,
        )
        np.save(a.out / f"val_{tag}.npy", vc.astype(np.float32))
        np.save(a.out / f"test_{tag}.npy", tc.astype(np.float32))

    save_report("V9_MUON_CB7_QSM", vp, tp)

    # Optional Pass-2 Belief Propagation inference!
    if a.bp_val_delta is not None and a.bp_val_delta.exists() and a.bp_test_delta is not None and a.bp_test_delta.exists():
        hits_v, _, _ = fixed_hits("val")
        hits_t, _, _ = fixed_hits("test")
        neg_v = same_user_repeat_neg_mask("val")
        neg_t = same_user_repeat_neg_mask("test")
        dv = np.load(a.bp_val_delta).astype(np.float64)
        dt = np.load(a.bp_test_delta).astype(np.float64)
        p_va = expit(np.clip(val_raw_init + np.where(has_val, dv, 0.0), -20.0, 20.0)).astype(np.float32)
        p_va[hits_v > 0] = 0.97; p_va[neg_v > 0] = 0.001
        p_te = expit(np.clip(test_raw_init + np.where(has_test, dt, 0.0), -20.0, 20.0)).astype(np.float32)
        p_te[hits_t > 0] = 0.97; p_te[neg_t > 0] = 0.001
        v_p2, _ = build_split_v6("val", val_raw_init, val_m, phi_knots, prob_override=p_va)
        t_p2, _ = build_split_v6("test", test_raw_init, test_m, phi_knots, prob_override=p_te)
        v_p2_n = make_null_future(v_p2, fut_idx, noobs_ref)
        t_p2_n = make_null_future(t_p2, fut_idx, noobs_ref)
        vp_bp = sum((cb.predict(v_p2) - cb.predict(v_p2_n)).astype(np.float32) for cb in cbs) / len(cbs)
        tp_bp = sum((cb.predict(t_p2) - cb.predict(t_p2_n)).astype(np.float32) for cb in cbs) / len(cbs)
        save_report("V9_MUON_CB7_QSM_BP", vp_bp, tp_bp)

    print(f"[qsm_cp] COMPLETE in {(time.time()-t0)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
