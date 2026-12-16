"""Mega-Scale Bayesian Counter-Physics v2 Engine (Stage A/B + 15m clock physics + 6x adv>0.5 observer aug
+ 300k extra random-like feeds + 5x exact-Bayes NO_obs subsampling + LGB31 + LGB63 + CatBoost + PyTorch MLP).

Produces:
  - Exact 4-window CV OOF predictions on R90+R85b (122k random feeds, original unmodified observers)
  - Full-train-refit predictions for BOTH val and test saved to runs/mega-counter-v2/
"""

import ctypes
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier, Pool

from avito.future_counter import trajectory_features as old_traj_feats
from avito.metrics import ndcg_by_group
from tools.exp_counter_physics import CTX_NAMES, build_context
from tools.f5_future import DAY, NETS, NN, OBSERVER_SHARE, SOURCES, fit_init, future_feats as old_future_feats, raw_column
from tools.score_global_choices import get_base, paired, splits

LIB = ctypes.CDLL("/tmp/counter_physics_v2.so")
LIB.compute_counter_physics_v2.argtypes = [
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int,
]
N_CPP = 56
CPP_NAMES = [
    "first_chg_dt", "first_chg_d", "first_pos_dt", "first_pos_d", "first_pos_step", "first_pos_step_dt",
    "first_neg_dt", "first_neg_d", "last_same_dt", "n_same_before_chg",
    "max_step_up_03_3h", "max_step_up_03_3h_dt", "max_step_up_05_6h", "max_step_up_05_6h_dt",
    "min_step_03_3h", "net_d_05_to_3h", "net_d_05_to_6h",
    "n_obs_0_05h", "n_obs_05_2h", "n_obs_2_6h", "n_obs_6_24h", "n_obs_past", "n_obs_total",
    "n_pos_steps_later", "n_neg_steps_later", "n_eq_steps_later", "n_pos_steps_past", "n_neg_steps_past",
    "past1_d", "past1_dt", "past2_d", "past2_dt", "past_span_h",
    "is_f5_zero", "is_f5_cold", "is_f5_cap", "a0_sign", "a05_sign", "a2_sign",
    "cold_to_warm_3h", "cold_still_cold_3h", "a05_logodds", "a2_logodds", "max_logodds_3h",
    "a025_d", "a025_v", "a025_dt", "a025_sign", "a025_logodds",
    "crossed_hr_a0", "crossed_hr_a025", "crossed_hr_fpos",
    "max_step_up_015_1h", "max_step_up_015_2h", "cold_to_warm_1h", "cold_still_cold_1h",
]


def run_cpp_v2(q_win, q_item, q_ts, q_f5, o_win, o_item, o_ts, o_f5, threads=24):
    q_grp = np.ascontiguousarray(q_win.astype(np.int64) * (1 << 31) + q_item.astype(np.int64), dtype=np.int64)
    q_ts_c = np.ascontiguousarray(q_ts, dtype=np.int64)
    q_f5_c = np.ascontiguousarray(q_f5, dtype=np.float32)

    o_grp = o_win.astype(np.int64) * (1 << 31) + o_item.astype(np.int64)
    order = np.lexsort((o_ts, o_grp))
    o_grp_c = np.ascontiguousarray(o_grp[order], dtype=np.int64)
    o_ts_c = np.ascontiguousarray(o_ts[order], dtype=np.int64)
    o_f5_c = np.ascontiguousarray(o_f5[order], dtype=np.float32)

    out = np.empty((len(q_grp), N_CPP), dtype=np.float32)
    LIB.compute_counter_physics_v2(
        len(q_grp),
        q_grp.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        q_ts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        q_f5_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        len(o_grp_c),
        o_grp_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        o_ts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        o_f5_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        threads,
    )
    return out


def subsample_for_stageb(X, y, init, has_obs, noobs_keep=0.20, seed=42):
    """Exact-Bayes subsampling: keep 100% of observed rows (w=1.0) and `noobs_keep` of NO_obs rows (w=1/noobs_keep)."""
    rng = np.random.default_rng(seed)
    keep = has_obs | (rng.random(len(y)) < noobs_keep)
    w = np.where(has_obs[keep], 1.0, 1.0 / noobs_keep).astype(np.float32)
    return X[keep], y[keep], init[keep], w


def build_split_matrix(split, val_or_test_z, tau, c_val):
    cache = Path("artifacts/future_counter/v1")
    x_old = np.load(cache / f"{split}_x.npy")
    m = np.load(f"{NN}/{split}/m.npy")
    ts = np.repeat(np.load(f"{NN}/{split}/timestamp.npy").astype(np.int64), m)
    item = np.load(f"{NN}/{split}/item_id.npy")
    f5 = raw_column(split, "f5")
    win = np.zeros(len(ts), dtype=np.int64)
    cpp = run_cpp_v2(win, item, ts, f5, win, item, ts, f5, threads=24)
    init = tau * val_or_test_z - np.log(np.repeat(m, m)) + c_val
    ctx = build_context(
        ts, np.load(f"{NN}/{split}/category_id.npy"),
        np.load(f"{NN}/{split}/st_ic.npy"), np.load(f"{NN}/{split}/st_ip.npy"),
        np.load(f"{NN}/{split}/pq_u.npy"), np.load(f"{NN}/{split}/pq_t1.npy"), np.load(f"{NN}/{split}/pq_tx.npy"),
        init, m,
    )
    return np.hstack([x_old, cpp, ctx]).astype(np.float32), ~np.isnan(x_old[:, 0])


class CounterMLP(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(192, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(96, 48), nn.GELU(),
            nn.Linear(48, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_predict_mlp(X_tr, y_tr, init_tr, w_tr, X_evals, seed=42, epochs=6, bs=8192):
    torch.set_num_threads(24)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # Add explicit NaN indicator for key future columns + standardize
    nan_cols = [0, 3, 7, 10, 13, 16, 25, 64, 66, 70, 74, 108]
    def prep(A, mu=None, sd=None):
        ind = np.isnan(A[:, nan_cols]).astype(np.float32)
        C = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
        if mu is None:
            mu = C.mean(axis=0)
            sd = np.maximum(C.std(axis=0), 1e-5)
        Z = np.clip((C - mu) / sd, -8.0, 8.0).astype(np.float32)
        return np.hstack([Z, ind]), mu, sd

    Z_tr, mu, sd = prep(X_tr)
    model = CounterMLP(Z_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.02)
    n = len(Z_tr)
    steps_per_ep = (n + bs - 1) // bs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=5e-5)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(n)
        for a in range(0, n, bs):
            idx = perm[a : a + bs]
            bx = torch.from_numpy(Z_tr[idx])
            by = torch.from_numpy(y_tr[idx].astype(np.float32))
            bi = torch.from_numpy(init_tr[idx].astype(np.float32))
            bw = torch.from_numpy(w_tr[idx])
            pred = bi + model(bx)
            loss = (F.binary_cross_entropy_with_logits(pred, by, reduction="none") * bw).sum() / bw.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
    model.eval()
    outs = []
    with torch.inference_mode():
        for Xe in X_evals:
            Ze, _, _ = prep(Xe, mu, sd)
            res = np.empty(len(Ze), dtype=np.float32)
            for a in range(0, len(Ze), 65536):
                res[a : a + 65536] = model(torch.from_numpy(Ze[a : a + 65536])).numpy()
            outs.append(res)
    return outs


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
    fit_v, tune_v, late_v = splits()
    v026, _ = get_base("val")
    v026_nd = ndcg_by_group(val_y, v026 + 1e3 * val_hits, val_m, (None,))["ndcg"]
    v023_nd = ndcg_by_group(val_y, val_z + 1e3 * val_hits, val_m, (None,))["ndcg"]
    tau_val, c_val = fit_init(val_z, np.repeat(val_m, val_m).astype(np.float64), val_y.astype(np.float64))

    # Build val and test 136-feature matrices
    val_xb, has_val = build_split_matrix("val", val_z, tau_val, c_val)
    test_xb, has_test = build_split_matrix("test", test_z, tau_val, c_val)
    print(f"Built val {val_xb.shape} (cov={has_val.mean():.4f}) & test {test_xb.shape} (cov={has_test.mean():.4f}) in {time.time()-t0:.1f}s", flush=True)

    # Load train metadata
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
    rows_list, ts_list, obs_list, q_feeds_list = [], [], [], []
    for name, _ in SOURCES:
        feeds = np.load(f"{NETS}/feeds_{name}.npy")
        q_feeds_list.append(feeds)
        rows = np.concatenate([np.arange(co_all[f], co_all[f + 1]) for f in feeds])
        m = m_all[feeds]
        rows_list.append(rows)
        ts_list.append(np.repeat(ts_all[feeds], m))
        obs_list.append(np.repeat(rng.random(len(feeds)) < OBSERVER_SHARE[name], m))
    q_feeds_set = set(np.concatenate(q_feeds_list).tolist())
    q_rows = np.concatenate(rows_list)
    q_ts = np.concatenate(ts_list)
    q_obs = np.concatenate(obs_list)
    q_item = np.asarray(item_all[q_rows])
    q_f5 = f5_all[q_rows]
    t_min_day = (q_ts.min() // DAY) * DAY
    q_win = (q_ts - t_min_day) // (4 * DAY)
    assert np.array_equal(q_win, tr_win)

    tr_cpp0 = run_cpp_v2(q_win, q_item, q_ts, q_f5, q_win[q_obs], q_item[q_obs], q_ts[q_obs], q_f5[q_obs], threads=24)
    tr_ctx = build_context(
        q_ts, np.asarray(cat_all[q_rows]),
        np.asarray(st_ic_all[q_rows]), np.asarray(st_ip_all[q_rows]),
        np.asarray(pq_u_all[q_rows]), np.asarray(pq_t1_all[q_rows]), np.asarray(pq_tx_all[q_rows]),
        tr_init, tr_sizes,
    )
    tr_xb0 = np.hstack([tr_x_old, tr_cpp0, tr_ctx]).astype(np.float32)
    has_tr0 = ~np.isnan(tr_x_old[:, 0])
    cat_idx_b = 64 + N_CPP + CTX_NAMES.index("category_id")
    print(f"Built original R90+R85b matrix {tr_xb0.shape} (cov={has_tr0.mean():.4f}) in {time.time()-t0:.1f}s", flush=True)

    # Stage A OOF (strictly non-future features!)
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
    print(f"Stage A OOF ready in {time.time()-t0:.1f}s", flush=True)

    # Build 4 EXTRA DISJOINT `train_adv > 0.5` OBSERVER POOLS (exact ~18% test coverage!!)
    adv = np.load("artifacts/random_feeds/train_adv.npy")
    cand_obs_feeds = np.flatnonzero(adv > 0.5)
    # Exclude R90+R85b? Actually keeping disjoint pools of 100k feeds from adv > 0.5 (533,841 feeds -> 5 disjoint pools of 100k!)
    rng_p = np.random.default_rng(2026)
    perm_adv = rng_p.permutation(cand_obs_feeds)
    K_EXTRA = 4  # total 5 observer realizations (original + 4 adv>0.5 pools)!
    pool_sz = 100_000  # ~7.14k random-like feeds/day -> exact test density!

    # Store SUBSAMPLED (100% obs + 20% NO_obs with exact weights!) per pool -> super memory-light & 3x faster!
    pool_data = []  # list of (X_sub, y_sub, init_sub, w_sub, win_sub)
    # Pool 0 (original observers)
    X0s, y0s, i0s, w0s = subsample_for_stageb(tr_xb0, tr_y, oof_a, has_tr0, noobs_keep=0.20, seed=10)
    keep0_mask = has_tr0 | (np.random.default_rng(10).random(len(tr_y)) < 0.20)
    pool_data.append((X0s, y0s, i0s, w0s, tr_win[keep0_mask]))
    print(f"  Pool 0 (orig): cov={has_tr0.mean():.4f}, sub_rows={len(y0s)}", flush=True)

    q_dict = dict(item=q_item, ts=q_ts, f5=q_f5, win=q_win)
    for k in range(1, K_EXTRA + 1):
        t1 = time.time()
        o_feeds = np.sort(perm_adv[(k - 1) * pool_sz : k * pool_sz])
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
        print(f"  Pool {k} (adv>0.5): o_rows={len(o_rows)}, cov={has_k.mean():.4f}, sub_rows={len(Xk)} ({time.time()-t1:.1f}s)", flush=True)

    # Concatenate all 5 pools for training!
    all_X = np.concatenate([p[0] for p in pool_data], axis=0)
    all_y = np.concatenate([p[1] for p in pool_data], axis=0)
    all_i = np.concatenate([p[2] for p in pool_data], axis=0)
    all_w = np.concatenate([p[3] for p in pool_data], axis=0)
    all_win = np.concatenate([p[4] for p in pool_data], axis=0)
    del pool_data
    print(f"Combined 5x augmented Stage-B train set: {all_X.shape} (pos={int(all_y.sum())}) in {time.time()-t0:.1f}s", flush=True)

    base_tr_nd = ndcg_by_group(tr_y, tr_init, tr_sizes, (None,))["ndcg"]

    def report_model(tag, oof, val_p):
        oof_c = np.where(has_tr0, oof, oof[~has_tr0].mean())
        val_c = np.where(has_val, val_p, val_p[~has_val].mean())
        for subtag, oo, vv in [(tag, oof, val_p), (tag + " [const_noobs]", oof_c, val_c)]:
            for a in (0.85, 1.0):
                nd_tr = ndcg_by_group(tr_y, tr_init + a * oo, tr_sizes, (None,))["ndcg"]
                nd_va = ndcg_by_group(val_y, tau_val * val_z + a * vv + 1e3 * val_hits, val_m, (None,))["ndcg"]
                print(f"  {subtag:30s} a={a:.2f} | 4win={nd_tr.mean():.6f} (d={nd_tr.mean()-base_tr_nd.mean():+.6f}) | val={nd_va.mean():.6f} (vs26 {nd_va.mean()-v026_nd.mean():+.6f}, vs23 {nd_va.mean()-v023_nd.mean():+.6f}) | tune={nd_va[tune_v].mean()-v026_nd[tune_v].mean():+.6f} | late_vs23={nd_va[late_v].mean()-v023_nd[late_v].mean():+.6f}", flush=True)

    # Model B1: LightGBM leaves=31 (5x aug, 2 seeds per fold + full refit for val & test!)
    params_b1 = dict(objective="binary", learning_rate=0.025, num_leaves=31, min_data_in_leaf=600,
                     feature_fraction=0.70, bagging_fraction=0.85, bagging_freq=1,
                     lambda_l2=30.0, verbose=-1, num_threads=24, force_col_wise=True)
    oof_b1 = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr = all_win != w
        te = tr_win == w
        dtr = lgb.Dataset(all_X[tr], label=all_y[tr], init_score=all_i[tr], weight=all_w[tr], categorical_feature=[cat_idx_b])
        mdl = lgb.train({**params_b1, "seed": 100 + int(w)}, dtr, 550)
        oof_b1[te] = mdl.predict(tr_xb0[te], raw_score=True, num_threads=24)
    # Full refit (3 seeds) for val & test
    val_b1 = np.zeros(len(val_y), np.float64)
    test_b1 = np.zeros(len(test_z), np.float64)
    dtr_full = lgb.Dataset(all_X, label=all_y, init_score=all_i, weight=all_w, categorical_feature=[cat_idx_b])
    for s in (1, 2, 3):
        mdl = lgb.train({**params_b1, "seed": s}, dtr_full, 550)
        val_b1 += mdl.predict(val_xb, raw_score=True, num_threads=24) / 3.0
        test_b1 += mdl.predict(test_xb, raw_score=True, num_threads=24) / 3.0
    print(f"\n=== MODEL B1: LGB-31 5x-Aug ({time.time()-t0:.0f}s) ===", flush=True)
    report_model("B1_LGB31", oof_b1, val_b1)
    np.save(out_dir / "oof_b1.npy", oof_b1); np.save(out_dir / "val_b1.npy", val_b1); np.save(out_dir / "test_b1.npy", test_b1)

    # Model B2: LightGBM leaves=63 (higher interaction capacity with 5x more observed positives!)
    params_b2 = dict(objective="binary", learning_rate=0.02, num_leaves=63, min_data_in_leaf=800,
                     feature_fraction=0.65, bagging_fraction=0.85, bagging_freq=1,
                     lambda_l2=45.0, verbose=-1, num_threads=24, force_col_wise=True)
    oof_b2 = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr = all_win != w
        te = tr_win == w
        dtr = lgb.Dataset(all_X[tr], label=all_y[tr], init_score=all_i[tr], weight=all_w[tr], categorical_feature=[cat_idx_b])
        mdl = lgb.train({**params_b2, "seed": 200 + int(w)}, dtr, 550)
        oof_b2[te] = mdl.predict(tr_xb0[te], raw_score=True, num_threads=24)
    val_b2 = np.zeros(len(val_y), np.float64)
    test_b2 = np.zeros(len(test_z), np.float64)
    for s in (11, 12, 13):
        mdl = lgb.train({**params_b2, "seed": s}, dtr_full, 550)
        val_b2 += mdl.predict(val_xb, raw_score=True, num_threads=24) / 3.0
        test_b2 += mdl.predict(test_xb, raw_score=True, num_threads=24) / 3.0
    del dtr_full
    print(f"\n=== MODEL B2: LGB-63 5x-Aug ({time.time()-t0:.0f}s) ===", flush=True)
    report_model("B2_LGB63", oof_b2, val_b2)
    np.save(out_dir / "oof_b2.npy", oof_b2); np.save(out_dir / "val_b2.npy", val_b2); np.save(out_dir / "test_b2.npy", test_b2)

    # Model B3: CatBoost depth=6 on 5x-Aug subsampled set!
    oof_b3 = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr = all_win != w
        te = tr_win == w
        cb = CatBoostClassifier(
            iterations=900, learning_rate=0.04, depth=6, l2_leaf_reg=30.0,
            border_count=128, thread_count=24, random_seed=300 + int(w), verbose=0, loss_function="Logloss",
        )
        cb.fit(Pool(all_X[tr], label=all_y[tr], baseline=all_i[tr], weight=all_w[tr]))
        oof_b3[te] = cb.predict(tr_xb0[te], prediction_type="RawFormulaVal")
    val_b3 = np.zeros(len(val_y), np.float64)
    test_b3 = np.zeros(len(test_z), np.float64)
    full_pool = Pool(all_X, label=all_y, baseline=all_i, weight=all_w)
    for s in (21, 22):
        cb = CatBoostClassifier(
            iterations=900, learning_rate=0.04, depth=6, l2_leaf_reg=30.0,
            border_count=128, thread_count=24, random_seed=s, verbose=0, loss_function="Logloss",
        )
        cb.fit(full_pool)
        val_b3 += cb.predict(val_xb, prediction_type="RawFormulaVal") / 2.0
        test_b3 += cb.predict(test_xb, prediction_type="RawFormulaVal") / 2.0
    del full_pool
    print(f"\n=== MODEL B3: CatBoost-6 5x-Aug ({time.time()-t0:.0f}s) ===", flush=True)
    report_model("B3_CB6", oof_b3, val_b3)
    np.save(out_dir / "oof_b3.npy", oof_b3); np.save(out_dir / "val_b3.npy", val_b3); np.save(out_dir / "test_b3.npy", test_b3)

    # Model B4: PyTorch Residual MLP on 5x-Aug subsampled set!
    oof_b4 = np.zeros(len(tr_y), np.float32)
    for w in windows:
        tr = all_win != w
        te = tr_win == w
        [p_te] = fit_predict_mlp(all_X[tr], all_y[tr], all_i[tr], all_w[tr], [tr_xb0[te]], seed=400 + int(w), epochs=6)
        oof_b4[te] = p_te
    val_b4, test_b4 = fit_predict_mlp(all_X, all_y, all_i, all_w, [val_xb, test_xb], seed=499, epochs=6)
    print(f"\n=== MODEL B4: PyTorch MLP 5x-Aug ({time.time()-t0:.0f}s) ===", flush=True)
    report_model("B4_MLP", oof_b4, val_b4)
    np.save(out_dir / "oof_b4.npy", oof_b4); np.save(out_dir / "val_b4.npy", val_b4); np.save(out_dir / "test_b4.npy", test_b4)

    # Grand Stage-B 4-model ensemble!
    print(f"\n=== MEGA STAGE-B ENSEMBLE ({time.time()-t0:.0f}s) ===", flush=True)
    for tag, ws in [
        ("0.30*B1+0.25*B2+0.30*B3+0.15*B4", (0.30, 0.25, 0.30, 0.15)),
        ("0.35*B1+0.25*B2+0.40*B3", (0.35, 0.25, 0.40, 0.00)),
        ("0.25*B1+0.25*B2+0.30*B3+0.20*B4", (0.25, 0.25, 0.30, 0.20)),
    ]:
        oo = ws[0]*oof_b1 + ws[1]*oof_b2 + ws[2]*oof_b3 + ws[3]*oof_b4
        vv = ws[0]*val_b1 + ws[1]*val_b2 + ws[2]*val_b3 + ws[3]*val_b4
        report_model(tag, oo, vv)
    np.save(out_dir / "has_val.npy", has_val)
    np.save(out_dir / "has_test.npy", has_test)
    np.save(out_dir / "has_tr0.npy", has_tr0)
    print("All Mega Counter-Physics v2 artifacts saved to", out_dir, flush=True)


if __name__ == "__main__":
    main()
