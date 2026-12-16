#!/usr/bin/env python3
"""v080 GPU WAVE-1A & WAVE-3 ENGINE: Exact-Null 3-Paradigm `CP_LG_v18_GBDT` (CatBoost GPU + XGBoost GPU + LightGBM)!

Fixes EVERY flaw discovered in v070 `train_cplg_v15_gbdt_gpu.py`:
  1. Automatic `T_opt` QSM prior calibration on `train_292k` prior before setting `base_margin`
     (eliminates the `+0.23 * prior` temperature-scaling leak caught in our `TransGraph v2.2` forensic audit!).
  2. Normalized `y_norm = y / P_f` per-feed labels in GPU CatBoost `QuerySoftMax` (matches exact equal-feed QSM!).
  3. 6 verified forensic physics features extracted from `seq_active.npz` (`lgv3_48 -> lgv3_54`, strictly 0 in null!):
       - `has_short_dt600_fut`: next feed `dt <= 600s` (where `f5` has ~10-min update lag -> `0/151` CTR!)
       - `log_min_fut_dt`: `log1p(min_fut_dt_h * 6)`
       - `df5_short_dt600`: max `df5` inside `dt <= 600s` (directly isolates lag false-positives!)
       - `df5_clean_gt600`: first lag-free future `df5` (`dt > 600s`)
       - `bayes_cp_credit`: `sum_{dt>600s} max(dphi, 0) / (1 + sum_comp_p_between)` (Bayesian explaining-away!)
       - `n_fut_clean_gt600`: count of lag-free future feed appearances!
  4. Round-2 Iterative Belief Propagation ready via `--prior-tr / --prior-val / --prior-test`!
  5. Exact Counterfactual Null-Invariance: `delta = f(X_full) - f(X_null)` across all 3 tree paradigms!
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group


def augment_lgv3_forensic54(lgv3: np.ndarray, seq_npz: Path, n_cand: int) -> np.ndarray:
    """Append 6 verified forensic physics cols to lgv3_48 -> 54 cols (strictly 0 when inactive!)."""
    z = np.load(seq_npz)
    act_rows = z["active_rows"].astype(np.int64)
    sf = z["seq_f"]  # [Na, 20, 16]: [0]=dt_h, [4]=df5, [6]=dphi, [10]=sum_comp_p_between
    sc = z["seq_c"]  # [Na, 20, 3]: kind==2 is future feed!

    fut_m = sc[..., 0] == 2
    dt_h = np.where(fut_m, np.abs(sf[..., 0].astype(np.float32)), 1e6)
    df5 = np.where(fut_m, np.nan_to_num(sf[..., 4].astype(np.float32), nan=0.0), 0.0)
    dphi = np.where(fut_m, np.nan_to_num(sf[..., 6].astype(np.float32), nan=0.0), 0.0)
    comp = np.where(fut_m, np.maximum(np.nan_to_num(sf[..., 10].astype(np.float32), nan=0.0), 0.0), 0.0)

    has_ff = fut_m.any(axis=1)
    min_dt_h = dt_h.min(axis=1)
    short_m = fut_m & (dt_h <= (600.0 / 3600.0))
    clean_m = fut_m & (dt_h > (600.0 / 3600.0))

    # First lag-free (dt > 600s) future feed df5
    clean_dt = np.where(clean_m, dt_h, 1e6)
    first_clean_idx = np.argmin(clean_dt, axis=1)
    has_clean = clean_m.any(axis=1)
    df5_clean = np.where(has_clean, df5[np.arange(len(act_rows)), first_clean_idx], 0.0)

    # Max df5 inside short dt <= 600s window
    df5_short = np.where(short_m, df5, -1e6).max(axis=1)
    df5_short = np.where(short_m.any(axis=1), df5_short, 0.0)

    # Bayesian explaining-away credit across clean future feeds
    bayes_cr = np.where(clean_m, np.maximum(dphi, 0.0) / (1.0 + comp), 0.0).sum(axis=1)

    extra = np.zeros((n_cand, 6), dtype=np.float32)
    extra[act_rows, 0] = (has_ff & (min_dt_h <= (600.0 / 3600.0))).astype(np.float32)
    extra[act_rows, 1] = np.where(has_ff, np.log1p(np.minimum(min_dt_h, 96.0) * 6.0), 0.0).astype(np.float32)
    extra[act_rows, 2] = np.clip(df5_short, -1.0, 1.0).astype(np.float32)
    extra[act_rows, 3] = np.clip(df5_clean, -1.0, 1.0).astype(np.float32)
    extra[act_rows, 4] = np.clip(bayes_cr, 0.0, 20.0).astype(np.float32)
    extra[act_rows, 5] = clean_m.sum(axis=1).astype(np.float32)

    lg = np.nan_to_num(lgv3.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return np.hstack([lg, extra])


def build_features(
    lgv3_54: np.ndarray, m: np.ndarray, prior: np.ndarray,
    f1: np.ndarray, f2: np.ndarray, f3: np.ndarray, f4: np.ndarray, f5: np.ndarray,
    cat: np.ndarray, stic: np.ndarray, null_transductive: bool = False,
) -> np.ndarray:
    """Build 76-col matrix: [ctx16, lgv3_54, peer_prop6]. Zeroes cols [16:76] when null_transductive=True!"""
    N = len(prior)
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    st = co[:-1]

    def _fz(arr):
        a64 = arr.astype(np.float64)
        mu = np.repeat(np.add.reduceat(a64, st) / m, m)
        sd = np.repeat(np.sqrt(np.add.reduceat((a64 - mu) ** 2, st) / m) + 1e-4, m)
        return np.clip((a64 - mu) / sd, -5.0, 5.0).astype(np.float32)

    pr64 = prior.astype(np.float64)
    mx = np.repeat(np.maximum.reduceat(pr64, st), m)
    ctx = np.column_stack([
        prior, _fz(prior), np.clip(mx - pr64, 0.0, 12.0),
        np.log(np.repeat(m, m).astype(np.float32)),
        f1, f2, f3, f4, f5,
        (stic == 0).astype(np.float32),
        np.log1p(np.maximum(stic, 0).astype(np.float32)),
        ((f5 > 0.001) & (f5 < 0.017)).astype(np.float32),
        (f5 > 0.983).astype(np.float32),
        _fz(f5), _fz(f4),
        cat.astype(np.float32),
    ]).astype(np.float32)

    if null_transductive:
        return np.hstack([ctx, np.zeros((N, 60), dtype=np.float32)])

    def _fmean(v):
        v64 = v.astype(np.float64)
        s = np.repeat(np.add.reduceat(v64, st), m)
        return ((s - v64) / np.maximum(np.repeat(m, m) - 1, 1)).astype(np.float32)

    def _fmax(v):
        return np.repeat(np.maximum.reduceat(v.astype(np.float32), st), m)

    prop6 = np.column_stack([
        _fmean(lgv3_54[:, 44]),  # peer has_fut_feed fraction
        _fmean(lgv3_54[:, 45]),  # peer has_fut_hist fraction
        _fmean(lgv3_54[:, 21]),  # peer mean dphi_next
        _fmax(lgv3_54[:, 21]),   # feed max dphi_next
        _fmean(lgv3_54[:, 1] + lgv3_54[:, 2]),  # peer mean fav+sim future hist
        _fmax(lgv3_54[:, 52]),   # feed max Bayesian clean CP credit!
    ]).astype(np.float32)

    return np.hstack([ctx, lgv3_54, prop6])


def exact_qsm_obj_factory(m: np.ndarray, y: np.ndarray):
    co = np.r_[0, np.cumsum(m.astype(np.int64))]
    st = co[:-1]
    y64 = y.astype(np.float64)
    pos_cnt = np.add.reduceat(y64, st)
    has_pos = (pos_cnt > 0).astype(np.float64)
    y_norm = np.where(np.repeat(pos_cnt, m) > 0, y64 / np.maximum(np.repeat(pos_cnt, m), 1.0), 0.0)
    w_feed = np.repeat(has_pos, m)
    inv_f = 1.0 / max(float(has_pos.sum()), 1.0)

    def _obj(preds: np.ndarray, dtrain):
        p64 = preds.astype(np.float64)
        mx = np.repeat(np.maximum.reduceat(p64, st), m)
        ex = np.exp(np.clip(p64 - mx, -40.0, 0.0))
        sm = np.repeat(np.add.reduceat(ex, st), m)
        prob = ex / np.maximum(sm, 1e-12)
        g = (prob - y_norm) * w_feed * inv_f * 1e5
        h = np.maximum(prob * (1.0 - prob), 1e-6) * w_feed * inv_f * 1e5
        return g.astype(np.float32), h.astype(np.float32)

    return _obj


def calibrate_prior_temp(pr: np.ndarray, y: np.ndarray, m: np.ndarray, offset: np.ndarray | None = None) -> float:
    """Find optimal scalar temperature T so d(QSM)/dT == 0 on base_margin (prevents temperature leak!)."""
    pos_m = np.add.reduceat(y.astype(np.int32), np.r_[0, np.cumsum(m)[:-1]]) > 0
    off = offset.astype(np.float64) if offset is not None else 0.0
    res = minimize_scalar(
        lambda t: float(qsm_loss_np((pr * t + off).astype(np.float64), y, m, pos_m)),
        bounds=(0.5, 2.2), method="bounded", options={"xatol": 1e-3},
    )
    return float(res.x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn-dir", type=Path, required=True)
    ap.add_argument("--f32-dir", type=Path, required=True)
    ap.add_argument("--tg-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prior-292k", type=Path, default=None)
    ap.add_argument("--prior-val", type=Path, default=None)
    ap.add_argument("--prior-test", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-lgb", action="store_true")
    ap.add_argument("--skip-cb", action="store_true")
    ap.add_argument("--skip-xgb", action="store_true")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--pos-292k", type=Path, default=None, help="Optional train_292k_pos.npy for exact Frozen-Scroll Examination MLE!")
    ap.add_argument("--scroll-table", type=Path, default=None, help="Scroll MLE npz (exact_scroll_mle_v2.npz or exact_scroll_and_end_tables.npz)")
    ap.add_argument("--scroll-key", type=str, default="log_e_pure", help="Key in scroll-table npz (e.g., beta_mle or log_e_pure)")
    ap.add_argument("--scroll-alpha", type=float, default=1.0)
    ap.add_argument("--unbiased-clone-eval", action="store_true", help="Also include scroll_ho in CLONE-48K early stopping & T_opt calibration!")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    _, _, late_v = val_splits(str(a.nn_dir))

    def load_vt(sp: str, pr_override: Path | None):
        sd = a.nn_dir / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        pr = np.load(pr_override).astype(np.float32) if pr_override else np.load(a.tg_dir / f"{sp}_sharp_prior.npy").astype(np.float32)
        lg54 = augment_lgv3_forensic54(np.load(a.tg_dir / f"{sp}_lgv3_48.npy"), a.tg_dir / f"{sp}_seq_active.npz", int(m.sum()))
        f1 = np.load(a.f32_dir / f"{sp}_f1.npy"); f2 = np.load(a.f32_dir / f"{sp}_f2.npy")
        f3 = np.load(a.f32_dir / f"{sp}_f3.npy"); f4 = np.load(a.f32_dir / f"{sp}_f4.npy"); f5 = np.load(a.f32_dir / f"{sp}_f5.npy")
        cat = np.load(sd / "category_id.npy"); stic = np.load(sd / "st_ic.npy")
        Xf = build_features(lg54, m, pr, f1, f2, f3, f4, f5, cat, stic, False)
        Xn = build_features(lg54, m, pr, f1, f2, f3, f4, f5, cat, stic, True)
        return m, y, pr, Xf, Xn

    vm, vy, vpr, Xv_f, Xv_n = load_vt("val", a.prior_val)
    tm, _, tpr, Xt_f, Xt_n = load_vt("test", a.prior_test)

    m292 = np.load(a.tg_dir / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(a.tg_dir / "train_292k_y.npy").astype(np.int8)
    ws = np.load(a.tg_dir / "train_292k_win_shard.npy")
    pr292_raw = np.load(a.prior_292k).astype(np.float32) if a.prior_292k else np.load(a.tg_dir / "train_292k_l6m6_prior.npy").astype(np.float32)

    ok_f = ws >= 0
    tr_f = np.flatnonzero(ok_f & ((ws % 6) != 0))
    ho_f = np.flatnonzero(ok_f & ((ws % 6) == 0))
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]

    # Optional Frozen-Scroll Examination MLE lookup table
    scroll_292k = None
    if a.pos_292k is not None and a.scroll_table is not None:
        pos292 = np.load(a.pos_292k).astype(np.int32)
        s_tbl = np.load(a.scroll_table)[a.scroll_key].astype(np.float32)
        scroll_292k = (a.scroll_alpha * s_tbl[np.clip(pos292, 0, len(s_tbl) - 1)]).astype(np.float32)
        del pos292

    # Automatic T_opt calibration on train_292k shard 1..5 (ZERO val labels touched!)
    tr_sample_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f[:40000]])
    cal_off = scroll_292k[tr_sample_rows] if (scroll_292k is not None and a.unbiased_clone_eval) else None
    T_opt = calibrate_prior_temp(pr292_raw[tr_sample_rows], y292[tr_sample_rows], m292[tr_f[:40000]], offset=cal_off)
    pr292 = (pr292_raw * T_opt).astype(np.float32)
    print(f"[CP_LG_v18] Calibrated train_292k prior T_opt={T_opt:.4f} (scroll_cal={cal_off is not None})", flush=True)

    lg292_54 = augment_lgv3_forensic54(
        np.load(a.tg_dir / "train_292k_lgv3_48.npy"), a.tg_dir / "train_292k_seq_active.npz", int(m292.sum())
    )
    X292 = build_features(
        lg292_54, m292, pr292,
        np.load(a.tg_dir / "train_292k_f1.npy"), np.load(a.tg_dir / "train_292k_f2.npy"),
        np.load(a.tg_dir / "train_292k_f3.npy"), np.load(a.tg_dir / "train_292k_f4.npy"),
        np.load(a.tg_dir / "train_292k_f5.npy"), np.load(a.tg_dir / "train_292k_cat.npy"),
        np.load(a.tg_dir / "train_292k_stic.npy"), False,
    )
    del lg292_54; gc.collect()

    def slice_feeds(fids):
        rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in fids])
        return m292[fids], y292[rows], pr292[rows], X292[rows]

    tr_m, tr_y, tr_pr, X_tr = slice_feeds(tr_f)
    ho_m, ho_y, ho_pr, X_ho_f = slice_feeds(ho_f)
    X_ho_n = X_ho_f.copy(); X_ho_n[:, 16:] = 0.0
    del X292; gc.collect()

    # Optional Frozen-Scroll Examination MLE: adds exact unconfounded scroll_off strictly to TRAINING (and optional CLONE eval) base_margin!
    tr_pr_fit = tr_pr.copy()
    ho_pr_fit = ho_pr.copy()
    if scroll_292k is not None:
        tr_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f])
        ho_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in ho_f])
        scroll_off = scroll_292k[tr_rows]
        scroll_ho = scroll_292k[ho_rows]
        tr_pr_fit = (tr_pr + scroll_off).astype(np.float32)
        if a.unbiased_clone_eval:
            ho_pr_fit = (ho_pr + scroll_ho).astype(np.float32)
        print(f"[SCROLL-MLE ENABLED] key={a.scroll_key} alpha={a.scroll_alpha:.2f} | tr mean={scroll_off.mean():+.4f} std={scroll_off.std():.4f} | unbiased_clone={a.unbiased_clone_eval} (VAL/TEST=0.0!)", flush=True)

    v_nd0 = ndcg_by_group(vy, vpr.astype(np.float64), vm, (None,))["ndcg"].mean()
    v_q0 = float(qsm_loss_np(vpr.astype(np.float64), vy, vm, vm > 0))
    v_ql0 = float(qsm_loss_np(vpr.astype(np.float64), vy, vm, late_v))
    ho_nd0 = ndcg_by_group(ho_y, ho_pr.astype(np.float64), ho_m, (None,))["ndcg"].mean()
    ho_q0 = float(qsm_loss_np(ho_pr.astype(np.float64), ho_y, ho_m, ho_m > 0))
    print(f"[BASE] CLONE48K ALL={ho_nd0:.5f} Q={ho_q0:.5f} | VAL ALL={v_nd0:.5f} Q={v_q0:.5f} Ql={v_ql0:.5f}", flush=True)

    # =========================================================================
    # MODEL 1: CatBoost GPU Normalized-QSM (depth=7, 2 seeds)
    # =========================================================================
    cb_v = np.zeros(len(vy), dtype=np.float64)
    cb_t = np.zeros(len(tpr), dtype=np.float64)
    cb_ho = np.zeros(len(ho_y), dtype=np.float64)
    if not a.skip_cb:
        gid_tr = np.repeat(np.arange(len(tr_m), dtype=np.int32), tr_m)
        gid_ho = np.repeat(np.arange(len(ho_m), dtype=np.int32), ho_m)
        tr_pc = np.add.reduceat(tr_y.astype(np.int32), np.r_[0, np.cumsum(tr_m)[:-1]])
        ho_pc = np.add.reduceat(ho_y.astype(np.int32), np.r_[0, np.cumsum(ho_m)[:-1]])
        tr_pos_r = np.repeat(tr_pc > 0, tr_m)
        ho_pos_r = np.repeat(ho_pc > 0, ho_m)
        tr_yn = (tr_y.astype(np.float32) / np.maximum(np.repeat(tr_pc, tr_m), 1.0)).astype(np.float32)
        ho_yn = (ho_y.astype(np.float32) / np.maximum(np.repeat(ho_pc, ho_m), 1.0)).astype(np.float32)

        pool_tr = Pool(X_tr[tr_pos_r], label=tr_yn[tr_pos_r], group_id=gid_tr[tr_pos_r], baseline=tr_pr_fit[tr_pos_r])
        pool_ho = Pool(X_ho_f[ho_pos_r], label=ho_yn[ho_pos_r], group_id=gid_ho[ho_pos_r], baseline=ho_pr_fit[ho_pos_r])
        for sd in (811, 812):
            t1 = time.time()
            cb = CatBoostRanker(
                loss_function="QuerySoftMax", eval_metric="QuerySoftMax",
                iterations=2400, learning_rate=0.045, depth=7, l2_leaf_reg=15.0,
                random_seed=sd, task_type="GPU" if a.device == "cuda" else "CPU",
                thread_count=a.threads, early_stopping_rounds=120, verbose=400,
            )
            cb.fit(pool_tr, eval_set=pool_ho, use_best_model=True)
            d_ho = cb.predict(X_ho_f) - cb.predict(X_ho_n)
            d_v = cb.predict(Xv_f) - cb.predict(Xv_n)
            d_t = cb.predict(Xt_f) - cb.predict(Xt_n)
            cb_ho += d_ho / 2.0; cb_v += d_v / 2.0; cb_t += d_t / 2.0
            print(f"  [CB-v18 sd={sd} it={cb.get_best_iteration()} {time.time()-t1:.0f}s] "
                  f"CLONE Q={qsm_loss_np(ho_pr+d_ho, ho_y, ho_m, ho_m>0):.5f} | "
                  f"VAL ALL={ndcg_by_group(vy, vpr+d_v, vm, (None,))['ndcg'].mean():.5f} "
                  f"Q={qsm_loss_np(vpr+d_v, vy, vm, vm>0):.5f} Ql={qsm_loss_np(vpr+d_v, vy, vm, late_v):.5f}", flush=True)
        del pool_tr, pool_ho; gc.collect()
        np.save(a.out / "val_v18_cb_qsm.npy", cb_v.astype(np.float32))
        np.save(a.out / "test_v18_cb_qsm.npy", cb_t.astype(np.float32))
        np.save(a.out / "clone48k_v18_cb_qsm.npy", cb_ho.astype(np.float32))

    # =========================================================================
    # MODEL 2: XGBoost GPU Exact-QSM (depthwise d7 + lossguide lg63)
    # =========================================================================
    obj_tr = exact_qsm_obj_factory(tr_m, tr_y)
    xgb_v = np.zeros(len(vy), dtype=np.float64)
    xgb_t = np.zeros(len(tpr), dtype=np.float64)
    xgb_ho = np.zeros(len(ho_y), dtype=np.float64)
    if not a.skip_xgb:
        # Low-RAM QuantileDMatrix + inplace_predict avoids 35GB+ host DMatrix duplication on 52GB Colab L4!
        dtr = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), max_bin=256)
        dtr.set_base_margin(tr_pr_fit)
        dho_f = xgb.QuantileDMatrix(X_ho_f, label=ho_y.astype(np.float32), ref=dtr, max_bin=256)
        dho_f.set_base_margin(ho_pr_fit)

        def eval_ho_qsm(preds, dmat):
            return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0))

        specs = [
            ("d7", dict(max_depth=7, grow_policy="depthwise", min_child_weight=80.0, subsample=0.80, colsample_bytree=0.75, reg_lambda=25.0, eta=0.04, seed=821)),
            ("lg63", dict(max_depth=0, max_leaves=63, grow_policy="lossguide", min_child_weight=100.0, subsample=0.80, colsample_bytree=0.75, reg_lambda=30.0, eta=0.04, seed=822)),
        ]
        for nm, p in specs:
            t1 = time.time()
            params = dict(tree_method="hist", device=a.device, nthread=a.threads, max_bin=256, disable_default_eval_metric=1, **p)
            bst = xgb.train(
                params, dtr, num_boost_round=1800, obj=obj_tr, custom_metric=eval_ho_qsm,
                evals=[(dho_f, "clone")], early_stopping_rounds=80, verbose_eval=200,
            )
            bi = bst.best_iteration + 1
            d_ho = bst.inplace_predict(X_ho_f, iteration_range=(0, bi)) - bst.inplace_predict(X_ho_n, iteration_range=(0, bi))
            d_v = bst.inplace_predict(Xv_f, iteration_range=(0, bi)) - bst.inplace_predict(Xv_n, iteration_range=(0, bi))
            d_t = bst.inplace_predict(Xt_f, iteration_range=(0, bi)) - bst.inplace_predict(Xt_n, iteration_range=(0, bi))
            xgb_ho += d_ho / len(specs); xgb_v += d_v / len(specs); xgb_t += d_t / len(specs)
            print(f"  [XGB-v18 {nm:4s} it={bi} {time.time()-t1:.0f}s] "
                  f"CLONE Q={qsm_loss_np(ho_pr+d_ho, ho_y, ho_m, ho_m>0):.5f} | "
                  f"VAL ALL={ndcg_by_group(vy, vpr+d_v, vm, (None,))['ndcg'].mean():.5f} "
                  f"Q={qsm_loss_np(vpr+d_v, vy, vm, vm>0):.5f} Ql={qsm_loss_np(vpr+d_v, vy, vm, late_v):.5f}", flush=True)
        del dtr, dho_f; gc.collect()
        np.save(a.out / "val_v18_xgb_qsm.npy", xgb_v.astype(np.float32))
        np.save(a.out / "test_v18_xgb_qsm.npy", xgb_t.astype(np.float32))
        np.save(a.out / "clone48k_v18_xgb_qsm.npy", xgb_ho.astype(np.float32))

    # =========================================================================
    # MODEL 3: LightGBM Leaf-Wise Exact-QSM (optional fast 3rd paradigm!)
    # =========================================================================
    if not a.skip_lgb:
        t1 = time.time()
        ds_tr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=tr_pr_fit, free_raw_data=False)
        ds_ho = lgb.Dataset(X_ho_f, label=ho_y.astype(np.float32), init_score=ho_pr_fit, reference=ds_tr, free_raw_data=False)
        def eval_lgb(preds, dset):
            return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0)), False
        bst_l = lgb.train(
            dict(
                objective=obj_tr, learning_rate=0.045, num_leaves=63, min_child_samples=400,
                subsample=0.80, subsample_freq=1, colsample_bytree=0.75, reg_lambda=25.0,
                num_threads=a.threads, seed=831, verbose=-1,
            ),
            ds_tr, num_boost_round=1400, valid_sets=[ds_ho], valid_names=["clone"],
            feval=eval_lgb, callbacks=[lgb.early_stopping(80, verbose=False), lgb.log_evaluation(200)],
        )
        bi = bst_l.best_iteration
        lgb_ho = bst_l.predict(X_ho_f, num_iteration=bi) - bst_l.predict(X_ho_n, num_iteration=bi)
        lgb_v = bst_l.predict(Xv_f, num_iteration=bi) - bst_l.predict(Xv_n, num_iteration=bi)
        lgb_t = bst_l.predict(Xt_f, num_iteration=bi) - bst_l.predict(Xt_n, num_iteration=bi)
        np.save(a.out / "val_v18_lgb_qsm.npy", lgb_v.astype(np.float32))
        np.save(a.out / "test_v18_lgb_qsm.npy", lgb_t.astype(np.float32))
        np.save(a.out / "clone48k_v18_lgb_qsm.npy", lgb_ho.astype(np.float32))
        if a.skip_xgb and a.skip_cb:
            ens_ho, ens_v, ens_t = lgb_ho, lgb_v, lgb_t
        elif a.skip_cb:
            ens_ho = 0.62 * lgb_ho + 0.38 * xgb_ho
            ens_v = 0.62 * lgb_v + 0.38 * xgb_v
            ens_t = 0.62 * lgb_t + 0.38 * xgb_t
        else:
            ens_ho = 0.40 * cb_ho + 0.35 * xgb_ho + 0.25 * lgb_ho
            ens_v = 0.40 * cb_v + 0.35 * xgb_v + 0.25 * lgb_v
            ens_t = 0.40 * cb_t + 0.35 * xgb_t + 0.25 * lgb_t
        print(f"  [LGB-v18 it={bi} {time.time()-t1:.0f}s] CLONE Q={qsm_loss_np(ho_pr+lgb_ho, ho_y, ho_m, ho_m>0):.5f} | "
              f"VAL Q={qsm_loss_np(vpr+lgb_v, vy, vm, vm>0):.5f} Ql={qsm_loss_np(vpr+lgb_v, vy, vm, late_v):.5f}", flush=True)
    else:
        ens_ho = 0.55 * cb_ho + 0.45 * xgb_ho
        ens_v = 0.55 * cb_v + 0.45 * xgb_v
        ens_t = 0.55 * cb_t + 0.45 * xgb_t

    np.save(a.out / "val_v18_ens_qsm.npy", ens_v.astype(np.float32))
    np.save(a.out / "test_v18_ens_qsm.npy", ens_t.astype(np.float32))
    np.save(a.out / "clone48k_v18_ens_qsm.npy", ens_ho.astype(np.float32))
    print(f"\n[DONE CP_LG_v18_GBDT in {(time.time()-t0)/60:.1f}m] "
          f"CLONE Q={qsm_loss_np(ho_pr+ens_ho, ho_y, ho_m, ho_m>0):.5f} (dQ={qsm_loss_np(ho_pr+ens_ho, ho_y, ho_m, ho_m>0)-ho_q0:+.5f}) | "
          f"VAL ALL={ndcg_by_group(vy, vpr+ens_v, vm, (None,))['ndcg'].mean():.5f} "
          f"Q={qsm_loss_np(vpr+ens_v, vy, vm, vm>0):.5f} ({qsm_loss_np(vpr+ens_v, vy, vm, vm>0)-v_q0:+.5f}) "
          f"Ql={qsm_loss_np(vpr+ens_v, vy, vm, late_v):.5f} ({qsm_loss_np(vpr+ens_v, vy, vm, late_v)-v_ql0:+.5f})", flush=True)


if __name__ == "__main__":
    main()
