#!/usr/bin/env python3
"""v090 TreeSniper-v9-DirectOnLIVE: Freshness-Invariant & Within-Category Zero-Sum GBDT Suite on LIVE.

Trained DIRECTLY on exact LIVE (`0.40819` val / `0.40386078` Public LB) with exact LIVE_TRUE_FWD
for 100% zero-leak causal forward evaluation (`early -> late`), using our ultra-clean 189-col
`runs/v090/meta_v5_pack/` (TRUE chronology, BehavMetric-256, ScrollMLE-Krig14, v090 FT_reg_v2,
OUT80 gold8_v512, explicit within-category z-scores — ZERO external data, ZERO boundary leaks!).

Trains 4 orthogonal, heavily regularized QSM+IDCG residual GBDT models:
  1. `lgb_qsm_k96`        : LightGBM QSM residual on top-96 of LIVE (all feeds)
  2. `lgb_et_qsm_k96`     : ExtraTrees LightGBM QSM residual on top-96 of LIVE (ultra-low variance)
  3. `xgb_qsm_k96`        : XGBoost QSM residual on top-96 of LIVE
  4. `lgb_wcat_long_m100` : Dedicated Long-Feed (M>=100, K=256) Within-Category Zero-Sum GBDT!

Saves `val_oof.npy`, `val_fwd_late.npy`, `test_5f.npy`, `test_fullval.npy`, `test_pred.npy` to
`runs/v090/treesniper_v9_live/` and evaluates directly on LIVE + 108-hit test oracle!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")

import gc
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
PACK = ROOT / "runs/v090/meta_v5_pack"
OUT = ROOT / "runs/v090/treesniper_v9_live"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld
from tools.v060.train_top32_ndcg_reranker_gpu import make_seed42_user_folds
from tools.v090.build_within_cat_long_feats import within_cat_zscore
from tools.v090.finalize_v090_omega_sub import fresh_warm_zero_mean


def build_topk_indices(base: np.ndarray, m: np.ndarray, K: int, feed_mask: np.ndarray | None = None):
    co = np.r_[0, np.cumsum(m, dtype=np.int64)]
    idxs, g_sizes = [], []
    for fi in range(len(m)):
        if feed_mask is not None and not feed_mask[fi]:
            continue
        s, e = int(co[fi]), int(co[fi + 1])
        mf = e - s
        if mf <= 0:
            continue
        kk = min(K, mf)
        if kk < mf:
            bf = base[s:e]
            part = np.argpartition(-bf, kk - 1)[:kk]
            ord_k = part[np.argsort(-bf[part], kind="mergesort")]
            idxs.append(s + ord_k)
        else:
            ord_k = np.argsort(-base[s:e], kind="mergesort")
            idxs.append(s + ord_k)
        g_sizes.append(kk)
    return np.concatenate(idxs).astype(np.int64), np.array(g_sizes, dtype=np.int32)


def make_qsm_obj(groups: np.ndarray, y: np.ndarray, w_pos_feed: np.ndarray):
    """Exact Vectorized Softmax Cross-Entropy (QSM) gradient & hessian with per-feed IDCG weighting!"""
    co = np.r_[0, np.cumsum(groups, dtype=np.int64)]
    n_g = len(groups)
    fidx = np.repeat(np.arange(n_g, dtype=np.int64), groups)
    pos_cnt = np.add.reduceat(y, co[:-1])
    valid_g = pos_cnt > 0
    y_norm = np.where(valid_g[fidx], y / np.maximum(pos_cnt[fidx], 1.0), 0.0)
    fw = np.where(valid_g, w_pos_feed, 0.0)[fidx]

    def obj(preds: np.ndarray, _dtrain=None):
        # Numerically stable per-group softmax
        mx = np.maximum.reduceat(preds, co[:-1])[fidx]
        ex = np.exp(np.clip(preds - mx, -30.0, 30.0))
        sm = np.add.reduceat(ex, co[:-1])[fidx]
        p = ex / np.maximum(sm, 1e-12)
        grad = fw * (p - y_norm)
        hess = fw * np.maximum(p * (1.0 - p), 1e-4)
        return grad, hess

    return obj


def build_feature_matrix(base: np.ndarray, cp: np.ndarray, ex: np.ndarray, fctx: np.ndarray,
                         fr: np.ndarray, m: np.ndarray, idx: np.ndarray, groups: np.ndarray,
                         f_sel: np.ndarray):
    """Fast compact feature matrix for selected top-K rows: [base_z, base_gap, rk_norm, fr, cp_z, ex(189), fctx(10)]."""
    n_r = len(idx)
    d_ex = ex.shape[1]
    d_fc = fctx.shape[1]
    X = np.empty((n_r, 5 + d_ex + d_fc), dtype=np.float32)
    co = np.r_[0, np.cumsum(groups, dtype=np.int64)]
    bs = base[idx].astype(np.float32)
    cps = cp[idx].astype(np.float32)
    # Per-feed base stats & rank
    fidx = np.repeat(np.arange(len(groups), dtype=np.int64), groups)
    b_top = bs[co[:-1]][fidx]
    b_mu = (np.add.reduceat(bs, co[:-1]) / np.maximum(groups, 1))[fidx]
    b_s2 = (np.add.reduceat(bs * bs, co[:-1]) / np.maximum(groups, 1))[fidx]
    b_sd = np.sqrt(np.maximum(b_s2 - b_mu * b_mu, 0.01))
    rk = (np.arange(n_r, dtype=np.float32) - np.repeat(co[:-1], groups)) / np.maximum(np.repeat(groups, groups), 1.0)
    cp_mu = (np.add.reduceat(cps, co[:-1]) / np.maximum(groups, 1))[fidx]
    cp_s2 = (np.add.reduceat(cps * cps, co[:-1]) / np.maximum(groups, 1))[fidx]
    cp_sd = np.sqrt(np.maximum(cp_s2 - cp_mu * cp_mu, 0.0025))

    X[:, 0] = (bs - b_mu) / b_sd
    X[:, 1] = bs - b_top
    X[:, 2] = rk
    X[:, 3] = fr[idx].astype(np.float32)
    X[:, 4] = np.clip((cps - cp_mu) / cp_sd, -5.0, 5.0)
    X[:, 5:5 + d_ex] = ex[idx].astype(np.float32)
    X[:, 5 + d_ex:] = np.repeat(fctx[f_sel], groups, axis=0)
    return X


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    y_v = np.load(NN / "val/target.npy").astype(np.float64)
    m_v = np.load(NN / "val/m.npy").astype(np.int32)
    m_t = np.load(NN / "test/m.npy").astype(np.int32)
    fr_v = (np.load(NN / "val/st_ic.npy") == 0)
    fr_t = (np.load(NN / "test/st_ic.npy") == 0)
    cat_v = np.load(NN / "val/category_id.npy").astype(np.int32)
    cat_t = np.load(NN / "test/category_id.npy").astype(np.int32)
    folds = make_seed42_user_folds(np.load(NN / "val/user_id.npy"), np.load(NN / "val/feed_id.npy"), 5)
    _, _, late_v = val_splits(str(NN))
    all_v = m_v > 0

    live_v = np.load(PACK / "val_live.npy").astype(np.float64)
    live_f = np.load(PACK / "val_live_fwd.npy").astype(np.float64)
    live_t = np.load(PACK / "test_live.npy").astype(np.float64)
    cp_v = np.load(PACK / "val_ls2_cp.npy").astype(np.float32)
    cp_t = np.load(PACK / "test_ls2_cp.npy").astype(np.float32)
    vfctx = np.load(PACK / "val_fctx10.npy").astype(np.float32)
    tfctx = np.load(PACK / "test_fctx10.npy").astype(np.float32)
    Xv_ex = np.load(PACK / "val_meta_v5_ex.npy")  # fp16
    Xt_ex = np.load(PACK / "test_meta_v5_ex.npy")  # fp16

    # Oracle & baseline metrics
    nd0 = ndcg_by_group(y_v, live_v, m_v, (None,))["ndcg"]
    nd0_f = ndcg_by_group(y_v, live_f, m_v, (None,))["ndcg"]
    q0 = float(qsm_loss_np(live_v, y_v, m_v, all_v))
    ql0 = float(qsm_loss_np(live_v, y_v, m_v, late_v))
    qlf0 = float(qsm_loss_np(live_f, y_v, m_v, late_v))
    co_t = np.r_[0, np.cumsum(m_t, dtype=np.int64)]
    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    hit_f = np.add.reduceat((hits_t > 0.5).astype(np.int32), co_t[:-1]) > 0
    nd108_0 = ndcg_by_group(hits_t, live_t, m_t, (None,))["ndcg"][hit_f].mean()

    def run_family(name: str, kind: str, K: int, m_min: int, post_mode: str, n_rounds_max: int = 350):
        tf0 = time.time()
        elig_v = m_v >= m_min
        elig_t = m_t >= m_min
        print(f"\n=== [{name}] kind={kind} K={K} m_min={m_min} elig_v={elig_v.sum()} post={post_mode} ===", flush=True)

        # Build val matrices (standard & causal FWD)
        idx_v, g_v = build_topk_indices(live_v, m_v, K, elig_v)
        f_v = np.flatnonzero(elig_v)
        X_v = build_feature_matrix(live_v, cp_v, Xv_ex, vfctx, fr_v, m_v, idx_v, g_v, f_v)
        yv_k = y_v[idx_v]
        bv_k = live_v[idx_v]

        idx_f, g_f = build_topk_indices(live_f, m_v, K, elig_v)
        X_f = build_feature_matrix(live_f, cp_v, Xv_ex, vfctx, fr_v, m_v, idx_f, g_f, f_v)
        yf_k = y_v[idx_f]
        bf_k = live_f[idx_f]

        # Test matrix
        idx_t, g_t = build_topk_indices(live_t, m_t, K, elig_t)
        f_t = np.flatnonzero(elig_t)
        X_t = build_feature_matrix(live_t, cp_t, Xt_ex, tfctx, fr_t, m_t, idx_t, g_t, f_t)

        # Feed-level row slice helpers on elig_v
        co_e = np.r_[0, np.cumsum(g_v, dtype=np.int64)]
        co_ef = np.r_[0, np.cumsum(g_f, dtype=np.int64)]
        f_folds = folds[elig_v]
        f_late = late_v[elig_v]
        f_m = m_v[elig_v]

        def fit_predict_split(X_all, y_all, b_all, g_all, co_all, tr_fmask, ev_fmask, seed: int, n_est_fixed: int | None = None):
            tr_fi = np.flatnonzero(tr_fmask)
            tr_r = np.concatenate([np.arange(co_all[i], co_all[i + 1]) for i in tr_fi])
            g_tr = g_all[tr_fi]
            w_tr = np.clip((f_m[tr_fi] / 96.0) ** 0.25, 0.7, 1.5)
            obj_fn = make_qsm_obj(g_tr, y_all[tr_r], w_tr)

            if ev_fmask is not None:
                ev_fi = np.flatnonzero(ev_fmask)
                ev_r = np.concatenate([np.arange(co_all[i], co_all[i + 1]) for i in ev_fi])
                g_ev = g_all[ev_fi]
                co_ev = np.r_[0, np.cumsum(g_ev, dtype=np.int64)]
                y_ev = y_all[ev_r]
                pos_ev = np.add.reduceat(y_ev, co_ev[:-1])
                vg_ev = pos_ev > 0
                fidx_ev = np.repeat(np.arange(len(g_ev), dtype=np.int64), g_ev)

                def eval_qsm(preds, _d):
                    mx = np.maximum.reduceat(preds, co_ev[:-1])[fidx_ev]
                    ex_p = np.exp(np.clip(preds - mx, -30.0, 30.0))
                    sm = np.add.reduceat(ex_p, co_ev[:-1])
                    lp = np.log(np.maximum(sm, 1e-12))[fidx_ev] - (preds - mx)
                    # mean negative log prob of positive items per feed
                    loss_g = np.add.reduceat(y_ev * lp, co_ev[:-1]) / np.maximum(pos_ev, 1.0)
                    return "qsm", float(loss_g[vg_ev].mean()), False
            else:
                ev_r = None

            if kind in ("lgb", "lgb_et"):
                dtr = lgb.Dataset(X_all[tr_r], label=y_all[tr_r], init_score=b_all[tr_r], free_raw_data=False)
                params = dict(
                    learning_rate=0.025,
                    num_leaves=15,
                    max_depth=4,
                    min_child_samples=400,
                    subsample=0.75,
                    subsample_freq=1,
                    colsample_bytree=0.22,
                    reg_alpha=15.0,
                    reg_lambda=250.0,
                    extra_trees=(kind == "lgb_et"),
                    n_jobs=16,
                    seed=seed,
                    verbose=-1,
                    objective=obj_fn,
                )
                if ev_r is not None and n_est_fixed is None:
                    dev = lgb.Dataset(X_all[ev_r], label=y_all[ev_r], init_score=b_all[ev_r], reference=dtr, free_raw_data=False)
                    bst = lgb.train(
                        params, dtr, num_boost_round=n_rounds_max,
                        valid_sets=[dev], feval=eval_qsm,
                        callbacks=[lgb.early_stopping(35, verbose=False)],
                    )
                    best_it = max(10, bst.best_iteration)
                    p_ev = bst.predict(X_all[ev_r], num_iteration=best_it)
                    return bst, best_it, ev_r, p_ev
                else:
                    bst = lgb.train(params, dtr, num_boost_round=n_est_fixed or 120)
                    return bst, n_est_fixed or 120, None, None
            elif kind == "xgb":
                dtr = xgb.DMatrix(X_all[tr_r], label=y_all[tr_r], base_margin=b_all[tr_r])
                params = dict(
                    eta=0.025,
                    max_depth=4,
                    min_child_weight=250.0,
                    subsample=0.75,
                    colsample_bytree=0.22,
                    reg_alpha=15.0,
                    reg_lambda=250.0,
                    tree_method="hist",
                    nthread=16,
                    seed=seed,
                    disable_default_eval_metric=1,
                )
                if ev_r is not None and n_est_fixed is None:
                    dev = xgb.DMatrix(X_all[ev_r], label=y_all[ev_r], base_margin=b_all[ev_r])
                    def xgb_eval(preds, d):
                        nm, val, _ = eval_qsm(preds, d)
                        return nm, val
                    bst = xgb.train(
                        params, dtr, num_boost_round=n_rounds_max,
                        obj=obj_fn, evals=[(dev, "ev")], custom_metric=xgb_eval,
                        early_stopping_rounds=35, verbose_eval=False,
                    )
                    best_it = max(10, bst.best_iteration + 1)
                    # output_margin=True returns raw additive delta (no base_score/link!)
                    p_ev = bst.predict(xgb.DMatrix(X_all[ev_r]), iteration_range=(0, best_it), output_margin=True)
                    return bst, best_it, ev_r, p_ev
                else:
                    bst = xgb.train(params, dtr, num_boost_round=n_est_fixed or 120, obj=obj_fn, verbose_eval=False)
                    return bst, n_est_fixed or 120, None, None

        def pred_model(bst, X_in, best_it):
            if kind in ("lgb", "lgb_et"):
                return bst.predict(X_in, num_iteration=best_it)
            return bst.predict(xgb.DMatrix(X_in), iteration_range=(0, best_it), output_margin=True)

        # 1. Strict FWD on LIVE_TRUE_FWD
        dv_fwd = np.zeros_like(live_f)
        for si, sd in enumerate((101, 202)):
            bst_f, bit_f, ev_r, p_ev = fit_predict_split(X_f, yf_k, bf_k, g_f, co_ef, ~f_late, f_late, sd)
            dv_fwd[idx_f[ev_r]] += p_ev / 2.0
            del bst_f

        # 2. 5-fold OOF on exact seed42 folds
        dv_oof = np.zeros_like(live_v)
        dt_5f = np.zeros_like(live_t)
        best_its = []
        for fl in range(5):
            for si, sd in enumerate((300 + fl * 17, 700 + fl * 29)):
                bst, bit, ev_r, p_ev = fit_predict_split(X_v, yv_k, bv_k, g_v, co_e, f_folds != fl, f_folds == fl, sd)
                best_its.append(bit)
                dv_oof[idx_v[ev_r]] += p_ev / 2.0
                dt_5f[idx_t] += pred_model(bst, X_t, bit) / 10.0
                del bst

        # 3. Full-val refit (2 seeds)
        fv_it = max(15, int(round(np.mean(best_its))))
        dt_fv = np.zeros_like(live_t)
        for sd in (1901, 2903):
            bst, _, _, _ = fit_predict_split(X_v, yv_k, bv_k, g_v, co_e, np.ones(len(f_v), dtype=bool), None, sd, n_est_fixed=fv_it)
            dt_fv[idx_t] += pred_model(bst, X_t, fv_it) / 2.0
            del bst
        dt_blend = 0.50 * dt_5f + 0.50 * dt_fv

        # Post-projection invariance!
        def project(arr, ma, fa, cata, elig_f):
            if post_mode == "fresh_warm":
                out = fresh_warm_zero_mean(arr, ma, fa)
            elif post_mode == "wcat_zero_sum":
                out = within_cat_zscore(arr, ma, cata) * max(float(arr[np.repeat(elig_f, ma)].std()), 1e-6)
                # Preserve exact raw magnitude via per-(feed,cat) zero-mean subtraction (no rescaling!)
                out = arr.copy()
                co = np.r_[0, np.cumsum(ma, dtype=np.int64)]
                for fi in np.flatnonzero(elig_f):
                    s, e = int(co[fi]), int(co[fi + 1])
                    cf = cata[s:e]; vf = out[s:e]
                    for cu in np.unique(cf):
                        ix = np.flatnonzero(cf == cu)
                        if len(ix) < 2:
                            vf[ix] = 0.0
                        else:
                            vf[ix] -= vf[ix].mean()
                    out[s:e] = vf
            else:
                out = fc(arr, ma)
            return np.where(np.repeat(elig_f, ma), out, 0.0)

        dv_oof_p = project(dv_oof, m_v, fr_v, cat_v, elig_v)
        dv_fwd_p = project(dv_fwd, m_v, fr_v, cat_v, elig_v)
        dt_5f_p = project(dt_5f, m_t, fr_t, cat_t, elig_t)
        dt_fv_p = project(dt_fv, m_t, fr_t, cat_t, elig_t)
        dt_p = project(dt_blend, m_t, fr_t, cat_t, elig_t)

        # Save
        od = OUT / name
        od.mkdir(parents=True, exist_ok=True)
        np.save(od / "val_oof_delta.npy", dv_oof_p.astype(np.float32))
        np.save(od / "val_fwd_delta.npy", dv_fwd_p.astype(np.float32))
        np.save(od / "test_5f_delta.npy", dt_5f_p.astype(np.float32))
        np.save(od / "test_fullval_delta.npy", dt_fv_p.astype(np.float32))
        np.save(od / "test_pred_delta.npy", dt_p.astype(np.float32))

        # Audit at w = 0.5, 1.0!
        par = 100.0 * dt_p.std() / max(dv_oof_p.std(), 1e-8)
        for w in (0.5, 1.0):
            sv = live_v + w * dv_oof_p
            sf = live_f + w * dv_fwd_p
            st = live_t + w * dt_p
            d = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"] - nd0
            dfw = ndcg_by_group(y_v, sf, m_v, (None,))["ndcg"][late_v].mean() - nd0_f[late_v].mean()
            dq = float(qsm_loss_np(sv, y_v, m_v, all_v)) - q0
            dql = float(qsm_loss_np(sv, y_v, m_v, late_v)) - ql0
            dqlf = float(qsm_loss_np(sf, y_v, m_v, late_v)) - qlf0
            fpos = sum(int(d[folds == k].mean() > 0) for k in range(5))
            nd108 = ndcg_by_group(hits_t, st, m_t, (None,))["ndcg"][hit_f].mean() - nd108_0
            print(f"  [{name} w={w:.1f}] ALL={d.mean():+.5f} f={fpos}/5 LA={d[late_v].mean():+.5f} FWD={dfw:+.5f} M160={d[m_v>160].mean():+.5f} | "
                  f"dQ={dq:+.5f} dQl={dql:+.5f} dQlf={dqlf:+.5f} | 108h={nd108:+.5f} par={par:5.1f}% it={fv_it} ({time.time()-tf0:.0f}s)", flush=True)
        del X_v, X_f, X_t
        gc.collect()

    run_family("lgb_qsm_k96", "lgb", 96, 0, "fresh_warm")
    run_family("lgb_et_qsm_k96", "lgb_et", 96, 0, "fresh_warm")
    run_family("xgb_qsm_k96", "xgb", 96, 0, "fresh_warm")
    run_family("lgb_wcat_long_m100", "lgb_et", 256, 100, "wcat_zero_sum")
    print(f"\n[TreeSniper-v9-DirectOnLIVE] ALL 4 FAMILIES DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
