#!/usr/bin/env python3
"""v090 TreeSniper-v9b-Slate: 3-Family (LGB-ET + Fixed XGB + CatBoost QuerySoftMax) Direct-on-LIVE Suite.

Upgrades over TreeSniper-v9:
  1. Appends 20 brand-new ZERO-VAL-LABEL `slate_intent20` features (TRAIN-verified `(event_type, event_source)`
     High/Low Intent similarities in Content-128 & BehavMetric-256 + Slate Higher-Rank Cannibalization +
     Within-Category LIVE Rank & Margins) -> 209 ultra-clean zero-leak features!
  2. Fixes XGBoost `output_margin=True` so XGB QSM residuals are exact raw additive deltas!
  3. Adds **CatBoost `QuerySoftMax`** (symmetric oblivious trees with `baseline = LIVE`) for genuine
     3-family tree diversity (LGB-ET + XGB + CatBoost)!
  4. Evaluates BOTH raw and CP-orthogonal + Top-16 Fresh/Warm Shielded deltas on LIVE + 108-hit test oracle!

Saves to `runs/v090/treesniper_v9b_slate/`.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "16")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "16")

import gc
import sys
import time
from pathlib import Path

from catboost import CatBoostRanker, Pool
import lightgbm as lgb
import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NN = ROOT / "artifacts/nn"
PACK = ROOT / "runs/v090/meta_v5_pack"
OUT = ROOT / "runs/v090/treesniper_v9b_slate"

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.audit_v051_gen6_gate import audit_top1_flips_pub
from tools.make_sub_v043 import fc
from tools.plateau_lib import ld as plateau_ld
from tools.v060.train_top32_ndcg_reranker_gpu import make_seed42_user_folds
from tools.v090.finalize_v090_omega_sub import fresh_warm_zero_mean
from tools.v090.train_treesniper_v9_direct_live import (
    build_feature_matrix,
    build_topk_indices,
    make_qsm_obj,
)
from tools.v090.wave2a_final_sweep_and_export import Wave2AWorkspace, topk_fw_align


def wcat_zero_mean_raw(arr: np.ndarray, ma: np.ndarray, cata: np.ndarray, elig_f: np.ndarray) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.float64)
    co = np.r_[0, np.cumsum(ma, dtype=np.int64)]
    for fi in np.flatnonzero(elig_f):
        s, e = int(co[fi]), int(co[fi + 1])
        cf = cata[s:e]
        vf = arr[s:e].copy()
        for cu in np.unique(cf):
            ix = np.flatnonzero(cf == cu)
            if len(ix) < 2:
                vf[ix] = 0.0
            else:
                vf[ix] -= vf[ix].mean()
        out[s:e] = vf
    return out


def cp_fw_shield_val_only(dv, df, dt, live_v, live_f, live_t, cp_v, cp_t, m_v, m_t, fr_v, fr_t, k_fw=16):
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    top_v = np.zeros(len(dv), dtype=bool)
    for fi in range(len(m_v)):
        s, e = int(co_v[fi]), int(co_v[fi + 1])
        kk = min(k_fw, e - s)
        idx = np.argpartition(-live_v[s:e], kk - 1)[:kk]
        top_v[s + idx] = True
    c0 = cp_v[top_v] - cp_v[top_v].mean()
    d0 = dv[top_v] - dv[top_v].mean()
    beta = float(np.dot(d0, c0) / max(np.dot(c0, c0), 1e-8))
    if beta < 0:
        dv = dv - beta * cp_v
        df = df - beta * cp_v
        dt = dt - beta * cp_t
    dv = topk_fw_align(dv, live_v, m_v, fr_v, topk=k_fw)
    df = topk_fw_align(df, live_f, m_v, fr_v, topk=k_fw)
    dt = topk_fw_align(dt, live_t, m_t, fr_t, topk=k_fw)
    return dv, df, dt, beta


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    ws = Wave2AWorkspace()
    y_v, m_v, m_t, fr_v, fr_t = ws.y_v, ws.m_v, ws.m_t, ws.fr_v, ws.fr_t
    cat_v = ws.vcat
    cat_t = np.load(NN / "test/category_id.npy").astype(np.int32)
    folds = ws.folds
    late_v, all_v = ws.late_v, ws.all_v
    pub_f, f5_t, cp5_t = ws.ctx["pub_f"], ws.ctx["f5_t"], ws.A["cp5_t"]

    live_v = np.load(PACK / "val_live.npy").astype(np.float64)
    live_f = np.load(PACK / "val_live_fwd.npy").astype(np.float64)
    live_t = np.load(PACK / "test_live.npy").astype(np.float64)
    cp_v = np.load(PACK / "val_ls2_cp.npy").astype(np.float32)
    cp_t = np.load(PACK / "test_ls2_cp.npy").astype(np.float32)
    vfctx = np.load(PACK / "val_fctx10.npy").astype(np.float32)
    tfctx = np.load(PACK / "test_fctx10.npy").astype(np.float32)

    # Concatenate 189-col pack + 20-col slate_intent20 -> 209 features!
    Xv_ex = np.hstack([np.load(PACK / "val_meta_v5_ex.npy"), np.load(PACK / "val_slate_intent20.npy")])
    Xt_ex = np.hstack([np.load(PACK / "test_meta_v5_ex.npy"), np.load(PACK / "test_slate_intent20.npy")])
    print(f"[TS9b-Slate] Loaded 209-col features: val={Xv_ex.shape} test={Xt_ex.shape}", flush=True)

    co_t = np.r_[0, np.cumsum(m_t, dtype=np.int64)]
    hits_t = plateau_ld("A_hits_t").astype(np.float64)
    hit_f = np.add.reduceat((hits_t > 0.5).astype(np.int32), co_t[:-1]) > 0
    nd108_0 = ndcg_by_group(hits_t, live_t, m_t, (None,))["ndcg"][hit_f].mean()

    def run_family(name: str, kind: str, K: int, m_min: int, post_mode: str):
        tf0 = time.time()
        elig_v = m_v >= m_min
        elig_t = m_t >= m_min
        print(f"\n=== [{name}] kind={kind} K={K} m_min={m_min} elig_v={elig_v.sum()} post={post_mode} ===", flush=True)

        idx_v, g_v = build_topk_indices(live_v, m_v, K, elig_v)
        f_v = np.flatnonzero(elig_v)
        X_v = build_feature_matrix(live_v, cp_v, Xv_ex, vfctx, fr_v, m_v, idx_v, g_v, f_v)
        yv_k = y_v[idx_v]; bv_k = live_v[idx_v]

        idx_f, g_f = build_topk_indices(live_f, m_v, K, elig_v)
        X_f = build_feature_matrix(live_f, cp_v, Xv_ex, vfctx, fr_v, m_v, idx_f, g_f, f_v)
        yf_k = y_v[idx_f]; bf_k = live_f[idx_f]

        idx_t, g_t = build_topk_indices(live_t, m_t, K, elig_t)
        f_t = np.flatnonzero(elig_t)
        X_t = build_feature_matrix(live_t, cp_t, Xt_ex, tfctx, fr_t, m_t, idx_t, g_t, f_t)

        co_e = np.r_[0, np.cumsum(g_v, dtype=np.int64)]
        co_ef = np.r_[0, np.cumsum(g_f, dtype=np.int64)]
        f_folds = folds[elig_v]
        f_late = late_v[elig_v]
        f_m = m_v[elig_v]
        gid_t = np.repeat(np.arange(len(g_t), dtype=np.int32), g_t)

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
                    loss_g = np.add.reduceat(y_ev * lp, co_ev[:-1]) / np.maximum(pos_ev, 1.0)
                    return "qsm", float(loss_g[vg_ev].mean()), False
            else:
                ev_r = None

            if kind == "lgb_et":
                dtr = lgb.Dataset(X_all[tr_r], label=y_all[tr_r], init_score=b_all[tr_r], free_raw_data=False)
                params = dict(
                    learning_rate=0.025, num_leaves=15, max_depth=4, min_child_samples=400,
                    subsample=0.75, subsample_freq=1, colsample_bytree=0.20,
                    reg_alpha=15.0, reg_lambda=280.0, extra_trees=True,
                    n_jobs=16, seed=seed, verbose=-1, objective=obj_fn,
                )
                if ev_r is not None and n_est_fixed is None:
                    dev = lgb.Dataset(X_all[ev_r], label=y_all[ev_r], init_score=b_all[ev_r], reference=dtr, free_raw_data=False)
                    bst = lgb.train(params, dtr, num_boost_round=350, valid_sets=[dev], feval=eval_qsm,
                                    callbacks=[lgb.early_stopping(35, verbose=False)])
                    bit = max(10, bst.best_iteration)
                    return bst, bit, ev_r, bst.predict(X_all[ev_r], num_iteration=bit)
                bst = lgb.train(params, dtr, num_boost_round=n_est_fixed or 120)
                return bst, n_est_fixed or 120, None, None

            elif kind == "xgb":
                dtr = xgb.DMatrix(X_all[tr_r], label=y_all[tr_r], base_margin=b_all[tr_r])
                params = dict(
                    eta=0.025, max_depth=4, min_child_weight=280.0,
                    subsample=0.75, colsample_bytree=0.20,
                    reg_alpha=15.0, reg_lambda=300.0,
                    tree_method="hist", nthread=16, seed=seed, disable_default_eval_metric=1,
                )
                if ev_r is not None and n_est_fixed is None:
                    dev = xgb.DMatrix(X_all[ev_r], label=y_all[ev_r], base_margin=b_all[ev_r])
                    bst = xgb.train(params, dtr, num_boost_round=350, obj=obj_fn, evals=[(dev, "ev")],
                                    custom_metric=lambda p, d: eval_qsm(p, d)[:2],
                                    early_stopping_rounds=35, verbose_eval=False)
                    bit = max(10, bst.best_iteration + 1)
                    # CRITICAL FIX: subtract base_margin using DMatrix with base_margin=0 & output_margin=True!
                    d_zero = xgb.DMatrix(X_all[ev_r], base_margin=np.zeros(len(ev_r), dtype=np.float32))
                    p_ev = bst.predict(d_zero, iteration_range=(0, bit), output_margin=True)
                    return bst, bit, ev_r, p_ev
                bst = xgb.train(params, dtr, num_boost_round=n_est_fixed or 120, obj=obj_fn, verbose_eval=False)
                return bst, n_est_fixed or 120, None, None

            elif kind == "cb":
                gid_tr = np.repeat(np.arange(len(g_tr), dtype=np.int32), g_tr)
                w_row_tr = np.repeat(w_tr, g_tr).astype(np.float32)
                p_tr = Pool(X_all[tr_r], label=y_all[tr_r], group_id=gid_tr, baseline=b_all[tr_r], weight=w_row_tr)
                n_it = n_est_fixed if n_est_fixed is not None else 450
                cb = CatBoostRanker(
                    loss_function="QuerySoftMax",
                    eval_metric="QuerySoftMax",
                    iterations=n_it,
                    learning_rate=0.03,
                    depth=5,
                    l2_leaf_reg=180.0,
                    rsm=0.22,
                    random_strength=1.5,
                    subsample=0.75,
                    bootstrap_type="Bernoulli",
                    thread_count=16,
                    random_seed=seed,
                    verbose=0,
                )
                if ev_r is not None and n_est_fixed is None:
                    gid_ev = np.repeat(np.arange(len(g_ev), dtype=np.int32), g_ev)
                    p_ev_pool = Pool(X_all[ev_r], label=y_all[ev_r], group_id=gid_ev, baseline=b_all[ev_r])
                    cb.fit(p_tr, eval_set=p_ev_pool, early_stopping_rounds=45, use_best_model=True)
                    bit = max(15, cb.get_best_iteration() + 1)
                    # Predict pure delta (baseline=0)!
                    p_ev = cb.predict(Pool(X_all[ev_r], group_id=gid_ev))
                    return cb, bit, ev_r, p_ev
                cb.fit(p_tr)
                return cb, n_it, None, None

        def pred_model(bst, X_in, bit):
            if kind == "lgb_et":
                return bst.predict(X_in, num_iteration=bit)
            if kind == "xgb":
                d_z = xgb.DMatrix(X_in, base_margin=np.zeros(len(X_in), dtype=np.float32))
                return bst.predict(d_z, iteration_range=(0, bit), output_margin=True)
            return bst.predict(Pool(X_in, group_id=gid_t))

        # 1. Strict FWD on LIVE_TRUE_FWD
        dv_fwd = np.zeros_like(live_f)
        for sd in (101, 202):
            bst_f, bit_f, ev_r, p_ev = fit_predict_split(X_f, yf_k, bf_k, g_f, co_ef, ~f_late, f_late, sd)
            dv_fwd[idx_f[ev_r]] += p_ev / 2.0
            del bst_f

        # 2. 5-fold OOF
        dv_oof = np.zeros_like(live_v)
        dt_5f = np.zeros_like(live_t)
        best_its = []
        for fl in range(5):
            for sd in (300 + fl * 17, 700 + fl * 29):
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

        # Post-projection
        if post_mode == "wcat_zero_sum":
            dv_p = wcat_zero_mean_raw(dv_oof, m_v, cat_v, elig_v)
            df_p = wcat_zero_mean_raw(dv_fwd, m_v, cat_v, elig_v)
            dt_5_p = wcat_zero_mean_raw(dt_5f, m_t, cat_t, elig_t)
            dt_fv_p = wcat_zero_mean_raw(dt_fv, m_t, cat_t, elig_t)
            dt_p = wcat_zero_mean_raw(dt_blend, m_t, cat_t, elig_t)
        else:
            dv_p = np.where(np.repeat(elig_v, m_v), fresh_warm_zero_mean(dv_oof, m_v, fr_v), 0.0)
            df_p = np.where(np.repeat(elig_v, m_v), fresh_warm_zero_mean(dv_fwd, m_v, fr_v), 0.0)
            dt_5_p = np.where(np.repeat(elig_t, m_t), fresh_warm_zero_mean(dt_5f, m_t, fr_t), 0.0)
            dt_fv_p = np.where(np.repeat(elig_t, m_t), fresh_warm_zero_mean(dt_fv, m_t, fr_t), 0.0)
            dt_p = np.where(np.repeat(elig_t, m_t), fresh_warm_zero_mean(dt_blend, m_t, fr_t), 0.0)

        od = OUT / name
        od.mkdir(parents=True, exist_ok=True)
        np.save(od / "val_oof_delta.npy", dv_p.astype(np.float32))
        np.save(od / "val_fwd_delta.npy", df_p.astype(np.float32))
        np.save(od / "test_5f_delta.npy", dt_5_p.astype(np.float32))
        np.save(od / "test_fullval_delta.npy", dt_fv_p.astype(np.float32))
        np.save(od / "test_pred_delta.npy", dt_p.astype(np.float32))

        # Audit BOTH raw & CP+Top16-FW shielded!
        dvs, dfs, dts, beta = cp_fw_shield_val_only(dv_p, df_p, dt_p, live_v, live_f, live_t, cp_v, cp_t, m_v, m_t, fr_v, fr_t, k_fw=16)
        if m_min > 0:
            dvs = np.where(np.repeat(elig_v, m_v), dvs, 0.0)
            dfs = np.where(np.repeat(elig_v, m_v), dfs, 0.0)
            dts = np.where(np.repeat(elig_t, m_t), dts, 0.0)
        for tag, xv, xf, xt, w in [("RAW", dv_p, df_p, dt_p, 0.5), ("SHLD", dvs, dfs, dts, 0.6)]:
            sv = fc(live_v + w * xv, m_v); sf = fc(live_f + w * xf, m_v); st = fc(live_t + w * xt, m_t)
            d = ndcg_by_group(y_v, sv, m_v, (None,))["ndcg"] - ws.nd_l
            dfw = ndcg_by_group(y_v, sf, m_v, (None,))["ndcg"][late_v].mean() - ws.nd_lf[late_v].mean()
            dq = float(qsm_loss_np(sv, y_v, m_v, all_v)) - ws.q_l0
            dql = float(qsm_loss_np(sv, y_v, m_v, late_v)) - ws.ql_l0
            dqlf = float(qsm_loss_np(sf, y_v, m_v, late_v)) - ws.qlf_l0
            fpos = sum(int(d[folds == k].mean() > 0) for k in range(5))
            fl = audit_top1_flips_pub(st, live_t, m_t, pub_f, f5_t, cp5_t, fr_t)
            nd108 = ndcg_by_group(hits_t, st, m_t, (None,))["ndcg"][hit_f].mean() - nd108_0
            par = 100.0 * xt.std() / max(xv.std(), 1e-8)
            print(f"  [{name:22s} {tag:4s} w={w:.1f}] ALL={d.mean():+.5f} f={fpos}/5 LA={d[late_v].mean():+.5f} FWD={dfw:+.5f} M160={d[m_v>160].mean():+.5f} | "
                  f"dQ={dq:+.5f} dQl={dql:+.5f} dQlf={dqlf:+.5f} | 108h={nd108:+.5f} par={par:5.1f}% dcp={fl['dcp']:+.3f} dfr={fl['dfr']:+5.2f}% beta={beta:+.4f} it={fv_it} ({time.time()-tf0:.0f}s)", flush=True)
        del X_v, X_f, X_t
        gc.collect()

    run_family("xgb_slate_qsm_k96", "xgb", 96, 0, "fresh_warm")
    run_family("cb_slate_qsm_k96", "cb", 96, 0, "fresh_warm")
    run_family("lgb_et_slate_qsm_k96", "lgb_et", 96, 0, "fresh_warm")
    run_family("xgb_slate_wcat_m100", "xgb", 256, 100, "wcat_zero_sum")
    run_family("lgb_et_slate_wcat_m100", "lgb_et", 256, 100, "wcat_zero_sum")
    print(f"\n[TreeSniper-v9b-Slate] ALL 5 FAMILIES DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
