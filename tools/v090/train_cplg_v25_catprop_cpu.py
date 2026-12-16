#!/usr/bin/env python3
"""v090 PILLAR-3 UPGRADE #2: `CP_LG_v25_CatProp` (Within-Category Transductive Explaining-Away + ExtraTrees + XGB + LGB)!

Upgrades over verified `CP_LG_v24_Omega` (+0.00019 ALL, +0.00085 M>160, -0.00015 Q, -0.00014 Ql above LIVE!):
  1. Adds 6 ZERO-LAG WITHIN-CATEGORY TRANSDUCTIVE EXPLAINING-AWAY FEATURES (`cat_prop6`, strictly zeroed in `X_null`!):
       - `cat_peer_has_fut`    : fraction of OTHER items in the SAME (feed, category) with future impressions
       - `cat_peer_dphi_c1`    : mean `dphi_first_clean` of OTHER items in the SAME (feed, category)
       - `cat_max_dphi_c1`     : max `dphi_first_clean` in the SAME (feed, category)
       - `cat_peer_bayes_pos`  : log1p(sum of positive `bayes_exact_lr` among OTHER items in SAME category!)
       - `bayes_vs_cat_max`    : `bayes_exact_lr - cat_max_bayes_exact_lr` (dominance within same category!)
       - `cat_peer_fav_sim`    : peer mean future `fav+sim` within SAME (feed, category)
     Physics: A future click on a Car in the feed explains away the OTHER 19 Cars (same category), NOT 20 Phones!
  2. Adds LightGBM ExtraTrees (`LGB_ET`) alongside `XGB d7`, `XGB lg63`, and `LGB Leafwise` (4 fast orthogonal models, ~25-30m total!).
  3. Exact 2D `v090` deconfounding + `1/IDCG(K) * M^0.20` smooth-QSM + exact Counterfactual Null-Invariance (`f(X_full) - f(X_null)`)!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "24")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")

import argparse
import gc
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from tools.v080.gpu.train_cplg_v23_round2_gpu import build_features_v23, calibrate_prior_temp
from tools.v090.train_cplg_v24_omega_cpu import compute_2d_deconf_292k, exact_idcg_qsm_obj_factory

OUT80 = ROOT / "scratch/v080"
V070 = ROOT / "scratch/v070_assets"


def compute_cat_prop6(lgv4_64: np.ndarray, m: np.ndarray, cat: np.ndarray, null_transductive: bool = False) -> np.ndarray:
    """Fast vectorized 6 within-(feed, category) transductive explaining-away features (0 when null_transductive=True!)."""
    N = len(cat)
    if null_transductive:
        return np.zeros((N, 6), dtype=np.float32)
    lg = np.nan_to_num(lgv4_64.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    rf = np.repeat(np.arange(len(m), dtype=np.int64), m)
    key = rf * 64 + cat.astype(np.int64)
    ord_k = np.argsort(key, kind="mergesort")
    ks = key[ord_k]
    chg = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1], True])
    st = chg[:-1]
    cnt_g = np.diff(chg).astype(np.float64)
    inv_g = np.repeat(np.arange(len(st), dtype=np.int64), np.diff(chg))
    denom = np.maximum(cnt_g[inv_g] - 1.0, 1.0)
    has_peer = cnt_g[inv_g] >= 2.0

    def _cpeer_mean(v: np.ndarray) -> np.ndarray:
        vs = v[ord_k].astype(np.float64)
        sm = np.add.reduceat(vs, st)[inv_g]
        res = np.where(has_peer, (sm - vs) / denom, 0.0)
        out = np.empty(N, dtype=np.float32); out[ord_k] = res.astype(np.float32)
        return out

    def _cmax(v: np.ndarray) -> np.ndarray:
        vs = v[ord_k].astype(np.float64)
        mx = np.maximum.reduceat(vs, st)[inv_g]
        out = np.empty(N, dtype=np.float32); out[ord_k] = mx.astype(np.float32)
        return out

    b_pos = np.maximum(lg[:, 57].astype(np.float64), 0.0)
    vs_b = b_pos[ord_k]
    sm_b = np.add.reduceat(vs_b, st)[inv_g]
    c_sum_b = np.empty(N, dtype=np.float32)
    c_sum_b[ord_k] = np.log1p(np.maximum(sm_b - vs_b, 0.0)).astype(np.float32)

    cmax_b = _cmax(lg[:, 57])
    return np.column_stack([
        _cpeer_mean(lg[:, 44]),            # cat_peer_has_fut_feed
        _cpeer_mean(lg[:, 52]),            # cat_peer_dphi_first_clean
        _cmax(lg[:, 52]),                  # cat_max_dphi_first_clean
        c_sum_b,                           # cat_peer_sum_bayes_pos
        lg[:, 57] - cmax_b,                # bayes_vs_cat_max
        _cpeer_mean(lg[:, 1] + lg[:, 2]),  # cat_peer_fav_sim
    ]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nn-dir", type=Path, default=ROOT / "artifacts/nn")
    ap.add_argument("--f32-dir", type=Path, default=Path("/data/avito_v042/f32"))
    ap.add_argument("--tg1-dir", type=Path, default=V070 / "transgraph_v1")
    ap.add_argument("--tg2-dir", type=Path, default=OUT80 / "transgraph_v2")
    ap.add_argument("--fids-292k", type=Path, default=ROOT / "runs/v042/causal_292k_graph_ev/feeds_292k.npy")
    ap.add_argument("--deconf-npz", type=Path, default=ROOT / "runs/v090/v090_deconf_tables.npz")
    ap.add_argument("--p-rand", type=Path, default=ROOT / "runs/v090/train_p_rand_v2.npy")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/v090/cplg_v25_catprop")
    ap.add_argument("--m-pow", type=float, default=0.20)
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    _, _, late_v = val_splits(str(a.nn_dir))

    def load_vt(sp: str):
        sd = a.nn_dir / sp
        m = np.load(sd / "m.npy").astype(np.int32)
        y = np.load(sd / "target.npy").astype(np.int8) if (sd / "target.npy").exists() else None
        pr = np.load(a.tg2_dir / f"{sp}_clean_prior.npy").astype(np.float32)
        lg64 = np.load(a.tg2_dir / f"{sp}_lgv4_64.npy").astype(np.float32)
        f1 = np.load(a.f32_dir / f"{sp}_f1.npy"); f2 = np.load(a.f32_dir / f"{sp}_f2.npy")
        f3 = np.load(a.f32_dir / f"{sp}_f3.npy"); f4 = np.load(a.f32_dir / f"{sp}_f4.npy"); f5 = np.load(a.f32_dir / f"{sp}_f5.npy")
        cat = np.load(sd / "category_id.npy"); stic = np.load(sd / "st_ic.npy")
        Xf = np.hstack([build_features_v23(lg64, m, pr, f1, f2, f3, f4, f5, cat, stic, False), compute_cat_prop6(lg64, m, cat, False)])
        Xn = np.hstack([build_features_v23(lg64, m, pr, f1, f2, f3, f4, f5, cat, stic, True),  compute_cat_prop6(lg64, m, cat, True)])
        return m, y, pr, Xf, Xn

    vm, vy, vpr, Xv_f, Xv_n = load_vt("val")
    tm, _, tpr, Xt_f, Xt_n = load_vt("test")

    m292 = np.load(a.tg1_dir / "train_292k_m.npy").astype(np.int32)
    y292 = np.load(a.tg1_dir / "train_292k_y.npy").astype(np.int8)
    ws = np.load(a.tg2_dir / "train_292k_win_shard_4d.npy")
    fids292 = np.load(a.fids_292k).astype(np.int64)
    pr292_raw = np.load(a.tg2_dir / "train_292k_clean_prior.npy").astype(np.float32)
    off_292k = compute_2d_deconf_292k(a.nn_dir, a.deconf_npz, a.p_rand, fids292, m292)

    ok_f = ws >= 0
    tr_f = np.flatnonzero(ok_f & ((ws % 6) != 0))
    ho_f = np.flatnonzero(ok_f & ((ws % 6) == 0))
    co292 = np.r_[0, np.cumsum(m292, dtype=np.int64)]
    tr_sample_rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in tr_f[:40000]])
    T_opt = calibrate_prior_temp(pr292_raw[tr_sample_rows], y292[tr_sample_rows], m292[tr_f[:40000]], offset=off_292k[tr_sample_rows])
    pr292 = (pr292_raw * T_opt).astype(np.float32)

    lg292 = np.load(a.tg2_dir / "train_292k_lgv4_64.npy")
    cat292 = np.load(a.tg1_dir / "train_292k_cat.npy")
    X292 = np.hstack([
        build_features_v23(
            lg292, m292, pr292,
            np.load(a.tg1_dir / "train_292k_f1.npy"), np.load(a.tg1_dir / "train_292k_f2.npy"),
            np.load(a.tg1_dir / "train_292k_f3.npy"), np.load(a.tg1_dir / "train_292k_f4.npy"),
            np.load(a.tg1_dir / "train_292k_f5.npy"), cat292, np.load(a.tg1_dir / "train_292k_stic.npy"), False,
        ),
        compute_cat_prop6(lg292, m292, cat292, False),
    ])
    del lg292, cat292; gc.collect()

    def slice_feeds(fids):
        rows = np.concatenate([np.arange(co292[f], co292[f + 1], dtype=np.int64) for f in fids])
        return m292[fids], y292[rows], pr292[rows], X292[rows], rows

    tr_m, tr_y, tr_pr, X_tr, tr_rows = slice_feeds(tr_f)
    ho_m, ho_y, ho_pr, X_ho_f, ho_rows = slice_feeds(ho_f)
    X_ho_n = X_ho_f.copy(); X_ho_n[:, 16:] = 0.0
    del X292; gc.collect()

    tr_pr_fit = (tr_pr + off_292k[tr_rows]).astype(np.float32)
    ho_pr_fit = (ho_pr + off_292k[ho_rows]).astype(np.float32)
    print(f"[CP_LG_v25_CatProp] T_opt={T_opt:.4f} X_dim={X_tr.shape[1]} (90 + 6 cat_prop!) ({time.time()-t0:.1f}s)", flush=True)

    obj_tr = exact_idcg_qsm_obj_factory(tr_m, tr_y, m_pow=a.m_pow)
    def eval_ho_qsm(preds, dmat):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0))
    def eval_lgb(preds, dset):
        return "qsm", float(qsm_loss_np(preds.astype(np.float64), ho_y, ho_m, ho_m > 0)), False

    # 1. XGBoost (d7 + lg63)
    dtr = xgb.QuantileDMatrix(X_tr, label=tr_y.astype(np.float32), max_bin=256); dtr.set_base_margin(tr_pr_fit)
    dho = xgb.QuantileDMatrix(X_ho_f, label=ho_y.astype(np.float32), ref=dtr, max_bin=256); dho.set_base_margin(ho_pr_fit)
    xgb_v = np.zeros(len(vy), dtype=np.float64); xgb_t = np.zeros(len(tpr), dtype=np.float64)
    for nm, p in [
        ("d7", dict(max_depth=7, grow_policy="depthwise", min_child_weight=80.0, subsample=0.80, colsample_bytree=0.72, reg_lambda=25.0, eta=0.04, seed=951)),
        ("lg63", dict(max_depth=0, max_leaves=63, grow_policy="lossguide", min_child_weight=100.0, subsample=0.80, colsample_bytree=0.72, reg_lambda=30.0, eta=0.04, seed=952)),
    ]:
        t1 = time.time()
        bst = xgb.train(dict(tree_method="hist", device="cpu", nthread=a.threads, max_bin=256, disable_default_eval_metric=1, **p),
                        dtr, num_boost_round=1600, obj=obj_tr, custom_metric=eval_ho_qsm, evals=[(dho, "clone")], early_stopping_rounds=70, verbose_eval=200)
        bi = bst.best_iteration + 1
        d_ho = bst.inplace_predict(X_ho_f, iteration_range=(0, bi)) - bst.inplace_predict(X_ho_n, iteration_range=(0, bi))
        d_v = bst.inplace_predict(Xv_f, iteration_range=(0, bi)) - bst.inplace_predict(Xv_n, iteration_range=(0, bi))
        d_t = bst.inplace_predict(Xt_f, iteration_range=(0, bi)) - bst.inplace_predict(Xt_n, iteration_range=(0, bi))
        xgb_v += 0.5 * d_v; xgb_t += 0.5 * d_t
        print(f"  [XGB-v25 {nm:4s} it={bi} {time.time()-t1:.0f}s] CLONE Q={qsm_loss_np(ho_pr_fit+d_ho,ho_y,ho_m,ho_m>0):.5f} | VAL ALL={ndcg_by_group(vy,vpr+d_v,vm,(None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+d_v,vy,vm,vm>0):.5f} Ql={qsm_loss_np(vpr+d_v,vy,vm,late_v):.5f}", flush=True)
    del dtr, dho; gc.collect()
    np.save(a.out / "val_v25_xgb_qsm.npy", xgb_v.astype(np.float32))
    np.save(a.out / "test_v25_xgb_qsm.npy", xgb_t.astype(np.float32))

    # 2. LightGBM Leafwise + LightGBM ExtraTrees!
    ds_tr = lgb.Dataset(X_tr, label=tr_y.astype(np.float32), init_score=tr_pr_fit, free_raw_data=False)
    ds_ho = lgb.Dataset(X_ho_f, label=ho_y.astype(np.float32), init_score=ho_pr_fit, reference=ds_tr, free_raw_data=False)
    out_l = {}
    for nm, extra, nl, sd in [("lgb", False, 63, 953), ("lgb_et", True, 95, 954)]:
        t1 = time.time()
        bst_l = lgb.train(
            dict(objective=obj_tr, learning_rate=0.045, num_leaves=nl, extra_trees=extra, min_child_samples=400,
                 subsample=0.80, subsample_freq=1, colsample_bytree=0.72, reg_lambda=25.0,
                 num_threads=a.threads, seed=sd, verbose=-1),
            ds_tr, num_boost_round=1600, valid_sets=[ds_ho], valid_names=["clone"],
            feval=eval_lgb, callbacks=[lgb.early_stopping(70, verbose=False), lgb.log_evaluation(200)],
        )
        bi = bst_l.best_iteration
        dh = bst_l.predict(X_ho_f, num_iteration=bi) - bst_l.predict(X_ho_n, num_iteration=bi)
        dv = bst_l.predict(Xv_f, num_iteration=bi) - bst_l.predict(Xv_n, num_iteration=bi)
        dt = bst_l.predict(Xt_f, num_iteration=bi) - bst_l.predict(Xt_n, num_iteration=bi)
        np.save(a.out / f"val_v25_{nm}_qsm.npy", dv.astype(np.float32))
        np.save(a.out / f"test_v25_{nm}_qsm.npy", dt.astype(np.float32))
        out_l[nm] = (dv, dt)
        print(f"  [LGB-v25 {nm:6s} it={bi} {time.time()-t1:.0f}s] CLONE Q={qsm_loss_np(ho_pr_fit+dh,ho_y,ho_m,ho_m>0):.5f} | VAL ALL={ndcg_by_group(vy,vpr+dv,vm,(None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+dv,vy,vm,vm>0):.5f} Ql={qsm_loss_np(vpr+dv,vy,vm,late_v):.5f}", flush=True)
    del ds_tr, ds_ho; gc.collect()

    ens_v = 0.35 * xgb_v + 0.35 * out_l["lgb"][0] + 0.30 * out_l["lgb_et"][0]
    ens_t = 0.35 * xgb_t + 0.35 * out_l["lgb"][1] + 0.30 * out_l["lgb_et"][1]
    np.save(a.out / "val_v25_ens_qsm.npy", ens_v.astype(np.float32))
    np.save(a.out / "test_v25_ens_qsm.npy", ens_t.astype(np.float32))
    print(f"\n[DONE CP_LG_v25_CatProp in {(time.time()-t0)/60:.1f}m] VAL ALL={ndcg_by_group(vy,vpr+ens_v,vm,(None,))['ndcg'].mean():.5f} Q={qsm_loss_np(vpr+ens_v,vy,vm,vm>0):.5f} Ql={qsm_loss_np(vpr+ens_v,vy,vm,late_v):.5f}", flush=True)


if __name__ == "__main__":
    main()
