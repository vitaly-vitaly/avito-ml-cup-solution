"""Fast L40S GPU Zero-Drift Nonlinear Residual Reranker Suite over ALL breakthrough feature banks:
  - Global Signals v1..v4 + 584M ev10
  - Exact Sparse Graph KNN v1 + v2 + v3 + v4 (RP3beta b90 +6.55σ!)
  - GPU Exact Semantic-Twin (100% fresh st_ic==0 coverage, 99.9% val/test parity!)
  - pos_heads_12 + safe within-feed slate context!

Runs GPU CatBoost QuerySoftMax (d4/d5/d6), GPU XGBoost logistic/rank:ndcg residual, and LightGBM Soft-NDCG in ~3 min on L40S!
Strict 5-fold USER-GROUPED CV + strict forward chronological check (fit+tune -> unseen late!) + val/test std parity!
"""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from avito.seqrank import feed_hash_fold
from tools.f5_future import fit_init
from tools.make_sub3 import zscore
from tools.score_global_choices import paired, splits


def user_grouped_folds(feed_ids, user_ids, n_folds=5, seed=42):
    keys = np.where(user_ids > 0, user_ids.astype(np.int64), -1 - feed_ids.astype(np.int64))
    return feed_hash_fold(keys.astype(np.uint64), n_folds, seed=seed)


def soft_target(y, sizes):
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    k = np.add.reduceat(y, starts).astype(np.int64)
    idcg = np.r_[1.0, np.cumsum(1.0 / np.log2(np.arange(2, int(k.max()) + 2)))]
    return (y / np.repeat(idcg[k], sizes)).astype(np.float64)


def qsm_loss(scores, y, m, mask):
    st = np.r_[0, np.cumsum(m)[:-1]]
    pos = np.add.reduceat(y, st)
    ok = mask & (pos > 0)
    rm = np.repeat(ok, m)
    sf = scores[rm].astype(np.float64)
    yf = y[rm].astype(np.float64)
    mf = m[ok]
    stf = np.r_[0, np.cumsum(mf)[:-1]]
    pf = np.repeat(pos[ok], mf)
    mx = np.repeat(np.maximum.reduceat(sf, stf), mf)
    sm = np.repeat(np.add.reduceat(np.exp(sf - mx), stf), mf)
    return float(-np.sum((yf / pf) * ((sf - mx) - np.log(sm))) / len(mf))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True, help="NPZ bundle with Xv, Xt, base_v, base_t, base_v_eval, s37_v, y_v, m_v, m_t, uid_v, fid_v")
    ap.add_argument("--out", type=Path, default=Path("runs/v042/nonlinear_qsm_gpu"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    D = np.load(a.bundle)
    Xv, Xt = D["Xv"].astype(np.float32), D["Xt"].astype(np.float32)
    base_v = D["base_v"].astype(np.float64)            # clean base (without +1e3 hits) for training residuals
    base_v_eval = D["base_v_eval"].astype(np.float64)  # full base (with +1e3 hits - 3*neg) for NDCG eval
    s37_v = D["s37_v"].astype(np.float64)
    y_v, m_v, m_t = D["y_v"], D["m_v"], D["m_t"]
    uid_v, fid_v = D["uid_v"], D["fid_v"]

    fit_v, tune_v, late_v = splits()
    llong_v = late_v & (m_v > 150)
    folds = user_grouped_folds(fid_v, uid_v, n_folds=5, seed=42)
    row_fold = np.repeat(folds, m_v)
    gid_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
    gid_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)
    r_ft = np.repeat(fit_v | tune_v, m_v)
    r_la = np.repeat(late_v, m_v)
    nd37 = ndcg_by_group(y_v, s37_v, m_v, (None,))["ndcg"]
    qa0 = qsm_loss(base_v, y_v, m_v, m_v > 0)
    ql0 = qsm_loss(base_v, y_v, m_v, late_v)
    qll0 = qsm_loss(base_v, y_v, m_v, llong_v)
    print(f"Loaded GPU Nonlinear QSM bundle: Xv={Xv.shape}, Xt={Xt.shape} | v037={nd37.mean():.6f} | base QSM all={qa0:.5f} late={ql0:.5f} ll={qll0:.5f}", flush=True)

    def audit(tag, oof_r, tst_r, fwd_la, t1):
        nd = ndcg_by_group(y_v, base_v_eval + oof_r, m_v, (None,))["ndcg"]
        ff = np.zeros_like(oof_r); ff[r_la] = fwd_la
        ndf = ndcg_by_group(y_v, base_v_eval + ff, m_v, (None,))["ndcg"]
        qa = qsm_loss(base_v + oof_r, y_v, m_v, m_v > 0)
        ql = qsm_loss(base_v + oof_r, y_v, m_v, late_v)
        qll = qsm_loss(base_v + oof_r, y_v, m_v, llong_v)
        qfwd = qsm_loss(base_v + ff, y_v, m_v, late_v)
        p = paired(nd, nd37, m_v > 0)
        print(
            f"  [{tag:18s}] ({time.time()-t1:4.0f}s) | QSM: all={qa:.5f}({qa-qa0:+.5f}) late={ql:.5f}({ql-ql0:+.5f}) fwdL={qfwd:.5f}({qfwd-ql0:+.5f}) ll={qll:.5f} | "
            f"val={nd.mean():.6f} (vs37 {p['delta']:+.6f} CI[{p['cluster_ci95'][0]:+.5f},{p['cluster_ci95'][1]:+.5f}]) | "
            f"FWD->late={ndf[late_v].mean()-nd37[late_v].mean():+.5f} (ll={ndf[llong_v].mean()-nd37[llong_v].mean():+.5f}) | "
            f"std v/t={oof_r.std():.4f}/{tst_r.std():.4f} ({100*tst_r.std()/max(oof_r.std(),1e-9):.1f}%)",
            flush=True,
        )
        np.save(a.out / f"val_{tag}.npy", oof_r.astype(np.float32))
        np.save(a.out / f"test_{tag}.npy", tst_r.astype(np.float32))
        np.save(a.out / f"fwdlate_{tag}.npy", fwd_la.astype(np.float32))

    # 1. GPU CatBoost QuerySoftMax (d4, d5, d6)
    p_t0 = Pool(Xt, group_id=gid_t, baseline=np.zeros(len(Xt), np.float64))
    p_la0 = Pool(Xv[r_la], group_id=gid_v[r_la], baseline=np.zeros(int(r_la.sum()), np.float64))
    p_ft = Pool(Xv[r_ft], label=y_v[r_ft], group_id=gid_v[r_ft], baseline=base_v[r_ft])

    for tag, depth, iters, lr, l2, seeds in [
        ("GPU_CB_QSM_d4", 4, 700, 0.030, 50.0, (101, 102)),
        ("GPU_CB_QSM_d5", 5, 600, 0.025, 70.0, (201, 202)),
        ("GPU_CB_QSM_d6", 6, 500, 0.022, 90.0, (301, 302)),
    ]:
        t1 = time.time()
        oof, tst, fwd = np.zeros(len(y_v)), np.zeros(len(Xt)), np.zeros(int(r_la.sum()))
        for sd in seeds:
            for k in range(5):
                tr, te = row_fold != k, row_fold == k
                ptr = Pool(Xv[tr], label=y_v[tr], group_id=gid_v[tr], baseline=base_v[tr])
                pte = Pool(Xv[te], group_id=gid_v[te], baseline=np.zeros(int(te.sum()), np.float64))
                cb = CatBoostRanker(
                    loss_function="QuerySoftMax", iterations=iters, learning_rate=lr, depth=depth,
                    l2_leaf_reg=l2, border_count=128, task_type="GPU", random_seed=sd * 10 + k, verbose=0,
                )
                cb.fit(ptr)
                oof[te] += cb.predict(pte) / len(seeds)
                tst += cb.predict(p_t0) / (5.0 * len(seeds))
            cb_f = CatBoostRanker(
                loss_function="QuerySoftMax", iterations=iters, learning_rate=lr, depth=depth,
                l2_leaf_reg=l2, border_count=128, task_type="GPU", random_seed=sd * 10 + 99, verbose=0,
            )
            cb_f.fit(p_ft)
            fwd += cb_f.predict(p_la0) / len(seeds)
        audit(tag, oof, tst, fwd, t1)

    # 2. GPU XGBoost Residual Logistic (d4 & d5, high regularization!)
    cal_b = minimize(lambda w: np.mean(np.logaddexp(0, w[0] * base_v + w[1]) - y_v * (w[0] * base_v + w[1])), [1.0, -3.5], method="BFGS").x
    init_x = cal_b[0] * base_v + cal_b[1]
    dt = xgb.DMatrix(Xt)
    dla = xgb.DMatrix(Xv[r_la])
    for tag, md, mcw, reg, n_it, seeds in [
        ("GPU_XGB_BCE_d4", 4, 150.0, 80.0, 500, (401, 402)),
        ("GPU_XGB_BCE_d5", 5, 200.0, 120.0, 450, (501, 502)),
    ]:
        t1 = time.time()
        oof, tst, fwd = np.zeros(len(y_v)), np.zeros(len(Xt)), np.zeros(int(r_la.sum()))
        p_x = dict(objective="binary:logistic", tree_method="hist", device=a.device, learning_rate=0.025,
                   max_depth=md, min_child_weight=mcw, subsample=0.8, colsample_bytree=0.35, reg_lambda=reg, max_bin=256)
        for sd in seeds:
            for k in range(5):
                tr, te = row_fold != k, row_fold == k
                dtr = xgb.QuantileDMatrix(Xv[tr], label=y_v[tr], base_margin=init_x[tr])
                dte = xgb.DMatrix(Xv[te])
                bst = xgb.train({**p_x, "seed": sd * 10 + k}, dtr, num_boost_round=n_it)
                oof[te] += bst.predict(dte, output_margin=True) / len(seeds)
                tst += bst.predict(dt, output_margin=True) / (5.0 * len(seeds))
            dft = xgb.QuantileDMatrix(Xv[r_ft], label=y_v[r_ft], base_margin=init_x[r_ft])
            bst_f = xgb.train({**p_x, "seed": sd * 10 + 99}, dft, num_boost_round=n_it)
            fwd += bst_f.predict(dla, output_margin=True) / len(seeds)
        audit(tag, oof, tst, fwd, t1)

    # 2b. GPU XGBoost Lossguide Logistic Residual (max_leaves=23, heavy L2 — ultra-clean leafwise paradigm!)
    t1 = time.time()
    oof, tst, fwd = np.zeros(len(y_v)), np.zeros(len(Xt)), np.zeros(int(r_la.sum()))
    p_lg = dict(objective="binary:logistic", tree_method="hist", grow_policy="lossguide", device=a.device, learning_rate=0.025,
                max_leaves=23, max_depth=8, min_child_weight=200.0, subsample=0.8, colsample_bytree=0.35, reg_lambda=120.0, max_bin=256)
    for sd in (451, 452):
        for k in range(5):
            tr, te = row_fold != k, row_fold == k
            dtr = xgb.QuantileDMatrix(Xv[tr], label=y_v[tr], base_margin=init_x[tr])
            dte = xgb.DMatrix(Xv[te])
            bst = xgb.train({**p_lg, "seed": sd * 10 + k}, dtr, num_boost_round=450)
            oof[te] += bst.predict(dte, output_margin=True) / 2.0
            tst += bst.predict(dt, output_margin=True) / 10.0
        dft = xgb.QuantileDMatrix(Xv[r_ft], label=y_v[r_ft], base_margin=init_x[r_ft])
        bst_f = xgb.train({**p_lg, "seed": sd * 10 + 99}, dft, num_boost_round=450)
        fwd += bst_f.predict(dla, output_margin=True) / 2.0
    audit("GPU_XGB_LG23", oof, tst, fwd, t1)

    # 3. LightGBM Residual Soft-NDCG (cross_entropy on y/IDCG)
    t1 = time.time()
    y_soft = soft_target(y_v, m_v)
    cal_s = minimize(lambda w: np.mean(np.logaddexp(0, w[0] * base_v + w[1]) - y_soft * (w[0] * base_v + w[1])), [1.0, -3.5], method="BFGS").x
    init_s = cal_s[0] * base_v + cal_s[1]
    oof, tst, fwd = np.zeros(len(y_v)), np.zeros(len(Xt)), np.zeros(int(r_la.sum()))
    p_l = dict(objective="cross_entropy", learning_rate=0.025, num_leaves=15, min_data_in_leaf=500,
               feature_fraction=0.35, bagging_fraction=0.8, bagging_freq=1, lambda_l2=80.0,
               verbosity=-1, num_threads=32, force_col_wise=True)
    for sd in (601, 602):
        for k in range(5):
            tr, te = row_fold != k, row_fold == k
            mdl = lgb.train({**p_l, "seed": sd * 10 + k}, lgb.Dataset(Xv[tr], label=y_soft[tr], init_score=init_s[tr]), 450)
            oof[te] += mdl.predict(Xv[te], raw_score=True, num_threads=32) / 2.0
            tst += mdl.predict(Xt, raw_score=True, num_threads=32) / 10.0
        mdlf = lgb.train({**p_l, "seed": sd * 10 + 99}, lgb.Dataset(Xv[r_ft], label=y_soft[r_ft], init_score=init_s[r_ft]), 450)
        fwd += mdlf.predict(Xv[r_la], raw_score=True, num_threads=32) / 2.0
    audit("CPU_LGB_Soft15", oof, tst, fwd, t1)

    print(f"GPU NONLINEAR QSM SUITE COMPLETE in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
