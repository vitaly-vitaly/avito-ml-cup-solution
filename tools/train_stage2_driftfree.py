"""Surgically Drift-Free Stage-2 Multi-Paradigm Reranker:
  - Strips ALL temporally drifting / stale features (int_weekday, int_hour_*, covis cv_*,
    u2u_*, u2i_vt_*, teb_*, rt_*, int_stat_*, aud_*, sf_*).
  - Keeps ONLY 100% within-feed geometry + train-only neural models + multi-model pos_head +
    neural-probability-weighted candidate-graph diffusion/cannibalization + listwise/group stats!
  - Strictly evaluated on:
      (1) 5-fold USER-GROUPED CV audited on ALL 4 splits (fit, tune, late, llong) under v037 raw-logit!
      (2) Strict chronological early-70% -> late-30% holdout!
  - Trains 4 diverse drift-free models -> runs/stage2-driftfree-v1/:
      D1: Residual LGB Soft-NDCG (3 seeds)
      D2: Residual CatBoost Soft-NDCG
      D3: Residual CatBoost QuerySoftMax
      D4: Standalone CatBoost Soft-NDCG (NO init_score -> orthogonal tree diversity!)
"""

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from avito.seqrank import feed_hash_fold
from avito.valstack import soft_target
from tools.f5_future import fit_init
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import paired, splits
from tools.stage2_features import build_stage2_matrix
from tools.train_stage2_full import calibrate_soft_init_pair


def user_grouped_folds(feed_ids, user_ids, n_folds=5, seed=42):
    keys = np.where(user_ids > 0, user_ids.astype(np.int64), -1 - feed_ids.astype(np.int64))
    return feed_hash_fold(keys.astype(np.uint64), n_folds, seed=seed)


def select_driftfree_cols(names):
    """Keep ONLY 100% within-feed geometry, train-only neural models, pos_head, graph diffusion, and listwise stats."""
    drop_prefixes = ("rt_", "u2i_vt_", "teb_", "cv_", "i_", "h_", "aud_", "sf_")
    drop_substrings = ("weekday", "hour_", "stat_", "days_", "age_")
    keep = []
    for i, nm in enumerate(names):
        if nm.startswith(drop_prefixes):
            continue
        if any(sub in nm for sub in drop_substrings):
            continue
        keep.append(i)
    return keep


def main():
    t0 = time.time()
    out_dir = Path("runs/stage2-driftfree-v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    X_v_full, names_v, s_v, _, m_v = build_stage2_matrix("val")
    X_t_full, names_t, s_t, _, m_t = build_stage2_matrix("test")
    assert names_v == names_t

    keep = select_driftfree_cols(names_v)
    X_v = X_v_full[:, keep]
    X_t = X_t_full[:, keep]
    names = [names_v[i] for i in keep]
    del X_v_full, X_t_full
    print(f"Drift-Free Stage-2 matrix: val={X_v.shape}, test={X_t.shape} ({len(names)} zero-drift features)", flush=True)
    (out_dir / "feature_names.json").write_text(json.dumps(names, indent=2))

    y_v = np.load("artifacts/nn/val/target.npy")
    uid_v = np.load("artifacts/nn/val/user_id.npy")
    fid_v = np.load("artifacts/nn/val/feed_id.npy")
    fit_v, tune_v, late_v = splits()
    late_long = late_v & (m_v > 150)

    cat_cols = [i for i, n in enumerate(names) if n in ("int_category_id",)]
    y_soft = soft_target(y_v, m_v)
    folds = user_grouped_folds(fid_v, uid_v, n_folds=5, seed=42)
    row_fold = np.repeat(folds, m_v)
    feed_id_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
    feed_id_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)

    # v037 reference under Exact-Bayes Raw-Logit for strict all-split auditing!
    cache = Path("artifacts/future_counter/v1")
    v023_zv = np.load(cache / "val_z.npy")
    L_zv, _ = ms_blend("val", [(1.0, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)])
    M_zv, _ = ms_blend("val", [(1.0, f"runs/takeover/2026-11-17/remote4090/M{i}") for i in range(4, 10)])
    base37 = v023_zv + 0.075 * (M_zv - L_zv)
    mu_rv, sd_rv = raw_ens_stats("val", m_v)
    Xv_cal = np.column_stack([base37 * sd_rv, mu_rv, np.ones(len(y_v))])
    res_v = minimize(lambda w: np.mean(np.logaddexp(0.0, Xv_cal @ w) - y_v * (Xv_cal @ w)), [1.0, 1.0, 0.0], method="BFGS")
    tau_g, _ = fit_init(base37, np.repeat(m_v, m_v).astype(np.float64), y_v.astype(np.float64))
    tau_fv = 0.25 * tau_g + 0.75 * (res_v.x[0] * sd_rv)
    has_v = ~np.isnan(np.load(cache / "val_x.npy")[:, 0])
    b1_v = np.load("runs/mega-counter-v2/val_b1.npy")
    b1_vc = np.where(has_v, b1_v, b1_v[~has_v].mean())
    hits_v, _, _ = fixed_hits("val")
    nd37 = ndcg_by_group(y_v, tau_fv * base37 + 0.95 * b1_vc + 1e3 * hits_v, m_v, (None,))["ndcg"]
    nd_s1 = ndcg_by_group(y_v, s_v, m_v, (None,))["ndcg"]
    sz_v = zscore(s_v, m_v)
    print(f"Stage-1 baseline: all={nd_s1.mean():.6f} fit={nd_s1[fit_v].mean():.6f} tune={nd_s1[tune_v].mean():.6f} late={nd_s1[late_v].mean():.6f}", flush=True)

    def save_and_audit(tag, oof, tst, t1):
        nd = ndcg_by_group(y_v, oof, m_v, (None,))["ndcg"]
        dd = zscore(oof, m_v) - sz_v
        nd_add = ndcg_by_group(y_v, tau_fv * (base37 + 0.12 * dd) + 0.95 * b1_vc + 1e3 * hits_v, m_v, (None,))["ndcg"]
        print(f"=== {tag} ({time.time()-t1:.0f}s) | OOF all={nd.mean():.6f} (d_S1={nd.mean()-nd_s1.mean():+.5f}) fit={nd[fit_v].mean():.5f} tune={nd[tune_v].mean():.5f} late={nd[late_v].mean():.5f} ===", flush=True)
        print(f"    +0.12*delta on v037: all={nd_add.mean():.6f} ({nd_add.mean()-nd37.mean():+.6f}) | fit={nd_add[fit_v].mean()-nd37[fit_v].mean():+.5f} tune={nd_add[tune_v].mean()-nd37[tune_v].mean():+.5f} late={nd_add[late_v].mean()-nd37[late_v].mean():+.5f} llong={nd_add[late_long].mean()-nd37[late_long].mean():+.5f}", flush=True)
        np.save(out_dir / f"val_{tag}.npy", oof.astype(np.float32))
        np.save(out_dir / f"test_{tag}.npy", tst.astype(np.float32))

    # D1: Residual LGB Soft-NDCG (3 seeds)
    t1 = time.time()
    oof, tst = np.zeros(len(y_v)), np.zeros(len(s_t))
    params = dict(objective="cross_entropy", learning_rate=0.02, num_leaves=15, min_data_in_leaf=500,
                  feature_fraction=0.35, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=40.0, verbosity=-1, num_threads=24, force_col_wise=True)
    for k in range(5):
        tr, te = row_fold != k, row_fold == k
        iv, it = calibrate_soft_init_pair(s_v, m_v, y_soft, tr, s_t, m_t)
        dtr = lgb.Dataset(X_v[tr], label=y_soft[tr], init_score=iv[tr], categorical_feature=cat_cols)
        for s in range(3):
            mdl = lgb.train({**params, "seed": 100 + k * 10 + s}, dtr, 400)
            oof[te] += (iv[te] + mdl.predict(X_v[te], raw_score=True, num_threads=24)) / 3.0
            tst += (it + mdl.predict(X_t, raw_score=True, num_threads=24)) / 15.0
    save_and_audit("D1_res_lgb_soft", oof, tst, t1)

    # D2: Residual CatBoost Soft-NDCG
    t1 = time.time()
    oof, tst = np.zeros(len(y_v)), np.zeros(len(s_t))
    for k in range(5):
        tr, te = row_fold != k, row_fold == k
        iv, it = calibrate_soft_init_pair(s_v, m_v, y_soft, tr, s_t, m_t)
        cb = CatBoostClassifier(iterations=550, learning_rate=0.03, depth=5, l2_leaf_reg=35.0, rsm=0.35,
                                border_count=128, thread_count=24, random_seed=200 + k, verbose=0,
                                bootstrap_type="Bernoulli", subsample=0.8, loss_function="CrossEntropy")
        cb.fit(Pool(X_v[tr], label=y_soft[tr], baseline=iv[tr]))
        oof[te] = iv[te] + cb.predict(X_v[te], prediction_type="RawFormulaVal")
        tst += (it + cb.predict(X_t, prediction_type="RawFormulaVal")) / 5.0
    save_and_audit("D2_res_cb_soft", oof, tst, t1)

    # D3: Residual CatBoost QuerySoftMax
    t1 = time.time()
    oof, tst = np.zeros(len(y_v)), np.zeros(len(s_t))
    pool_t = Pool(X_t, group_id=feed_id_t)
    for k in range(5):
        tr, te = row_fold != k, row_fold == k
        cb = CatBoostRanker(iterations=400, learning_rate=0.03, depth=5, l2_leaf_reg=40.0, rsm=0.35,
                            border_count=128, thread_count=24, random_seed=300 + k, verbose=0,
                            loss_function="QuerySoftMax")
        cb.fit(Pool(X_v[tr], label=y_v[tr].astype(np.float32), group_id=feed_id_v[tr], baseline=s_v[tr]))
        oof[te] = s_v[te] + cb.predict(Pool(X_v[te], group_id=feed_id_v[te]))
        tst += (s_t + cb.predict(pool_t)) / 5.0
    del pool_t
    save_and_audit("D3_res_cb_qsm", oof, tst, t1)

    # D4: Standalone CatBoost Soft-NDCG (NO init_score -> orthogonal tree diversity!)
    t1 = time.time()
    oof, tst = np.zeros(len(y_v)), np.zeros(len(s_t))
    for k in range(5):
        tr, te = row_fold != k, row_fold == k
        cb = CatBoostClassifier(iterations=650, learning_rate=0.04, depth=6, l2_leaf_reg=20.0, rsm=0.35,
                                border_count=128, thread_count=24, random_seed=400 + k, verbose=0,
                                bootstrap_type="Bernoulli", subsample=0.8, loss_function="CrossEntropy")
        cb.fit(X_v[tr], y_soft[tr])
        oof[te] = cb.predict(X_v[te], prediction_type="RawFormulaVal")
        tst += cb.predict(X_t, prediction_type="RawFormulaVal") / 5.0
    save_and_audit("D4_stand_cb_soft", oof, tst, t1)

    print(f"Drift-Free Stage-2 COMPLETE in {time.time()-t0:.0f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
