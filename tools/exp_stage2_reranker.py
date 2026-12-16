"""Exp 2.1: Clean Residual & Listwise Stage-2 Meta-Rerankers (LGB Soft-NDCG, LGB LambdaRank, CatBoost Soft-NDCG).

Evaluates strictly with:
  (A) 5-fold USER-GROUPED CV on val (train-only base models inside Stage-2 -> zero nested leakage!)
  (B) Strict chronological early70 -> late30 holdout (user-disjoint!)
Compares standalone vs vs-allL-s3-soft (0.39522) & vs-allL-cb-soft (0.39504),
and combined with base nets + Stage-B Bayesian counter-physics vs v026 (0.399132).
"""

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from catboost import CatBoostClassifier, Pool

from avito.metrics import ndcg_by_group
from avito.seqrank import feed_hash_fold
from avito.valstack import soft_target
from tools.f5_future import fit_init
from tools.make_sub3 import zscore
from tools.score_global_choices import get_base, paired, splits
from tools.stage2_features import build_stage2_matrix


def user_grouped_folds(feed_ids, user_ids, n_folds=5, seed=42):
    """Assign folds grouped by user_id (anonymous user_id==0 grouped by feed_id)."""
    keys = np.where(user_ids > 0, user_ids.astype(np.int64), -1 - feed_ids.astype(np.int64))
    return feed_hash_fold(keys.astype(np.uint64), n_folds, seed=seed)


from scipy.optimize import minimize
from scipy.special import expit


def calibrate_soft_init(s, m, y_soft, mask_rows):
    """Fit 3-param logistic init_score: a * s + b * log(m) + c for soft target y / IDCG(K) on train rows ONLY."""
    x1 = s[mask_rows].astype(np.float64)
    x2 = np.log(np.repeat(m, m)[mask_rows].astype(np.float64))
    yy = y_soft[mask_rows].astype(np.float64)

    def obj(w):
        z = np.clip(w[0] * x1 + w[1] * x2 + w[2], -25.0, 25.0)
        p = expit(z)
        loss = np.mean(np.logaddexp(0.0, z) - yy * z)
        diff = (p - yy) / len(yy)
        grad = np.array([np.dot(diff, x1), np.dot(diff, x2), diff.sum()])
        return loss, grad

    res = minimize(obj, np.array([1.0, -0.5, 0.0]), method="L-BFGS-B", jac=True)
    a, b, c = res.x
    init_all = a * s.astype(np.float64) + b * np.log(np.repeat(m, m).astype(np.float64)) + c
    return init_all, a, c


def main():
    t0 = time.time()
    # Include L1 pos_heads if present in /tmp
    X, names, s_ens, s_ens_z, m = build_stage2_matrix("val", include_pos_heads_dir="/tmp")
    y = np.load("artifacts/nn/val/target.npy")
    uid = np.load("artifacts/nn/val/user_id.npy")
    fid = np.load("artifacts/nn/val/feed_id.npy")
    fit_v, tune_v, late_v = splits()
    v026, hits = get_base("val")
    v026_nd = ndcg_by_group(y, v026 + 1e3 * hits, m, (None,))["ndcg"]
    v023_z = np.load("artifacts/future_counter/v1/val_z.npy")
    v023_nd = ndcg_by_group(y, v023_z + 1e3 * hits, m, (None,))["ndcg"]

    nd_ens = ndcg_by_group(y, s_ens, m, (None,))["ndcg"]
    nd_ens_z = ndcg_by_group(y, s_ens_z, m, (None,))["ndcg"]
    print(f"Train-only Stage-1 (0.55L+0.35M+0.10Q): raw={nd_ens.mean():.6f} (late {nd_ens[late_v].mean():.6f}) | z={nd_ens_z.mean():.6f} (late {nd_ens_z[late_v].mean():.6f})", flush=True)
    print(f"v023+hits: all={v023_nd.mean():.6f} tune={v023_nd[tune_v].mean():.6f} late={v023_nd[late_v].mean():.6f}")
    print(f"v026+hits: all={v026_nd.mean():.6f} tune={v026_nd[tune_v].mean():.6f} late={v026_nd[late_v].mean():.6f}", flush=True)

    # Identify categorical column index (int_category_id)
    cat_cols = [i for i, n in enumerate(names) if n in ("int_category_id",)]
    y_soft = soft_target(y, m)
    folds = user_grouped_folds(fid, uid, n_folds=5, seed=42)
    row_fold = np.repeat(folds, m)

    # Also build strict chronological early70 -> late30 mask (user-disjoint!)
    early_mask = (~late_v) & (~np.isin(uid, np.unique(uid[late_v & (uid > 0)])))
    r_early = np.repeat(early_mask, m)
    r_late = np.repeat(late_v, m)
    print(f"Chronological early feeds={early_mask.sum()}, late feeds={late_v.sum()}, features={X.shape[1]}", flush=True)

    def run_5fold_and_chrono(tag, fit_predict_fn):
        t1 = time.time()
        oof = np.zeros(len(y), dtype=np.float64)
        imp = np.zeros(len(names), dtype=np.float64)
        for k in range(5):
            tr = row_fold != k
            te = row_fold == k
            pred_te, fi = fit_predict_fn(tr, te, folds != k, folds == k, seed=100 + k)
            oof[te] = pred_te
            if fi is not None:
                imp += fi
        # Strict chronological early -> late
        pred_late, _ = fit_predict_fn(r_early, r_late, early_mask, late_v, seed=999)
        nd_oof = ndcg_by_group(y, oof, m, (None,))["ndcg"]
        nd_late_chr = ndcg_by_group(y[r_late], pred_late, m[late_v], (None,))["ndcg"]
        print(f"\n=== {tag} ({time.time()-t1:.1f}s) ===", flush=True)
        print(f"  5-fold User-CV OOF : all={nd_oof.mean():.6f} (vs s3_soft {nd_oof.mean()-0.395225:+.6f}, vs Stage1 {nd_oof.mean()-nd_ens.mean():+.6f}) | tune={nd_oof[tune_v].mean():.6f} | late={nd_oof[late_v].mean():.6f}")
        print(f"  Strict Chrono Late : late={nd_late_chr.mean():.6f} (vs Stage1 late {nd_late_chr.mean()-nd_ens[late_v].mean():+.6f}, vs s3_soft late {nd_late_chr.mean()-0.395638:+.6f})")
        if imp.sum() > 0:
            ord_i = np.argsort(-imp)
            top15 = ", ".join(f"{names[i]}:{imp[i]/imp.sum():.3f}" for i in ord_i[:15])
            print(f"  Top 15 gain: {top15}", flush=True)
        return oof, pred_late

    # M1: Residual LightGBM (Soft-NDCG cross_entropy, init_score = calibrated Stage-1!)
    def m1_resid_lgb_soft(tr, te, ftr, fte, seed):
        init_all, _, _ = calibrate_soft_init(s_ens, m, y_soft, tr)
        params = dict(
            objective="cross_entropy", learning_rate=0.02, num_leaves=15, min_data_in_leaf=400,
            feature_fraction=0.35, bagging_fraction=0.8, bagging_freq=1,
            lambda_l2=30.0, verbosity=-1, num_threads=24, seed=seed, force_col_wise=True,
        )
        preds = np.zeros(te.sum(), dtype=np.float64)
        fi = np.zeros(len(names))
        for s in range(2):
            p2 = {**params, "seed": seed + s * 17}
            mdl = lgb.train(p2, lgb.Dataset(X[tr], label=y_soft[tr], init_score=init_all[tr], categorical_feature=cat_cols), 450)
            preds += (init_all[te] + mdl.predict(X[te], raw_score=True, num_threads=24)) / 2.0
            fi += mdl.feature_importance("gain")
        return preds, fi

    # M2: Residual LightGBM (LambdaRank full-list NDCG, init_score = s_ens!)
    def m2_resid_lgb_lambda(tr, te, ftr, fte, seed):
        params = dict(
            objective="lambdarank", lambdarank_truncation_level=400, label_gain=[0, 1],
            learning_rate=0.02, num_leaves=15, min_data_in_leaf=400,
            feature_fraction=0.35, bagging_fraction=0.8, bagging_freq=1, bagging_by_query=True,
            lambda_l2=40.0, verbosity=-1, num_threads=24, seed=seed, force_col_wise=True,
        )
        preds = np.zeros(te.sum(), dtype=np.float64)
        fi = np.zeros(len(names))
        for s in range(2):
            p2 = {**params, "seed": seed + s * 17}
            mdl = lgb.train(p2, lgb.Dataset(X[tr], label=y[tr], group=m[ftr], init_score=s_ens[tr], categorical_feature=cat_cols), 350)
            preds += (s_ens[te] + mdl.predict(X[te], raw_score=True, num_threads=24)) / 2.0
            fi += mdl.feature_importance("gain")
        return preds, fi

    # M3: Residual CatBoost (Soft-NDCG CrossEntropy, baseline = calibrated Stage-1!)
    def m3_resid_cb_soft(tr, te, ftr, fte, seed):
        init_all, _, _ = calibrate_soft_init(s_ens, m, y_soft, tr)
        cb = CatBoostClassifier(
            iterations=600, learning_rate=0.03, depth=5, l2_leaf_reg=30.0, rsm=0.35,
            border_count=128, thread_count=24, random_seed=seed, verbose=0,
            bootstrap_type="Bernoulli", subsample=0.8, loss_function="CrossEntropy",
        )
        cb.fit(Pool(X[tr], label=y_soft[tr], baseline=init_all[tr]))
        pred = init_all[te] + cb.predict(X[te], prediction_type="RawFormulaVal")
        return pred, cb.get_feature_importance()

    # M4: Standalone LightGBM (Soft-NDCG, NO init_score - direct upgrade of vs-allL-s3-soft!)
    def m4_standalone_lgb_soft(tr, te, ftr, fte, seed):
        params = dict(
            objective="cross_entropy", learning_rate=0.02, num_leaves=31, min_data_in_leaf=400,
            feature_fraction=0.3, bagging_fraction=0.8, bagging_freq=1,
            lambda_l2=20.0, verbosity=-1, num_threads=24, seed=seed, force_col_wise=True,
        )
        mdl = lgb.train(params, lgb.Dataset(X[tr], label=y_soft[tr], categorical_feature=cat_cols), 550)
        return mdl.predict(X[te], raw_score=True, num_threads=24), mdl.feature_importance("gain")

    oof_m1, chr_m1 = run_5fold_and_chrono("M1: Residual LGB Soft-NDCG", m1_resid_lgb_soft)
    oof_m2, chr_m2 = run_5fold_and_chrono("M2: Residual LGB LambdaRank", m2_resid_lgb_lambda)
    oof_m3, chr_m3 = run_5fold_and_chrono("M3: Residual CatBoost Soft-NDCG", m3_resid_cb_soft)
    oof_m4, chr_m4 = run_5fold_and_chrono("M4: Standalone LGB Soft-NDCG (no init)", m4_standalone_lgb_soft)

    # Blend Stage-2 models!
    s2_oof = (zscore(oof_m1, m) + zscore(oof_m2, m) + zscore(oof_m3, m) + 0.5 * zscore(oof_m4, m)) / 3.5
    s2_chr = (zscore(chr_m1, m[late_v]) + zscore(chr_m2, m[late_v]) + zscore(chr_m3, m[late_v]) + 0.5 * zscore(chr_m4, m[late_v])) / 3.5
    nd_s2 = ndcg_by_group(y, s2_oof, m, (None,))["ndcg"]
    nd_s2_chr = ndcg_by_group(y[r_late], s2_chr, m[late_v], (None,))["ndcg"]
    print(f"\n=== STAGE-2 ENSEMBLE (M1+M2+M3+0.5*M4) ===")
    print(f"  5-fold User-CV OOF : all={nd_s2.mean():.6f} (vs Stage1 {nd_s2.mean()-nd_ens.mean():+.6f}, vs v023_nohits {nd_s2.mean()-ndcg_by_group(y, v023_z, m, (None,))['ndcg'].mean():+.6f}) | tune={nd_s2[tune_v].mean():.6f} | late={nd_s2[late_v].mean():.6f}")
    print(f"  Strict Chrono Late : late={nd_s2_chr.mean():.6f} (vs Stage1 late {nd_s2_chr.mean()-nd_ens[late_v].mean():+.6f})")

    # Now check combining Stage-2 Ensemble + ftv_L + Stage-B Counter-Physics vs v026!
    ftv_z = np.mean([zscore(np.load(f"runs/seq/pod_sync2/ftv_L{i}/val_scores.npy"), m) for i in range(1, 7)], axis=0)
    # Load our Stage-B counter physics val residual
    d_cp = Path("runs/exp-counter-physics-v1")
    cp_val = 0.4 * np.load(d_cp / "val_lgb124.npy") + 0.2 * np.load(d_cp / "val_lgb_aug3.npy") + 0.4 * np.load(d_cp / "val_cb124.npy")

    print("\n=== COMBINED PIPELINE (NO f5_future YET, + hits) vs v023 ===")
    for w_ftv in (0.0, 0.25, 0.35):
        for w_old in (0.0, 0.25):
            comb = (1.0 - w_ftv - w_old) * s2_oof + w_ftv * ftv_z + w_old * v023_z
            nd = ndcg_by_group(y, comb + 1e3 * hits, m, (None,))["ndcg"]
            print(f"  w_ftv={w_ftv:.2f} w_v023={w_old:.2f}: all={nd.mean():.6f} (vs v023 {nd.mean()-v023_nd.mean():+.6f}) | tune={nd[tune_v].mean()-v023_nd[tune_v].mean():+.6f} | late={nd[late_v].mean()-v023_nd[late_v].mean():+.6f}")

    print("\n=== COMBINED PIPELINE (+ Stage-B Counter-Physics + hits) vs v026 ===")
    for w_ftv in (0.0, 0.25, 0.35):
        for w_old in (0.0, 0.25):
            comb = (1.0 - w_ftv - w_old) * s2_oof + w_ftv * ftv_z + w_old * v023_z
            tau_c, _ = fit_init(comb, np.repeat(m, m).astype(np.float64), y.astype(np.float64))
            for a_cp in (0.85, 1.0):
                nd = ndcg_by_group(y, tau_c * comb + a_cp * cp_val + 1e3 * hits, m, (None,))["ndcg"]
                p_all = paired(nd, v026_nd, m > 0)
                p_late = paired(nd, v026_nd, late_v)
                print(f"  w_ftv={w_ftv:.2f} w_v023={w_old:.2f} a_cp={a_cp:.2f}: all={nd.mean():.6f} ({p_all['delta']:+.6f} CI={[round(x,5) for x in p_all['cluster_ci95']]}) | tune={nd[tune_v].mean()-v026_nd[tune_v].mean():+.6f} | late={p_late['delta']:+.6f} CI={[round(x,5) for x in p_late['cluster_ci95']]}")

    out_dir = Path("runs/exp-stage2-v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "oof_m1.npy", oof_m1)
    np.save(out_dir / "oof_m2.npy", oof_m2)
    np.save(out_dir / "oof_m3.npy", oof_m3)
    np.save(out_dir / "oof_m4.npy", oof_m4)
    np.save(out_dir / "chr_m1.npy", chr_m1)
    np.save(out_dir / "chr_m2.npy", chr_m2)
    np.save(out_dir / "chr_m3.npy", chr_m3)
    np.save(out_dir / "chr_m4.npy", chr_m4)
    print(f"All done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
