"""Production Stage-2 Multi-Paradigm Reranker Suite (5-fold USER-GROUPED CV -> BOTH val OOF and 5-fold averaged test).

Trains 7 truly diverse Stage-2 models on train-only base models + rich listwise/diffusion/pos_head/u2u/eb features:
  S1: Residual LGB Soft-NDCG (cross_entropy y/IDCG(K), 3 seeds)
  S2: Residual CatBoost QuerySoftMax (listwise softmax over feed)
  S3: Residual CatBoost Soft-NDCG (CrossEntropy y/IDCG(K))
  S4: Residual LGB LambdaRank (pairwise delta-NDCG, 3 seeds; saves both r=90 & r=300 for top-swap diversity!)
  S5: Residual LGB rank_xendcg (listwise cross-entropy NDCG, 3 seeds; corr=0.905 high diversity!)
  S6: Standalone LGB Soft-NDCG (NO init_score, 3 seeds; upgrades vs-allL-s3-soft)
  S7: Standalone CatBoost Soft-NDCG (NO init_score, 650 trees; upgrades vs-allL-cb-soft)
  S8: PyTorch Listwise Set-Transformer (2-layer BiasBlock with cosine + cat + f2 attention bias, 2 seeds!)
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from avito.metrics import ndcg_by_group
from avito.valstack import soft_target
from tools.score_global_choices import splits
from tools.stage2_features import build_stage2_matrix


def user_grouped_folds(feed_ids, user_ids, n_folds=5, seed=42):
    """Assign folds grouped by user_id (anonymous user_id==0 grouped by feed_id)."""
    from avito.seqrank import feed_hash_fold
    keys = np.where(user_ids > 0, user_ids.astype(np.int64), -1 - feed_ids.astype(np.int64))
    return feed_hash_fold(keys.astype(np.uint64), n_folds, seed=seed)


def calibrate_soft_init_pair(s_v, m_v, y_soft, tr_mask, s_t, m_t):
    """Fit 3-param logistic init_score on val train rows ONLY and apply to both val and test."""
    logm_v = np.log(np.repeat(m_v, m_v).astype(np.float64))
    logm_t = np.log(np.repeat(m_t, m_t).astype(np.float64))
    x1 = s_v[tr_mask].astype(np.float64)
    x2 = logm_v[tr_mask]
    yy = y_soft[tr_mask].astype(np.float64)

    def obj(w):
        z = np.clip(w[0] * x1 + w[1] * x2 + w[2], -25.0, 25.0)
        p = expit(z)
        loss = np.mean(np.logaddexp(0.0, z) - yy * z)
        diff = (p - yy) / len(yy)
        grad = np.array([np.dot(diff, x1), np.dot(diff, x2), diff.sum()])
        return loss, grad

    res = minimize(obj, np.array([1.0, -0.5, 0.0]), method="L-BFGS-B", jac=True)
    a, b, c = res.x
    init_v = a * s_v.astype(np.float64) + b * logm_v + c
    init_t = a * s_t.astype(np.float64) + b * logm_t + c
    return init_v, init_t


def train_set_reranker_val_test(X_v, s_v, y_v, m_v, cat_v, f2_v, eidx_v, emb_v,
                                X_t, s_t, m_t, cat_t, f2_t, eidx_t, emb_t,
                                folds, seeds=(700, 800), epochs=12):
    import torch
    import torch.nn as nn
    from avito.seqrank import lambda_loss, make_batches
    from tools.exp_stage2_listwise import SetReranker, listwise_ndcg_softmax_loss, prep_feed_tensors

    torch.set_num_threads(24)
    co_v = np.r_[0, np.cumsum(m_v, dtype=np.int64)]
    co_t = np.r_[0, np.cumsum(m_t, dtype=np.int64)]
    Xv_clean = np.nan_to_num(X_v, nan=0.0, posinf=0.0, neginf=0.0)
    Xt_clean = np.nan_to_num(X_t, nan=0.0, posinf=0.0, neginf=0.0)
    y_t_dummy = np.zeros(len(s_t), dtype=np.float32)

    oof = np.zeros(len(y_v), dtype=np.float64)
    tst = np.zeros(len(s_t), dtype=np.float64)
    t_batches = make_batches(m_t, np.arange(len(m_t)), 10000, None, shuffle=False, max_feeds=64)

    for k in range(5):
        t1 = time.time()
        tr_f = np.flatnonzero(folds != k)
        te_f = np.flatnonzero(folds == k)
        tr_rows = np.concatenate([np.arange(co_v[f], co_v[f + 1]) for f in tr_f])
        mu = Xv_clean[tr_rows].mean(axis=0)
        sd = np.maximum(Xv_clean[tr_rows].std(axis=0), 1e-5)
        Xv_std = np.clip((Xv_clean - mu) / sd, -8.0, 8.0).astype(np.float32)
        Xt_std = np.clip((Xt_clean - mu) / sd, -8.0, 8.0).astype(np.float32)

        te_batches = make_batches(m_v, te_f, 8000, None, shuffle=False, max_feeds=64)
        te_tensors = [prep_feed_tensors(Xv_std, s_v, y_v, m_v, cat_v, f2_v, eidx_v, emb_v, b) for b in te_batches]

        for seed_base in seeds:
            seed = seed_base + k
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            perm = rng.permutation(tr_f)
            n_es = max(500, len(perm) // 10)
            es_f, fit_f = np.sort(perm[:n_es]), np.sort(perm[n_es:])
            es_batches = make_batches(m_v, es_f, 8000, None, shuffle=False, max_feeds=64)
            es_tensors = [prep_feed_tensors(Xv_std, s_v, y_v, m_v, cat_v, f2_v, eidx_v, emb_v, b) for b in es_batches]
            fit_batches = make_batches(m_v, fit_f, 5000, rng, shuffle=True, max_feeds=48)
            fit_tensors = [prep_feed_tensors(Xv_std, s_v, y_v, m_v, cat_v, f2_v, eidx_v, emb_v, b) for b in fit_batches]

            model = SetReranker(Xv_std.shape[1], d=64, heads=4, layers=2, dropout=0.20)
            opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=0.03)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(fit_tensors), eta_min=5e-5)

            best_es, best_state = -1.0, None
            for ep in range(epochs):
                model.train()
                for idx in rng.permutation(len(fit_tensors)):
                    bx, bp, by, bpad, sim, sc, sf2 = fit_tensors[idx]
                    lg = model(bx, bp, bpad, sim, sc, sf2)
                    loss = listwise_ndcg_softmax_loss(lg, by, bpad) + 0.5 * lambda_loss(lg, by, bpad)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    sched.step()
                model.eval()
                out_map = {}
                with torch.inference_mode():
                    for b, (bx, bp, by, bpad, sim, sc, sf2) in zip(es_batches, es_tensors):
                        lg = model(bx, bp, bpad, sim, sc, sf2).numpy()
                        for r, f in enumerate(b):
                            out_map[int(f)] = lg[r, : int(m_v[f])]
                sc_es = np.concatenate([out_map[int(f)] for f in es_f])
                y_es = np.concatenate([y_v[co_v[f] : co_v[f + 1]] for f in es_f])
                es_nd = float(ndcg_by_group(y_es, sc_es, m_v[es_f], (None,))["ndcg"].mean())
                if es_nd > best_es:
                    best_es = es_nd
                    best_state = {kk: vv.clone() for kk, vv in model.state_dict().items()}

            model.load_state_dict(best_state)
            model.eval()
            with torch.inference_mode():
                for b, (bx, bp, by, bpad, sim, sc, sf2) in zip(te_batches, te_tensors):
                    lg = model(bx, bp, bpad, sim, sc, sf2).numpy()
                    for r, f in enumerate(b):
                        oof[co_v[f] : co_v[f + 1]] += lg[r, : int(m_v[f])] / len(seeds)
                for b in t_batches:
                    bx, bp, _, bpad, sim, sc, sf2 = prep_feed_tensors(Xt_std, s_t, y_t_dummy, m_t, cat_t, f2_t, eidx_t, emb_t, b)
                    lg = model(bx, bp, bpad, sim, sc, sf2).numpy()
                    for r, f in enumerate(b):
                        tst[co_t[f] : co_t[f + 1]] += lg[r, : int(m_t[f])] / (5.0 * len(seeds))
        print(f"    S8 SetTrans fold {k} done ({time.time()-t1:.0f}s)", flush=True)
    return oof, tst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("gbdt", "set", "all"), default="gbdt")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path("runs/stage2-full-v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    X_v, names_v, s_v, _, m_v = build_stage2_matrix("val")
    X_t, names_t, s_t, _, m_t = build_stage2_matrix("test")
    assert names_v == names_t, "Val/test feature mismatch!"
    (out_dir / "feature_names.json").write_text(json.dumps(names_v, indent=2))

    y_v = np.load("artifacts/nn/val/target.npy")
    uid_v = np.load("artifacts/nn/val/user_id.npy")
    fid_v = np.load("artifacts/nn/val/feed_id.npy")
    fit_v, tune_v, late_v = splits()

    cat_cols = [i for i, n in enumerate(names_v) if n in ("int_category_id",)]
    y_soft = soft_target(y_v, m_v)
    folds = user_grouped_folds(fid_v, uid_v, n_folds=5, seed=42)
    row_fold = np.repeat(folds, m_v)
    feed_id_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
    feed_id_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)

    nd_s1 = ndcg_by_group(y_v, s_v, m_v, (None,))["ndcg"]
    print(f"Stage-1 baseline: all={nd_s1.mean():.6f} tune={nd_s1[tune_v].mean():.6f} late={nd_s1[late_v].mean():.6f}", flush=True)

    def save_and_log(tag, oof, tst, t_start):
        nd = ndcg_by_group(y_v, oof, m_v, (None,))["ndcg"]
        print(f"=== {tag} ({time.time()-t_start:.0f}s) | OOF all={nd.mean():.6f} (d_S1={nd.mean()-nd_s1.mean():+.6f}) tune={nd[tune_v].mean():.6f} late={nd[late_v].mean():.6f} ===", flush=True)
        np.save(out_dir / f"val_{tag}.npy", oof.astype(np.float32))
        np.save(out_dir / f"test_{tag}.npy", tst.astype(np.float32))

    def fold_soft_init(tr):
        return calibrate_soft_init_pair(s_v, m_v, y_soft, tr, s_t, m_t)

    if args.only in ("gbdt", "all"):
        import lightgbm as lgb
        from catboost import CatBoostClassifier, CatBoostRanker, Pool

        # S1: Residual LGB Soft-NDCG (3 seeds)
        if not (out_dir / "test_S1_res_lgb_soft.npy").exists():
            t1 = time.time()
            oof, tst = np.zeros(len(y_v)), np.zeros(len(s_t))
            params = dict(objective="cross_entropy", learning_rate=0.02, num_leaves=15, min_data_in_leaf=400,
                          feature_fraction=0.35, bagging_fraction=0.8, bagging_freq=1,
                          lambda_l2=30.0, verbosity=-1, num_threads=24, force_col_wise=True)
            for k in range(5):
                tr, te = row_fold != k, row_fold == k
                iv, it = fold_soft_init(tr)
                dtr = lgb.Dataset(X_v[tr], label=y_soft[tr], init_score=iv[tr], categorical_feature=cat_cols)
                for s in range(3):
                    mdl = lgb.train({**params, "seed": 100 + k * 10 + s}, dtr, 450)
                    oof[te] += (iv[te] + mdl.predict(X_v[te], raw_score=True, num_threads=24)) / 3.0
                    tst += (it + mdl.predict(X_t, raw_score=True, num_threads=24)) / 15.0
            save_and_log("S1_res_lgb_soft", oof, tst, t1)

        # S2: Residual CatBoost QuerySoftMax
        if not (out_dir / "test_S2_res_cb_qsm.npy").exists():
            t1 = time.time()
            oof, tst = np.zeros(len(y_v)), np.zeros(len(s_t))
            pool_t = Pool(X_t, group_id=feed_id_t)
            for k in range(5):
                tr, te = row_fold != k, row_fold == k
                cb = CatBoostRanker(iterations=450, learning_rate=0.03, depth=5, l2_leaf_reg=35.0, rsm=0.35,
                                    border_count=128, thread_count=24, random_seed=200 + k, verbose=0,
                                    loss_function="QuerySoftMax")
                cb.fit(Pool(X_v[tr], label=y_v[tr].astype(np.float32), group_id=feed_id_v[tr], baseline=s_v[tr]))
                oof[te] = s_v[te] + cb.predict(Pool(X_v[te], group_id=feed_id_v[te]))
                tst += (s_t + cb.predict(pool_t)) / 5.0
            del pool_t
            save_and_log("S2_res_cb_qsm", oof, tst, t1)

        # S3: Residual CatBoost Soft-NDCG
        if not (out_dir / "test_S3_res_cb_soft.npy").exists():
            t1 = time.time()
            oof, tst = np.zeros(len(y_v)), np.zeros(len(s_t))
            for k in range(5):
                tr, te = row_fold != k, row_fold == k
                iv, it = fold_soft_init(tr)
                cb = CatBoostClassifier(iterations=600, learning_rate=0.03, depth=5, l2_leaf_reg=30.0, rsm=0.35,
                                        border_count=128, thread_count=24, random_seed=300 + k, verbose=0,
                                        bootstrap_type="Bernoulli", subsample=0.8, loss_function="CrossEntropy")
                cb.fit(Pool(X_v[tr], label=y_soft[tr], baseline=iv[tr]))
                oof[te] = iv[te] + cb.predict(X_v[te], prediction_type="RawFormulaVal")
                tst += (it + cb.predict(X_t, prediction_type="RawFormulaVal")) / 5.0
            save_and_log("S3_res_cb_soft", oof, tst, t1)

        # S4: Residual LGB LambdaRank (save both r=300 raw delta and r=90!)
        if not (out_dir / "test_S4_res_lgb_lam300.npy").exists():
            t1 = time.time()
            oof90, tst90 = np.zeros(len(y_v)), np.zeros(len(s_t))
            oof300, tst300 = np.zeros(len(y_v)), np.zeros(len(s_t))
            params = dict(objective="lambdarank", lambdarank_truncation_level=400, label_gain=[0, 1],
                          learning_rate=0.02, num_leaves=15, min_data_in_leaf=400,
                          feature_fraction=0.35, bagging_fraction=0.8, bagging_freq=1, bagging_by_query=True,
                          lambda_l2=40.0, verbosity=-1, num_threads=24, force_col_wise=True)
            for k in range(5):
                tr, te = row_fold != k, row_fold == k
                dtr = lgb.Dataset(X_v[tr], label=y_v[tr], group=m_v[folds != k], init_score=s_v[tr], categorical_feature=cat_cols)
                for s in range(3):
                    mdl = lgb.train({**params, "seed": 400 + k * 10 + s}, dtr, 300)
                    oof90[te] += (s_v[te] + mdl.predict(X_v[te], num_iteration=90, raw_score=True, num_threads=24)) / 3.0
                    tst90 += (s_t + mdl.predict(X_t, num_iteration=90, raw_score=True, num_threads=24)) / 15.0
                    oof300[te] += (s_v[te] + mdl.predict(X_v[te], num_iteration=300, raw_score=True, num_threads=24)) / 3.0
                    tst300 += (s_t + mdl.predict(X_t, num_iteration=300, raw_score=True, num_threads=24)) / 15.0
            save_and_log("S4_res_lgb_lam90", oof90, tst90, t1)
            save_and_log("S4_res_lgb_lam300", oof300, tst300, t1)

        # S5: Residual LGB rank_xendcg (corr=0.905 high diversity!)
        if not (out_dir / "test_S5_res_lgb_xendcg.npy").exists():
            t1 = time.time()
            oof, tst = np.zeros(len(y_v)), np.zeros(len(s_t))
            params = dict(objective="rank_xendcg", learning_rate=0.015, num_leaves=15, min_data_in_leaf=400,
                          feature_fraction=0.30, bagging_fraction=0.8, bagging_freq=1, bagging_by_query=True,
                          lambda_l2=40.0, verbosity=-1, num_threads=24, force_col_wise=True)
            for k in range(5):
                tr, te = row_fold != k, row_fold == k
                dtr = lgb.Dataset(X_v[tr], label=y_v[tr], group=m_v[folds != k], init_score=s_v[tr], categorical_feature=cat_cols)
                for s in range(3):
                    mdl = lgb.train({**params, "seed": 500 + k * 10 + s}, dtr, 150)
                    oof[te] += (s_v[te] + mdl.predict(X_v[te], raw_score=True, num_threads=24)) / 3.0
                    tst += (s_t + mdl.predict(X_t, raw_score=True, num_threads=24)) / 15.0
            save_and_log("S5_res_lgb_xendcg", oof, tst, t1)

        # S6: Standalone LGB Soft-NDCG (NO init_score -> high diversity, upgrades vs-allL-s3-soft!)
        if not (out_dir / "test_S6_stand_lgb_soft.npy").exists():
            t1 = time.time()
            oof, tst = np.zeros(len(y_v)), np.zeros(len(s_t))
            params = dict(objective="cross_entropy", learning_rate=0.02, num_leaves=31, min_data_in_leaf=400,
                          feature_fraction=0.30, bagging_fraction=0.8, bagging_freq=1,
                          lambda_l2=20.0, verbosity=-1, num_threads=24, force_col_wise=True)
            for k in range(5):
                tr, te = row_fold != k, row_fold == k
                dtr = lgb.Dataset(X_v[tr], label=y_soft[tr], categorical_feature=cat_cols)
                for s in range(3):
                    mdl = lgb.train({**params, "seed": 600 + k * 10 + s}, dtr, 550)
                    oof[te] += mdl.predict(X_v[te], raw_score=True, num_threads=24) / 3.0
                    tst += mdl.predict(X_t, raw_score=True, num_threads=24) / 15.0
            save_and_log("S6_stand_lgb_soft", oof, tst, t1)

        # S7: Standalone CatBoost Soft-NDCG (NO init_score, 650 trees -> upgrades vs-allL-cb-soft!)
        if not (out_dir / "test_S7_stand_cb_soft.npy").exists():
            t1 = time.time()
            oof, tst = np.zeros(len(y_v)), np.zeros(len(s_t))
            for k in range(5):
                tr, te = row_fold != k, row_fold == k
                cb = CatBoostClassifier(iterations=650, learning_rate=0.04, depth=6, l2_leaf_reg=15.0, rsm=0.35,
                                        border_count=128, thread_count=24, random_seed=700 + k, verbose=0,
                                        bootstrap_type="Bernoulli", subsample=0.8, loss_function="CrossEntropy")
                cb.fit(X_v[tr], y_soft[tr])
                oof[te] = cb.predict(X_v[te], prediction_type="RawFormulaVal")
                tst += cb.predict(X_t, prediction_type="RawFormulaVal") / 5.0
            save_and_log("S7_stand_cb_soft", oof, tst, t1)

    if args.only in ("set", "all"):
        # S8: PyTorch Listwise Set-Transformer (2-layer BiasBlock, cosine + cat + f2 attention bias!)
        if not (out_dir / "test_S8_set_transformer.npy").exists():
            from avito.data import embedding_table
            t1 = time.time()
            keep_nn = [i for i, nm in enumerate(names_v) if not nm.startswith(("int_", "aud_", "sf_")) or nm in (
                "int_category_id", "int_feed_size", "int_history_size", "int_embedding_cosine",
                "int_history_cosine_max", "int_history_cosine_decay", "int_full_history_max",
                "int_full_history_category_max", "int_intent_log_decay_05", "int_set_similar_5_count",
                "int_set_top3_cosine", "int_stat_item_ctr_50", "int_stat_user_ctr_500",
            )]
            cat_v = np.load("artifacts/nn/val/category_id.npy")
            eidx_v = np.load("artifacts/nn/val/item_id__embedding_idx.npy")
            emb_v = embedding_table(Path("data/competition/val"))
            cat_t = np.load("artifacts/nn/test/category_id.npy")
            eidx_t = np.load("artifacts/nn/test/item_id__embedding_idx.npy")
            emb_t = embedding_table(Path("data/competition/test"))
            f2_idx = names_v.index("f2")
            oof, tst = train_set_reranker_val_test(
                X_v[:, keep_nn], s_v, y_v, m_v, cat_v, X_v[:, f2_idx], eidx_v, emb_v,
                X_t[:, keep_nn], s_t, m_t, cat_t, X_t[:, f2_idx], eidx_t, emb_t,
                folds, seeds=(700, 800), epochs=12,
            )
            save_and_log("S8_set_transformer", oof, tst, t1)

    print(f"Stage-2 Full Suite COMPLETE in {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
