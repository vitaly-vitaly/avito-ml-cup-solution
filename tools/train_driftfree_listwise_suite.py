"""Multi-Seed, Multi-Depth Drift-Free Listwise Reranker Suite (on 304 zero-drift within-feed features):
  Builds on our 4-for-4 all-split winner D3_res_cb_qsm (fit +0.00013, tune +0.00011, late +0.00009, llong +0.00041!):
    --only gbdt:
      L1_qsm_d4    : CatBoost QuerySoftMax depth=4, 550 iters, 2 seeds
      L2_qsm_d5    : CatBoost QuerySoftMax depth=5, 450 iters, 3 seeds (variance-reduced D3!)
      L3_qsm_d6    : CatBoost QuerySoftMax depth=6, 400 iters, 2 seeds
      L4_plp_d5    : CatBoost PairLogitPairwise depth=5, 400 iters, 2 seeds (pairwise within-feed diversity!)
    --only set:
      L5_set_df    : 2-seed PyTorch Listwise Set-Transformer (BiasBlock with cosine + cat + f2 attention bias)
                     trained strictly on the 304 zero-drift within-feed features!
  Saves to runs/stage2-driftfree-listwise-v1/ and audits strictly on ALL 4 splits under v039!
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from avito.metrics import ndcg_by_group
from avito.seqrank import feed_hash_fold
from tools.f5_future import fit_init
from tools.make_sub3 import blend as ms_blend, zscore
from tools.make_sub_v035 import fixed_hits
from tools.make_sub_v037 import raw_ens_stats
from tools.score_global_choices import splits
from tools.stage2_features import build_stage2_matrix
from tools.train_stage2_driftfree import select_driftfree_cols


def user_grouped_folds(feed_ids, user_ids, n_folds=5, seed=42):
    keys = np.where(user_ids > 0, user_ids.astype(np.int64), -1 - feed_ids.astype(np.int64))
    return feed_hash_fold(keys.astype(np.uint64), n_folds, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("gbdt", "set"), default="gbdt")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path("runs/stage2-driftfree-listwise-v1")
    out_dir.mkdir(parents=True, exist_ok=True)

    X_v_full, names_v, s_v, _, m_v = build_stage2_matrix("val")
    X_t_full, names_t, s_t, _, m_t = build_stage2_matrix("test")
    assert names_v == names_t
    keep = select_driftfree_cols(names_v)
    X_v, X_t = X_v_full[:, keep], X_t_full[:, keep]
    names = [names_v[i] for i in keep]
    del X_v_full, X_t_full
    print(f"Drift-Free Listwise matrix ({args.only}): val={X_v.shape}, test={X_t.shape}", flush=True)

    y_v = np.load("artifacts/nn/val/target.npy")
    uid_v = np.load("artifacts/nn/val/user_id.npy")
    fid_v = np.load("artifacts/nn/val/feed_id.npy")
    fit_v, tune_v, late_v = splits()
    late_long = late_v & (m_v > 150)

    folds = user_grouped_folds(fid_v, uid_v, n_folds=5, seed=42)
    row_fold = np.repeat(folds, m_v)
    feed_id_v = np.repeat(np.arange(len(m_v), dtype=np.int32), m_v)
    feed_id_t = np.repeat(np.arange(len(m_t), dtype=np.int32), m_t)

    # Load v037/Grand-Trinity reference for clean all-split audit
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

    def lzc(p):
        x = np.load(p)
        return np.where(has_v, x - x[~has_v].mean(), 0.0)

    B_trin = (
        0.200 * lzc("runs/mega-counter-v2/val_b1.npy")
        + 0.050 * lzc("runs/mega-counter-v2/val_b2.npy")
        + 0.125 * lzc("runs/mega-counter-v4/val_v4_b1.npy")
        + 0.125 * lzc("runs/mega-counter-v4/val_v4_b2.npy")
        + 0.200 * lzc("runs/mega-counter-v5/val_v5_b1.npy")
        + 0.200 * lzc("runs/mega-counter-v5/val_v5_b2.npy")
        + 0.100 * lzc("runs/mega-counter-v5/val_v5_b3.npy")
    )
    hits_v, _, _ = fixed_hits("val")
    nd_ref = ndcg_by_group(y_v, tau_fv * base37 + 0.95 * B_trin + 1e3 * hits_v, m_v, (None,))["ndcg"]
    sz_s1 = zscore(s_v, m_v)
    print(f"Ref (Grand Trinity, no D): all={nd_ref.mean():.6f} fit={nd_ref[fit_v].mean():.6f} tune={nd_ref[tune_v].mean():.6f} late={nd_ref[late_v].mean():.6f} llong={nd_ref[late_long].mean():.5f}", flush=True)

    def save_and_audit(tag, oof, tst, t1):
        dd = zscore(oof, m_v) - sz_s1
        nd = ndcg_by_group(y_v, tau_fv * (base37 + 0.12 * dd) + 0.95 * B_trin + 1e3 * hits_v, m_v, (None,))["ndcg"]
        print(f"=== {tag} ({time.time()-t1:.0f}s) | +0.12 on Trin: all={nd.mean():.6f} ({nd.mean()-nd_ref.mean():+.6f}) | fit={nd[fit_v].mean()-nd_ref[fit_v].mean():+.5f} tune={nd[tune_v].mean()-nd_ref[tune_v].mean():+.5f} late={nd[late_v].mean()-nd_ref[late_v].mean():+.5f} llong={nd[late_long].mean()-nd_ref[late_long].mean():+.5f} ===", flush=True)
        np.save(out_dir / f"val_{tag}.npy", oof.astype(np.float32))
        np.save(out_dir / f"test_{tag}.npy", tst.astype(np.float32))

    if args.only == "gbdt":
        from catboost import CatBoostRanker, Pool
        pool_t = Pool(X_t, group_id=feed_id_t)

        configs = [
            ("L1_qsm_d4", "QuerySoftMax", 4, 550, 0.030, 35.0, (100, 150)),
            ("L2_qsm_d5", "QuerySoftMax", 5, 450, 0.030, 40.0, (200, 250, 280)),
            ("L3_qsm_d6", "QuerySoftMax", 6, 400, 0.025, 45.0, (300, 350)),
            ("L4_plp_d5", "PairLogitPairwise", 5, 350, 0.030, 40.0, (400, 450)),
        ]
        for tag, loss_fn, depth, iters, lr, l2, seeds in configs:
            if (out_dir / f"test_{tag}.npy").exists():
                print(f"Skipping completed {tag}", flush=True)
                continue
            t1 = time.time()
            oof, tst = np.zeros(len(y_v)), np.zeros(len(s_t))
            for k in range(5):
                tr, te = row_fold != k, row_fold == k
                p_tr = Pool(X_v[tr], label=y_v[tr].astype(np.float32), group_id=feed_id_v[tr], baseline=s_v[tr])
                p_te = Pool(X_v[te], group_id=feed_id_v[te])
                for sd in seeds:
                    cb = CatBoostRanker(
                        iterations=iters, learning_rate=lr, depth=depth, l2_leaf_reg=l2, rsm=0.35,
                        border_count=128, thread_count=24, random_seed=sd + k, verbose=0, loss_function=loss_fn,
                    )
                    cb.fit(p_tr)
                    oof[te] += (s_v[te] + cb.predict(p_te)) / len(seeds)
                    tst += (s_t + cb.predict(pool_t)) / (5.0 * len(seeds))
            save_and_audit(tag, oof, tst, t1)
        del pool_t

    if args.only == "set":
        if not (out_dir / "test_L5_set_df.npy").exists():
            from avito.data import embedding_table
            from tools.train_stage2_full import train_set_reranker_val_test
            t1 = time.time()
            cat_v = np.load("artifacts/nn/val/category_id.npy")
            eidx_v = np.load("artifacts/nn/val/item_id__embedding_idx.npy")
            emb_v = embedding_table(Path("data/competition/val"))
            cat_t = np.load("artifacts/nn/test/category_id.npy")
            eidx_t = np.load("artifacts/nn/test/item_id__embedding_idx.npy")
            emb_t = embedding_table(Path("data/competition/test"))
            f2_idx = names.index("f2")
            oof, tst = train_set_reranker_val_test(
                X_v, s_v, y_v, m_v, cat_v, X_v[:, f2_idx], eidx_v, emb_v,
                X_t, s_t, m_t, cat_t, X_t[:, f2_idx], eidx_t, emb_t,
                folds, seeds=(700, 800), epochs=12,
            )
            save_and_audit("L5_set_df", oof, tst, t1)

    print(f"Drift-Free Listwise Suite ({args.only}) COMPLETE in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
