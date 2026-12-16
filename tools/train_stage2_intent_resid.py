"""Residual Stage-2 Intent + Global + Graph + Neural-Disagreement Reranker (ZERO Bayes Distortion!):
Fixes why standalone ValStack hurt after Counter-Physics (standalone Soft-NDCG distorts feed-level log-odds scale
against Counter-Physics!), by training strictly as an EXACT BAYES RESIDUAL (init_score / baseline = full base_v
INCLUDING Counter-Physics + R292 + TSG + LUPI + Linear QSM!) on:
  - ALL 265 artifacts/intent tabular/category/history-event/set-similarity features
  - ALL covis + u2u + cl features
  - 3 orthogonal train-trained tabular models (intent-xendcg-large, neural-intent-large, statistics-xendcg)
  - ALL Stage-1 neural scores, top-gaps, and cross-architecture disagreements (MR2, DIR1, ..., 6L, 6M, FT533v2)
  - ALL Global v4 + Graph KNN v4 + Semantic-Twin + ev10 + ResidEB 533k features
  - Strict USER-GROUPED 5-fold CV + strict chronological forward (fit+tune -> late) verification + val/test parity!
"""

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize

from avito.megaranker_v2 import qsm_loss_np, val_splits
from avito.metrics import ndcg_by_group
from avito.seqrank import feed_hash_fold
from avito.train import CATEGORICAL
from tools.make_sub_v043 import fc, get_pub_weights
from tools.train_valstack_v044 import load_full_matrix, map_to_flat

KEYS = ["feed_id", "item_id"]
NN = Path("artifacts/nn")
D44 = Path("/data/avito_v044")


def map_flat_to_cache(flat_keys, cache_keys, arr):
    df = flat_keys.with_columns(pl.Series("v", arr.astype(np.float64))).group_by(KEYS).agg(pl.col("v").mean())
    out = cache_keys.with_columns(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)
    ).join(df, on=KEYS, how="left", maintain_order="left")["v"].to_numpy()
    assert not np.isnan(out).any(), "NaNs in map_flat_to_cache!"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-npz", type=Path, required=True, help="NPZ with base_v, base_v_eval, base_t, hits_v, neg_v")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--extra", nargs="*", default=[
        f"MR2:{D44}/MR2_MegaV2",
        f"DIR1:{D44}/DIR1_DeepInt",
    ])
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()

    t0 = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    extra_runs = [tuple(x.split(":", 1)) for x in a.extra]

    B = np.load(a.base_npz)
    base_v_flat = B["base_v"].astype(np.float64)
    base_v_eval = B["base_v_eval"].astype(np.float64)
    base_t_flat = B["base_t"].astype(np.float64)
    hits_v = B["hits_v"].astype(np.float64)
    neg_v = B["neg_v"].astype(np.float64)

    vk, vflat, Xv, names, vsizes = load_full_matrix("val", extra_runs, a.threads)
    tk, tflat, Xt, tnames, tsizes = load_full_matrix("test", extra_runs, a.threads)
    assert names == tnames

    m_v, y_v_flat = np.load(NN / "val/m.npy"), np.load(NN / "val/target.npy")
    m_t = np.load(NN / "test/m.npy")
    fid_v, uid_v = np.load(NN / "val/feed_id.npy"), np.load(NN / "val/user_id.npy")
    fit_v, tune_v, late_v = val_splits()
    ll_v = late_v & (m_v > 150)
    w_pub = get_pub_weights(m_v, m_t)

    # Map base_v (clean, without hits/neg) & metadata onto cache order!
    base_c = map_flat_to_cache(vflat, vk, base_v_flat)
    base_ct = map_flat_to_cache(tflat, tk, base_t_flat)

    # Add base_c zscore & top-gap as residual context features!
    from tools.make_sub3 import zscore
    from tools.train_valstack_v044 import feed_top_gap
    b_add_v = np.column_stack([
        base_c.astype(np.float32),
        zscore(base_c, vsizes).astype(np.float32),
        feed_top_gap(base_c, vsizes),
    ])
    b_add_t = np.column_stack([
        base_ct.astype(np.float32),
        zscore(base_ct, tsizes).astype(np.float32),
        feed_top_gap(base_ct, tsizes),
    ])
    Xv = np.hstack([Xv, b_add_v])
    Xt = np.hstack([Xt, b_add_t])
    names = names + ["base_raw", "base_z", "base_gap"]
    print(f"Loaded Residual Intent Stage-2: Xv={Xv.shape}, Xt={Xt.shape} in {time.time()-t0:.1f}s", flush=True)

    # User-grouped 5-fold CV + chronological fit+tune -> late!
    keys_u = np.where(uid_v > 0, uid_v.astype(np.int64), -1 - fid_v.astype(np.int64))
    folds_f = feed_hash_fold(keys_u.astype(np.uint64), 5, seed=42)
    df_meta = pl.DataFrame({"feed_id": fid_v.astype(np.int32), "fold": folds_f.astype(np.int32), "is_ft": (fit_v | tune_v), "is_late": late_v})
    df_y = vflat.with_columns(pl.Series("y", y_v_flat.astype(np.int8))).group_by(KEYS).agg(pl.col("y").max())
    vmeta = vk.with_columns(pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32)).join(df_meta, on="feed_id", how="left").join(df_y, on=KEYS, how="left")
    y_c = vmeta["y"].to_numpy().astype(np.float64)
    rowfold = vmeta["fold"].to_numpy()
    r_ft = vmeta["is_ft"].to_numpy()
    r_la = vmeta["is_late"].to_numpy()
    gid_v = np.repeat(np.arange(len(vsizes), dtype=np.int32), vsizes)
    gid_t = np.repeat(np.arange(len(tsizes), dtype=np.int32), tsizes)
    cats = [c for c in CATEGORICAL if c in names]

    # Calibrate init_score for binary logloss residual (2 scalars only!)
    cal = minimize(lambda w: np.mean(np.logaddexp(0, w[0] * base_c + w[1]) - y_c * (w[0] * base_c + w[1])), [1.0, -3.5], method="BFGS").x
    init_v = cal[0] * base_c + cal[1]
    print(f"Base calibration: slope={cal[0]:.4f} intercept={cal[1]:.4f}", flush=True)

    nd0 = ndcg_by_group(y_v_flat, base_v_eval, m_v, (None, 1))
    qa0 = qsm_loss_np(base_v_flat, y_v_flat, m_v, m_v > 0)
    ql0 = qsm_loss_np(base_v_flat, y_v_flat, m_v, late_v)
    qll0 = qsm_loss_np(base_v_flat, y_v_flat, m_v, ll_v)
    print(f"  [BASE            ] | val={nd0['ndcg'].mean():.6f} pub_w={float((nd0['ndcg']*w_pub).sum()):.6f} late={nd0['ndcg'][late_v].mean():.5f} @1_L={nd0['ndcg_at_1'][late_v].mean():.5f} | QSM all={qa0:.5f} L={ql0:.5f} ll={qll0:.5f}", flush=True)

    def audit(tag, oof_c, tst_c, fwd_la_c, t1, scales=(0.35, 0.50, 0.75, 1.0)):
        oof_f = fc(map_to_flat(vk, vflat, oof_c), m_v)
        tst_f = fc(map_to_flat(tk, tflat, tst_c), m_t)
        ff_c = np.zeros_like(oof_c); ff_c[r_la] = fwd_la_c
        fwd_f = fc(map_to_flat(vk, vflat, ff_c), m_v)
        np.save(a.output / f"val_{tag}.npy", oof_f.astype(np.float32))
        np.save(a.output / f"test_{tag}.npy", tst_f.astype(np.float32))
        np.save(a.output / f"fwd_{tag}.npy", fwd_f.astype(np.float32))
        print(f"  [{tag:18s}] ({time.time()-t1:4.0f}s) | std v/t={oof_f.std():.4f}/{tst_f.std():.4f} ({100*tst_f.std()/max(oof_f.std(),1e-9):.1f}%)", flush=True)
        for s in scales:
            nd = ndcg_by_group(y_v_flat, base_v_eval + s * oof_f, m_v, (None, 1))
            ndf = ndcg_by_group(y_v_flat, base_v_eval + s * fwd_f, m_v, (None, 1))
            qa = qsm_loss_np(base_v_flat + s * oof_f, y_v_flat, m_v, m_v > 0)
            ql = qsm_loss_np(base_v_flat + s * oof_f, y_v_flat, m_v, late_v)
            qfl = qsm_loss_np(base_v_flat + s * fwd_f, y_v_flat, m_v, late_v)
            qll = qsm_loss_np(base_v_flat + s * oof_f, y_v_flat, m_v, ll_v)
            print(
                f"    w={s:4.2f} | val={nd['ndcg'].mean():.5f}({nd['ndcg'].mean()-nd0['ndcg'].mean():+.5f}) pub_w={float((nd['ndcg']*w_pub).sum()):.5f} "
                f"FWD->L={ndf['ndcg'][late_v].mean():.5f}({ndf['ndcg'][late_v].mean()-nd0['ndcg'][late_v].mean():+.5f}) @1_FL={ndf['ndcg_at_1'][late_v].mean():.5f} | "
                f"QSM all={qa:.5f}({qa-qa0:+.5f}) L={ql:.5f} fwdL={qfl:.5f}({qfl-ql0:+.5f}) ll={qll:.5f}({qll-qll0:+.5f})",
                flush=True,
            )

    # 1. LightGBM Residual Binary Logloss (strongly regularized shallow trees -> zero overfit!)
    t1 = time.time()
    oof_lgb = np.zeros(len(y_c), np.float64)
    tst_lgb = np.zeros(len(Xt), np.float64)
    fwd_lgb = np.zeros(int(r_la.sum()), np.float64)
    gain = np.zeros(len(names), np.float64)
    for sd in (0, 1):
        for k in range(5):
            tr = rowfold != k
            params = dict(
                objective="binary", learning_rate=0.02, num_leaves=19, max_depth=6, min_data_in_leaf=600,
                feature_fraction=0.25, bagging_fraction=0.80, bagging_freq=1, lambda_l2=80.0,
                verbosity=-1, num_threads=a.threads, seed=5000 + sd * 100 + k,
            )
            mdl = lgb.train(params, lgb.Dataset(Xv[tr], label=y_c[tr], init_score=init_v[tr], feature_name=names, categorical_feature=cats), 450)
            oof_lgb[~tr] += mdl.predict(Xv[~tr], raw_score=True) / 2.0
            tst_lgb += mdl.predict(Xt, raw_score=True) / 10.0
            gain += mdl.feature_importance("gain")
        mdl_f = lgb.train(
            dict(objective="binary", learning_rate=0.02, num_leaves=19, max_depth=6, min_data_in_leaf=600,
                 feature_fraction=0.25, bagging_fraction=0.80, bagging_freq=1, lambda_l2=80.0,
                 verbosity=-1, num_threads=a.threads, seed=5500 + sd * 100),
            lgb.Dataset(Xv[r_ft], label=y_c[r_ft], init_score=init_v[r_ft], feature_name=names, categorical_feature=cats), 450,
        )
        fwd_lgb += mdl_f.predict(Xv[r_la], raw_score=True) / 2.0
    audit("resid_intent_lgb", oof_lgb, tst_lgb, fwd_lgb, t1, scales=(0.25, 0.40, 0.60, 0.85, 1.0))
    top20 = [(names[i], round(float(gain[i] / max(gain.sum(), 1e-9)), 4)) for i in np.argsort(-gain)[:20]]
    print("  Top-20 Resid-LGB gain:", top20, flush=True)

    # 2. CatBoost Residual QuerySoftMax (oblivious trees directly optimizing QuerySoftMax on top of base_c!)
    t2 = time.time()
    oof_cb = np.zeros(len(y_c), np.float64)
    tst_cb = np.zeros(len(Xt), np.float64)
    p_t0 = Pool(Xt, group_id=gid_t, baseline=np.zeros(len(Xt), np.float64))
    for k in range(5):
        tr = rowfold != k
        cb = CatBoostRanker(
            loss_function="QuerySoftMax", iterations=550, learning_rate=0.025, depth=5, l2_leaf_reg=90.0,
            rsm=0.30, border_count=128, thread_count=a.threads, random_seed=6000 + k, verbose=0,
            bootstrap_type="Bernoulli", subsample=0.80,
        )
        cb.fit(Pool(Xv[tr], label=y_c[tr], group_id=gid_v[tr], baseline=base_c[tr]))
        oof_cb[~tr] = cb.predict(Pool(Xv[~tr], group_id=gid_v[~tr], baseline=np.zeros(int((~tr).sum()), np.float64)))
        tst_cb += cb.predict(p_t0) / 5.0
    cbf = CatBoostRanker(
        loss_function="QuerySoftMax", iterations=550, learning_rate=0.025, depth=5, l2_leaf_reg=90.0,
        rsm=0.30, border_count=128, thread_count=a.threads, random_seed=6099, verbose=0,
        bootstrap_type="Bernoulli", subsample=0.80,
    )
    cbf.fit(Pool(Xv[r_ft], label=y_c[r_ft], group_id=gid_v[r_ft], baseline=base_c[r_ft]))
    fwd_cb = cbf.predict(Pool(Xv[r_la], group_id=gid_v[r_la], baseline=np.zeros(int(r_la.sum()), np.float64)))
    audit("resid_intent_cbq", oof_cb, tst_cb, fwd_cb, t2, scales=(0.35, 0.55, 0.75, 1.0))

    # 3. 50/50 Blend of Residual LGB + Residual CB_QSM!
    audit("resid_intent_mix", 0.50 * oof_lgb + 0.50 * oof_cb, 0.50 * tst_lgb + 0.50 * tst_cb, 0.50 * fwd_lgb + 0.50 * fwd_cb, t0, scales=(0.40, 0.60, 0.80, 1.0))
    (a.output / "meta.json").write_text(json.dumps({"features": len(names), "top20_lgb": top20}, indent=2))
    print(f"DONE Residual Intent Stage-2 in {time.time()-t0:.0f}s!", flush=True)


if __name__ == "__main__":
    main()
