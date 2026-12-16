"""Adversarial validation and bounded feed weights using UNLABELED val/test features."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

CONSTANT = [
    "feed_size",
    "history_size",
    "user_norm",
    "history_unique_categories",
    "history_unique_items",
    "history_embedding_fraction",
    "stat_user_log_count",
    "stat_user_log_positive",
    *[f"history_event_{i}_fraction" for i in range(1, 11)],
]
VARYING = [
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "item_norm",
    "embedding_cosine",
    "history_cosine_max",
    "stat_item_log_count",
    "stat_user_category_log_positive",
]


def summarize(cache):
    files = sorted(cache.glob("*.parquet"))
    return (
        pl.scan_parquet(files)
        .group_by("feed_id")
        .agg(
            *[pl.col(name).first() for name in CONSTANT],
            *[
                expr
                for name in VARYING
                for expr in [
                    pl.col(name).mean().alias(name + "_mean"),
                    pl.col(name).std(ddof=0).fill_null(0).alias(name + "_std"),
                ]
            ],
        )
        .collect(engine="streaming")
        .sort("feed_id")
    )


def build(train_cache, val_cache, test_cache, output, threads=8):
    if output.exists():
        raise FileExistsError(output)
    train = summarize(train_cache)
    domain = pl.concat([summarize(val_cache), summarize(test_cache)])
    features = [x for x in train.columns if x != "feed_id"]
    matrix = np.vstack([train.select(features).to_numpy(), domain.select(features).to_numpy()])
    labels = np.r_[np.zeros(len(train)), np.ones(len(domain))]
    ids = np.r_[train["feed_id"].to_numpy(), domain["feed_id"].to_numpy()]
    valid = (ids.astype(np.int64) * 104729 + 42) % 5 == 0
    params = dict(
        objective="binary",
        metric="auc",
        num_leaves=31,
        min_data_in_leaf=200,
        max_bin=127,
        learning_rate=0.05,
        lambda_l2=20.0,
        scale_pos_weight=len(train) / len(domain),
        num_threads=threads,
        verbosity=-1,
        seed=42,
        deterministic=True,
        force_col_wise=True,
    )
    model = lgb.train(
        params,
        lgb.Dataset(matrix[~valid], label=labels[~valid], feature_name=features),
        num_boost_round=400,
        valid_sets=[lgb.Dataset(matrix[valid], label=labels[valid], feature_name=features)],
        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(50)],
    )
    p = model.predict(train.select(features).to_numpy(), num_threads=threads)
    weights = np.clip(p / np.maximum(1 - p, 1e-6), 0.05, 5.0)
    weights /= weights.mean()
    output.parent.mkdir(parents=True, exist_ok=True)
    train.select("feed_id").with_columns(pl.Series("weight", weights.astype(np.float32))).write_parquet(
        output
    )
    report = {
        "auxiliary_task": "Distinguish train feeds from unlabeled val/test feeds",
        "holdout_auc": model.best_score["valid_0"]["auc"],
        "features": features,
        "train_feeds": len(train),
        "domain_feeds": len(domain),
        "weight_quantiles": np.quantile(weights, [0, 0.1, 0.5, 0.9, 1]).tolist(),
        "uses_competition_target": False,
        "data_sources": [str(train_cache), str(val_cache), str(test_cache)],
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    model.save_model(str(output.with_suffix(".model.txt")))
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-cache", type=Path, default=Path("artifacts/with_stats/train"))
    p.add_argument("--val-cache", type=Path, default=Path("artifacts/with_stats/val"))
    p.add_argument("--test-cache", type=Path, default=Path("artifacts/strong_test"))
    p.add_argument("--output", type=Path, default=Path("artifacts/domain_weights.parquet"))
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    build(a.train_cache, a.val_cache, a.test_cache, a.output, a.threads)
