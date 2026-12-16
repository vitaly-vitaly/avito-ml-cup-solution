"""Train a CPU LightGBM ranker with official NDCG early stopping."""

import argparse
import gc
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from avito.features import BASE_FEATURES
from avito.metrics import ndcg_by_group, ranking_metrics

CATEGORICAL = [
    "category_id",
    "weekday",
    "history_common_source",
    "nearest_history_event",
    "nearest_history_source",
    "full_history_nearest_event",
    "full_history_nearest_source",
]


def load_cache(directory, columns=None):
    directory = Path(directory)
    if not (directory / "manifest.json").exists():
        raise ValueError(f"Feature cache is incomplete: {directory}")
    return pl.read_parquet(sorted(directory.glob("*.parquet")), columns=columns)


def group_sizes(frame):
    ids = frame["feed_id"].to_numpy()
    sizes = np.diff(np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1, len(ids)]).astype(np.int32)
    if len(sizes) != frame["feed_id"].n_unique():
        raise ValueError("A feed occurs in multiple non-contiguous blocks")
    return sizes


def training_positions(data, candidates):
    """Align original exposure positions by keys; never make them model features."""
    keys = ["feed_id", "item_id"]
    feeds = candidates.select("feed_id").unique()
    files = sorted((Path(data) / "train/impressions").glob("*.parquet"))
    raw = (
        pl.scan_parquet(files)
        .select("feed_id", "item_id", "pos")
        .join(feeds.lazy(), on="feed_id", how="semi")
        .explode("item_id", "pos", empty_as_null=False)
        .collect(engine="streaming")
    )
    aligned = candidates.select(keys).join(raw, on=keys, how="left", validate="1:1", maintain_order="left")
    if aligned["pos"].null_count() or aligned["pos"].min() < 0:
        raise ValueError("Original training positions are missing/invalid")
    return aligned["pos"].to_numpy().astype(np.int32)


def observed_prefix_mask(labels, positions, sizes, margin=0):
    """Keep the prefix through the last positive; do not label the unseen tail negative."""
    labels, positions, sizes = np.asarray(labels), np.asarray(positions), np.asarray(sizes)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    last = np.maximum.reduceat(np.where(labels > 0, positions, -1), starts)
    keep = positions <= np.repeat(last + margin, sizes)
    positives = np.add.reduceat(labels, starts)
    retained = np.add.reduceat(keep.astype(int), starts)
    informative = (positives > 0) & (retained > positives)
    return keep & np.repeat(informative, sizes)


def make_evaluator(labels, sizes, feed_weights=None):
    # Fixed grouping arrays are reused on every boosting iteration.
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    groups = np.repeat(np.arange(len(sizes)), sizes)
    discounts = 1.0 / np.log2(np.arange(sizes.max()) + 2.0)
    positions = np.arange(len(labels)) - np.repeat(starts, sizes)
    discount_rows = discounts[positions]
    positives = np.add.reduceat(labels, starts).astype(np.int64)
    ideal = np.r_[0.0, np.cumsum(discounts)][positives]

    def evaluate(scores, dataset):
        order = np.lexsort((labels, -scores, groups))
        dcg = np.add.reduceat(labels[order] * discount_rows, starts)
        values = np.divide(dcg, ideal, out=np.ones(len(sizes)), where=ideal > 0)
        official = ("official_ndcg", float(values.mean()), True)
        if feed_weights is not None:
            return [("public_size_ndcg", float(np.average(values, weights=feed_weights)), True), official]
        return official

    return evaluate


def train(
    train_cache,
    val_cache,
    output,
    feature_set="history",
    objective="lambdarank",
    iterations=1000,
    early_stopping=80,
    learning_rate=0.06,
    num_leaves=63,
    min_data_in_leaf=150,
    seed=42,
    threads=16,
    debias_position=False,
    data=Path("data/competition"),
    max_bin=127,
    truncation=301,
    group_weights=None,
    exposure_prefix=False,
    exposure_margin=0,
    val_weights=None,
):
    source_hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")
    }
    if debias_position and objective != "lambdarank":
        raise ValueError("Native position bias correction requires LambdaRank")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose a new run directory: {output}")
    output.mkdir(parents=True)
    started = time.monotonic()
    train_manifest = json.loads((Path(train_cache) / "manifest.json").read_text())
    val_manifest = json.loads((Path(val_cache) / "manifest.json").read_text())
    if train_manifest["config"]["split"] != "train" or val_manifest["config"]["split"] != "val":
        raise ValueError("Training and validation caches must use their respective official splits")
    if val_manifest["config"]["fraction"] != 1.0:
        raise ValueError("Use the full official validation split")
    features = BASE_FEATURES if feature_set == "base" else train_manifest["features"]
    if feature_set == "context":
        features = [f for f in features if not f.startswith("user_item_product_")]
    if not set(features).issubset(val_manifest["features"]):
        raise ValueError("Train and validation feature schemas differ")
    cats = [name for name in CATEGORICAL if name in features]
    params = dict(
        objective=objective,
        metric="None",
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_data_in_leaf=min_data_in_leaf,
        max_bin=max_bin,
        feature_fraction=0.9,
        lambda_l2=5.0,
        verbosity=-1,
        num_threads=threads,
        seed=seed,
        deterministic=True,
        force_col_wise=True,
        lambdarank_truncation_level=truncation,
        label_gain=[0, 1],
    )
    print(
        f"Loading {len(features)} features ({feature_set}), train={train_manifest['rows']:,} rows", flush=True
    )
    need_positions = debias_position or exposure_prefix
    tr = load_cache(train_cache, ["feed_id", "target", *(["item_id"] if need_positions else []), *features])
    tr_sizes = group_sizes(tr)
    positions = training_positions(data, tr) if need_positions else None
    original_rows = len(tr)
    if exposure_prefix:
        keep = observed_prefix_mask(tr["target"].to_numpy(), positions, tr_sizes, exposure_margin)
        tr = tr.filter(pl.Series(keep))
        positions = positions[keep]
        tr_sizes = group_sizes(tr)
        print(
            f"Observed-prefix training: {len(tr):,}/{original_rows:,} candidates, {len(tr_sizes):,} feeds",
            flush=True,
        )
    tr_labels = tr["target"].to_numpy()
    row_weights = None
    if group_weights:
        weights = pl.read_parquet(group_weights)
        aligned = tr.select("feed_id").join(
            weights, on="feed_id", how="left", validate="m:1", maintain_order="left"
        )
        if (
            aligned["weight"].null_count()
            or not aligned["weight"].is_finite().all()
            or aligned["weight"].min() <= 0
        ):
            raise ValueError("Invalid or incomplete feed weights")
        row_weights = aligned["weight"].to_numpy()
    if not debias_position:
        positions = None
    if debias_position:
        params["lambdarank_position_bias_regularization"] = 1.0
        print(f"Native position bias correction: {len(np.unique(positions))} exposure positions", flush=True)
    train_set = lgb.Dataset(
        tr.select(features).to_numpy(order="c"),
        label=tr_labels,
        group=tr_sizes,
        feature_name=features,
        categorical_feature=cats,
        params=params,
        position=positions,
        weight=row_weights,
    )
    train_set.construct()
    del tr
    gc.collect()
    va = load_cache(val_cache, ["feed_id", "item_id", "timestamp", "target", *features])
    va_sizes = group_sizes(va)
    va_labels = va["target"].to_numpy()
    feed_weights = None
    if val_weights:
        starts = np.r_[0, np.cumsum(va_sizes)[:-1]]
        ids = pl.DataFrame({"feed_id": va["feed_id"].to_numpy()[starts]})
        feed_weights = ids.join(
            pl.read_parquet(val_weights), on="feed_id", how="left", validate="1:1", maintain_order="left"
        )["weight"].to_numpy()
        if not np.isfinite(feed_weights).all() or (feed_weights <= 0).any():
            raise ValueError("Invalid validation feed weights")
    va_matrix = va.select(features).to_numpy(order="c")
    valid_set = lgb.Dataset(
        va_matrix,
        label=va_labels,
        group=va_sizes,
        reference=train_set,
        feature_name=features,
        categorical_feature=cats,
    )
    history = {}
    print(f"Training, val={len(va):,} candidates in {len(va_sizes):,} feeds", flush=True)
    model = lgb.train(
        params,
        train_set,
        num_boost_round=iterations,
        valid_sets=[valid_set],
        valid_names=["val"],
        feval=make_evaluator(va_labels, va_sizes, feed_weights),
        callbacks=[
            lgb.early_stopping(early_stopping, first_metric_only=True),
            lgb.log_evaluation(25),
            lgb.record_evaluation(history),
        ],
    )
    model.save_model(str(output / "model.txt"))
    scores = model.predict(va_matrix, num_threads=threads).astype(np.float32)
    metrics = ranking_metrics(va_labels, scores, va_sizes)
    per_feed = ndcg_by_group(va_labels, scores, va_sizes)["ndcg"]
    if feed_weights is not None:
        metrics["public_size_ndcg"] = float(np.average(per_feed, weights=feed_weights))
    metrics["ndcg_standard_error"] = float(per_feed.std(ddof=1) / np.sqrt(len(per_feed)))
    starts = np.r_[0, np.cumsum(va_sizes)[:-1]]
    timestamps = va["timestamp"].to_numpy()[starts]
    mid = np.median(timestamps)
    metrics["ndcg_early_half"] = float(per_feed[timestamps <= mid].mean())
    metrics["ndcg_late_half"] = float(per_feed[timestamps > mid].mean())
    va.select("feed_id", "item_id", "timestamp", "target").with_columns(
        pl.Series("score", scores)
    ).write_parquet(output / "val_predictions.parquet")
    pl.DataFrame(
        {
            "feature": features,
            "gain": model.feature_importance(importance_type="gain"),
            "splits": model.feature_importance(importance_type="split"),
        }
    ).sort("gain", descending=True).write_csv(output / "feature_importance.csv")
    report = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        config=dict(
            train_cache=str(train_cache),
            val_cache=str(val_cache),
            feature_set=feature_set,
            objective=objective,
            iterations=iterations,
            early_stopping=early_stopping,
            debias_position=debias_position,
            group_weights=str(group_weights) if group_weights else None,
            exposure_prefix=exposure_prefix,
            exposure_margin=exposure_margin,
            val_weights=str(val_weights) if val_weights else None,
        ),
        params=params,
        features=features,
        categorical_features=cats,
        metrics=metrics,
        best_iteration=model.best_iteration,
        train_feeds=int(len(tr_sizes)),
        train_candidates=int(tr_sizes.sum()),
        val_feeds=len(va_sizes),
        val_candidates=len(va),
        seconds=time.monotonic() - started,
        cache_fingerprints={"train": train_manifest["fingerprint"], "val": val_manifest["fingerprint"]},
        versions={
            "python": platform.python_version(),
            "lightgbm": lgb.__version__,
            "numpy": np.__version__,
            "polars": pl.__version__,
        },
        source_hashes=source_hashes,
    )
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    (output / "learning_curve.json").write_text(json.dumps(history) + "\n")
    print(json.dumps({k: report[k] for k in ("metrics", "best_iteration", "seconds")}, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-cache", type=Path, default=Path("artifacts/features/train"))
    parser.add_argument("--val-cache", type=Path, default=Path("artifacts/features/val"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-set", choices=["base", "history", "context"], default="history")
    parser.add_argument("--objective", choices=["lambdarank", "rank_xendcg"], default="lambdarank")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--early-stopping", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=0.06)
    parser.add_argument("--num-leaves", type=int, default=63)
    parser.add_argument("--min-data-in-leaf", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--debias-position", action="store_true")
    parser.add_argument("--data", type=Path, default=Path("data/competition"))
    parser.add_argument("--max-bin", type=int, default=127)
    parser.add_argument("--truncation", type=int, default=301)
    parser.add_argument("--group-weights", type=Path)
    parser.add_argument("--exposure-prefix", action="store_true")
    parser.add_argument("--exposure-margin", type=int, default=0)
    parser.add_argument("--val-weights", type=Path)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
