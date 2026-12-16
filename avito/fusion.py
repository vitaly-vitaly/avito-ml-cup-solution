"""Metric-aware rank fusion and deterministic resolution of exact score ties."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from avito.metrics import ranking_metrics
from avito.train import group_sizes, load_cache


def ordinal_scores(scores, sizes, item_ids, secondary=None):
    """Preserve every strict ordering, break ties without labels, emit unique float32 scores."""
    scores = np.asarray(scores, dtype=np.float32)
    sizes = np.asarray(sizes, dtype=np.int64)
    secondary = np.zeros(len(scores)) if secondary is None else np.asarray(secondary)
    if (
        scores.ndim != 1
        or secondary.shape != scores.shape
        or len(item_ids) != len(scores)
        or not np.isfinite(scores).all()
        or not np.isfinite(secondary).all()
        or np.any(sizes <= 0)
        or sizes.sum() != len(scores)
    ):
        raise ValueError("Tie resolution requires finite, aligned scores and complete positive-size groups")
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    groups = np.repeat(np.arange(len(sizes)), sizes)
    order = np.lexsort((np.asarray(item_ids), -secondary, -scores, groups))
    rank = np.empty(len(scores), dtype=np.int32)
    rank[order] = np.arange(len(scores)) - np.repeat(starts, sizes)
    return -rank.astype(np.float32)


def search(runs, cache, output):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    frame = load_cache(cache, ["feed_id", "item_id", "target", "timestamp", "history_cosine_max"]).sort(
        ["feed_id", "item_id"]
    )
    sizes = group_sizes(frame)
    labels = frame["target"].to_numpy()
    item_ids = frame["item_id"].to_numpy()
    secondary = frame["history_cosine_max"].to_numpy()
    rank_columns = []
    for i, path in enumerate(runs):
        data = pl.read_parquet(path / "val_predictions.parquet").sort(["feed_id", "item_id"])
        if not data.select("feed_id", "item_id", "target").equals(
            frame.select("feed_id", "item_id", "target")
        ):
            raise ValueError("Different validation keys/labels")
        rank_columns.append(1.0 - ordinal_scores(data["score"].to_numpy(), sizes, item_ids, secondary))
    # Last component: direct history affinity, normalized to a rank.
    rank_columns.append(1.0 - ordinal_scores(secondary, sizes, item_ids))
    recipes = []
    n = len(runs)
    groups = [list(range(min(2, n))), list(range(n))]
    if n >= 4:
        groups.append([0, 1, 2])
    for indexes in groups:
        for history_weight in [0.0, 0.1, 0.2]:
            weights = np.zeros(n + 1)
            weights[indexes] = (1 - history_weight) / len(indexes)
            weights[-1] = history_weight
            for k in [1.0, 5.0, 10.0, 30.0, 60.0]:
                scores = sum(w / (k + rank) for w, rank in zip(weights, rank_columns, strict=True))
                scores = ordinal_scores(scores, sizes, item_ids, secondary)
                metrics = ranking_metrics(labels, scores, sizes)
                record = {"k": k, "weights": weights.tolist(), "metrics": metrics}
                recipes.append(record)
                print(record, flush=True)
    best = max(recipes, key=lambda r: r["metrics"]["ndcg"])
    scores = sum(w / (best["k"] + rank) for w, rank in zip(best["weights"], rank_columns, strict=True))
    scores = ordinal_scores(scores, sizes, item_ids, secondary)
    frame.select("feed_id", "item_id", "timestamp", "target").with_columns(
        pl.Series("score", scores)
    ).write_parquet(output / "val_predictions.parquet")
    (output / "fusion_report.json").write_text(
        json.dumps({"runs": [str(x) for x in runs], "selected": best, "search": recipes}, indent=2) + "\n"
    )
    print("BEST", best, flush=True)
    return best


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--cache", type=Path, default=Path("artifacts/with_stats/val"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    search(a.runs, a.cache, a.output)
