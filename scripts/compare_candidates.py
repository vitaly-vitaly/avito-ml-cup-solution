"""Paired, feed-level comparison of two prediction files with identical labels."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avito.metrics import ndcg_by_group
from avito.train import group_sizes


def compare(old, new, weights):
    a = pl.read_parquet(old).sort(["feed_id", "item_id"])
    b = pl.read_parquet(new).sort(["feed_id", "item_id"])
    keys = ["feed_id", "item_id", "target"]
    if not a.select(keys).equals(b.select(keys)):
        raise ValueError("Prediction keys and labels must agree exactly")
    sizes = group_sizes(a)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    ids = pl.DataFrame({"feed_id": a["feed_id"].to_numpy()[starts]})
    w = (
        ids.join(pl.read_parquet(weights), on="feed_id", how="left", validate="1:1", maintain_order="left")[
            "weight"
        ].to_numpy()
        if weights
        else np.ones(len(sizes))
    )
    if not np.isfinite(w).all():
        raise ValueError("Missing feed weights")
    metrics = [ndcg_by_group(a["target"].to_numpy(), f["score"].to_numpy(), sizes)["ndcg"] for f in [a, b]]
    diff = metrics[1] - metrics[0]
    delta = float(np.average(diff, weights=w))
    se = float(np.std(w * (diff - delta), ddof=1) / (w.mean() * np.sqrt(len(w))))
    return {
        "old": str(old),
        "new": str(new),
        "feeds": len(sizes),
        "old_ndcg": float(metrics[0].mean()),
        "new_ndcg": float(metrics[1].mean()),
        "old_public_size_ndcg": float(np.average(metrics[0], weights=w)),
        "new_public_size_ndcg": float(np.average(metrics[1], weights=w)),
        "paired_public_size_delta": delta,
        "paired_standard_error": se,
        "approximate_95pct_interval": [delta - 1.96 * se, delta + 1.96 * se],
        "improved_feeds": int((diff > 0).sum()),
        "worsened_feeds": int((diff < 0).sum()),
        "caveat": "Development comparison: shared validation labels were used for base model early stopping.",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--weights", type=Path, default=Path("artifacts/public_size_val_weights.parquet"))
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    report = compare(a.old, a.new, a.weights)
    if a.output:
        a.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
