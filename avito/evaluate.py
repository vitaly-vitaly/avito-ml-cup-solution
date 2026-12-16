"""Evaluate saved validation predictions and compare two runs on paired feeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from avito.metrics import ndcg_by_group, ranking_metrics
from avito.train import group_sizes


def evaluate(predictions, reference=None):
    frame = pl.read_parquet(predictions).sort(["feed_id", "item_id"])
    sizes = group_sizes(frame)
    result = ranking_metrics(frame["target"].to_numpy(), frame["score"].to_numpy(), sizes)
    if reference:
        other = pl.read_parquet(reference).sort(["feed_id", "item_id"])
        if not frame.select("feed_id", "item_id", "target").equals(
            other.select("feed_id", "item_id", "target")
        ):
            raise ValueError("Validation keys and labels must match exactly")
        values = ndcg_by_group(frame["target"].to_numpy(), frame["score"].to_numpy(), sizes)["ndcg"]
        base = ndcg_by_group(other["target"].to_numpy(), other["score"].to_numpy(), sizes)["ndcg"]
        difference = values - base
        se = float(difference.std(ddof=1) / np.sqrt(len(values)))
        result["paired_comparison"] = {
            "reference": str(reference),
            "ndcg_delta": float(difference.mean()),
            "standard_error": se,
            "approx_95pct_interval": [
                float(difference.mean() - 1.96 * se),
                float(difference.mean() + 1.96 * se),
            ],
            "feeds": len(sizes),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.predictions, args.reference), indent=2))
