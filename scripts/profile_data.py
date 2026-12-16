"""Summarize the official splits without materializing candidates as rows."""

import argparse
import json
from pathlib import Path

import polars as pl


def profile(data):
    result = {}
    for split in ["train", "val", "test"]:
        files = sorted((data / split / "impressions").glob("*.parquet"))
        if not files:
            continue
        frame = pl.scan_parquet(files)
        exprs = [
            pl.len().alias("feeds"),
            pl.col("item_id").list.len().sum().alias("candidates"),
            pl.col("item_id").list.len().max().alias("max_candidates"),
            pl.col("history__item_id").list.len().mean().alias("mean_history"),
            pl.col("timestamp").min().alias("min_timestamp"),
            pl.col("timestamp").max().alias("max_timestamp"),
        ]
        if "target" in frame.collect_schema():
            exprs.append(pl.col("target").list.sum().sum().alias("positives"))
        result[split] = frame.select(exprs).collect().row(0, named=True)
        result[split]["files"] = len(files)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/competition"))
    parser.add_argument("--output", type=Path, default=Path("docs/data_profile.json"))
    args = parser.parse_args()
    result = profile(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
