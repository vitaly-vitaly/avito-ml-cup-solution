"""Submission integrity checks against the official template."""

import argparse
import json
from pathlib import Path

import polars as pl


def validate_submission(predictions, sample):
    predictions = pl.read_parquet(predictions) if isinstance(predictions, (str, Path)) else predictions
    sample = pl.read_parquet(sample) if isinstance(sample, (str, Path)) else sample
    expected = {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32}
    if dict(predictions.schema) != expected:
        raise ValueError(f"Expected {expected}, got {dict(predictions.schema)}")
    if not len(predictions) or len(predictions) != len(sample):
        raise ValueError("Wrong number of prediction rows")
    if predictions.null_count().to_numpy().any() or not predictions["score"].is_finite().all():
        raise ValueError("Null/non-finite prediction")
    keys = ["feed_id", "item_id"]
    if predictions.select(pl.struct(keys).n_unique()).item() != len(predictions):
        raise ValueError("Duplicate prediction keys")
    if sample.select(pl.struct(keys).n_unique()).item() != len(sample):
        raise ValueError("Duplicate template keys")
    if len(sample.select(keys).join(predictions.select(keys), on=keys, how="anti")):
        raise ValueError("Prediction keys differ from the sample submission")
    return {"rows": len(predictions), "feeds": predictions["feed_id"].n_unique(), "status": "passed"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--sample", type=Path, default=Path("data/competition/sample_submission.parquet"))
    args = parser.parse_args()
    print(json.dumps(validate_submission(args.predictions, args.sample), indent=2))


if __name__ == "__main__":
    main()
