"""Score cached test candidates and validate the submission before saving."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from avito.blend import group_zscore
from avito.fusion import ordinal_scores
from avito.linear_stack import design
from avito.scoring import feature_names, load_tree, tree_scores
from avito.submission import validate_submission
from avito.train import group_sizes


def predict(cache, model, output, sample, threads=16):
    cache, model, output = Path(cache), Path(model), Path(output)
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads((cache / "manifest.json").read_text())
    if manifest["config"]["split"] != "test" or manifest["config"]["fraction"] != 1.0:
        raise ValueError("Submission requires the complete test cache")
    bundle = None
    if model.suffix == ".json":
        bundle = json.loads(model.read_text())
        if bundle["version"] not in (1, 2, 3):
            raise ValueError("Unsupported model bundle")
        if bundle["version"] == 1 and bundle["normalization"] != "within_feed_zscore":
            raise ValueError("Unsupported normalization")
        if bundle["version"] == 2 and (bundle["normalization"] != "reciprocal_rank" or bundle["k"] <= 0):
            raise ValueError("Invalid reciprocal-rank bundle")
        models = []
        for entry in bundle["models"]:
            path = model.parent / entry["file"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
                raise ValueError(f"Model checksum mismatch: {path}")
            if "schema_sha256" in entry:
                if (
                    hashlib.sha256(path.with_suffix(".json").read_bytes()).hexdigest()
                    != entry["schema_sha256"]
                ):
                    raise ValueError(f"Model schema checksum mismatch: {path}")
            models.append((load_tree(path), entry.get("weight", 1.0)))
        feature_components = bundle.get("features", [])
        if bundle["version"] == 3:
            path = model.parent / bundle["weights"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != bundle["weights_sha256"]:
                raise ValueError("Meta model checksum mismatch")
            linear_weights = np.load(path, allow_pickle=False)["weights"]
    else:
        models = [(load_tree(model), 1.0)]
        feature_components = []
    features = sorted(
        set(name for ranker, _ in models for name in feature_names(ranker))
        | {entry["name"] for entry in feature_components}
        | (set(bundle["context"]) if bundle and bundle["version"] == 3 else set())
        | ({"history_cosine_max"} if "history_cosine_max" in manifest["features"] else set())
    )
    predictions = []
    for path in sorted(cache.glob("*.parquet")):
        frame = pl.read_parquet(path, columns=["feed_id", "item_id", *features])
        sizes = group_sizes(frame)
        scores = np.zeros(len(frame), dtype=np.float64)
        raw_predictions = [tree_scores(ranker, frame, threads) for ranker, _ in models]
        if bundle and bundle["version"] == 3:
            matrix, names = design(
                frame, raw_predictions, sizes, bundle["context"], bundle.get("rank_features", False)
            )
            if names != bundle["feature_names"] or len(names) != len(linear_weights):
                raise ValueError("Meta feature order differs from the trained bundle")
            scores = matrix @ linear_weights
        elif bundle and bundle["version"] == 2:
            ids = frame["item_id"].to_numpy()
            secondary = frame["history_cosine_max"].to_numpy()
            for raw, (_, weight) in zip(raw_predictions, models, strict=True):
                ranks = 1.0 - ordinal_scores(raw, sizes, ids, secondary)
                scores += weight / (bundle["k"] + ranks)
            for entry in feature_components:
                ranks = 1.0 - ordinal_scores(frame[entry["name"]].to_numpy(), sizes, ids)
                scores += entry["weight"] / (bundle["k"] + ranks)
        else:
            for raw, (_, weight) in zip(raw_predictions, models, strict=True):
                scores += weight * (group_zscore(raw, sizes) if bundle else raw)
            for entry in feature_components:
                scores += entry["weight"] * group_zscore(frame[entry["name"]].to_numpy(), sizes)
        scores = ordinal_scores(
            scores,
            sizes,
            frame["item_id"].to_numpy(),
            frame["history_cosine_max"].to_numpy() if "history_cosine_max" in frame else None,
        )
        predictions.append(
            frame.select("feed_id", "item_id").with_columns(pl.Series("score", scores, dtype=pl.Float32))
        )
    result = pl.concat(predictions)
    report = validate_submission(result, sample)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(output, compression="zstd")
    output.with_suffix(".validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("artifacts/features/test"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample", type=Path, default=Path("data/competition/sample_submission.parquet"))
    parser.add_argument("--threads", type=int, default=16)
    predict(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
