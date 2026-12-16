"""Average aligned checkpoints from one neural training trajectory and evaluate."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from avito.metrics import ndcg_by_group, ranking_metrics
from avito.mlp import NumpyMLPModel
from avito.train import group_sizes, load_cache


def average(runs, cache, output, val_weights=None):
    if output.exists():
        raise FileExistsError(output)
    models = [NumpyMLPModel(p / "model.npz") for p in runs]
    if len(models) < 2:
        raise ValueError("At least two aligned checkpoints are required")
    reference = models[0]
    for model in models[1:]:
        if (
            model.schema != reference.schema
            or not np.array_equal(model.mean, reference.mean)
            or not np.array_equal(model.scale, reference.scale)
        ):
            raise ValueError("Checkpoints must have identical features and normalization")
        if any(model.params[k].shape != reference.params[k].shape for k in reference.params):
            raise ValueError("Neural architectures differ")
    output.mkdir(parents=True)
    params = {
        k: np.mean([model.params[k] for model in models], axis=0, dtype=np.float64).astype(np.float32)
        for k in reference.params
    }
    np.savez(output / "model.npz", **params, mean=reference.mean, scale=reference.scale)
    (output / "model.json").write_text(json.dumps(reference.schema, indent=2) + "\n")
    model = NumpyMLPModel(output / "model.npz")
    frame = load_cache(cache, ["feed_id", "item_id", "timestamp", "target", *model.feature_names_])
    scores = model.predict_frame(frame)
    sizes = group_sizes(frame)
    metrics = ranking_metrics(frame["target"].to_numpy(), scores, sizes)
    if val_weights:
        starts = np.r_[0, np.cumsum(sizes)[:-1]]
        weights = (
            pl.DataFrame({"feed_id": frame["feed_id"].to_numpy()[starts]})
            .join(
                pl.read_parquet(val_weights), on="feed_id", how="left", validate="1:1", maintain_order="left"
            )["weight"]
            .to_numpy()
        )
        if not np.isfinite(weights).all():
            raise ValueError("Invalid validation weights")
        values = ndcg_by_group(frame["target"].to_numpy(), scores, sizes)["ndcg"]
        metrics["public_size_ndcg"] = float(np.average(values, weights=weights))
    frame.select("feed_id", "item_id", "timestamp", "target").with_columns(
        pl.Series("score", scores)
    ).write_parquet(output / "val_predictions.parquet")
    report = {
        "kind": "numpy_mlp_checkpoint_average",
        "runs": [str(p) for p in runs],
        "features": model.feature_names_,
        "metrics": metrics,
        "note": "Equal parameter average of checkpoints from one trajectory; no extra training.",
    }
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--val-weights", type=Path)
    average(**vars(p.parse_args()))
