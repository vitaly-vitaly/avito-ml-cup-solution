"""Compare a small, fixed set of ranking blends on the official validation set."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import polars as pl

from avito.metrics import ranking_metrics
from avito.train import group_sizes, load_cache, make_evaluator


def group_zscore(scores, sizes):
    scores = np.asarray(scores, dtype=np.float64)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    means = np.add.reduceat(scores, starts) / sizes
    centered = scores - np.repeat(means, sizes)
    variance = np.add.reduceat(centered**2, starts) / sizes
    return centered / np.maximum(np.repeat(np.sqrt(variance), sizes), 1e-8)


def build_blend(runs, val_cache, output):
    if len(runs) != 2:
        raise ValueError("Provide two complementary ranking runs")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    frame = load_cache(val_cache, ["feed_id", "item_id", "timestamp", "target", "history_cosine_max"]).sort(
        ["feed_id", "item_id"]
    )
    sizes = group_sizes(frame)
    labels = frame["target"].to_numpy()
    components = []
    reports = []
    for run in runs:
        report = json.loads((run / "run.json").read_text())
        # Feature caches can differ across models; exact keys and labels below
        # prove that predictions cover the same official validation examples.
        scores = pl.read_parquet(run / "val_predictions.parquet").sort(["feed_id", "item_id"])
        if not frame.select("feed_id", "item_id", "target").equals(
            scores.select("feed_id", "item_id", "target")
        ):
            raise ValueError("Validation rows/labels differ between runs")
        components.append(group_zscore(scores["score"].to_numpy(), sizes))
        reports.append(report)
    components.append(group_zscore(frame["history_cosine_max"].to_numpy(), sizes))
    candidates = [
        ("first_model", [1.0, 0.0, 0.0]),
        ("second_model", [0.0, 1.0, 0.0]),
        ("models_equal", [0.5, 0.5, 0.0]),
        ("first_history", [0.8, 0.0, 0.2]),
        ("second_history", [0.0, 0.8, 0.2]),
        ("models_history", [0.4, 0.4, 0.2]),
    ]
    evaluate = make_evaluator(labels, sizes)
    search = []
    for name, weights in candidates:
        scores = sum(w * x for w, x in zip(weights, components, strict=True))
        value = evaluate(scores.astype(np.float32), None)[1]
        search.append({"name": name, "weights": weights, "ndcg": value})
        print(search[-1], flush=True)
    best = max(search, key=lambda entry: entry["ndcg"])
    scores = sum(w * x for w, x in zip(best["weights"], components, strict=True)).astype(np.float32)
    output.mkdir(parents=True)
    bundle = {"version": 1, "normalization": "within_feed_zscore", "models": [], "features": []}
    for i, (run, weight) in enumerate(zip(runs, best["weights"][:2], strict=True)):
        if weight:
            name = f"model-{i}.txt"
            shutil.copyfile(run / "model.txt", output / name)
            digest = hashlib.sha256((output / name).read_bytes()).hexdigest()
            bundle["models"].append(
                {"file": name, "weight": weight, "sha256": digest, "source_run": str(run)}
            )
    if best["weights"][2]:
        bundle["features"].append({"name": "history_cosine_max", "weight": best["weights"][2]})
    (output / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    frame.select("feed_id", "item_id", "timestamp", "target").with_columns(
        pl.Series("score", scores)
    ).write_parquet(output / "val_predictions.parquet")
    metrics = ranking_metrics(labels, scores, sizes)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    stamps = frame["timestamp"].to_numpy()[starts]
    from avito.metrics import ndcg_by_group

    per_feed = ndcg_by_group(labels, scores, sizes)["ndcg"]
    metrics["ndcg_early_half"] = float(per_feed[stamps <= np.median(stamps)].mean())
    metrics["ndcg_late_half"] = float(per_feed[stamps > np.median(stamps)].mean())
    report = {
        "kind": "blend",
        "metrics": metrics,
        "selection": best,
        "search": search,
        "sources": [str(p) for p in runs],
        "train_feeds": max(r["train_feeds"] for r in reports),
        "features": reports[0]["features"],
        "best_iteration": "blend",
        "val_feeds": len(sizes),
        "val_candidates": len(frame),
    }
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"selection": best, "metrics": metrics}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs=2, type=Path)
    parser.add_argument("--val-cache", type=Path, default=Path("artifacts/features/val"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_blend(args.runs, args.val_cache, args.output)


if __name__ == "__main__":
    main()
