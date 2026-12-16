"""Adapt a pretrained ranker to randomized impressions with a temporal holdout."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from avito.blend import group_zscore
from avito.metrics import ranking_metrics
from avito.train import CATEGORICAL, group_sizes, load_cache, make_evaluator


def adapt(
    base_run,
    val_cache,
    output,
    train_fraction=0.7,
    iterations=500,
    learning_rate=0.04,
    num_leaves=15,
    min_data_in_leaf=200,
    threads=8,
    seed=42,
    refit=False,
    stack_run=None,
):
    if refit and stack_run:
        raise ValueError("Stack refit requires the dedicated stack inference pipeline")
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    started = time.monotonic()
    base = lgb.Booster(model_file=str(base_run / "model.txt"))
    features = base.feature_name()
    frame = load_cache(val_cache, ["feed_id", "item_id", "timestamp", "target", *features]).sort(
        ["timestamp", "feed_id", "item_id"]
    )
    if stack_run:
        sizes = group_sizes(frame)
        starts = np.r_[0, np.cumsum(sizes)[:-1]]
        references = []
        for i, path in enumerate([base_run, *stack_run]):
            scores = pl.read_parquet(path / "val_predictions.parquet").select(
                "feed_id", "item_id", pl.col("score").alias(f"stack_score_{i}")
            )
            frame = frame.join(
                scores, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left"
            )
            raw = frame[f"stack_score_{i}"].to_numpy()
            if not np.isfinite(raw).all():
                raise ValueError("Stack validation keys differ")
            normalized = group_zscore(raw, sizes).astype(np.float32)
            maxima = np.maximum.reduceat(raw, starts)
            frame = frame.with_columns(
                pl.Series(f"stack_zscore_{i}", normalized),
                pl.Series(f"stack_gap_max_{i}", raw - np.repeat(maxima, sizes)),
            )
            features += [f"stack_score_{i}", f"stack_zscore_{i}", f"stack_gap_max_{i}"]
            references.append(normalized)
        reference = 0.8 * np.mean(references, axis=0) + 0.2 * group_zscore(
            frame["history_cosine_max"].to_numpy(), sizes
        )
        frame = frame.with_columns(pl.Series("reference_score", reference.astype(np.float32)))
    feed_stamps = frame.select("feed_id", "timestamp").unique().sort(["timestamp", "feed_id"])
    cutoff = feed_stamps["timestamp"][int(len(feed_stamps) * train_fraction)]
    tr = frame.filter(pl.col("timestamp") < cutoff)
    va = frame.filter(pl.col("timestamp") >= cutoff)
    cats = [name for name in CATEGORICAL if name in features]
    params = dict(
        objective="lambdarank",
        metric="None",
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        min_data_in_leaf=min_data_in_leaf,
        max_bin=127,
        feature_fraction=0.9,
        lambda_l2=20.0,
        verbosity=-1,
        num_threads=threads,
        seed=seed,
        deterministic=True,
        force_col_wise=True,
        lambdarank_truncation_level=301,
        label_gain=[0, 1],
    )
    tr_matrix = tr.select(features).to_numpy(order="c")
    va_matrix = va.select(features).to_numpy(order="c")
    tr_sizes, va_sizes = group_sizes(tr), group_sizes(va)
    tr_labels, va_labels = tr["target"].to_numpy(), va["target"].to_numpy()
    dtrain = lgb.Dataset(
        tr_matrix,
        label=tr_labels,
        group=tr_sizes,
        feature_name=features,
        categorical_feature=cats,
        params=params,
    )
    dval = lgb.Dataset(va_matrix, label=va_labels, group=va_sizes, reference=dtrain)
    original_scores = (
        va["reference_score"].to_numpy()
        if stack_run
        else base.predict(va_matrix, num_threads=threads).astype(np.float32)
    )
    original = ranking_metrics(va_labels, original_scores, va_sizes)
    print(
        f"Temporal split: {len(tr_sizes)} adaptation feeds, {len(va_sizes)} holdout feeds; baseline={original}",
        flush=True,
    )
    history = {}
    model = lgb.train(
        params,
        dtrain,
        num_boost_round=iterations,
        init_model=None if stack_run else base,
        valid_sets=[dval],
        valid_names=["temporal_holdout"],
        feval=make_evaluator(va_labels, va_sizes),
        callbacks=[
            lgb.early_stopping(50, first_metric_only=True),
            lgb.log_evaluation(25),
            lgb.record_evaluation(history),
        ],
    )
    adapted_scores = model.predict(va_matrix, num_threads=threads).astype(np.float32)
    metrics = ranking_metrics(va_labels, adapted_scores, va_sizes)
    adaptation_trees = model.best_iteration - (0 if stack_run else base.num_trees())
    model.save_model(str(output / "holdout_model.txt"))
    va.select("feed_id", "item_id", "timestamp", "target").with_columns(
        pl.Series("score", adapted_scores), pl.Series("base_score", original_scores)
    ).write_parquet(output / "holdout_predictions.parquet")
    # A small fixed blend grid, evaluated only on the chronological holdout.
    z_adapt, z_base = group_zscore(adapted_scores, va_sizes), group_zscore(original_scores, va_sizes)
    z_history = group_zscore(va["history_cosine_max"].to_numpy(), va_sizes)
    grid = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.8, 0.2, 0.0],
        [0.8, 0.0, 0.2],
        [0.0, 0.8, 0.2],
        [0.4, 0.4, 0.2],
    ]
    search = []
    for weights in grid:
        scores = sum(w * x for w, x in zip(weights, [z_adapt, z_base, z_history], strict=True)).astype(
            np.float32
        )
        search.append({"weights": weights, **ranking_metrics(va_labels, scores, va_sizes)})
    best = max(search, key=lambda entry: entry["ndcg"])
    report = {
        "validation_scope": "last chronological 30% of official val; first 70% used for adaptation",
        "base_run": str(base_run),
        "mode": "stack" if stack_run else "residual_adaptation",
        "stack_runs": [str(x) for x in stack_run] if stack_run else [],
        "cutoff_timestamp": int(cutoff),
        "adaptation_feeds": len(tr_sizes),
        "holdout_feeds": len(va_sizes),
        "holdout_candidates": len(va),
        "baseline_metrics": original,
        "adapted_metrics": metrics,
        "blend_search": search,
        "selected_blend": best,
        "adaptation_trees": adaptation_trees,
        "params": params,
        "features": features,
        "seconds": time.monotonic() - started,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "caveat": "Base model's early stopping used full val; this is a development holdout, not an independent test.",
    }
    (output / "learning_curve.json").write_text(json.dumps(history) + "\n")
    if refit:
        # Fixed number of additional trees; never quote in-sample full-val quality.
        full = lgb.Dataset(
            frame.select(features).to_numpy(order="c"),
            label=frame["target"].to_numpy(),
            group=group_sizes(frame),
            feature_name=features,
            categorical_feature=cats,
            params=params,
        )
        final = lgb.train(params, full, num_boost_round=adaptation_trees, init_model=base)
        final.save_model(str(output / "model-adapted.txt"))
        shutil.copyfile(base_run / "model.txt", output / "model-base.txt")
        bundle = {"version": 1, "normalization": "within_feed_zscore", "models": [], "features": []}
        for name, weight in zip(["model-adapted.txt", "model-base.txt"], best["weights"][:2], strict=True):
            if weight:
                bundle["models"].append(
                    {
                        "file": name,
                        "weight": weight,
                        "sha256": hashlib.sha256((output / name).read_bytes()).hexdigest(),
                        "source_run": str(base_run),
                    }
                )
        if best["weights"][2]:
            bundle["features"].append({"name": "history_cosine_max", "weight": best["weights"][2]})
        (output / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
        report["final_fit"] = "All official val, fixed adaptation tree count from temporal holdout"
    (output / "adaptation_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--val-cache", type=Path, default=Path("artifacts/features/val"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--num-leaves", type=int, default=15)
    parser.add_argument("--min-data-in-leaf", type=int, default=200)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--stack-run", action="append", type=Path)
    adapt(**vars(parser.parse_args()))
