"""Regularized query-softmax stacking, trained on randomized validation impressions."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.special import expit, ndtri
from scipy.stats import rankdata

from avito.blend import group_zscore
from avito.fusion import ordinal_scores
from avito.metrics import ndcg_by_group, ranking_metrics
from avito.train import group_sizes, load_cache

CONTEXT = [
    "history_cosine_max",
    "history_cosine_category",
    "history_cosine_recent8",
    "embedding_cosine",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "stat_item_ctr_5",
    "stat_item_ctr_50",
    "stat_item_log_count",
    "stat_user_category_ctr_5",
]


def design(frame, scores, sizes, context=None, rank_features=False):
    context = CONTEXT if context is None else context
    normalized = [np.clip(group_zscore(x, sizes), -6, 6) for x in scores]
    arrays = [*normalized]
    names = [f"model_{i}" for i in range(len(scores))]
    for name in context:
        arrays.append(np.clip(group_zscore(frame[name].to_numpy(), sizes), -6, 6))
        names.append(name)
    if rank_features:
        offsets = np.r_[0, np.cumsum(sizes)]
        for i, values in enumerate(scores):
            gaussian = np.empty(len(frame), dtype=np.float64)
            for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
                ranks = rankdata(values[lo:hi], method="average")
                gaussian[lo:hi] = ndtri((ranks - 0.5) / (hi - lo))
            arrays.append(gaussian)
            names.append(f"model_gaussian_rank_{i}")
    category = frame["category_id"].to_numpy().astype(int)
    avg = (normalized[0] + normalized[1]) / 2
    history = arrays[len(scores)]
    for prefix, multiplier in [
        ("category", np.ones(len(frame))),
        ("category_model", avg),
        ("category_history", history),
    ]:
        for c in range(54):
            arrays.append((category == c) * multiplier)
            names.append(f"{prefix}_{c}")
    arrays.append(avg * history)
    names.append("model_history_interaction")
    return np.column_stack(arrays).astype(np.float64), names


def objective(weights, matrix, labels, sizes, prior, regularization):
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    scores = matrix @ weights
    maxima = np.maximum.reduceat(scores, starts)
    exp = np.exp(scores - np.repeat(maxima, sizes))
    denominator = np.add.reduceat(exp, starts)
    probabilities = exp / np.repeat(denominator, sizes)
    positives = np.add.reduceat(labels, starts)
    target = labels / np.repeat(np.maximum(positives, 1), sizes)
    loss = float(np.sum(np.log(denominator) + maxima) - np.dot(target, scores))
    delta = weights - prior
    loss += 0.5 * regularization * np.dot(delta, delta)
    gradient = matrix.T @ (probabilities - target) + regularization * delta
    return loss, gradient


def pairwise_objective(weights, differences, pair_weights, prior, regularization):
    margins = differences @ weights
    delta = weights - prior
    loss = np.dot(pair_weights, np.logaddexp(0.0, -margins)) + 0.5 * regularization * np.dot(delta, delta)
    gradient = differences.T @ (-pair_weights * expit(-margins)) + regularization * delta
    return float(loss), gradient


def solve(matrix, labels, sizes, prior, regularization, start, nmodels, maxiter, loss):
    if loss == "pairwise":
        offsets = np.r_[0, np.cumsum(sizes)]
        base = matrix @ prior
        positive, negative, weights = [], [], []
        for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
            y = labels[lo:hi]
            pos, neg = np.flatnonzero(y > 0), np.flatnonzero(y == 0)
            if not len(pos) or not len(neg):
                continue
            ordered = np.argsort(-base[lo:hi], kind="stable")
            ranks = np.empty(hi - lo, dtype=int)
            ranks[ordered] = np.arange(hi - lo)
            neg = neg[np.argsort(-base[lo:hi][neg], kind="stable")]
            keep = np.unique(
                np.r_[
                    np.arange(min(32, len(neg))),
                    np.linspace(min(32, len(neg) - 1), len(neg) - 1, 8).astype(int),
                ]
            )
            neg = neg[keep]
            p, n = np.repeat(pos, len(neg)), np.tile(neg, len(pos))
            discount = 1.0 / np.log2(ranks + 2.0)
            importance = np.abs(discount[p] - discount[n])
            importance /= importance.sum()
            positive.append(p + lo)
            negative.append(n + lo)
            weights.append(importance)
        p, n = np.concatenate(positive), np.concatenate(negative)
        differences = matrix[p] - matrix[n]
        function = pairwise_objective
        args = (differences, np.concatenate(weights), prior, regularization)
    else:
        function = objective
        args = (matrix, labels, sizes, prior, regularization)
    return minimize(
        function,
        start,
        args=args,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-8},
        bounds=[(0.0, 6.0)] * nmodels + [(-3.0, 3.0)] * (len(prior) - nmodels),
    )


def fit(
    runs,
    cache,
    output,
    threads=4,
    refit=False,
    regularization=None,
    cv_folds=0,
    loss="listwise",
    val_weights=None,
    extra_context=None,
    rank_features=False,
):
    if len(runs) < 2:
        raise ValueError("Linear stacking requires at least two source models")
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    started = time.monotonic()
    context = [*CONTEXT, *(extra_context or [])]
    if len(set(context)) != len(context):
        raise ValueError("Repeated context feature")
    frame = load_cache(cache, ["feed_id", "item_id", "timestamp", "target", "category_id", *context]).sort(
        ["timestamp", "feed_id", "item_id"]
    )
    scores = []
    for i, path in enumerate(runs):
        predicted = pl.read_parquet(path / "val_predictions.parquet").select(
            "feed_id", "item_id", pl.col("score").alias(f"model_{i}")
        )
        frame = frame.join(
            predicted, on=["feed_id", "item_id"], how="left", validate="1:1", maintain_order="left"
        )
        values = frame[f"model_{i}"].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("Prediction keys differ")
        scores.append(values)
    sizes = group_sizes(frame)
    matrix, names = design(frame, scores, sizes, context, rank_features)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    feed_weights = None
    if val_weights:
        ids = pl.DataFrame({"feed_id": frame["feed_id"].to_numpy()[starts]})
        feed_weights = ids.join(
            pl.read_parquet(val_weights), on="feed_id", how="left", validate="1:1", maintain_order="left"
        )["weight"].to_numpy()
        if not np.isfinite(feed_weights).all() or (feed_weights <= 0).any():
            raise ValueError("Invalid validation weights")

    def evaluate(labels, scores, groups, weights):
        result = ranking_metrics(labels, scores, groups)
        if weights is not None:
            per_feed = ndcg_by_group(labels, scores, groups)["ndcg"]
            result["public_size_ndcg"] = float(np.average(per_feed, weights=weights))
        return result

    stamps = frame["timestamp"].to_numpy()[starts]
    cutoff = np.sort(stamps)[int(0.7 * len(stamps))]
    train_groups = stamps < cutoff
    ntrain = int(sizes[train_groups].sum())
    tr_sizes, va_sizes = sizes[train_groups], sizes[~train_groups]
    labels = frame["target"].to_numpy().astype(np.float64)
    prior = np.zeros(len(names))
    prior[:2] = 0.4
    prior[len(scores)] = 0.2
    baseline = (matrix @ prior).astype(np.float32)
    holdout_feed_weights = feed_weights[~train_groups] if feed_weights is not None else None
    baseline_metrics = evaluate(labels[ntrain:], baseline[ntrain:], va_sizes, holdout_feed_weights)
    print("Same temporal holdout baseline:", baseline_metrics, flush=True)
    results = []
    solutions = []
    regularizations = [10.0, 100.0, 1000.0] if regularization is None else [regularization]
    for regularization in regularizations:
        result = solve(
            matrix[:ntrain], labels[:ntrain], tr_sizes, prior, regularization, prior, len(scores), 120, loss
        )
        predicted = (matrix[ntrain:] @ result.x).astype(np.float32)
        metrics = evaluate(labels[ntrain:], predicted, va_sizes, holdout_feed_weights)
        record = {
            "regularization": regularization,
            "metrics": metrics,
            "optimizer_success": bool(result.success),
            "iterations": result.nit,
            "message": str(result.message),
        }
        results.append(record)
        solutions.append(result.x)
        print(record, flush=True)
    selection_metric = "public_size_ndcg" if feed_weights is not None else "ndcg"
    best_index = max(range(len(results)), key=lambda i: results[i]["metrics"][selection_metric])
    weights = solutions[best_index]
    predicted = (matrix[ntrain:] @ weights).astype(np.float32)
    frame.slice(ntrain).select("feed_id", "item_id", "timestamp", "target").with_columns(
        pl.Series("score", predicted), pl.Series("base_score", baseline[ntrain:])
    ).write_parquet(output / "holdout_predictions.parquet")
    np.savez(output / "holdout_weights.npz", weights=weights)
    report = {
        "kind": "linear_stack",
        "loss": loss,
        "selection_metric": selection_metric,
        "runs": [str(x) for x in runs],
        "context": context,
        "rank_features": rank_features,
        "feature_names": names,
        "baseline_metrics": baseline_metrics,
        "search": results,
        "selected": results[best_index],
        "cutoff_timestamp": int(cutoff),
        "holdout_feeds": len(va_sizes),
        "training_feeds": len(tr_sizes),
        "validation_scope": "last 30% of official val; first 70% used for fitting",
        "caveat": "Base models selected their trees on full val; development estimate, not independent test.",
        "seconds": time.monotonic() - started,
    }
    if cv_folds:
        feed_ids = frame["feed_id"].to_numpy()[starts]
        folds = (feed_ids.astype(np.int64) * 104729 + 42) % cv_folds
        oof = np.zeros(len(frame), dtype=np.float32)
        fold_results = []
        for fold in range(cv_folds):
            valid_groups = folds == fold
            valid_rows = np.repeat(valid_groups, sizes)
            fit_rows = ~valid_rows
            reg = results[best_index]["regularization"] * (~valid_groups).sum() / len(tr_sizes)
            optimized = solve(
                matrix[fit_rows],
                labels[fit_rows],
                sizes[~valid_groups],
                prior,
                reg,
                weights,
                len(scores),
                120,
                loss,
            )
            oof[valid_rows] = matrix[valid_rows] @ optimized.x
            metric = evaluate(
                labels[valid_rows],
                oof[valid_rows],
                sizes[valid_groups],
                feed_weights[valid_groups] if feed_weights is not None else None,
            )
            fold_results.append({"fold": fold, "metrics": metric, "iterations": optimized.nit})
            print("OOF", fold_results[-1], flush=True)
            np.savez(output / f"fold-{fold}.npz", weights=optimized.x)
        oof = ordinal_scores(oof, sizes, frame["item_id"].to_numpy(), frame["history_cosine_max"].to_numpy())
        frame.select("feed_id", "item_id", "timestamp", "target").with_columns(
            pl.Series("score", oof)
        ).write_parquet(output / "oof_predictions.parquet")
        report["oof_metrics"] = evaluate(labels, oof, sizes, feed_weights)
        report["oof_folds"] = fold_results
        report["oof_scope"] = (
            "Feed-disjoint cross-fitting of the meta model; base model early stopping used full val."
        )
        print("OOF ALL", report["oof_metrics"], flush=True)
    pl.DataFrame({"feature": names, "weight": weights}).sort("weight", descending=True).write_csv(
        output / "weights.csv"
    )
    pl.DataFrame({"feature": names, "weight": weights}).sort("weight", descending=True).write_csv(
        output / "holdout_weights.csv"
    )
    if refit:
        regularization = results[best_index]["regularization"] * len(sizes) / len(tr_sizes)
        final = solve(matrix, labels, sizes, prior, regularization, weights, len(scores), 160, loss)
        report["final_optimizer"] = {
            "success": bool(final.success),
            "iterations": final.nit,
            "message": str(final.message),
        }
        np.savez(output / "weights.npz", weights=final.x)
        pl.DataFrame({"feature": names, "weight": final.x}).sort("weight", descending=True).write_csv(
            output / "weights.csv"
        )
        for i, path in enumerate(runs):
            source = next(
                path / f"model{extension}"
                for extension in [".cbm", ".txt", ".npz"]
                if (path / f"model{extension}").exists()
            )
            shutil.copyfile(source, output / f"model-{i}{source.suffix}")
            if source.suffix == ".npz":
                shutil.copyfile(source.with_suffix(".json"), output / f"model-{i}.json")
        report["final_fit"] = "All official val, regularization chosen on temporal holdout"
        bundle = {
            "version": 3,
            "type": "linear_query_softmax",
            "weights": "weights.npz",
            "weights_sha256": hashlib.sha256((output / "weights.npz").read_bytes()).hexdigest(),
            "context": context,
            "rank_features": rank_features,
            "feature_names": names,
            "models": [],
        }
        for i, path in enumerate(runs):
            file = next(
                f"model-{i}{extension}"
                for extension in [".cbm", ".txt", ".npz"]
                if (output / f"model-{i}{extension}").exists()
            )
            bundle["models"].append(
                {
                    "file": file,
                    "sha256": hashlib.sha256((output / file).read_bytes()).hexdigest(),
                    "source_run": str(path),
                }
            )
            if file.endswith(".npz"):
                bundle["models"][-1]["schema_sha256"] = hashlib.sha256(
                    (output / f"model-{i}.json").read_bytes()
                ).hexdigest()
        (output / "bundle.json").write_text(json.dumps(bundle, indent=2) + "\n")
    (output / "linear_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--cache", type=Path, default=Path("artifacts/with_stats/val"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--regularization", type=float)
    p.add_argument("--cv-folds", type=int, default=0)
    p.add_argument("--loss", choices=["listwise", "pairwise"], default="listwise")
    p.add_argument("--val-weights", type=Path)
    p.add_argument("--extra-context", nargs="*", default=[])
    p.add_argument("--rank-features", action="store_true")
    a = p.parse_args()
    fit(
        a.runs,
        a.cache,
        a.output,
        a.threads,
        a.refit,
        a.regularization,
        a.cv_folds,
        a.loss,
        a.val_weights,
        a.extra_context,
        a.rank_features,
    )
