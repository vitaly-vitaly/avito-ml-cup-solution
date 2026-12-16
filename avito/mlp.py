"""Small CPU MLP ranker with query-softmax loss, NumPy/BLAS and AdamW."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from avito.metrics import ndcg_by_group, ranking_metrics
from avito.train import CATEGORICAL, group_sizes, load_cache


def initialize(width, hidden, seed):
    rng = np.random.default_rng(seed)
    a, b = hidden
    return {
        "w1": rng.normal(0, np.sqrt(2 / width), (width, a)).astype(np.float32),
        "b1": np.zeros(a, np.float32),
        "w2": rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32),
        "b2": np.zeros(b, np.float32),
        "w3": rng.normal(0, 0.01, b).astype(np.float32),
    }


def forward(x, params, dropout=0.0, rng=None):
    z1 = x @ params["w1"] + params["b1"]
    h1 = np.maximum(z1, 0)
    m1 = None
    if dropout:
        m1 = (rng.random(h1.shape) >= dropout).astype(x.dtype) / (1 - dropout)
        h1 *= m1
    z2 = h1 @ params["w2"] + params["b2"]
    h2 = np.maximum(z2, 0)
    m2 = None
    if dropout:
        m2 = (rng.random(h2.shape) >= dropout).astype(x.dtype) / (1 - dropout)
        h2 *= m2
    return h2 @ params["w3"], (x, z1, h1, m1, z2, h2, m2)


def loss_grad(x, labels, sizes, params, dropout=0.0, rng=None):
    scores, cache = forward(x, params, dropout, rng)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    maxima = np.maximum.reduceat(scores, starts)
    exponential = np.exp(scores - np.repeat(maxima, sizes))
    sums = np.add.reduceat(exponential, starts)
    probability = exponential / np.repeat(sums, sizes)
    positives = np.add.reduceat(labels, starts)
    target = labels / np.repeat(np.maximum(positives, 1), sizes)
    loss = (np.sum(np.log(sums) + maxima) - np.dot(target, scores)) / len(sizes)
    ds = (probability - target) / len(sizes)
    x, z1, h1, m1, z2, h2, m2 = cache
    gradients = {"w3": h2.T @ ds}
    dz2 = ds[:, None] * params["w3"][None, :]
    if m2 is not None:
        dz2 *= m2
    dz2 *= z2 > 0
    gradients["w2"] = h1.T @ dz2
    gradients["b2"] = dz2.sum(axis=0)
    dz1 = dz2 @ params["w2"].T
    if m1 is not None:
        dz1 *= m1
    dz1 *= z1 > 0
    gradients["w1"] = x.T @ dz1
    gradients["b1"] = dz1.sum(axis=0)
    return float(loss), gradients


def categorical_codes(frame, names, cards):
    out = np.zeros((len(frame), len(names)), dtype=np.int16)
    for i, (name, card) in enumerate(zip(names, cards, strict=True)):
        values = frame[name].to_numpy().astype(np.int32)
        out[:, i] = np.where((values >= 0) & (values < card), values, 0)
    return out


def assemble(numeric, categories, cards, indices):
    out = np.zeros((len(indices), numeric.shape[1] + sum(cards)), dtype=np.float32)
    out[:, : numeric.shape[1]] = numeric[indices]
    rows = np.arange(len(indices))
    offset = numeric.shape[1]
    for i, card in enumerate(cards):
        out[rows, offset + categories[indices, i]] = 1.0
        offset += card
    return out


def normalize(numeric, mean, scale):
    numeric -= mean
    numeric /= scale
    np.clip(numeric, -6, 6, out=numeric)
    return numeric


class NumpyMLPModel:
    def __init__(self, path):
        path = Path(path)
        self.schema = json.loads(path.with_suffix(".json").read_text())
        self.feature_names_ = self.schema["features"]
        with np.load(path, allow_pickle=False) as data:
            self.mean, self.scale = data["mean"].copy(), data["scale"].copy()
            self.params = {name: data[name].copy() for name in ["w1", "b1", "w2", "b2", "w3"]}

    def predict_frame(self, frame, batch_size=32768):
        numeric = frame.select(self.schema["numeric"]).to_numpy(order="c", writable=True)
        normalize(numeric, self.mean, self.scale)
        cats = categorical_codes(frame, self.schema["categorical"], self.schema["cards"])
        return predict_inputs(numeric, cats, self.schema["cards"], self.params, batch_size)


def predict_inputs(numeric, cats, cards, params, batch_size=32768):
    scores = np.empty(len(numeric), dtype=np.float32)
    for lo in range(0, len(numeric), batch_size):
        hi = min(lo + batch_size, len(numeric))
        x = assemble(numeric, cats, cards, np.arange(lo, hi))
        scores[lo:hi] = forward(x, params)[0]
    return scores


def train(
    train_cache,
    val_cache,
    output,
    epochs=8,
    patience=2,
    batch_feeds=128,
    seed=2026,
    learning_rate=0.001,
    dropout=0.1,
    decay=0.001,
    val_weights=None,
    hidden=(64, 32),
    initial_model=None,
):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    started = time.monotonic()
    manifest = json.loads((train_cache / "manifest.json").read_text())
    vmeta = json.loads((val_cache / "manifest.json").read_text())
    if (
        manifest["config"]["split"] != "train"
        or vmeta["config"]["split"] != "val"
        or vmeta["config"]["fraction"] != 1.0
    ):
        raise ValueError("Use sampled train and the complete official validation cache")
    features = manifest["features"]
    initial = NumpyMLPModel(initial_model) if initial_model else None
    if initial and (initial.feature_names_ != features or tuple(initial.schema["hidden"]) != tuple(hidden)):
        raise ValueError("Initial neural model has a different feature schema or architecture")
    cats = [name for name in CATEGORICAL if name in features]
    numeric_names = [name for name in features if name not in cats]
    tr = load_cache(train_cache, ["feed_id", "target", *features])
    tr_sizes = group_sizes(tr)
    labels = tr["target"].to_numpy().astype(np.float32)
    cards = [int(tr[name].max()) + 1 for name in cats]
    if initial and cards != initial.schema["cards"]:
        raise ValueError("Initial categorical vocabulary differs")
    tr_cats = categorical_codes(tr, cats, cards)
    numeric = tr.select(numeric_names).to_numpy(order="c", writable=True)
    del tr
    rng = np.random.default_rng(seed)
    if initial:
        mean, scale = initial.mean.copy(), initial.scale.copy()
    else:
        sample = numeric[rng.choice(len(numeric), min(200000, len(numeric)), replace=False)]
        mean = sample.mean(axis=0, dtype=np.float64).astype(np.float32)
        scale = sample.std(axis=0, dtype=np.float64).astype(np.float32)
        scale[scale < 1e-6] = 1.0
        del sample
    normalize(numeric, mean, scale)
    va = load_cache(val_cache, ["feed_id", "item_id", "timestamp", "target", *features])
    va_sizes = group_sizes(va)
    va_labels = va["target"].to_numpy().astype(np.float32)
    va_numeric = va.select(numeric_names).to_numpy(order="c", writable=True)
    normalize(va_numeric, mean, scale)
    va_cats = categorical_codes(va, cats, cards)
    keys = va.select("feed_id", "item_id", "timestamp", "target")
    del va
    weights = None
    starts_val = np.r_[0, np.cumsum(va_sizes)[:-1]]
    if val_weights:
        wframe = pl.read_parquet(val_weights)
        ids = pl.DataFrame({"feed_id": keys["feed_id"].to_numpy()[starts_val]})
        weights = ids.join(wframe, on="feed_id", how="left", validate="1:1", maintain_order="left")[
            "weight"
        ].to_numpy()
        if not np.isfinite(weights).all():
            raise ValueError("Validation weights missing")
    params = initial.params if initial else initialize(numeric.shape[1] + sum(cards), hidden, seed)
    first = {name: np.zeros_like(value) for name, value in params.items()}
    second = {name: np.zeros_like(value) for name, value in params.items()}
    offsets = np.r_[0, np.cumsum(tr_sizes)]
    step = 0
    best = -np.inf
    best_epoch = 0
    history = []
    print(
        f"MLP: {len(tr_sizes):,} feeds, {len(numeric):,} candidates, input {numeric.shape[1] + sum(cards)}, params {sum(x.size for x in params.values()):,}",
        flush=True,
    )
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(tr_sizes))
        loss_total = 0.0
        batches = 0
        epoch_start = time.monotonic()
        for lo in range(0, len(order), batch_feeds):
            selected = order[lo : lo + batch_feeds]
            ids = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in selected])
            x = assemble(numeric, tr_cats, cards, ids)
            loss, gradients = loss_grad(x, labels[ids], tr_sizes[selected], params, dropout, rng)
            if not np.isfinite(loss) or not all(np.isfinite(g).all() for g in gradients.values()):
                raise FloatingPointError("Nonfinite neural training state")
            norm = np.sqrt(sum(float(np.square(g, dtype=np.float64).sum()) for g in gradients.values()))
            step += 1
            rate = learning_rate * min(1.0, step / 100.0)
            for name in params:
                gradient = gradients[name] * min(1.0, 5.0 / max(norm, 1e-12))
                first[name] *= 0.9
                first[name] += 0.1 * gradient
                second[name] *= 0.999
                second[name] += 0.001 * gradient * gradient
                if name.startswith("w"):
                    params[name] *= 1.0 - rate * decay
                params[name] -= (
                    rate
                    * (first[name] / (1 - 0.9**step))
                    / (np.sqrt(second[name] / (1 - 0.999**step)) + 1e-8)
                )
            loss_total += loss
            batches += 1
        scores = predict_inputs(va_numeric, va_cats, cards, params)
        metrics = ranking_metrics(va_labels, scores, va_sizes)
        by_feed = ndcg_by_group(va_labels, scores, va_sizes)["ndcg"]
        selection = float(np.average(by_feed, weights=weights))
        record = {
            "epoch": epoch,
            "loss": loss_total / batches,
            "metrics": metrics,
            "selection_ndcg": selection,
            "epoch_seconds": time.monotonic() - epoch_start,
        }
        history.append(record)
        print(record, flush=True)
        if selection > best:
            best, best_epoch = selection, epoch
            np.savez(output / "model.npz", **params, mean=mean, scale=scale)
            schema = {
                "type": "numpy_mlp",
                "features": features,
                "numeric": numeric_names,
                "categorical": cats,
                "cards": cards,
                "hidden": list(hidden),
            }
            (output / "model.json").write_text(json.dumps(schema, indent=2) + "\n")
            keys.with_columns(pl.Series("score", scores)).write_parquet(output / "val_predictions.parquet")
            report = {
                "kind": "numpy_mlp",
                "initial_model": str(initial_model) if initial_model else None,
                "optimizer_initialization": "fresh AdamW moments",
                "features": features,
                "metrics": metrics,
                "selection_ndcg": selection,
                "best_iteration": epoch,
                "train_feeds": len(tr_sizes),
                "train_candidates": len(numeric),
                "val_feeds": len(va_sizes),
                "val_candidates": len(va_labels),
                "params": {
                    "seed": seed,
                    "batch_feeds": batch_feeds,
                    "learning_rate": learning_rate,
                    "dropout": dropout,
                    "decay": decay,
                    "hidden": list(hidden),
                },
                "cache_fingerprints": {"train": manifest["fingerprint"], "val": vmeta["fingerprint"]},
                "seconds": time.monotonic() - started,
            }
            (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
        (output / "learning_curve.json").write_text(json.dumps({"epochs": history}, indent=2) + "\n")
        if epoch - best_epoch >= patience:
            break
    return json.loads((output / "run.json").read_text())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-cache", type=Path, default=Path("artifacts/enriched/train"))
    p.add_argument("--val-cache", type=Path, default=Path("artifacts/enriched/val"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--batch-feeds", type=int, default=128)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--decay", type=float, default=0.001)
    p.add_argument("--val-weights", type=Path)
    p.add_argument("--hidden", type=int, nargs=2, default=[64, 32])
    p.add_argument("--initial-model", type=Path)
    train(**vars(p.parse_args()))
