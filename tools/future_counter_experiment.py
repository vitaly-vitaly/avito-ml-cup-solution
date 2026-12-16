"""Cache, cross-validate, and package a reproducible future-counter correction.

CV holds out complete four-day windows. The base networks previously saw train
labels, so these remain development estimates rather than an independent test.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import f5_future as old  # noqa: E402
import make_sub3 as blend  # noqa: E402

from avito.future_counter import trajectory_features  # noqa: E402
from avito.metrics import ndcg_by_group  # noqa: E402
from avito.submission import validate_submission  # noqa: E402


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def metric(y, score, sizes):
    return ndcg_by_group(y, score, sizes, cutoffs=(None,))["ndcg"]


def submission(args, prediction, destination):
    sizes = np.load("artifacts/nn/test/m.npy")
    hits = np.load(args.cache / "test_hits.npy", mmap_mode="r")
    frame = pl.DataFrame({"feed_id": np.repeat(np.load("artifacts/nn/test/feed_id.npy"), sizes),
                          "item_id": np.load("artifacts/nn/test/item_id.npy"), "raw": prediction + 1e3 * hits})
    frame = frame.group_by("feed_id", "item_id", maintain_order=True).agg(pl.col("raw").max())
    sub = frame.with_columns(score=(pl.col("raw").rank("ordinal").over("feed_id") / pl.len().over("feed_id")).cast(pl.Float32)).select(
        pl.col("feed_id").cast(pl.Int32), pl.col("item_id").cast(pl.Int32), "score")
    check = validate_submission(sub, Path("data/competition/sample_submission.parquet"))
    sub.write_parquet(destination, compression="zstd")
    return check


def prepare(args):
    ready = args.cache / "manifest.json"
    if ready.exists():
        print("using existing cache", ready, flush=True)
        return
    args.cache.mkdir(parents=True, exist_ok=True)
    base = json.loads(args.baseline.read_text())
    runs = [(r["weight"], r["run"]) for r in base["blend"]]
    data = old.train_set()
    query = {k: data[k] for k in ("item", "ts", "f5", "win")}
    observers = {k: v[data["obs"]] for k, v in query.items()}
    matrix, names, _ = old.matrix(query, observers, data["f4"], data["m_rep"], data["t_end"])
    extra, extra_names = trajectory_features(query, observers)
    np.save(args.cache / "train_x.npy", np.concatenate([matrix, extra], axis=1))
    all_sizes = np.load("artifacts/nn/train/m.npy", mmap_mode="r")
    sizes = np.concatenate([all_sizes[np.load(f"{old.NETS}/feeds_{name}.npy")] for name, _ in old.SOURCES])
    assert int(sizes.sum()) == len(matrix)
    starts = np.r_[0, np.cumsum(sizes, dtype=np.int64)[:-1]]
    for name, array in {"train_sizes": sizes, "train_feed_window": data["win"][starts],
                        "train_window": data["win"], "train_y": data["y"], "train_init": data["init"]}.items():
        np.save(args.cache / (name + ".npy"), array)
    print("train cache", len(matrix), len(names), len(extra_names), flush=True)
    del data, query, observers, matrix, extra
    for split in ("val", "test"):
        sizes = np.load(f"artifacts/nn/{split}/m.npy")
        timestamps = np.repeat(np.load(f"artifacts/nn/{split}/timestamp.npy").astype(np.int64), sizes)
        query = dict(item=np.load(f"artifacts/nn/{split}/item_id.npy"), ts=timestamps,
                     f5=old.raw_column(split, "f5"), win=np.zeros(len(timestamps), np.int64))
        matrix, split_names, _ = old.matrix(query, query, old.raw_column(split, "f4"), np.repeat(sizes, sizes),
                                           np.full(len(timestamps), timestamps.max()))
        extra, split_extra = trajectory_features(query, query)
        assert names == split_names and extra_names == split_extra
        np.save(args.cache / f"{split}_x.npy", np.concatenate([matrix, extra], axis=1))
        z, _ = blend.blend(split, runs)
        np.save(args.cache / f"{split}_z.npy", z)
        np.save(args.cache / f"{split}_hits.npy", blend.hits(split)[0])
        print(split, "cache", len(matrix), flush=True)
    fingerprint = hashlib.sha256(Path("avito/future_counter.py").read_bytes()).hexdigest()
    dump(ready, {"columns": names + extra_names, "baseline_columns": len(names), "baseline": base,
                 "feature_sha256": fingerprint, "created_at": time.time(), "sources": old.SOURCES,
                 "observer_share": old.OBSERVER_SHARE})


def project(args):
    """Materialize a future-only ablation; hard-link unchanged, read-only arrays."""
    source = args.source_cache
    original = json.loads((source / "manifest.json").read_text())
    keep = [i for i, name in enumerate(original["columns"])
            if not name.startswith("past_") and not name.endswith("_detrended")]
    assert keep[:original["baseline_columns"]] == list(range(original["baseline_columns"]))
    expected = {"source": str(source.resolve()), "source_manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
                "indices": keep}
    ready = args.cache / "manifest.json"
    if ready.exists():
        if json.loads(ready.read_text()).get("projection") != expected:
            raise ValueError("Existing cache has a different projection")
        print("using existing projection", args.cache, flush=True)
        return
    args.cache.mkdir(parents=True, exist_ok=True)
    binding = args.cache / "projection.json"
    if binding.exists() and json.loads(binding.read_text()) != expected:
        raise ValueError("Interrupted projection belongs to different source data")
    dump(binding, expected)
    for path in sorted(source.glob("*.npy")):
        destination = args.cache / path.name
        if path.stem.endswith("_x"):
            matrix = np.load(path, mmap_mode="r")
            output = np.lib.format.open_memmap(destination, mode="w+", dtype=matrix.dtype, shape=(len(matrix), len(keep)))
            for start in range(0, len(matrix), 200_000):
                output[start:start + 200_000] = matrix[start:start + 200_000, keep]
            output.flush()
            del output
        elif not destination.exists():
            os.link(path, destination)
    dump(ready, {**original, "columns": [original["columns"][i] for i in keep], "projection": expected})
    print("projected", len(original["columns"]), "->", len(keep), flush=True)


def arrays(args):
    meta = json.loads((args.cache / "manifest.json").read_text())
    if meta["feature_sha256"] != hashlib.sha256(Path("avito/future_counter.py").read_bytes()).hexdigest():
        raise ValueError("Feature code changed; use a fresh cache")
    for filename, digest in meta.get("extra_feature_sha256", {}).items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Feature code changed: {filename}; use a fresh cache")
    load = lambda n: np.load(args.cache / (n + ".npy"), mmap_mode="r")  # noqa: E731
    return meta, load


def train(args, matrix, y, init, seed, sizes=None):
    params = {**old.PARAMS, "num_threads": args.threads, "seed": seed, "force_col_wise": True}
    weights = None
    if getattr(args, "loss", "binary") == "ndcg-feed":
        from avito.counter_loss import ndcg_training_data

        y, weights = ndcg_training_data(y, sizes)
        params["objective"] = "cross_entropy"
    return lgb.train(params, lgb.Dataset(matrix, label=y, init_score=init, weight=weights), args.rounds)


def bind_config(args, meta, mode):
    config = {"cache": str(args.cache.resolve()), "feature_sha256": meta["feature_sha256"],
              "rounds": args.rounds, "features": args.features if mode == "fit" else "both",
              "params": old.PARAMS}
    if meta.get("extra_feature_sha256"):
        config["extra_feature_sha256"] = meta["extra_feature_sha256"]
    if getattr(args, "loss", "binary") != "binary":
        config["loss"] = args.loss
        config["loss_sha256"] = hashlib.sha256(Path("avito/counter_loss.py").read_bytes()).hexdigest()
    path = args.output / f"{mode}_config.json"
    if path.exists() and json.loads(path.read_text()) != config:
        raise ValueError("Existing models have different settings; choose another output directory")
    dump(path, config)


def cv(args):
    meta, load = arrays(args)
    args.output.mkdir(parents=True, exist_ok=True)
    bind_config(args, meta, "cv")
    x, y, init = load("train_x"), load("train_y"), load("train_init")
    window, sizes, feed_window = load("train_window"), load("train_sizes"), load("train_feed_window")
    base = metric(y, init, sizes)
    scores = {}
    report = {"caveat": __doc__, "alpha": args.alpha, "rounds": args.rounds, "folds": {}}
    for variant, columns in (("baseline", meta["baseline_columns"]), ("trajectory", x.shape[1])):
        prediction = np.empty(len(y), np.float32)
        for fold in np.unique(feed_window):
            tr, te = window != fold, window == fold
            path = args.output / f"{variant}-window-{fold}.txt"
            model = lgb.Booster(model_file=str(path)) if path.exists() else train(args, x[tr, :columns], y[tr], init[tr], 1, sizes[feed_window != fold])
            model.save_model(str(path))
            prediction[te] = model.predict(x[te, :columns], raw_score=True, num_threads=args.threads)
            value = metric(y[te], init[te] + args.alpha * prediction[te], sizes[feed_window == fold])
            report["folds"][f"{variant}-{fold}"] = {"ndcg": float(value.mean()), "feeds": len(value)}
            dump(args.output / "cv_report.json", report)
            print(variant, "window", int(fold), report["folds"][f"{variant}-{fold}"], flush=True)
        np.save(args.output / f"{variant}_oof_residual.npy", prediction)
        scores[variant] = metric(y, init + args.alpha * prediction, sizes)
        report[variant] = {"ndcg": float(scores[variant].mean()), "delta_vs_base": float((scores[variant] - base).mean())}
        dump(args.output / "cv_report.json", report)
    delta = scores["trajectory"] - scores["baseline"]
    se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
    report["trajectory_vs_baseline"] = {"delta": float(delta.mean()), "standard_error": se,
                                          "approximate_95pct_interval": [float(delta.mean() - 1.96 * se), float(delta.mean() + 1.96 * se)]}
    dump(args.output / "cv_report.json", report)
    print(json.dumps(report), flush=True)


def fit(args):
    meta, load = arrays(args)
    args.output.mkdir(parents=True, exist_ok=True)
    bind_config(args, meta, "fit")
    columns = meta["baseline_columns"] if args.features == "baseline" else len(meta["columns"])
    x, y, init = load("train_x"), load("train_y"), load("train_init")
    models = []
    for seed in (1, 2, 3):
        path = args.output / f"model-{seed}.txt"
        model = lgb.Booster(model_file=str(path)) if path.exists() else train(args, x[:, :columns], y, init, seed, load("train_sizes"))
        model.save_model(str(path))
        models.append(model)
        print("fitted", seed, flush=True)
    residual = lambda a: np.mean([m.predict(a[:, :columns], raw_score=True, num_threads=args.threads) for m in models], axis=0)  # noqa: E731
    zv = load("val_z")
    mv = np.load("artifacts/nn/val/m.npy")
    yv = np.load("artifacts/nn/val/target.npy")
    tau, _ = old.fit_init(zv, np.repeat(mv, mv).astype(np.float64), yv.astype(np.float64))
    prediction = tau * zv + args.alpha * residual(load("val_x"))
    hits = load("val_hits")
    base_values = metric(yv, zv + 1e6 * hits, mv)
    values = metric(yv, prediction + 1e6 * hits, mv)
    delta = values - base_values
    np.save(args.output / "val_scores.npy", prediction)
    report = {"features": args.features, "alpha": args.alpha, "rounds": args.rounds, "tau": tau,
              "val_ndcg": float(values.mean()), "base_ndcg": float(base_values.mean()),
              "delta": float(delta.mean()), "paired_standard_error": float(delta.std(ddof=1) / np.sqrt(len(delta))),
              "caveat": "Development val: base models and one calibration scalar used these labels. Public is unknown."}
    if getattr(args, "loss", "binary") != "binary":
        report["loss"] = args.loss
    dump(args.output / "fit_report.json", report)
    print(json.dumps(report), flush=True)
    prediction = tau * load("test_z") + args.alpha * residual(load("test_x"))
    np.save(args.output / "test_scores.npy", prediction)
    report["submission_check"] = submission(args, prediction, args.output / "submission.parquet")
    dump(args.output / "fit_report.json", report)
    dump(args.output / "bundle.json", {**report, "cache": str(args.cache), "columns": meta["columns"][:columns],
                                      "baseline": meta["baseline"], "feature_sha256": meta["feature_sha256"],
                                      **({"extra_feature_sha256": meta["extra_feature_sha256"]} if meta.get("extra_feature_sha256") else {}),
                                      "model_sha256": {f"model-{s}.txt": hashlib.sha256((args.output / f"model-{s}.txt").read_bytes()).hexdigest() for s in (1, 2, 3)}})
    print(json.dumps(report), flush=True)


def predict(args):
    bundle = json.loads((args.output / "bundle.json").read_text())
    args.cache = Path(bundle["cache"])
    meta, load = arrays(args)
    if meta["feature_sha256"] != bundle["feature_sha256"]:
        raise ValueError("Cache and bundle use different features")
    if meta.get("extra_feature_sha256", {}) != bundle.get("extra_feature_sha256", {}):
        raise ValueError("Cache and bundle use different extra features")
    if meta["columns"][:len(bundle["columns"])] != bundle["columns"]:
        raise ValueError("Cache feature order does not match the model bundle")
    models = []
    for name, digest in bundle["model_sha256"].items():
        path = args.output / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Model checksum mismatch: {name}")
        models.append(lgb.Booster(model_file=str(path)))
    x = load("test_x")[:, :len(bundle["columns"])]
    residual = np.mean([m.predict(x, raw_score=True, num_threads=args.threads) for m in models], axis=0)
    prediction = bundle["tau"] * load("test_z") + bundle["alpha"] * residual
    destination = args.submission or args.output / "submission-copy.parquet"
    print(json.dumps({"output": str(destination), **submission(args, prediction, destination)}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "project", "cv", "fit", "predict"])
    p.add_argument("--cache", type=Path, default=Path("artifacts/future_counter/v1"))
    p.add_argument("--baseline", type=Path, default=Path("runs/takeover/2026-11-17/baseline.json"))
    p.add_argument("--source-cache", type=Path, default=Path("artifacts/future_counter/v1"))
    p.add_argument("--output", type=Path, default=Path("runs/future-counter-v031"))
    p.add_argument("--features", choices=["baseline", "trajectory"], default="trajectory")
    p.add_argument("--loss", choices=["binary", "ndcg-feed"], default="binary")
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--rounds", type=int, default=300)
    p.add_argument("--alpha", type=float, default=0.75)
    p.add_argument("--submission", type=Path)
    args = p.parse_args()
    {"prepare": prepare, "project": project, "cv": cv, "fit": fit, "predict": predict}[args.mode](args)


if __name__ == "__main__":
    main()
