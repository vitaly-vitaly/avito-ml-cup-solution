"""Prepare a matched old/new stack comparison after M4-M9 finish.

Only early70 val trains the probe. Late30 is evaluated at fixed settings.
No GPU resources are created, and this probe does not publish a submission.
"""

import argparse
import ast
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avito.metrics import ndcg_by_group  # noqa: E402
from tools.make_sub3 import zscore  # noqa: E402

KEYS = ["feed_id", "item_id"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def dump(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def nn_row_mapping(keys, nn_keys):
    """Preserve cached feed order while mapping predictions from NN flat order."""
    if len(keys) != len(nn_keys) or keys.select(KEYS).is_duplicated().any() or nn_keys.select(KEYS).is_duplicated().any():
        raise ValueError("Expected identical, unique candidate keys")
    left = keys.select(pl.col(k).cast(pl.Int64) for k in KEYS)
    right = nn_keys.select(pl.col(k).cast(pl.Int64) for k in KEYS).with_row_index("nn_row")
    joined = left.join(right, on=KEYS, how="left", maintain_order="left")
    if joined["nn_row"].is_null().any():
        raise ValueError("Tree and neural candidate keys differ")
    return joined["nn_row"].to_numpy().astype(np.int64)


def paired(candidate, reference):
    delta = candidate - reference
    se = float(delta.std(ddof=1) / np.sqrt(len(delta)))
    return {"candidate_ndcg": float(candidate.mean()), "reference_ndcg": float(reference.mean()),
            "delta": float(delta.mean()), "paired_standard_error": se,
            "approximate_95pct_interval": [float(delta.mean() - 1.96 * se), float(delta.mean() + 1.96 * se)]}


def prepare(args):
    from avito import valstack as old

    report = json.loads((args.reference / "report.json").read_text())
    cfg = report["args"]
    if cfg["engine"] != "lightgbm" or cfg["soft"] != "True":
        raise ValueError("Expected the existing soft LightGBM stack")
    models, npy, aligned = (ast.literal_eval(cfg[k]) for k in ("models", "npy", "aligned"))
    files = [args.reference / "report.json", args.reference / "oof.parquet",
             Path("avito/valstack.py"), Path("avito/scoring.py"),
             Path(__file__).resolve().relative_to(Path(__file__).resolve().parents[1]),
             Path(cfg["cache"]) / "val/manifest.json"]
    files += list((Path(cfg["cache"]) / "val").glob("*.parquet"))
    files += [Path(p) for p in models] + [Path(p) / "val_scores.npy" for p in npy]
    files += [args.reference / f"model-{seed}-0.txt" for seed in range(int(cfg["seeds"]))]
    files += [Path(f"artifacts/covis/{a.format(split='val')}.parquet") for a in aligned]
    files += [Path(f"artifacts/nn/val/{n}.npy") for n in ("m", "target", "feed_id", "item_id", "timestamp")]
    signature = {str(p): sha(p) for p in sorted(set(files))}
    args.matrix_cache.mkdir(parents=True, exist_ok=True)
    ready, binding = args.matrix_cache / "manifest.json", args.matrix_cache / "source_binding.json"
    if ready.exists():
        if json.loads(ready.read_text())["source_sha256"] != signature:
            raise ValueError("Existing feature cache has different sources")
        print("using existing stack feature cache", flush=True)
        return
    if binding.exists() and json.loads(binding.read_text()) != signature:
        raise ValueError("Interrupted cache has different sources; use another directory")
    dump(binding, signature)
    keys, x, names, sizes, y = old.load("val", cfg["cache"], aligned, models, npy, args.threads)
    dropped = ast.literal_eval(cfg["drop"])
    keep = [i for i, name in enumerate(names) if name not in dropped]
    x, names = x[:, keep], [names[i] for i in keep]
    nn_m = np.load("artifacts/nn/val/m.npy")
    nn_keys = pl.DataFrame({"feed_id": np.repeat(np.load("artifacts/nn/val/feed_id.npy"), nn_m),
                            "item_id": np.load("artifacts/nn/val/item_id.npy")})
    row = nn_row_mapping(keys, nn_keys)
    np.testing.assert_array_equal(y, np.load("artifacts/nn/val/target.npy")[row])
    first_name = "m_" + Path(npy[0]).name
    expected_nn_feature = zscore(np.load(Path(npy[0]) / "val_scores.npy"), nn_m)[row].astype(x.dtype)
    np.testing.assert_array_equal(expected_nn_feature, x[:, names.index(first_name)])
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    np.testing.assert_array_equal(keys["feed_id"].to_numpy(), np.repeat(keys["feed_id"].to_numpy()[starts], sizes))
    timestamp = np.repeat(np.load("artifacts/nn/val/timestamp.npy"), nn_m)[row][starts]
    for name, array in {"x": x, "sizes": sizes, "target": y, "nn_rows": row, "timestamp": timestamp}.items():
        np.save(args.matrix_cache / f"{name}.npy", array)
    keys.write_parquet(args.matrix_cache / "keys.parquet")
    # Existing fold-0 models give an independent check of key/feature alignment.
    fold = old.feed_hash_fold(keys["feed_id"].to_numpy()[starts], int(cfg["folds"]))
    selected = np.repeat(fold == 0, sizes)
    old_scores = keys.join(pl.read_parquet(args.reference / "oof.parquet"), on=KEYS, how="left", maintain_order="left")["score"].to_numpy()
    prediction = np.zeros(int(selected.sum()), np.float64)
    for seed in range(int(cfg["seeds"])):
        model = lgb.Booster(model_file=str(args.reference / f"model-{seed}-0.txt"))
        if model.feature_name() != names:
            raise ValueError("Cached feature names differ from the existing stack")
        prediction += model.predict(x[selected], raw_score=True, num_threads=args.threads) / int(cfg["seeds"])
    error = float(np.max(np.abs(prediction.astype(np.float32) - old_scores[selected])))
    control = {"fold": 0, "rows": int(selected.sum()), "max_absolute_prediction_error": error,
               "exact_float32_matches": int((prediction.astype(np.float32) == old_scores[selected]).sum())}
    dump(args.matrix_cache / "control_inference.json", control)
    if error > 2e-6:
        raise ValueError("Existing stack predictions do not reproduce; inspect feature cache before probing")
    params = dict(objective="cross_entropy", learning_rate=float(cfg["lr"]), num_leaves=int(cfg["leaves"]),
                  min_data_in_leaf=int(cfg["min_leaf"]), feature_fraction=float(cfg["ff"]),
                  lambda_l2=10, verbosity=-1, bagging_fraction=0.8, bagging_freq=1)
    dump(ready, {"names": names, "categorical": [n for n in old.CATEGORICAL if n in names],
                 "source_sha256": signature, "matrix_sha256": {p.name: sha(p) for p in args.matrix_cache.glob("*.npy")},
                 "params": params, "seeds": int(cfg["seeds"]), "rounds": int(cfg["iterations"]),
                 "control_inference": control, "nn_feature_alignment_exact": True})
    print(json.dumps({"shape": x.shape, "dtype": str(x.dtype), "control": control}), flush=True)


def probe(args):
    from avito.valstack import soft_target

    meta = json.loads((args.matrix_cache / "manifest.json").read_text())
    for filename, expected in {**meta["source_sha256"], **{
            str(args.matrix_cache / p): h for p, h in meta["matrix_sha256"].items()}}.items():
        if sha(filename) != expected:
            raise ValueError(f"Stack probe input changed: {filename}")
    load = lambda n: np.load(args.matrix_cache / f"{n}.npy", mmap_mode="r")  # noqa: E731
    x, y, sizes, row, timestamp = (load(n) for n in ("x", "target", "sizes", "nn_rows", "timestamp"))
    late = timestamp >= np.quantile(timestamp, 0.7)
    tr = np.repeat(~late, sizes)
    nn_m = np.load("artifacts/nn/val/m.npy")
    models_root = args.watch_dir / "remote4090"
    paths = [models_root / name / f"{split}_scores.npy" for name in args.runs for split in ("val", "test")]
    if not all(p.exists() for p in paths):
        raise ValueError("Wait for completed GPU val/test artifacts")
    new = np.stack([zscore(np.load(models_root / name / "val_scores.npy"), nn_m)[row] for name in args.runs], axis=1).astype(x.dtype)
    if not np.isfinite(new).all():
        raise ValueError("Non-finite GPU features")
    base_path = args.base / "val_scores.npy"
    base = np.load(base_path)[row]
    hits = np.load(args.counter_cache / "val_hits.npy")[row]
    tau_path = args.calibration_base / "bundle.json"
    tau = json.loads(tau_path.read_text())["tau"]
    args.output.mkdir(parents=True, exist_ok=True)
    binding = {"matrix_manifest_sha256": sha(args.matrix_cache / "manifest.json"),
               "source_sha256": {str(p): sha(p) for p in [*paths, base_path, args.base / "bundle.json",
                                                          args.counter_cache / "val_hits.npy", tau_path]},
               "probe_code_sha256": sha(Path(__file__)),
               "component_weight": 0.20, "params": meta["params"], "rounds": meta["rounds"],
               "seeds": meta["seeds"], "selection": "fixed_early70_fit_late30_probe"}
    config = args.output / "probe_config.json"
    if config.exists() and json.loads(config.read_text()) != binding:
        raise ValueError("Existing probe models have different input data")
    dump(config, binding)
    labels = soft_target(y, sizes)
    predictions = {}
    for variant in ("control", "augmented"):
        matrix = np.asarray(x) if variant == "control" else np.concatenate([x, new], axis=1)
        names = meta["names"] + ([] if variant == "control" else ["m_" + n for n in args.runs])
        prediction = np.zeros(len(y), np.float64)
        for seed in range(meta["seeds"]):
            path = args.output / f"{variant}-{seed}.txt"
            if path.exists():
                model = lgb.Booster(model_file=str(path))
            else:
                model = lgb.train({**meta["params"], "seed": seed * 100, "num_threads": args.threads},
                                  lgb.Dataset(matrix[tr], label=labels[tr], feature_name=names,
                                              categorical_feature=meta["categorical"]), meta["rounds"])
                temporary = path.with_suffix(".tmp")
                model.save_model(str(temporary))
                temporary.replace(path)
            if model.feature_name() != names:
                raise ValueError("Saved probe model has different features")
            prediction += model.predict(matrix, raw_score=True, num_threads=args.threads) / meta["seeds"]
            print(variant, "seed", seed, flush=True)
        prediction = prediction.astype(np.float32)  # Same validation precision as the production OOF stack.
        predictions[variant] = prediction
        np.save(args.output / f"{variant}_val_raw.npy", prediction)
        del matrix
    change = tau * 0.20 * (zscore(predictions["augmented"], sizes) - zscore(predictions["control"], sizes))
    metric = lambda p: ndcg_by_group(y, p, sizes, cutoffs=(None,))["ndcg"]  # noqa: E731
    baseline, candidate = metric(base + 1e6 * hits), metric(base + change + 1e6 * hits)
    standalone = {k: metric(v) for k, v in predictions.items()}
    report = {"late30": paired(candidate[late], baseline[late]),
              "stack_only_late30": paired(standalone["augmented"][late], standalone["control"][late]),
              "late_feeds": int(late.sum()), "component_weight": 0.20,
              "caveat": "Development probe. Old checkpoint/stack selection used val. Early predictions here are in-sample; do not blend them as OOF. Public unknown."}
    report["long_feeds"] = {}
    for threshold in (150, 256):
        mask = late & (sizes > threshold)
        if mask.sum() >= 2:
            report["long_feeds"][str(threshold)] = {"feeds": int(mask.sum()), **paired(candidate[mask], baseline[mask])}
    report["gate_passed"] = bool(report["late30"]["approximate_95pct_interval"][0] > 0
                                  and report["stack_only_late30"]["delta"] >= 0
                                  and report["long_feeds"].get("150", {"delta": -1})["delta"] >= 0)
    report["decision"] = "Run full grouped OOF training for an augmented stack." if report["gate_passed"] else "No convincing late-val gain; retain the current stack."
    dump(args.output / "probe_report.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "probe", "wait"])
    p.add_argument("--reference", type=Path, default=Path("runs/vs-allL-s3-soft"))
    p.add_argument("--matrix-cache", type=Path, default=Path("artifacts/gpu_stack/v1"))
    p.add_argument("--watch-dir", type=Path, default=Path("runs/takeover/2026-11-17"))
    p.add_argument("--base", type=Path, default=Path("runs/gpu-M-next"))
    p.add_argument("--calibration-base", type=Path, default=Path("runs/future-counter-baseline-v026"))
    p.add_argument("--counter-cache", type=Path, default=Path("artifacts/future_counter/v1"))
    p.add_argument("--output", type=Path, default=Path("runs/gpu-stack-probe"))
    p.add_argument("--runs", nargs="+", default=[f"M{i}" for i in range(4, 10)])
    p.add_argument("--threads", type=int, default=8)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    lock = (args.output / "probe.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.mode == "prepare":
        prepare(args)
    elif args.mode == "probe":
        probe(args)
    else:
        while True:
            status = args.watch_dir / "postprocess_state.json"
            if status.exists():
                state = json.loads(status.read_text())
                if state["status"] == "complete":
                    probe(args)
                    break
                if state["status"] == "incomplete":
                    dump(args.output / "wait_state.json", {"status": "upstream_incomplete", "upstream": state})
                    raise SystemExit("GPU artifacts incomplete; no stack probe launched")
            time.sleep(60)
