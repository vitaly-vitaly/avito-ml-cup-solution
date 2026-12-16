"""Prepare neural exposure-context features without fitting to val/test labels.

The previous 64 trajectory columns remain an identical prefix. Model fitting,
four-window CV and inference use tools/future_counter_experiment.py.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avito.counter_context import context_features  # noqa: E402
from tools import future_counter_experiment as experiment  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def train_queries(source):
    m_all = np.load("artifacts/nn/train/m.npy", mmap_mode="r")
    ts_all = np.load("artifacts/nn/train/timestamp.npy", mmap_mode="r")
    items = np.load("artifacts/nn/train/item_id.npy", mmap_mode="r")
    offsets = np.r_[0, np.cumsum(m_all, dtype=np.int64)]
    init = np.load(source / "train_init.npy", mmap_mode="r")
    sizes = np.load(source / "train_sizes.npy", mmap_mode="r")
    rng, parts, cursor = np.random.default_rng(0), [], 0
    calibration = None
    for name, nets in experiment.old.SOURCES:
        feeds = np.load(f"{experiment.old.NETS}/feeds_{name}.npy")
        m = m_all[feeds]
        rows = np.concatenate([np.arange(offsets[f], offsets[f + 1]) for f in feeds])
        local_init = init[cursor:cursor + len(rows)]
        if calibration is None:
            z = sum(experiment.blend.zscore(np.load(f"{experiment.old.NETS}/L{i}_{name}.npy"), m)
                    for i in range(1, nets + 1)) / nets
            response = local_init + np.log(np.repeat(m, m))
            centered = z - z.mean()
            tau = float(np.dot(centered, response - response.mean()) / np.dot(centered, centered))
            intercept = float(response.mean() - tau * z.mean())
            error = float(np.max(np.abs(tau * z + intercept - response)))
            if error > 1e-6:
                raise ValueError("Cached train priors do not match the R90 neural scores")
            calibration = dict(source=name, tau=tau, intercept=intercept, reconstruction_error=error)
        parts.append(dict(item=items[rows], ts=np.repeat(ts_all[feeds].astype(np.int64), m),
                          probability=expit(local_init),
                          observed=np.repeat(rng.random(len(feeds)) < experiment.old.OBSERVER_SHARE[name], m)))
        cursor += len(rows)
        print("train metadata", name, len(rows), flush=True)
    if cursor != len(init):
        raise ValueError("Cached train priors have a different row order/length")
    query = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    query["win"] = np.load(source / "train_window.npy", mmap_mode="r")
    expected_win = (query["ts"] - (query["ts"].min() // 86400) * 86400) // (4 * 86400)
    np.testing.assert_array_equal(query["win"], expected_win)
    expected_sizes = np.concatenate([m_all[np.load(f"{experiment.old.NETS}/feeds_{name}.npy")]
                                     for name, _ in experiment.old.SOURCES])
    np.testing.assert_array_equal(sizes, expected_sizes)
    return query, calibration


def prepare(args):
    source = args.source_cache
    meta, _ = experiment.arrays(argparse.Namespace(cache=source))
    signature = {"source_manifest_sha256": sha(source / "manifest.json"),
                 "avito/counter_context.py": sha("avito/counter_context.py"),
                 "tools/counter_context_experiment.py": sha(__file__)}
    ready = args.cache / "manifest.json"
    if ready.exists():
        if json.loads(ready.read_text()).get("context_signature") != signature:
            raise ValueError("Existing context cache has different source/code")
        print("using existing context cache", args.cache, flush=True)
        return
    args.cache.mkdir(parents=True, exist_ok=True)
    binding = args.cache / "context_signature.json"
    if binding.exists() and json.loads(binding.read_text()) != signature:
        raise ValueError("Interrupted context cache has different source/code")
    experiment.dump(binding, signature)
    if meta["sources"] != [list(s) for s in experiment.old.SOURCES] or meta["observer_share"] != experiment.old.OBSERVER_SHARE:
        raise ValueError("Train observer population changed")
    query, calibration = train_queries(source)
    columns = None
    input_sha = {str(source / "train_init.npy"): sha(source / "train_init.npy")}
    for split in ("train", "val", "test"):
        if split != "train":
            m = np.load(f"artifacts/nn/{split}/m.npy")
            runs = [(1, f"runs/seq/pod_sync2/L{i}") for i in range(1, 7)]
            z, _ = experiment.blend.blend(split, runs)
            probability = expit(calibration["tau"] * z - np.log(np.repeat(m, m)) + calibration["intercept"])
            query = dict(item=np.load(f"artifacts/nn/{split}/item_id.npy"),
                         ts=np.repeat(np.load(f"artifacts/nn/{split}/timestamp.npy").astype(np.int64), m),
                         win=np.zeros(len(probability), np.int64), probability=probability,
                         observed=np.ones(len(probability), bool))
            for _, run in runs:
                filename = f"{run}/{split}_scores.npy"
                input_sha[filename] = sha(filename)
        observers = {k: v[query["observed"]] for k, v in query.items() if k != "observed"}
        extra, names = context_features(query, observers)
        if columns is not None and columns != names:
            raise ValueError("Context feature order changed between splits")
        columns = names
        original = np.load(source / f"{split}_x.npy", mmap_mode="r")
        if len(original) != len(extra):
            raise ValueError("Context row order/length does not match the original cache")
        x = np.lib.format.open_memmap(args.cache / f"{split}_x.npy", mode="w+", dtype=np.float32,
                                      shape=(len(original), original.shape[1] + len(names)))
        for start in range(0, len(x), 200_000):
            stop = start + 200_000
            x[start:stop, :original.shape[1]] = original[start:stop]
            x[start:stop, original.shape[1]:] = extra[start:stop]
        x.flush()
        del x, extra, observers, query
        print(split, "context cached", len(original), len(columns), flush=True)
    for path in source.glob("*.npy"):
        if not path.stem.endswith("_x") and not (args.cache / path.name).exists():
            os.link(path, args.cache / path.name)
    experiment.dump(ready, {**meta, "columns": meta["columns"] + columns,
                            "baseline_columns": len(meta["columns"]), "context_signature": signature,
                            "extra_feature_sha256": {k: v for k, v in signature.items() if k.endswith(".py")},
                            "prior_calibration": calibration, "prior_input_sha256": input_sha,
                            "caveat": "Train neural priors are in-sample. Split features never consume val/test labels."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-cache", type=Path, default=Path("artifacts/future_counter/v1"))
    parser.add_argument("--cache", type=Path, default=Path("artifacts/future_counter/context-v1"))
    prepare(parser.parse_args())
