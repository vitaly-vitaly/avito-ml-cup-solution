"""Parallel feature cache, one output shard per input Parquet file."""

import argparse
import hashlib
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from avito.data import embedding_table, read_feeds
from avito.features import FEATURE_VERSION, feed_features

_TABLES = {}


def prepare_shard(job):
    source, split, destination, fraction, seed, top_k, fingerprint, feed_ids = job
    source, destination = Path(source), Path(destination)
    stamp = destination.with_suffix(".json")
    if destination.exists() and stamp.exists():
        cached = json.loads(stamp.read_text())
        if cached.get("fingerprint") == fingerprint:
            return cached
        raise ValueError(f"Cache configuration changed; use a new output directory: {destination}")
    feeds = read_feeds(source, fraction, seed, feed_ids)
    if split not in _TABLES:
        _TABLES[split] = embedding_table(split)
    table = _TABLES[split]
    chunks = []
    names = None
    for row in feeds.iter_rows(named=True):
        feature = feed_features(row, table, top_k)
        if names is None:
            names = list(feature)
        n = len(row["item_id"])
        chunk = {
            "feed_id": np.full(n, row["feed_id"], dtype=np.int32),
            "item_id": np.asarray(row["item_id"], dtype=np.int32),
            "timestamp": np.full(n, row["timestamp"], dtype=np.int32),
            **feature,
        }
        if "target" in row:
            chunk["target"] = np.asarray(row["target"], dtype=np.int8)
        chunks.append(chunk)
    if not chunks:
        # Sampling can leave an empty shard; it has no data file.
        info = dict(fingerprint=fingerprint, feeds=0, rows=0, positives=0, features=None)
    else:
        output = pl.DataFrame({name: np.concatenate([chunk[name] for chunk in chunks]) for name in chunks[0]})
        if not np.isfinite(output.select(names).to_numpy()).all():
            raise ValueError(f"Non-finite engineered features: {source}")
        temp = destination.with_suffix(".parquet.tmp")
        output.write_parquet(temp, compression="zstd", compression_level=3)
        temp.replace(destination)
        info = dict(
            fingerprint=fingerprint,
            feeds=len(feeds),
            rows=len(output),
            positives=int(output["target"].sum()) if "target" in output else None,
            features=names,
        )
    stamp.write_text(json.dumps(info) + "\n")
    return info


def prepare(data, output, split, fraction=1.0, seed=42, workers=8, history_top_k=32, feed_ids=None):
    data, output = Path(data), Path(output)
    directory = data / split
    paths = sorted((directory / "impressions").glob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No Parquet shards under {directory}")
    output.mkdir(parents=True, exist_ok=True)
    config = dict(
        feature_version=FEATURE_VERSION,
        split=split,
        fraction=fraction,
        seed=seed,
        history_top_k=history_top_k,
    )
    if feed_ids:
        config["feed_ids"] = str(feed_ids)
    # Hash source and feature code too; never silently reuse a stale cache.
    sources = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            Path(__file__),
            Path(__file__).with_name("features.py"),
            Path(__file__).with_name("data.py"),
        ]
    }
    stat_paths = [*paths, directory / "item_embeddings/data.meta", directory / "item_embeddings/data.memmap"]
    fingerprint = hashlib.sha256(
        json.dumps(
            [
                config,
                sources,
                [(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns) for p in stat_paths],
            ],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    jobs = [
        (str(p), str(directory), str(output / p.name), fraction, seed, history_top_k, fingerprint, str(feed_ids) if feed_ids else None)
        for p in paths
    ]
    started = time.monotonic()
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, info in enumerate(pool.map(prepare_shard, jobs), 1):
            results.append(info)
            if i % 16 == 0 or i == len(jobs):
                print(
                    f"{split}: {i}/{len(jobs)} shards, {sum(r['feeds'] for r in results):,} feeds, "
                    f"{sum(r['rows'] for r in results):,} candidates, {time.monotonic() - started:.1f}s",
                    flush=True,
                )
    features = next(r["features"] for r in results if r["features"] is not None)
    if any(r["features"] != features for r in results if r["features"] is not None):
        raise ValueError("Feature schema differs between shards")
    manifest = {
        "config": config,
        "fingerprint": fingerprint,
        "features": features,
        "feeds": sum(r["feeds"] for r in results),
        "rows": sum(r["rows"] for r in results),
        "seconds": time.monotonic() - started,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if all(r["positives"] is not None for r in results):
        manifest["positives"] = sum(r["positives"] for r in results)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "features"}, indent=2), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/competition"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], required=True)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--history-top-k", type=int, default=32)
    parser.add_argument("--feed-ids", type=Path, help="npy of feed_id values to keep (applied after --fraction)")
    args = vars(parser.parse_args())
    prepare(**args)


if __name__ == "__main__":
    # Keep BLAS and Polars threads small inside the process pool (set before launch).
    if int(os.environ.get("OPENBLAS_NUM_THREADS", "1")) > 1:
        print("Tip: OPENBLAS_NUM_THREADS=1 avoids nested parallelism", flush=True)
    main()
