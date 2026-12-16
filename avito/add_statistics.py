"""Join causal full-train statistics onto a sampled feature cache."""

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

from avito import statistics

_STATS = {}


def shard(job):
    raw_path, base_path, out_path, statistics_path, split, fingerprint = job
    out_path = Path(out_path)
    stamp = out_path.with_suffix(".json")
    if out_path.exists() and stamp.exists():
        old = json.loads(stamp.read_text())
        if old["fingerprint"] == fingerprint:
            return old
        raise ValueError("Statistics cache changed; use a new output directory")
    if statistics_path not in _STATS:
        _STATS[statistics_path] = statistics.load(Path(statistics_path))
    meta, arrays = _STATS[statistics_path]
    base = pl.read_parquet(base_path)
    raw = pl.read_parquet(
        raw_path, columns=["feed_id", "item_id", "category_id", "timestamp", "user_id"]
    ).filter(pl.col("feed_id").is_in(base["feed_id"].unique().implode()))
    chunks = []
    keys = []
    for row in raw.iter_rows(named=True):
        chunks.append(statistics.features(row, split, meta, arrays))
        keys.extend(zip([row["feed_id"]] * len(row["item_id"]), row["item_id"], strict=True))
    if not np.array_equal(np.asarray(keys, dtype=np.int32), base.select("feed_id", "item_id").to_numpy()):
        raise ValueError("Statistics alignment error")
    extras = {name: np.concatenate([x[name] for x in chunks]) for name in chunks[0]}
    if not all(np.isfinite(x).all() for x in extras.values()):
        raise ValueError("Nonfinite statistics")
    result = base.with_columns([pl.Series(name, values) for name, values in extras.items()])
    temp = out_path.with_suffix(".parquet.tmp")
    result.write_parquet(temp, compression="zstd")
    temp.replace(out_path)
    info = {"fingerprint": fingerprint, "features": list(extras)}
    stamp.write_text(json.dumps(info) + "\n")
    return info


def augment(data, base_cache, statistics_dir, output, workers):
    manifest = json.loads((base_cache / "manifest.json").read_text())
    split = manifest["config"]["split"]
    output.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(
        (
            manifest["fingerprint"]
            + (statistics_dir / "metadata.json").read_text()
            + Path(__file__).read_text()
            + Path(statistics.__file__).read_text()
        ).encode()
    ).hexdigest()
    paths = sorted(base_cache.glob("*.parquet"))
    jobs = [
        (
            str(data / split / "impressions" / p.name),
            str(p),
            str(output / p.name),
            str(statistics_dir),
            split,
            digest,
        )
        for p in paths
    ]
    started = time.monotonic()
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, result in enumerate(pool.map(shard, jobs), 1):
            results.append(result)
            if i % 32 == 0 or i == len(jobs):
                print(
                    f"{split} statistics: {i}/{len(jobs)} shards, {time.monotonic() - started:.1f}s",
                    flush=True,
                )
    manifest["features"] += results[0]["features"]
    manifest["fingerprint"] = digest
    manifest["config"]["statistics_source"] = str(statistics_dir)
    manifest["config"]["parent_cache"] = str(base_cache)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/competition"))
    p.add_argument("--base-cache", type=Path, required=True)
    p.add_argument("--statistics-dir", type=Path, default=Path("artifacts/statistics"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    augment(a.data, a.base_cache, a.statistics_dir, a.output, a.workers)
