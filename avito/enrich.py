"""Extend a feature cache with full-history interactions and embedding products."""

import argparse
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import rankdata

from avito.data import embedding_table, lookup
from avito.features import normalize

_TABLES = {}


def full_history_features(row, table, products=True):
    item = normalize(lookup(table, row["item_id__embedding_idx"]))
    history = normalize(lookup(table, row["history__item_id__embedding_idx"]))
    user = normalize(np.asarray(row["user_embedding"], dtype=np.float32))
    m, h = len(item), len(history)
    cat = np.asarray(row["category_id"])
    hcat = np.asarray(row["history__category_id"])
    event = np.asarray(row["history__event_type"])
    source = np.asarray(row["history__event_source"])
    result = {}
    if h:
        present = np.linalg.norm(history, axis=1) > 0
        sim = item @ history.T
        sim[:, ~present] = -1.0
        nearest = sim.argmax(axis=1)
        ordered = np.sort(sim, axis=1)
        result["full_history_max"] = ordered[:, -1]
        result["full_history_top3"] = ordered[:, -min(3, h) :].mean(axis=1)
        result["full_history_top8"] = ordered[:, -min(8, h) :].mean(axis=1)
        result["full_history_nearest_recency"] = nearest
        result["full_history_nearest_event"] = event[nearest]
        result["full_history_nearest_source"] = source[nearest]
        result["full_history_nearest_category_match"] = hcat[nearest] == cat
        samecat = cat[:, None] == hcat[None, :]
        result["full_history_category_max"] = np.where(samecat, sim, -1).max(axis=1)
        for code in range(1, 11):
            mask = event == code
            result[f"full_history_event_{code}_max"] = (
                sim[:, mask].max(axis=1) if mask.any() else np.full(m, -1.0)
            )
        for size in [8, 64, 128]:
            result[f"full_history_recent{size}_max"] = sim[:, :size].max(axis=1)
        # Smooth attention-like statistics at different similarity temperatures.
        for temperature in [5.0, 15.0]:
            weights = np.exp((sim - sim.max(axis=1, keepdims=True)) * temperature)
            weights[:, ~present] = 0
            weights /= np.maximum(weights.sum(axis=1, keepdims=True), 1e-8)
            result[f"full_history_attention_{int(temperature)}"] = np.sum(weights * sim, axis=1)
            result[f"full_history_attention_recency_{int(temperature)}"] = weights @ np.arange(
                h, dtype=np.float32
            )
    else:
        for name in [
            "max",
            "top3",
            "top8",
            "nearest_recency",
            "nearest_event",
            "nearest_source",
            "nearest_category_match",
            "category_max",
            *[f"event_{c}_max" for c in range(1, 11)],
            *[f"recent{s}_max" for s in [8, 64, 128]],
            "attention_5",
            "attention_recency_5",
            "attention_15",
            "attention_recency_15",
        ]:
            result[f"full_history_{name}"] = np.full(m, -1.0 if ("max" in name or "top" in name) else 0.0)
    for name in ["full_history_max", "full_history_category_max", "full_history_top3"]:
        values = result[name]
        result[name + "_percentile"] = rankdata(values, method="average") / m
        result[name + "_zscore"] = (values - values.mean()) / (values.std() + 1e-6)
    if products:
        interaction = item * user[None, :]
        for j in range(128):
            result[f"user_item_product_{j:03d}"] = interaction[:, j]
    return {k: np.asarray(v, dtype=np.float32) for k, v in result.items()}


def shard(job):
    raw_path, base_path, output_path, split_dir, products, fingerprint = job
    output_path = Path(output_path)
    stamp = output_path.with_suffix(".json")
    if output_path.exists() and stamp.exists():
        old = json.loads(stamp.read_text())
        if old["fingerprint"] == fingerprint:
            return old
        raise ValueError("Use a new enrichment cache directory")
    base = pl.read_parquet(base_path)
    ids = base["feed_id"].unique()
    raw = pl.read_parquet(raw_path).filter(pl.col("feed_id").is_in(ids.implode()))
    if split_dir not in _TABLES:
        _TABLES[split_dir] = embedding_table(split_dir)
    table = _TABLES[split_dir]
    chunks = []
    keys = []
    for row in raw.iter_rows(named=True):
        chunks.append(full_history_features(row, table, products))
        keys.extend(zip([row["feed_id"]] * len(row["item_id"]), row["item_id"], strict=True))
    arrays = {name: np.concatenate([c[name] for c in chunks]) for name in chunks[0]}
    if not np.array_equal(np.asarray(keys, dtype=np.int32), base.select("feed_id", "item_id").to_numpy()):
        raise ValueError("Candidate order changed between base and enrichment")
    augmented = base.with_columns([pl.Series(name, array) for name, array in arrays.items()])
    temporary = output_path.with_suffix(".parquet.tmp")
    augmented.write_parquet(temporary, compression="zstd", compression_level=3)
    temporary.replace(output_path)
    result = {"fingerprint": fingerprint, "rows": len(base), "new_features": list(arrays)}
    stamp.write_text(json.dumps(result) + "\n")
    return result


def enrich(data, base_cache, output, workers=8, products=True):
    manifest = json.loads((base_cache / "manifest.json").read_text())
    split = manifest["config"]["split"]
    split_dir = data / split
    files = sorted(base_cache.glob("*.parquet"))
    output.mkdir(parents=True, exist_ok=True)
    fingerprint = hashlib.sha256(
        (manifest["fingerprint"] + str(products) + Path(__file__).read_text()).encode()
    ).hexdigest()
    jobs = [
        (
            str(split_dir / "impressions" / p.name),
            str(p),
            str(output / p.name),
            str(split_dir),
            products,
            fingerprint,
        )
        for p in files
    ]
    started = time.monotonic()
    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, result in enumerate(pool.map(shard, jobs), 1):
            results.append(result)
            if i % 16 == 0 or i == len(files):
                print(f"{split} enriched: {i}/{len(files)}, {time.monotonic() - started:.1f}s", flush=True)
    manifest["features"] += results[0]["new_features"]
    manifest["fingerprint"] = fingerprint
    manifest["config"]["enrichment"] = "full_history_products" if products else "full_history"
    manifest["config"]["parent_cache"] = str(base_cache)
    manifest["enrichment_seconds"] = time.monotonic() - started
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/competition"))
    p.add_argument("--base-cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-products", action="store_true")
    a = p.parse_args()
    enrich(a.data, a.base_cache, a.output, a.workers, not a.no_products)
