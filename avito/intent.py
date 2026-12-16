"""Recent intent and candidate-set geometry; no labels or candidate positions."""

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

from avito import enrich, statistics
from avito.data import embedding_table, lookup
from avito.features import normalize

_TABLES = {}
_STATS = {}


def intent_features(row, table):
    item = normalize(lookup(table, row["item_id__embedding_idx"]))
    history = normalize(lookup(table, row["history__item_id__embedding_idx"]))
    user = normalize(np.asarray(row["user_embedding"], dtype=np.float32))
    category = np.asarray(row["category_id"])
    hcat = np.asarray(row["history__category_id"])
    events = np.asarray(row["history__event_type"])
    sources = np.asarray(row["history__event_source"])
    m, h = len(item), len(history)
    present = np.linalg.norm(history, axis=1) > 0
    ages = np.arange(h, dtype=np.float32)
    sim = item @ history.T
    sim[:, ~present] = -1
    features = {}

    def maximum(values, mask=None):
        if mask is not None:
            values = values[:, mask]
        return values.max(axis=1) if values.shape[1] else np.full(m, -1.0)

    for penalty in [0.02, 0.05, 0.1]:
        name = f"intent_log_decay_{int(penalty * 100):02d}"
        adjusted = sim - penalty * np.log1p(ages)[None, :]
        adjusted[:, ~present] = -2
        features[name] = maximum(adjusted)
        features[name + "_age"] = adjusted.argmax(axis=1) if h else np.full(m, 256)
    for halflife in [8, 32, 128]:
        weights = np.exp2(-ages / halflife)
        adjusted = sim * weights[None, :]
        adjusted[:, ~present] = -1
        features[f"intent_exp_decay_{halflife}"] = maximum(adjusted)
        same_category = category[:, None] == hcat[None, :]
        features[f"intent_category_decay_{halflife}"] = maximum(np.where(same_category, adjusted, -1))
    for code in range(1, 11):
        features[f"intent_event_{code}_recent_max"] = maximum(sim, (events == code) & (ages < 32))
    # Source codes remain anonymous: each code is a separate channel.
    for code in range(31):
        features[f"intent_source_{code}_max"] = maximum(sim, sources == code)
    for threshold in [0.5, 0.7, 0.9]:
        matches = (sim >= threshold) & present[None, :]
        features[f"intent_similar_{int(threshold * 10)}_count"] = np.log1p(matches.sum(axis=1))
        features[f"intent_similar_{int(threshold * 10)}_recent"] = np.log1p(matches[:, :32].sum(axis=1))
    # Count a repeated history item once when estimating breadth of interest.
    _, unique = np.unique(np.asarray(row["history__item_id"]), return_index=True)
    unique = unique[present[unique]]
    for threshold in [0.5, 0.7]:
        features[f"intent_unique_similar_{int(threshold * 10)}"] = np.log1p(
            (sim[:, unique] >= threshold).sum(axis=1)
        )
    user_history = history @ user
    support = sim + 0.2 * user_history[None, :] - 0.05 * np.log1p(ages)[None, :]
    support[:, ~present] = -2
    features["intent_user_supported_max"] = maximum(support)

    # Geometry of the current retrieval set, always excluding the scored item.
    pair = item @ item.T
    valid_item = np.linalg.norm(item, axis=1) > 0
    np.fill_diagonal(pair, -1)
    pair[:, ~valid_item] = -1
    ordered = np.sort(pair, axis=1)
    features["set_nearest_cosine"] = ordered[:, -1]
    features["set_top3_cosine"] = ordered[:, -max(1, min(3, m - 1)) :].mean(axis=1)
    for threshold in [0.5, 0.7, 0.9]:
        features[f"set_similar_{int(threshold * 10)}_count"] = np.log1p((pair >= threshold).sum(axis=1))
    features["set_centroid_cosine"] = np.einsum("ij,ij->i", item, normalize(item.sum(axis=0) - item))
    cat_centers = np.zeros((54, 128), dtype=np.float32)
    np.add.at(cat_centers, category, item)
    features["set_category_centroid_cosine"] = np.einsum(
        "ij,ij->i", item, normalize(cat_centers[category] - item)
    )
    proxies = {
        "f1": np.asarray(row["f1"], dtype=np.float32),
        "user": item @ user,
        "history": maximum(sim),
    }
    for name, values in proxies.items():
        for k in [3, 10]:
            # Include every boundary tie, so input order cannot affect the center.
            cutoff = np.partition(values, max(0, m - k))[max(0, m - k)]
            weights = (values >= cutoff).astype(np.float32)
            center = weights @ item
            others = center[None, :] - weights[:, None] * item
            features[f"set_top{k}_{name}_cosine"] = np.einsum("ij,ij->i", item, normalize(others))
    for name in ["intent_log_decay_05", "intent_exp_decay_32", "set_nearest_cosine", "set_centroid_cosine"]:
        values = features[name]
        features[name + "_percentile"] = rankdata(values, method="average") / m
        features[name + "_zscore"] = (values - values.mean()) / (values.std() + 1e-6)
    return {name: np.asarray(values, dtype=np.float32) for name, values in features.items()}


def shard(job):
    raw_path, base_path, out_path, split_dir, stats_path, split, fingerprint = job
    out_path = Path(out_path)
    stamp = out_path.with_suffix(".json")
    if out_path.exists() and stamp.exists():
        old = json.loads(stamp.read_text())
        if old["fingerprint"] == fingerprint:
            return old
        raise ValueError("Intent cache changed; use a new directory")
    if split_dir not in _TABLES:
        _TABLES[split_dir] = embedding_table(split_dir)
    if stats_path and stats_path not in _STATS:
        _STATS[stats_path] = statistics.load(Path(stats_path))
    table = _TABLES[split_dir]
    base = pl.read_parquet(base_path)
    raw = pl.read_parquet(raw_path).filter(pl.col("feed_id").is_in(base["feed_id"].unique().implode()))
    chunks, keys = [], []
    for row in raw.iter_rows(named=True):
        extra = enrich.full_history_features(row, table, products=False)
        extra.update(intent_features(row, table))
        if stats_path:
            meta, arrays = _STATS[stats_path]
            extra.update(statistics.features(row, split, meta, arrays))
        chunks.append(extra)
        keys.extend(zip([row["feed_id"]] * len(row["item_id"]), row["item_id"], strict=True))
    if not np.array_equal(np.asarray(keys, dtype=np.int32), base.select("feed_id", "item_id").to_numpy()):
        raise ValueError("Intent feature keys changed")
    extras = {
        name: np.concatenate([x[name] for x in chunks]) for name in chunks[0] if name not in base.columns
    }
    if not all(np.isfinite(x).all() for x in extras.values()):
        raise ValueError("Nonfinite intent features")
    result = base.with_columns([pl.Series(name, values) for name, values in extras.items()])
    temporary = out_path.with_suffix(".parquet.tmp")
    result.write_parquet(temporary, compression="zstd", compression_level=3)
    temporary.replace(out_path)
    info = {"fingerprint": fingerprint, "features": list(extras)}
    stamp.write_text(json.dumps(info) + "\n")
    return info


def augment(data, base_cache, output, workers=8, statistics_dir=None):
    manifest = json.loads((base_cache / "manifest.json").read_text())
    split = manifest["config"]["split"]
    output.mkdir(parents=True, exist_ok=True)
    sources = "".join(Path(p).read_text() for p in [__file__, enrich.__file__, statistics.__file__])
    digest = hashlib.sha256(
        (manifest["fingerprint"] + sources + (str(statistics_dir) if statistics_dir else "")).encode()
    ).hexdigest()
    paths = sorted(base_cache.glob("*.parquet"))
    jobs = [
        (
            str(data / split / "impressions" / p.name),
            str(p),
            str(output / p.name),
            str(data / split),
            str(statistics_dir) if statistics_dir else None,
            split,
            digest,
        )
        for p in paths
    ]
    started, results = time.monotonic(), []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, result in enumerate(pool.map(shard, jobs), 1):
            results.append(result)
            if i % 16 == 0 or i == len(jobs):
                print(
                    f"{split} intent: {i}/{len(jobs)} shards, {time.monotonic() - started:.1f}s", flush=True
                )
    manifest["features"] += results[0]["features"]
    manifest["fingerprint"] = digest
    manifest["config"]["parent_cache"] = str(base_cache)
    manifest["config"]["intent_enrichment"] = True
    manifest["config"]["intent_statistics"] = str(statistics_dir) if statistics_dir else None
    manifest["enrichment_seconds"] = time.monotonic() - started
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/competition"))
    p.add_argument("--base-cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--statistics-dir", type=Path)
    p.add_argument("--workers", type=int, default=8)
    augment(**vars(p.parse_args()))
